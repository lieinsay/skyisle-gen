"""本地操作台服务（仅标准库 http.server）。

GET  /                        操作台页面
GET  /api/runs                产物目录列表
GET  /api/world?run=          世界数据包
GET  /api/fields?run=         特征场（量化）
GET  /api/grid?run=           ② 风场 / ④ 气候 1° 网格场（量化 + base64，R2）
GET  /api/texture?run=        行星贴图 PNG
GET  /api/config?run=         生效配置
GET  /api/check?run=          验收报告
GET  /api/ninegrid?run=&region=   九格表 markdown
GET  /api/path?run=&a=&b=&mode=   最优路径逐跳
GET  /api/island?run=&node=[&year=0][&force=1]   岛群生成器（第三层）：按需生成并返回摘要；/api/island/preview 取 preview.png（&main=1 主岛放大、&res=1 资源图）
GET  /island.html?run=&node=[&year=]   岛群调试台（2D 图层、四季、逐日天气、改年份 / 参数重生成；「营建此聚落」跳到 /town.html）
GET  /api/island/stats?run=            全量季型统计（islands/season_stats.json，没有就算，8000 群约 5 s）
GET  /api/island/data?run=&node=&year=   island.json + climate.json（含逐日天气）
GET  /api/island/raster?run=&node=       terrain.npz 的栅格（base64 定型数组，过大时抽稀）
GET  /water.html?run=&node=&island=&year=&day=&seconds=   所选岛的地表、地下水系三维透视
GET  /api/island/water                  同岛同刻的水系场景，网格和逐单元读数由返回的 X-Water-View 标识
GET  /api/island/water/asset?view=&part=terrain|surface   GET /api/island/water/cell?view=&cell=
POST /api/island/regen {run, node, year, sets:[...]}   强制重生成（可带 island.* 参数覆盖）
GET  /town.html?[run=&node=&site=] | ?[terrain=&style=]   营建调试台（聚落营建器，PLAN-TOWN 第五步；接口见 town_api.py）
GET  /api/town/styles · /api/town/style?name= · /api/town/sites?run=&node=   POST /api/town/plan {…}
POST /api/run  {seed, sets:[...], base_run}   后台重跑管线
GET  /api/run/status          进度
"""
from __future__ import annotations

import json
import shutil
import time
import threading
import traceback
import urllib.parse
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..cli import _ctx_from_run
from .bundle import build_fields, build_grid, build_river_display, build_texture, build_world, dumps
from .town_api import TownApi, town_dumps

STATIC = Path(__file__).parent / "static"


class App:
    def __init__(self, out_root: Path, water_sources=None, water_cache=None):
        self.out_root = Path(out_root)
        self.cache: dict[tuple, object] = {}
        self.lock = threading.Lock()
        self.island_lock = threading.Lock()   # 岛群生成器：一次只生成一个群，不挡住其它接口
        self.job = {"running": False, "log": [], "run_id": None, "error": None, "done_run": None}
        self.town = TownApi(self.out_root, self.ctx)
        from .water_view import WaterViews
        from .body3d_views import Terrain3DViews
        self.water = WaterViews(self.out_root, water_sources, water_cache)
        t3d_cache = (Path(water_cache) / "terrain3d") if water_cache else None
        self.terrain3d = Terrain3DViews(self.out_root, water_sources, t3d_cache)

    # ---- runs ----
    def runs(self) -> list[dict]:
        out = []
        if self.out_root.exists():
            for d in sorted(self.out_root.iterdir()):
                if (d / "manifest.json").exists() and (d / "s08_diffusion" / "fields.npz").exists():
                    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
                    out.append({"run_id": d.name, "seed": m.get("seed")})
        return out

    def ctx(self, run_id: str):
        return _ctx_from_run(str(self.out_root / run_id))

    def cached(self, key: tuple, fn):
        with self.lock:
            if key in self.cache:
                return self.cache[key]
        val = fn()
        with self.lock:
            self.cache[key] = val
        return val

    def invalidate(self, run_id: str):
        with self.lock:
            for k in [k for k in self.cache if k[1] == run_id]:
                del self.cache[k]

    # ---- pipeline job ----
    def start_run(self, seed: int, sets: list[str], run_id: str | None):
        if self.job["running"]:
            raise RuntimeError("已有任务在运行")
        from ..config import load_config
        from ..pipeline import run as pipeline_run
        cfg = load_config(sets=sets)
        rid = run_id or f"web-seed{seed}"
        cfg.setdefault("run", {})["id"] = rid
        self.job = {"running": True, "log": [], "run_id": rid, "error": None, "done_run": None}

        def work():
            try:
                pipeline_run(cfg, seed, self.out_root, upto=10, log=self.job["log"].append)
                self.invalidate(rid)
                self.job["done_run"] = rid
            except Exception as e:  # noqa: BLE001
                self.job["error"] = f"{e}\n{traceback.format_exc()[-1500:]}"
            finally:
                self.job["running"] = False

        threading.Thread(target=work, daemon=True).start()
        return rid


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *a, app: App, **kw):
        self.app = app
        super().__init__(*a, **kw)

    def log_message(self, fmt, *args):  # 安静
        pass

    def _send(self, body: bytes, ctype: str = "application/json; charset=utf-8", code: int = 200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(dumps(obj).encode("utf-8"), code=code)

    def _water_status(self, token, wait=False):
        while True:
            state = self.app.water.status(token)
            if isinstance(state, Path):
                self._water_file(state, "application/json; charset=utf-8", token)
                return
            if state["state"] == "error":
                self._json({"error": state["message"]}, 422)
                return
            if not wait:
                self._json(state, 202)
                return
            time.sleep(1)

    def _terrain3d_status(self, token, wait=False):
        while True:
            state = self.app.terrain3d.status(token)
            if isinstance(state, Path):
                self._water_file(state, "application/json; charset=utf-8", token)
                return
            if state["state"] == "error":
                self._json({"error": state["message"]}, 422)
                return
            if not wait:
                self._json(state, 202)
                return
            time.sleep(0.5)

    def _water_file(self, path, content_type, token=None, compressed=False):
        with path.open("rb") as stream:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(path.stat().st_size))
            if token:
                self.send_header("X-Water-View", token)
            if compressed:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Cache-Control", "private, max-age=31536000, immutable" if compressed else "no-store")
            self.end_headers()
            shutil.copyfileobj(stream, self.wfile, 256*1024)

    def do_GET(self):
        try:
            url = urllib.parse.urlparse(self.path)
            q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
            p = url.path
            if p in ("/", "/index.html"):
                self._send((STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif p == "/island.html":
                self._send((STATIC / "island.html").read_bytes(), "text/html; charset=utf-8")
            elif p in ("/water.html", "/water.js", "/water-catchments.js", "/water-calendar.js", "/water-profile.js", "/water.css",
                       "/terrain3d.html", "/terrain3d.js", "/terrain3d.css"):
                mime = {".html":"text/html", ".js":"application/javascript", ".css":"text/css"}
                f = STATIC / p[1:]
                self._send(f.read_bytes(), mime[f.suffix]+"; charset=utf-8")
            elif p == "/api/island/terrain3d":
                token = self.app.terrain3d.prepare(q)
                self._terrain3d_status(token, wait=q.get("prepare") != "1")
            elif p == "/api/island/terrain3d/status":
                self._terrain3d_status(q["view"])
            elif p == "/api/island/terrain3d/version":
                self._json({"format": self.app.terrain3d.format, "service": "zhouzhu-terrain3d"})
            elif p == "/api/island/terrain3d/asset":
                path = self.app.terrain3d.asset(q["view"], q["part"])
                self._water_file(path, "application/octet-stream", compressed=True)
            elif p == "/api/island/terrain3d/flow":
                self._json(self.app.terrain3d.underground_flow(q))
            elif p == "/api/island/terrain3d/section":
                self._json(self.app.terrain3d.section(q))
            elif p == "/api/island/terrain3d/probe":
                self._json(self.app.terrain3d.probe(q))
            elif p == "/api/island/terrain3d/voxels":
                gz_payload = self.app.terrain3d.voxels(q)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(gz_payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(gz_payload)
            elif p == "/api/island/water":
                token = self.app.water.prepare(q)
                self._water_status(token, wait=q.get("prepare") != "1")
            elif p == "/api/island/water/status":
                self._water_status(q["view"])
            elif p == "/api/island/water/version":
                self._json({"format": self.app.water.format})
            elif p == "/api/island/water/calendar":
                from .water_calendar import reference_file
                calendar = self.app.water.calendar(
                    q["run"], int(q["node"]), int(q["island"]),
                    int(q.get("year", 0)), int(q.get("day", 85)), float(q.get("seconds", 27000))
                )
                if calendar["estimate"] and q.get("mode","exact")=="exact" and int(q.get("year",0))==0:
                    index = reference_file(self.app.water.catalog,q["run"],int(q["node"]),int(q["island"]))
                    if index.with_name("survey.json").is_file():
                        survey = json.loads(index.with_name("survey.json").read_bytes())
                        if survey["source"]==json.loads(index.read_bytes())["source"]:
                            calendar["survey"] = survey["days"].get(q.get("day"))
                self._json(calendar)
            elif p == "/api/island/water/analogue":
                self._json(self.app.water.analogue(q))
            elif p == "/api/island/water/asset":
                path = self.app.water.asset(q["view"], q["part"])
                self._water_file(path, "application/octet-stream", compressed=True)
            elif p == "/api/island/water/profile":
                self._json(self.app.terrain3d.water_profile(q))
            elif p == "/api/island/water/cell":
                self._json(self.app.water.cell(q["view"], int(q["cell"]), int(q["body"]) if "body" in q else None))
            elif p == "/town.html":
                self._send((STATIC / "town.html").read_bytes(), "text/html; charset=utf-8")
            elif p == "/api/town/styles":
                self._send(town_dumps(self.app.town.styles()).encode("utf-8"))
            elif p == "/api/town/style":
                import json as _json
                self._send(self.app.town.style_text(q["name"], _json.loads(q.get("sets", "[]"))).encode("utf-8"), "text/plain; charset=utf-8")
            elif p == "/api/town/sites":
                self._send(town_dumps(self.app.town.sites(q["run"], int(q["node"]))).encode("utf-8"))
            elif p == "/api/island/stats":
                rid = q["run"]
                f = self.app.out_root / rid / "islands" / "season_stats.json"
                if not f.exists() or q.get("force") == "1":
                    from ..island import resolve_island_settings
                    from ..island.climate import classify_all
                    ctx = self.app.ctx(rid)
                    with self.app.island_lock:
                        classify_all(ctx, resolve_island_settings(ctx).island, log=lambda *a: None)
                self._send(f.read_bytes())
            elif p == "/api/island/data":
                self._json(self._island_data(q["run"], int(q["node"]), int(q.get("year", 0)), q.get("force") == "1"))
            elif p == "/api/island/raster":
                body = self._island_raster(q["run"], int(q["node"]))
                self._send(body)
            elif p.startswith("/vendor/"):
                f = (STATIC / "vendor" / Path(p).name)
                if f.exists():
                    self._send(f.read_bytes(), "application/javascript; charset=utf-8")
                else:
                    self._send(b"not found", "text/plain", 404)
            elif p == "/api/runs":
                self._json({"runs": self.app.runs(), "job": self.app.job})
            elif p == "/api/run/status":
                self._json(self.app.job)
            elif p == "/api/world":
                rid = q["run"]
                body = self.app.cached(("world", rid), lambda: dumps(build_world(self.app.ctx(rid))).encode("utf-8"))
                self._send(body)
            elif p == "/api/fields":
                rid = q["run"]
                body = self.app.cached(("fields", rid), lambda: dumps(build_fields(self.app.ctx(rid))).encode("utf-8"))
                self._send(body)
            elif p == "/api/grid":
                rid = q["run"]
                body = self.app.cached(("grid", rid), lambda: dumps(build_grid(self.app.ctx(rid))).encode("utf-8"))
                self._send(body)
            elif p == "/api/texture":
                rid = q["run"]
                body = self.app.cached(("texture", rid), lambda: build_texture(self.app.ctx(rid)))
                self._send(body, "image/png")
            elif p == "/api/config":
                rid = q["run"]
                self._json(self.app.ctx(rid).cfg)
            elif p == "/api/check":
                rid = q["run"]
                f = self.app.out_root / rid / "s10_output" / "check.json"
                self._send(f.read_bytes() if f.exists() else b'{"items":[]}')
            elif p == "/api/ninegrid":
                rid = q["run"]
                r = int(q["region"])
                ctx = self.app.ctx(rid)
                from ..ninegrid import RegionData, build_region_md
                rd = self.app.cached(("rd", rid), lambda: RegionData(ctx))
                md, _src = build_region_md(rd, r)
                self._send(md.encode("utf-8"), "text/markdown; charset=utf-8")
            elif p == "/api/path":
                rid = q["run"]
                self._json(self._path(rid, int(q["a"]), int(q["b"]), q.get("mode", "trade")))
            elif p == "/api/island":
                self._json(self._island(q["run"], int(q["node"]), int(q.get("year", 0)), q.get("force") == "1"))
            elif p == "/api/island/preview":
                name = "preview_main.png" if q.get("main") == "1" else ("preview_resources.png" if q.get("res") == "1" else "preview.png")
                f = self.app.out_root / q["run"] / "islands" / str(int(q["node"])) / name
                self._send(f.read_bytes(), "image/png") if f.exists() else self._send(b"not found", "text/plain", 404)
            else:
                self._send(b"not found", "text/plain", 404)
        except ConnectionError:
            return
        except (FileNotFoundError, ValueError, KeyError) as e:
            self._json({"error": str(e)}, 404 if isinstance(e, FileNotFoundError) else 400)
        except Exception as e:  # noqa: BLE001
            self._json({"error": str(e), "trace": traceback.format_exc()[-1200:]}, 500)

    def _path(self, rid, a, b, mode):
        import numpy as np
        from .. import MODES
        from ..graph import CSR, dijkstra
        from ..weights import lambda_ref, load_directed
        ctx = self.app.ctx(rid)
        g = self.app.cached(("graph", rid), lambda: load_directed(ctx))
        N = int(g["src_d"].max()) + 1
        csr = self.app.cached(("csr", rid), lambda: CSR(N, g["src_d"], g["dst_d"]))
        mi = MODES.index(mode)
        lam = lambda_ref(ctx.cfg)[mode]
        wgt = lam * g["cost_m"][:, mi] + g["L"][:, mi]
        dist, pn, pe = dijkstra(csr, wgt, [a])
        if not np.isfinite(dist[b]):
            return {"reachable": False}
        path, hops = [], []
        u = b
        while u >= 0:
            path.append(int(u))
            if pn[u] >= 0:
                e = int(pe[u])
                hops.append({"node": int(u), "cost": round(float(g["cost_m"][e, mi]), 3),
                             "perm": round(float(g["perm_d"][e, mi]), 4)})
            u = int(pn[u])
        path.reverse()
        hops.reverse()
        acc = 0.0
        for h in hops:
            acc += lam * h["cost"] - np.log(max(h["perm"], 1e-300))
            h["reach"] = round(float(np.exp(-acc)), 4)
        return {"reachable": True, "path": path, "hops": hops, "reach": round(float(np.exp(-dist[b])), 4),
                "lambda_ref": lam}

    def _island(self, rid, node, year, force):
        """岛群生成器：产物是当前的（版本戳对得上、同年份）就直接读，否则生成（约 5–15 s）。只读管线产物，不回灌。"""
        ctx = self.app.ctx(rid)
        out = ctx.out_dir / "islands" / str(node)
        from ..island import generate, products_stale
        if self._island_needs_generation(ctx, node, year, force):
            with self.app.island_lock:
                generate(ctx, node, year=year, log=lambda *a: None)
        J = json.loads((out / "island.json").read_text(encoding="utf-8"))
        C = json.loads((out / "climate.json").read_text(encoding="utf-8"))
        return {"node": node, "meta": J["meta"], "constraints": J["constraints"], "layout": J["layout"], "n_islands": len(J["islands"]),
                "islands": [{k: i[k] for k in ("id", "area_km2", "peak_m", "cliff_m", "age_zh", "n_lakes", "has_perennial_river")} for i in J["islands"][:8]],
                "hydro": {k: J["hydro"][k] for k in ("precip_mm", "n_lakes", "lake_km2", "main_basins")}, "landcover": J["landcover"]["share"],
                "climate": {"season_type_zh": C["season_type_zh"], "annual": C["annual"], "thermal": C["thermal"],
                            "seasons": [{k: s[k] for k in ("index", "name", "days", "temp_c", "temp_sea_c", "precip_mm", "storm", "window", "wind", "band_shift_deg")} for s in C["seasons"]]},
                "weather": C.get("weather", {}), "preview": f"/api/island/preview?run={rid}&node={node}&t={int(time.time())}",
                "preview_main": f"/api/island/preview?run={rid}&node={node}&main=1&t={int(time.time())}", "dir": str(out)}

    def _island_needs_generation(self, ctx, node, year, force):
        from ..island import products_stale
        stale = products_stale(ctx, node, year)
        review = self.app.water.catalog.get("runs", {}).get(ctx.out_dir.name, {}).get("review", {})
        if review.get("node") == node and (stale or force):
            raise ValueError(f"已发布地形样板须从同一游戏包准备总览。{stale or '重新制包后可更新'}")
        return bool(stale or force)

    def _island_data(self, rid, node, year, force=False, sets=None):
        ctx = self.app.ctx(rid)
        out = ctx.out_dir / "islands" / str(node)
        from ..island import generate, products_stale, resolve_island_settings
        if self._island_needs_generation(ctx, node, year, force):
            with self.app.island_lock:
                generate(ctx, node, year=year, sets=list(sets or []), log=lambda *a: None)
        J = json.loads((out / "island.json").read_text(encoding="utf-8"))
        C = json.loads((out / "climate.json").read_text(encoding="utf-8"))
        S = json.loads((out / "settlements.json").read_text(encoding="utf-8")) if (out / "settlements.json").exists() else None
        RS = json.loads((out / "resources.json").read_text(encoding="utf-8")) if (out / "resources.json").exists() else None
        RV = json.loads((out / "rivers.json").read_text(encoding="utf-8")) if (out / "rivers.json").exists() else None
        if RV:
            RV = build_river_display(RV)
        settings = resolve_island_settings(ctx, J["meta"].get("config_overrides"))
        return {"node": node, "run": rid, "year": year, "island": J, "climate": C, "settlements": S, "resources": RS, "rivers": RV, "island_cfg": settings.island,
                "preview_res": f"/api/island/preview?run={rid}&node={node}&res=1&t={int(time.time())}",
                "preview": f"/api/island/preview?run={rid}&node={node}&t={int(time.time())}",
                "preview_main": f"/api/island/preview?run={rid}&node={node}&main=1&t={int(time.time())}"}

    def _island_raster(self, rid, node) -> bytes:
        import base64
        import numpy as np
        ctx = self.app.ctx(rid)
        f = ctx.out_dir / "islands" / str(node) / "terrain.npz"
        with np.load(f) as z:
            arrs = {k: z[k] for k in z.files}
        H, W = arrs["height"].shape
        step = 1
        while (H // step) * (W // step) > 1_600_000:
            step += 1
        def pick(a):
            return np.ascontiguousarray(a[::step, ::step])
        h = pick(arrs["height"]).astype(np.float64)
        void = np.isnan(h)
        hq = np.where(void, 0, np.clip(np.round(h), 0, 65534) + 1).astype(np.uint16)   # 0 = 虚空，其余 = 高度 + 1
        out = {"rows": int(hq.shape[0]), "cols": int(hq.shape[1]), "step": step,
               "height_u16": base64.b64encode(hq.tobytes()).decode("ascii"),
               "island_id_i16": base64.b64encode(pick(arrs["island_id"]).astype(np.int16).tobytes()).decode("ascii")}
        review = self.app.water.catalog.get("runs", {}).get(rid, {}).get("review", {})
        if review.get("node") == node:
            wet = np.load(f.parent/"sample_wet.npy", allow_pickle=False)
            if wet.shape != (H, W):
                raise ValueError("样板湿格与地形的范围不同")
            out["sample_wet_u8"] = base64.b64encode(pick(wet).astype("u1").tobytes()).decode("ascii")
            out["height_f32"] = base64.b64encode(h.astype("<f4").tobytes()).decode("ascii")
        # P6b：landcover_natural = 没有人以前的地表（码同 landcover），landuse = 人工改造（0 没动过 … 7 采场，island/waterworks.py 的 LANDUSE_CLASSES）
        for k, dt in (("landcover", np.uint8), ("river", np.uint8), ("stream", np.uint8), ("lake", np.uint8), ("arable", np.uint8), ("cliff", np.uint8),
                      ("floodplain", np.uint8), ("terrain_zone", np.uint8), ("resource", np.uint8), ("landcover_natural", np.uint8), ("landuse", np.uint8),
                      ("lith", np.uint8),                                                # B2：出露岩性（码见 island.json 的 lith.classes）
                      ("confine", np.uint8), ("river_water", np.uint8)):   # C2 限制度、C1 记成水面的河道格
            if k in arrs:
                out[k + "_u8"] = base64.b64encode(pick(arrs[k]).astype(dt).tobytes()).decode("ascii")
        if "wt_depth_m" in arrs:      # B（四点四十九）：水位埋深（m，0–255 饱和；255 = 虚空 / 更深）——调试台「水位埋深」底图
            wd = np.nan_to_num(pick(arrs["wt_depth_m"]).astype(np.float64), nan=255.0, posinf=255.0, neginf=0.0)
            out["wtdepth_u8"] = base64.b64encode(np.clip(np.round(wd), 0, 255).astype(np.uint8).tobytes()).decode("ascii")
        if "cultivable" in arrs:      # P5：田的编码与 farmland.png 同——1 宜垦没开 / 2 已垦的田 / 3 已垦的梯田 / 4 撂荒
            from ..island.output import farmland_codes
            out["farm_u8"] = base64.b64encode(pick(farmland_codes(arrs)).astype(np.uint8).tobytes()).decode("ascii")
        if "res_field" in arrs:       # 散资源的赋存场 [K, H, W]（品位 × 255），层序见 resources.json 的 fields.kinds
            rf = np.ascontiguousarray(arrs["res_field"][:, ::step, ::step]).astype(np.uint8)
            out["res_field_u8"] = base64.b64encode(rf.tobytes()).decode("ascii")
            out["res_field_k"] = int(rf.shape[0])
        if "w_ch_m" in arrs:          # 河道（平岸）宽 × 2（年均流量口径；平岸宽在 rivers.json 的 segments 里）（0.5 m 一档，C1 去夸张后大多几米）、水深 × 10（u8：到 127.5 m / 25.5 m）
            out["river_width_u8"] = base64.b64encode(np.clip(np.round(pick(arrs["w_ch_m"]) * 2.0), 0, 255).astype(np.uint8).tobytes()).decode("ascii")
            out["river_depth_u8"] = base64.b64encode(np.clip(np.round(pick(arrs["d_ch_m"]) * 10.0), 0, 255).astype(np.uint8).tobytes()).decode("ascii")
        if "floor_w_m" in arrs:       # C2 谷底宽 / 20 m（到 5100 m）；C4 凝结水 / 4 mm（到 1020 mm）
            out["floor_w_u8"] = base64.b64encode(np.clip(np.round(pick(arrs["floor_w_m"]) / 20.0), 0, 255).astype(np.uint8).tobytes()).decode("ascii")
        if "slope_deg" in arrs:
            out["slope_u8"] = base64.b64encode(np.clip(np.round(pick(arrs["slope_deg"]) * 4), 0, 255).astype(np.uint8).tobytes()).decode("ascii")
        if "flowacc_km2" in arrs:
            fa = pick(arrs["flowacc_km2"]).astype(np.float64)
            out["flowacc_log_u8"] = base64.b64encode(np.clip(np.round(np.log10(np.maximum(fa, 0.0) + 0.01) * 40 + 100), 0, 255).astype(np.uint8).tobytes()).decode("ascii")
        return json.dumps(out).encode("utf-8")

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/api/run":
                rid = self.app.start_run(int(body.get("seed", 42)), list(body.get("sets", [])),
                                         body.get("run_id"))
                self._json({"started": True, "run_id": rid})
            elif self.path == "/api/town/plan":
                self._send(town_dumps(self.app.town.plan(body)).encode("utf-8"))
            elif self.path == "/api/island/regen":
                sets = [str(x).strip() for x in body.get("sets", []) if str(x).strip()]
                bad = [x for x in sets if not x.startswith("island.") or "=" not in x]
                if bad:
                    self._json({"error": f"参数覆盖只接受 island.a.b=value：{bad}"}, 400)
                else:
                    self._json(self._island_data(body["run"], int(body["node"]), int(body.get("year", 0)), force=True, sets=sets))
            else:
                self._send(b"not found", "text/plain", 404)
        except Exception as e:  # noqa: BLE001
            self._json({"error": str(e)}, 400)


def serve(out_root: Path, port: int = 8642, open_browser: bool = True, host: str = "127.0.0.1",
          water_sources=None, water_cache=None):
    """host 可以是逗号分隔的多个地址（每个地址一个监听套接字）。
    不接受 0.0.0.0 / ::：远程机（ME Pro）上要显式列出内网与 WG 地址，不要把操作台暴露到所有网卡。"""
    hosts = [h.strip() for h in host.split(",") if h.strip()] or ["127.0.0.1"]
    for h in hosts:
        if h in ("0.0.0.0", "::", "*"):
            raise SystemExit(f"--host 不接受 {h}：请显式列出地址，例如 --host 192.168.0.116,10.8.0.12")
    app = App(out_root, water_sources, water_cache)
    servers = []
    for h in hosts:
        srv = ThreadingHTTPServer((h, port), partial(Handler, app=app))
        srv.daemon_threads = True
        servers.append(srv)
    urls = [f"http://{h}:{port}/" for h in hosts]
    print(f"操作台：{'   '.join(urls)}   产物根目录：{Path(out_root).resolve()}   Ctrl+C 退出")
    if open_browser and hosts[0] in ("127.0.0.1", "localhost", "::1"):
        import webbrowser
        threading.Timer(0.8, lambda: webbrowser.open(urls[0])).start()
    for srv in servers[1:]:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        servers[0].serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for srv in servers:
            srv.shutdown()


def export_static(ctx, out_file: Path, body_only: bool = False) -> Path:
    """单文件导出：同一界面，数据与贴图内嵌，无重跑功能。
    body_only=True 时去掉 doctype/html/head/body 外壳（供嵌入式页面宿主使用）。"""
    import base64
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    if body_only:
        import re
        head = re.search(r"<head>(.*?)</head>", html, re.S).group(1)
        head = re.sub(r"<meta[^>]*>", "", head)
        body = re.search(r"<body>(.*?)</body>", html, re.S).group(1)
        html = head.strip() + "\n" + body
    world = build_world(ctx)
    fields = build_fields(ctx)
    tex = base64.b64encode(build_texture(ctx)).decode("ascii")
    from ..ninegrid import RegionData, build_region_md
    rd = RegionData(ctx)
    grids = {str(r): build_region_md(rd, r)[0] for r in range(rd.n_regions)}
    check_f = ctx.stage_dir(10) / "check.json"
    check = json.loads(check_f.read_text(encoding="utf-8")) if check_f.exists() else {"items": []}
    inline = {"world": world, "fields": fields, "grid": build_grid(ctx),
              "texture": "data:image/png;base64," + tex,
              "ninegrid": grids, "check": check, "config": ctx.cfg}
    payload = "<script>window.__INLINE__=" + dumps(inline).replace("</", "<\\/") + ";</script>"
    html = html.replace("<!--INLINE-->", payload)
    # 内嵌 globe.gl：单文件完全离线
    vendor = (STATIC / "vendor" / "globe.gl.min.js").read_text(encoding="utf-8")
    html = html.replace('<script src="vendor/globe.gl.min.js"></script><!--VENDOR-->',
                        "<script>" + vendor.replace("</script", "<\\/script") + "</script>")
    out_file.write_text(html, encoding="utf-8")
    return out_file
