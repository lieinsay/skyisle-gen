"""整岛三维连续底子（ZIB1 / IslandBody3D）的正式三维透视服务后端：
1. 为「岛屿水系 3D 透视」（water.html, VIEW_FORMAT=8）提供无缝贴线床面、亚三角形连续湿边、真实 Strahler 流域、逐日/任意年份水情与岩溶暗河通路；
2. 为「岛屿地形与地下 3D 透视」（terrain3d.html）提供九类成因地貌、表层/下伏岩性、松土剥离、空岛浮石底壳、三维地下溶洞/暗河/矿脉、潜水面、实时三维剖切墙与钻孔柱状取样。
"""
from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time

import numpy as np

from ..cli import _ctx_from_run
from ..config import CONFIG_DIR
from ..island import resolve_island_settings, with_island_profile
from ..island.engine import flat_config, inputs, planet_obj
from .water_source import Archive, matches_manifest, published_weather

TERRAIN3D_FORMAT = 3

@lru_cache(maxsize=4)
def _native_fingerprint(path: Path, _size: int, _mtime_ns: int) -> str:
    with path.open("rb") as extension:
        return hashlib.file_digest(extension, "sha256").hexdigest()[:16]


STRATA_LAYERS_ZH = [
    {"index": 0, "key": "topsoil", "name": "① 表土与河谷冲积覆盖层", "color": "#c59a5d",
     "host_desc": "风化坡积松土、河湖冲积砂砾与崖脚倒石堆（裸岩陡崖处自然尖灭露岩）"},
    {"index": 1, "key": "sedimentary", "name": "② 海相灰岩与泥灰岩沉积盖层", "color": "#88a4b0",
     "host_desc": "褶皱互层海相沉积岩 · 内嵌全岛岩溶溶洞、地下暗河与连续潜水面"},
    {"index": 2, "key": "gabbro_base", "name": "③ 坚硬辉长岩结晶基底山核", "color": "#586875",
     "host_desc": "中部隆起捅穿沉积层成高山陡崖 · 内穿顺构造主轴斜插的热液富金属矿脉"},
    {"index": 3, "key": "serpentinite", "name": "④ 深部变质蛇纹岩超基性层", "color": "#4f735e",
     "host_desc": "结晶基底下部超基性变质岩层，低渗致密承托上覆岩核"},
    {"index": 4, "key": "pumice_keel", "name": "⑤ 空岛闭孔浮石核心底壳", "color": "#cfc4b4",
     "host_desc": "倒锥形轻质浮力骨架底壳 · 内含深部巨型浮石气泡空腔"},
]

LANDFORM_CLASSES_ZH = [
    {"id": 0, "key": "coastal_rim", "name": "海岸与临空岛缘", "color": "#c7b287",
     "desc": "空岛外缘岸线与临空断崖顶缘过渡带（岸距 < 42 m）"},
    {"id": 1, "key": "bare_cliff", "name": "裸岩陡崖与岩壁", "color": "#d95f43",
     "desc": "坡度 ≥ 26.5° 且覆土极薄（< 0.16 m）的硬岩断崖与单斜层阶崖，保留几何硬法线真棱角"},
    {"id": 2, "key": "rock_ridge", "name": "裸岩山脊与岩台", "color": "#9b8d9e",
     "desc": "高处构造脊线、风化露岩山梁与薄土结构岩台（覆土 < 0.09 m）"},
    {"id": 3, "key": "talus_slope", "name": "崖脚崩积倒石堆", "color": "#c98a4b",
     "desc": "陡崖下方重力崩塌堆积的粗角砾麓坡（松散块石，天然休止角 ~36°）"},
    {"id": 4, "key": "regolith_slope", "name": "风化残积覆土山坡", "color": "#6f9e61",
     "desc": "坡度 ≥ 7.5° 的连续风化残积/坡积覆土丘陵与山坡（圆顺无微坑，休止角 ~27.5°）"},
    {"id": 5, "key": "gentle_plateau", "name": "连绵缓坡与构造台地", "color": "#a8c67c",
     "desc": "坡度 < 7.5° 的开阔连绵缓坡、山间平坝与构造台面"},
    {"id": 6, "key": "alluvial_valley", "name": "冲积河谷与漫滩阶地", "color": "#dfca74",
     "desc": "河流泥沙冲淤塑造的平缓谷底、河漫滩与边滩阶地（砂砾粉砂，休止角 ~32°）"},
    {"id": 7, "key": "channel_bed", "name": "连续河槽（深潭 / 浅滩）", "color": "#39b8c2",
     "desc": "平岸槽肩线以下的连续河道槽底，含弯道凹岸冲刷深潭与砾石浅滩托水槛"},
    {"id": 8, "key": "lake_basin", "name": "成因湖盆与洼地底床", "color": "#4f7fd8",
     "desc": "构造与差异溶蚀形成的非凸湖泊盆底与汇水蓄水洼地"},
]

SUBSURFACE_MATS_ZH = [
    {"id": 0, "name": "岛外 / 空气", "kind": "void", "color": "#122023", "mechanics": "空岛外部大气或地表以上空间"},
    {"id": 1, "name": "河湖冲积砂砾层", "kind": "loose", "color": "#dfc278", "mechanics": "松散无黏聚力（休止角 ~32°，饱水 ~24°），无支护挖掘易滑沙坍塌"},
    {"id": 2, "name": "风化残积松土层", "kind": "loose", "color": "#b88954", "mechanics": "弱黏聚力（休止角 ~27.5°），大跨度掏挖易塌顶，需支护"},
    {"id": 3, "name": "陡崖崩积碎石层", "kind": "loose", "color": "#c47d46", "mechanics": "粗角砾堆积（休止角 ~36°），孔隙大易滚落"},
    {"id": 4, "name": "海相硬石灰岩层", "kind": "rock", "color": "#88a4b0", "mechanics": "高抗拉强度 ~8.2 MPa，可自承大跨度洞顶，发育岩溶溶洞与暗河"},
    {"id": 5, "name": "软泥灰岩隔水夹层", "kind": "rock", "color": "#adb897", "mechanics": "抗拉强度 ~2.6 MPa，低渗透隔水层，常托举上覆岩溶水出泉"},
    {"id": 6, "name": "坚硬辉长岩基底", "kind": "rock", "color": "#586875", "mechanics": "致密坚硬 ~16.0 MPa，陡倾节理成有棱有角山崖，稳固耐深挖"},
    {"id": 7, "name": "深部变质蛇纹岩", "kind": "rock", "color": "#4f735e", "mechanics": "超基性变质岩 ~6.4 MPa，伴生铬镍矿化"},
    {"id": 8, "name": "断层热液金属矿脉", "kind": "vein", "color": "#e58928", "mechanics": "顺构造断裂面斜插地底（~14.5 MPa），可顺矿苗追脉深采"},
    {"id": 9, "name": "空岛闭孔浮石底壳", "kind": "keel", "color": "#cfc4b4", "mechanics": "轻质多孔浮石核心骨架（~1.9 MPa），提供整岛浮力，内含巨型空腔"},
    {"id": 10, "name": "天然地下溶洞 / 空腔", "kind": "cavity", "color": "#263849", "mechanics": "天然三维地下可通行空间（岩溶洞厅 / 裂隙晶洞 / 浮石巨洞）"},
    {"id": 11, "name": "地下暗河 / 洞穴水体", "kind": "water", "color": "#2ca3d8", "mechanics": "溶洞廊道内的流动暗河或饱水深潭，挖穿会引发涌水"},
]

CAVITY_KINDS_ZH = {
    0: "石灰岩溶洞与暗河廊道",
    1: "构造断层裂隙与富矿脉",
    2: "深部浮石骨架巨型空腔",
}


def find_zib_entry(ctx, catalog: dict, node: int, island: int):
    """检查 catalog 是否为该 (run, node, island) 登记了 ZIB1 三维连续底子归档。"""
    entry = catalog.get("runs", {}).get(ctx.out_dir.name, {})
    if not entry:
        return None
    root = Path(catalog.get("root", ctx.out_dir))
    zib_map = entry.get("zib_islands", {})
    key_pair = f"{node}:{island}"
    rel = zib_map.get(key_pair) or (zib_map.get(str(island)) if entry.get("review", {}).get("node", node) == node else None)
    zib_path = None
    if rel:
        cand = (root / rel).resolve()
        if cand.is_file():
            zib_path = cand
    if zib_path is None and "groups" in entry:
        cand = (root / entry["groups"] / str(node) / "watershed" / f"island-{island}.zib").resolve()
        if cand.is_file():
            zib_path = cand
    if zib_path is None:
        return None
    if "manifest_sha256" in entry and not matches_manifest(ctx.out_dir / "manifest.json", entry):
        raise ValueError("ZIB1 样板登记的行星阶段指纹与当前 run 不符")
    weather_path = None
    weather_sig = entry.get("island_sha1")
    if "groups" in entry:
        grp = (root / entry["groups"] / str(node)).resolve()
        wp = grp / "watershed" / "weather.bin"
        if wp.is_file():
            if not weather_sig and (grp / "stamp.json").is_file():
                weather_sig = json.loads((grp / "stamp.json").read_bytes())["run"]["island_sha1"]
            weather_path = wp
    return {
        "zib_path": zib_path,
        "weather_path": weather_path,
        "weather_sig": weather_sig,
        "entry": entry,
        "source_label": entry.get("source_label", "整岛三维连续底子 ZIB1"),
    }


@lru_cache(maxsize=4)
def _archived_weather(path, sig, node, size, mtime):
    return published_weather(Archive(path, b"ZWW1", node, sig))


def _year_weather(ctx, body, node, year, archived, days):
    """源档以外独立生成当年和上年，不遍历中间的年份。"""
    from .. import _core
    ctx_w = with_island_profile(ctx, CONFIG_DIR / "watershed_group.toml")
    cfg = _core.make_config(flat_config(resolve_island_settings(ctx_w).island))
    inp = inputs(ctx_w, node, {})
    pv = planet_obj(ctx_w)

    def read(y):
        if archived and y >= 0 and (y + 1) * days <= len(archived["rain_mm"]):
            sl = slice(y * days, (y + 1) * days)
            return archived["rain_mm"][sl], archived["temp_c"][sl]
        data = _core.weather_year(inp, pv, cfg, body.rim_m, y)["weather"]
        return (np.asarray(data["precip_mm"], dtype=float).tolist(),
                np.asarray(data["temp_c"], dtype=float).tolist())

    rain, temp = read(year)
    prev_rain, prev_temp = read(year - 1)
    if len(rain) != days or len(prev_rain) != days:
        raise ValueError("岛群雨温年长与历法不符")
    return dict(day_seconds=archived["day_seconds"] if archived else ctx.load_json(1, "planet")["calendar"]["day_hours"] * 3600.,
                climate_rain_mm=body.mean_rain_mm, reference_height_m=body.ref_height_m, lapse_c_km=body.lapse_c_km,
                reference_temp_c=archived["reference_temp_c"] if archived else temp,
                rain_mm=rain, temp_c=temp, antecedent_rain_mm=prev_rain, antecedent_temp_c=prev_temp)


def water_at_date(ctx, info, body, node, year, day, seconds):
    from .. import _core
    days = round(ctx.load_json(1, "planet")["calendar"]["year_days_solar"])
    absolute = year * days + day
    if year < 0 or not 0 <= day < days or absolute > 2147483647:
        raise ValueError("岛历日期超出有效范围")
    archived = None
    archive_key = None
    if info and info["weather_path"] and info["weather_sig"]:
        path = info["weather_path"]
        stat = path.stat()
        archive_key = (path, info["weather_sig"], node, stat.st_size, stat.st_mtime_ns)
        archived = _archived_weather(*archive_key)
        if len(archived["reference_temp_c"]) != days or len(archived["rain_mm"]) % days:
            raise ValueError("登记天气与岛历年长不一致")
    covered = archived is not None and absolute < len(archived["rain_mm"])
    first = 0 if covered else year * days
    key = (body, archive_key, first, covered)
    with RUNTIME.lock:
        if key not in RUNTIME.calendars:
            forcing = archived if covered else _year_weather(ctx, body, node, year, archived, days)
            RUNTIME.calendars[key] = (_core.IslandWaterCalendar(body, forcing, first), forcing)
            if len(RUNTIME.calendars) > 6:
                RUNTIME.calendars.popitem(last=False)
        RUNTIME.calendars.move_to_end(key)
        calendar, forcing = RUNTIME.calendars[key]
    if not 0 <= seconds < forcing["day_seconds"]:
        raise ValueError("岛历时刻超出当日范围")
    source = info["source_label"] if info else "按需构建的岛体"
    method = "登记天气与连续库存" if covered else "当年天气，库存用上一年雨温预热"
    return calendar.solve(absolute, seconds), forcing["rain_mm"][absolute - first], f"{source} · {method}"



class _RuntimeManager:
    """进程内共享的 IslandBody3D + WholeIslandBase3D 缓存，避免水系与地形服务重复建网。"""
    def __init__(self):
        self.lock = threading.Lock()
        self.items = OrderedDict()
        self.calendars = OrderedDict()

    def get_or_load(self, ctx, catalog: dict, node: int, island: int, cache_dir: Path, report=None):
        from .. import _core
        zib_info = find_zib_entry(ctx, catalog, node, island)
        if zib_info:
            zib_path = zib_info["zib_path"]
            stat = zib_path.stat()
            key = ("file", str(zib_path), stat.st_size, stat.st_mtime_ns)
        else:
            ctx_i = with_island_profile(ctx, CONFIG_DIR / "watershed_group.toml")
            settings = resolve_island_settings(ctx_i)
            native_path = Path(_core.__file__).resolve()
            native_stat = native_path.stat()
            native_sig = _native_fingerprint(native_path, native_stat.st_size, native_stat.st_mtime_ns)
            sig_parts = [ctx.seed, node, island, settings.stamp, native_sig]
            sig = hashlib.sha256(json.dumps(sig_parts, sort_keys=True).encode()).hexdigest()[:24]
            zib_path = cache_dir / "zib-auto" / f"{ctx.out_dir.name}-{node}-{island}-{sig}.zib"
            key = ("auto", str(zib_path))

        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return (*self.items[key], zib_info, zib_path)

        if not zib_path.is_file():
            if report:
                report(f"正在从行星源正向构建群 {node} 岛 {island} 的整岛三维连续底子…")
            ctx_i = with_island_profile(ctx, CONFIG_DIR / "watershed_group.toml")
            flat = flat_config(resolve_island_settings(ctx_i).island)
            cfg = _core.make_config(flat)
            body = _core.IslandBody3D.build_from_planet(inputs(ctx_i, node, {}), planet_obj(ctx_i), cfg, island, 8)
            zib_path.parent.mkdir(parents=True, exist_ok=True)
            raw_bytes = bytes(body.serialize_zib1())
            with tempfile.NamedTemporaryFile(dir=zib_path.parent, delete=False) as tmp:
                tmp.write(raw_bytes)
                tmp_name = tmp.name
            os.replace(tmp_name, zib_path)
            deser_ms = 0.0
        else:
            if report:
                report("正在解码紧凑 ZIB1 三维连续岛体归档…")
            body, deser_ms = _core.IslandBody3D.deserialize_zib1(zib_path.read_bytes())

        if report:
            report("正在生成全岛无缝非规则贴线三角网、九类成因地貌与地下三维实体…")
        base = body.build_whole_island_base(8, 512.0)
        meta = base.metadata()

        with self.lock:
            self.items[key] = (body, base, meta, float(deser_ms))
            while len(self.items) > 4:
                self.items.popitem(last=False)
        return body, base, meta, float(deser_ms), zib_info, zib_path


RUNTIME = _RuntimeManager()


def registered_points(entry, body, zib_path):
    """复用游戏样板在制包时登记的测点。无测点时保留全岛浏览，不随当日流量换站。"""
    review = entry.get("review", {})
    if (review.get("node"), review.get("island")) != (body.node_id, body.island_id):
        return []
    points = review.get("points", [])
    if points and review.get("source_sha256") != hashlib.sha256(zib_path.read_bytes()).hexdigest():
        raise ValueError("三维测点与当前 ZIB1 指纹不同，请重新登记游戏样板测点")
    return points



def measure_review_points_on_body(stations: list[dict], body, water_state=None) -> list[dict]:
    out = []
    for st in stations:
        x, z = float(st["x"]), float(st["z"])
        if water_state is not None:
            ev = body.evaluate_water_at(x, z, water_state)
            out.append(dict(st, bed_m=float(ev["ground_y"]), depth_m=float(ev["depth_m"])))
        else:
            sf = body.sample_surface(x, z)
            out.append(dict(st, bed_m=float(sf["ground_y"]), depth_m=None))
    return out


def export_zib_water_view(directory: Path, selection: dict, ctx, catalog: dict, cache_dir: Path,
                          bed_only: bool, report, bed_view=None) -> None:
    """将 IslandBody3D / WholeIslandBase3D 导出为官方 water.html VIEW_FORMAT=8 视图目录。"""
    from .water_view import VIEW_FORMAT
    node, island = int(selection["node"]), int(selection["island"])
    body, base, meta, _deser_ms, zib_info, zib_path = RUNTIME.get_or_load(ctx, catalog, node, island, cache_dir, report)
    pts = registered_points(zib_info["entry"], body, zib_path) if zib_info else []

    terrain = directory / "terrain.gz"
    if bed_view:
        # 已发布的床面按 ZIB1 与内核指纹隔离，同一份床面可供每个历日只读使用。
        source = cache_dir / bed_view / "terrain.gz"
        try:
            os.link(source, terrain)
        except OSError:
            shutil.copyfile(source, terrain)
    else:
        with gzip.open(terrain, "wb", compresslevel=1) as gz:
            gz.write(bytes(base.export_water_terrain_bytes()))
            # 旧版水系台的前缀与索引保持不变。ZIB1 床面在流域编号后附每点三个有符号字节。
            normals = base.export_water_normals()
            if len(normals) != 3 * meta["points"]:
                raise ValueError("地形解析法线数量与床面不符")
            gz.write(normals)

    chunks = []
    catchments = [dict(c) for c in meta["catchments"]]

    if bed_only:
        for ck in meta["chunks"]:
            chunks.append({"min": ck["min"], "max": ck["max"], "land": ck["land"], "water": [0, 0]})
        for c in catchments:
            c["number"] = 0
            c["flowing_edges"] = None
            c["wet_area_m2"] = None
        with gzip.open(directory / "surface.gz", "wb", compresslevel=1) as gz:
            gz.write(b"")
        (directory / "bodies.bin").write_bytes(b"")
        (directory / "cells.bin").write_bytes(b"\x00" * 28)
        info = dict(
            **selection,
            source="整岛三维连续底子（ZIB1 贴线网格床面）",
            body3d=True,
            terrain_normals="snorm8x3",
            missing=["moment_stage", "moment_volume", "moment_flow", "moment_m3", "moment_return_m3s"],
            origin=meta["origin"],
            bounds=meta["surface_bounds"],
            points=meta["points"],
            triangles=meta["triangles"],
            coast_edges=meta["coast_edges"],
            format=VIEW_FORMAT,
            catchments=catchments,
            channel_edges=meta["channel_edges"],
            lake_count=0,
            small_basin_count=0,
            water_vertices=0,
            split_shores=0,
            cell_count=1,
            chunks=chunks,
            pipes=[],
        )
        info["review_points"] = measure_review_points_on_body(pts, body, None)
        (directory / "scene.json").write_text(
            json.dumps(info, ensure_ascii=False, separators=(",", ":"), allow_nan=False), "utf-8"
        )
        return

    year = int(selection.get("year", 0))
    day = int(selection.get("day", 85))
    seconds = float(selection.get("seconds", 27000))
    wm, rain_today, prov_label = water_at_date(ctx, zib_info, body, node, year, day, seconds)

    if report:
        report(f"正在求算第 {year} 年第 {day} 天连续水面、湿岸裁剪与流域水账…")
    frame = body.evaluate_water_view_frame(base, wm, rain_today)

    with gzip.open(directory / "surface.gz", "wb", compresslevel=1) as gz:
        gz.write(bytes(frame["surface_bytes"]))
    (directory / "cells.bin").write_bytes(bytes(frame["cells_bytes"]))
    (directory / "bodies.bin").write_bytes(bytes(frame["bodies_bytes"]))

    w_offs = frame["chunk_water_offset"]
    w_cnts = frame["chunk_water_count"]
    w_maxy = frame["chunk_max_y"]
    for ck in meta["chunks"]:
        k = int(ck["key"])
        cmax = list(ck["max"])
        cmax[1] = max(cmax[1], float(w_maxy[k]))
        chunks.append({
            "min": ck["min"],
            "max": cmax,
            "land": ck["land"],
            "water": [int(w_offs[k]), int(w_cnts[k])],
        })

    f_edges = frame["catchment_flowing_edges"]
    w_areas = frame["catchment_wet_area_m2"]
    for idx, c in enumerate(catchments):
        fe = int(f_edges[idx]) if idx < len(f_edges) else 0
        c["flowing_edges"] = fe
        c["number"] = int(c["channel_rank"]) if fe > 0 else 0
        c["wet_area_m2"] = float(w_areas[idx]) if idx < len(w_areas) else 0.0

    zib_mb = zib_path.stat().st_size / (1024.0 * 1024.0)
    info = dict(
        **selection,
        source=f"{prov_label}（ZIB1 {zib_mb:.2f} MB）",
        body3d=True,
        terrain_normals="snorm8x3",
        bed_view=bed_view,
        missing=[],
        origin=meta["origin"],
        bounds=meta["surface_bounds"],
        points=meta["points"],
        triangles=meta["triangles"],
        coast_edges=meta["coast_edges"],
        format=VIEW_FORMAT,
        catchments=catchments,
        channel_edges=meta["channel_edges"],
        lake_count=int(frame["lake_count"]),
        small_basin_count=int(frame["small_basin_count"]),
        water_vertices=int(frame["water_vertices"]),
        split_shores=int(frame["split_shores"]),
        cell_count=int(frame["cell_count"]),
        chunks=chunks,
        pipes=frame["pipes"],
    )
    info["review_points"] = measure_review_points_on_body(pts, body, wm)
    anchor = next((p for p in pts if p.get("measure_pool")), {})
    survey = body.survey_rivers(wm, anchor.get("x", np.nan), anchor.get("z", np.nan))
    survey["river_area_m2"] = {key: frame["river_area_gt_" + suffix + "_m2"]
                               for key, suffix in (("0.01", "1cm"), ("1.0", "1m"), ("3.0", "3m"))}
    info["survey"] = survey
    (directory / "scene.json").write_text(
        json.dumps(info, ensure_ascii=False, separators=(",", ":"), allow_nan=False), "utf-8"
    )


def zib_calendar(ctx):
    """日历先供导航。验收数字随所见的水面帧返回，不另外重建整岛或另算湿宽。"""
    cal = ctx.load_json(1, "planet")["calendar"]
    return {
        "year_days": round(cal["year_days_solar"]),
        "months": int(cal["months_per_season"] * cal["seasons"]),
        "estimate": False,
        "exact_year": None,
        "keep_station": True,
        "method": "包内天气连续续算。包外按上年雨温预热，多年蓄水可能有偏差。",
        "review_days": [
            {"day": 72, "label": "久旱"},
            {"day": 85, "label": "开局"},
            {"day": 86, "label": "河口"},
            {"day": 87, "label": "河口"},
            {"day": 94, "label": "退水"},
            {"day": 177, "label": "大雨"},
        ],
    }



def _rle_encode_u8(arr: np.ndarray) -> list[int]:
    flat = np.asarray(arr, dtype=np.uint8).ravel()
    if flat.size == 0:
        return []
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.r_[0, changes]
    lengths = np.diff(np.r_[starts, flat.size])
    vals = flat[starts]
    out = np.empty(vals.size * 2, dtype=np.int32)
    out[0::2] = vals
    out[1::2] = lengths
    return out.tolist()


class Terrain3DViews:
    """正式服务：岛屿地形与地下 3D 透视（/terrain3d.html 及 /api/island/terrain3d*）。"""
    format = TERRAIN3D_FORMAT

    def __init__(self, out_root: Path, catalog_path=None, cache_dir=None):
        self.out_root = Path(out_root)
        self.cache = Path(cache_dir) if cache_dir else self.out_root / ".terrain3d-views"
        self.catalog = {}
        if catalog_path and Path(catalog_path).is_file():
            p = Path(catalog_path).resolve()
            self.catalog = dict(json.loads(p.read_bytes()), root=p.parent)
        self.lock = threading.Lock()
        self.jobs = {}
        self.tokens = {}  # token -> (rid, node, island)

    def _validate_run(self, rid: str):
        if not rid or rid in (".", "..") or Path(rid).name != rid or ":" in rid or "\\" in rid:
            raise ValueError("无效的行星产物名")
        return _ctx_from_run(str(self.out_root / rid))

    def prepare(self, q: dict) -> str:
        rid = q.get("run", "seed42")
        ctx = self._validate_run(rid)
        node = int(q.get("node", 6068))
        island = int(q.get("island", 1))
        if node < 0 or island < 0:
            raise ValueError("岛群或岛号参数无效")

        from .. import _core
        zib_info = find_zib_entry(ctx, self.catalog, node, island)
        ident_parts = [
            "terrain3d-network-v4", rid, ctx.seed, node, island,
            str(Path(_core.__file__).resolve()), Path(_core.__file__).stat().st_mtime_ns,
        ]
        if zib_info:
            zp = zib_info["zib_path"]
            st = zp.stat()
            ident_parts.extend([str(zp), st.st_size, st.st_mtime_ns, zib_info["entry"].get("review")])
        token = hashlib.sha256(json.dumps(ident_parts, sort_keys=True).encode()).hexdigest()[:32]
        target = self.cache / token

        with self.lock:
            self.tokens[token] = (rid, node, island)
            if (target / "scene.json").is_file():
                return token
            if self.jobs.get(token, {}).get("state") == "pending":
                return token
            self.jobs[token] = {"state": "pending", "message": "正在准备整岛三维地形与地下地质实体…", "updated": time.monotonic()}

        def worker():
            def report(msg: str):
                with self.lock:
                    if token in self.jobs:
                        self.jobs[token].update(message=msg, updated=time.monotonic())
            try:
                body, base, meta, deser_ms, zinfo, zpath = RUNTIME.get_or_load(ctx, self.catalog, node, island, self.cache, report)
                target.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=target.parent) as staging:
                    prod = Path(staging) / "view"
                    prod.mkdir()
                    report("正在压缩写入地表贴线三角网与地下三维实体包…")
                    with gzip.open(prod / "surface.gz", "wb", compresslevel=1) as f_surf:
                        f_surf.write(bytes(base.export_terrain3d_surface_bytes()))
                    with gzip.open(prod / "subsurface.gz", "wb", compresslevel=1) as f_sub:
                        f_sub.write(bytes(base.export_terrain3d_subsurface_bytes()))

                    points = registered_points(zinfo["entry"], body, zpath) if zinfo else []
                    rev_pts = measure_review_points_on_body(points, body, None)

                    total_area = float(sum(meta["landform_area_m2"])) or 1.0
                    landforms = []
                    for item in LANDFORM_CLASSES_ZH:
                        cid = item["id"]
                        area = float(meta["landform_area_m2"][cid])
                        tris = int(meta["landform_tri_count"][cid])
                        landforms.append(dict(
                            **item,
                            area_m2=round(area, 1),
                            ratio_pct=round(100.0 * area / total_area, 2),
                            triangles=tris,
                        ))

                    materials = []
                    for item in SUBSURFACE_MATS_ZH:
                        mid = item["id"]
                        s_area = float(meta["surface_mat_area_m2"][mid]) if mid < len(meta["surface_mat_area_m2"]) else 0.0
                        b_area = float(meta["bedrock_mat_area_m2"][mid]) if mid < len(meta["bedrock_mat_area_m2"]) else 0.0
                        materials.append(dict(
                            **item,
                            surface_area_m2=round(s_area, 1),
                            bedrock_area_m2=round(b_area, 1),
                        ))

                    cavs = []
                    for cv in meta["cavities"]:
                        cavs.append(dict(cv, kind_name=CAVITY_KINDS_ZH.get(cv["kind"], "天然地下空间")))

                    strata_layers = []
                    s_mean = meta.get("strata_mean_thick_m", [0.0] * 5)
                    s_max = meta.get("strata_max_thick_m", [0.0] * 5)
                    s_vol = meta.get("strata_volume_km3", [0.0] * 5)
                    for st_item in STRATA_LAYERS_ZH:
                        li = st_item["index"]
                        strata_layers.append(dict(
                            **st_item,
                            mean_thick_m=round(float(s_mean[li]), 5),
                            max_thick_m=round(float(s_max[li]), 1),
                            volume_km3=round(float(s_vol[li]), 3),
                        ))

                    zib_bytes = zpath.stat().st_size if zpath.is_file() else 0
                    scene = {
                        "format": TERRAIN3D_FORMAT,
                        "subsurface_network": getattr(body, "subsurface_network", False),
                        "sediment_beds_m": getattr(body, "sediment_beds_m", None),
                        "run": rid,
                        "seed": ctx.seed,
                        "node": node,
                        "island": island,
                        "source": (zinfo["source_label"] if zinfo else "整岛三维连续底子 ZIB1") + f"（{zib_bytes / (1024*1024):.2f} MB）",
                        "zib_bytes": zib_bytes,
                        "deserialize_ms": round(deser_ms, 2),
                        "build_ms": round(float(meta["build_ms"]), 1),
                        "rim_m": round(float(body.rim_m), 2),
                        "peak_m": round(float(body.peak_m), 2),
                        "cliff_m": round(float(body.cliff_m), 2),
                        "total_area_m2": round(total_area, 1),
                        "hard_cliff_area_m2": round(float(meta["hard_cliff_area_m2"]), 1),
                        "hard_cliff_triangles": int(meta["hard_cliff_triangles"]),
                        "origin": meta["origin"],
                        "surface_bounds": meta["surface_bounds"],
                        "full_bounds": meta["full_bounds"],
                        "points": int(meta["points"]),
                        "triangles": int(meta["triangles"]),
                        "coast_edges": int(meta["coast_edges"]),
                        "channel_edges": int(meta["channel_edges"]),
                        "bottom_vertices": int(meta["bottom_vertices"]),
                        "bottom_triangles": int(meta["bottom_triangles"]),
                        "cavity_vertices": int(meta["cavity_vertices"]),
                        "cavity_triangles": int(meta["cavity_triangles"]),
                        "wt_vertices": int(meta["wt_vertices"]),
                        "wt_triangles": int(meta["wt_triangles"]),
                        "breakline_segments": int(meta["breakline_segments"]),
                        "strata_vertices": int(meta.get("strata_vertices", 0)),
                        "strata_triangles": int(meta.get("strata_triangles", 0)),
                        "strata_rim_edges": int(meta.get("strata_rim_edges", 0)),
                        "strata_layers": strata_layers,
                        "chunks": meta["chunks"],
                        "landforms": landforms,
                        "materials": materials,
                        "hotspots": meta["hotspots"],
                        "cavities": cavs,
                        "catchments": meta["catchments"],
                        "review_points": rev_pts,
                    }
                    (prod / "scene.json").write_text(
                        json.dumps(scene, ensure_ascii=False, separators=(",", ":"), allow_nan=False), "utf-8"
                    )
                    try:
                        os.rename(prod, target)
                    except OSError:
                        if not (target / "scene.json").is_file():
                            raise
                with self.lock:
                    self.jobs.pop(token, None)
            except Exception as exc:  # noqa: BLE001
                with self.lock:
                    self.jobs[token] = {"state": "error", "message": str(exc)}

        threading.Thread(target=worker, daemon=True).start()
        return token

    def status(self, token: str):
        if not re.fullmatch(r"[0-9a-f]{32}", token):
            raise ValueError("无效的地形三维视图编号")
        path = self.cache / token / "scene.json"
        with self.lock:
            if path.is_file():
                return path
            if token not in self.jobs:
                raise FileNotFoundError("地形三维任务已失效，请刷新页面")
            job = dict(self.jobs[token], view=token)
            upd = job.pop("updated", None)
            if upd is not None:
                job["last_update_seconds"] = int(time.monotonic() - upd)
            return job

    def asset(self, token: str, part: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{32}", token) or part not in ("surface", "subsurface"):
            raise ValueError("无效的地形三维资源请求")
        p = self.cache / token / f"{part}.gz"
        if not p.is_file():
            raise FileNotFoundError("请求的地形三维网格尚未就绪")
        return p

    def _resolve_body(self, q: dict):
        if "view" in q and q["view"] in self.tokens:
            rid, node, island = self.tokens[q["view"]]
        else:
            rid = q.get("run", "seed42")
            node = int(q.get("node", 6068))
            island = int(q.get("island", 1))
        ctx = self._validate_run(rid)
        body, base, meta, _ms, zinfo, _zp = RUNTIME.get_or_load(ctx, self.catalog, node, island, self.cache)
        return ctx, body, base, meta, zinfo, node

    def water_profile(self, q: dict) -> dict:
        """同一组世界坐标取原始结构基岩、实床与多个历日的连续水面。"""
        ctx, body, _base, _meta, info, node = self._resolve_body(q)
        year, day, seconds = int(q.get("year", 0)), int(q.get("day", 85)), float(q.get("seconds", 27000))
        mode = q["profile"]
        if not np.isfinite(seconds) or mode not in ("along", "across", "line"):
            raise ValueError("请指定剖面方式和有效时刻")
        start = np.array([float(q["x"]), float(q["z"])])
        if not np.isfinite(start).all():
            raise ValueError("测点无效")
        rid = None
        labels = []

        def linear(a, b):
            length = np.linalg.norm(b-a)
            if not np.isfinite(length) or length > 1.e6:
                raise ValueError("测线超出岛体范围")
            return np.linspace(a, b, 1 + max(1, min(4096, int(np.ceil(length/.5)))))

        def lake_line(lid, end):
            path = body.lake_profile_path(lid, *end)
            return np.vstack([linear(np.array(a), np.array(b))[1:] for a, b in zip(path, path[1:])])

        if mode == "line":
            xy = linear(start, np.array([float(q["x1"]), float(q["z1"])]))
        else:
            data = body.summary()
            reaches = data["reaches"]
            if not reaches:
                raise ValueError("当前岛没有已登记的河段")
            sample = body.sample_surface(*start)
            rid = sample["reach_id"]
            if rid < 0:
                rid = min(range(len(reaches)), key=lambda i:
                          np.min(np.sum((reaches[i]["stations"][:, :2]-start)**2, axis=1)))
            r = reaches[rid]
            stations = r["stations"]
            idx = np.argmin(np.sum((stations[:, :2]-start)**2, axis=1))
            arc = r["sections"][:, 0]
            s = sample["reach_s_m"] if sample["reach_id"] == rid else arc[idx]
            axis = body.river_axis(rid, np.array([s], dtype=float))[0]
            if mode == "across":
                offset = axis[2:] * max(25., 1.25 * r["sections"][idx, 2])
                xy = linear(axis[:2]-offset, axis[:2]+offset)
                labels.append((len(xy)//2, "深泓"))
            else:
                # 默认观察当前河段的前后 250 m。临近入湖口或出湖口时延至湖心。
                left, right = max(0., s-250), min(arc[-1], s+250)
                if q.get("whole") == "1":
                    left, right = 0., arc[-1]
                chain = np.linspace(left, right, 1 + min(8192, int(np.ceil((right-left)/.5))))
                xy = body.river_axis(rid, chain)[:, :2].copy()
                shift = 0
                lid = r["from_lake"]
                if lid >= 0 and left == 0.:
                    lake = data["lakes"][lid]
                    lead = lake_line(lid, xy[0])[::-1]
                    shift = len(lead)
                    xy = np.vstack((lead, xy))
                    labels.append((0, f"湖 {lid} 中心"))
                    labels.append((shift+int(np.argmin(abs(chain-lake["outlet_crest_s_m"]))), "溢口"))
                labels.append((shift+int(np.argmin(abs(chain-s))), "选点"))
                lid = r["into_lake"]
                if lid >= 0 and right == arc[-1]:
                    tail = lake_line(lid, xy[-1])
                    xy = np.vstack((xy, tail))
                    labels.append((len(xy)-1, f"湖 {lid} 中心"))
        dist = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        if dist[-1] < .1:
            raise ValueError("两端点过近，请重新拉线")
        stages = {}
        for d in dict.fromkeys((72, 85, 94, day)):
            state, _, source = water_at_date(ctx, info, body, node, year, d, seconds)
            values = body.water_profile(xy, state)
            stages[d] = [round(float(h), 4) if depth > 0. else None for h, depth in values[:, 2:]]
        return dict(reach=rid, profile=mode, day=day, year=year, seconds=seconds, source=source,
                    dist=np.round(dist, 3).tolist(), points=np.round(xy, 3).tolist(),
                    rock=np.round(values[:, 0], 4).tolist(), bed=np.round(values[:, 1], 4).tolist(),
                    stages=stages, labels=labels)

    def underground_flow(self, q: dict) -> dict:
        """地下体和地形网格跨日共享，真实流量独立按岛历查询。"""
        ctx, body, _, meta, info, node = self._resolve_body(q)
        year, day = int(q.get("year", 0)), int(q.get("day", 85))
        wm, _, method = water_at_date(ctx, info, body, node, year, day, float(q.get("seconds", 27000)))
        if "portal" in q:
            idx = int(q["portal"])
            side = q.get("side")
            if side not in ("inlet", "outlet") or not 0 <= idx < len(meta["cavities"]):
                raise ValueError("洞口索引或方向无效")
            cv = meta["cavities"][idx]
            if cv["kind"] != 0 or not cv["open_" + side]:
                raise ValueError("此地下体没有对应的地表开口")
            # 仅在定位洞口时按半米取样，返回 C++ 实床水位与带符号水深，干湿边界沿用水系台口径。
            x, _, z = cv[side]
            offsets = np.arange(-64, 65, dtype=np.float64) * .5
            xx, zz = np.meshgrid(offsets + x, offsets + z)
            points = np.column_stack((xx.ravel(), zz.ravel()))
            values = body.water_profile(points, wm)
            return dict(steps=len(offsets), step_m=.5, day=wm.day, seconds=wm.seconds,
                        depths=np.round(values[:, 3], 4).tolist(), bed=np.round(values[:, 1], 4).tolist())
        return dict(year=year, day=day, seconds=wm.seconds, method=method, flow_m3s=wm.cavity_flow_m3s,
                    coupled=getattr(body, "subsurface_network", False),
                    stream_edges=body.stream_edges(wm) if getattr(body, "subsurface_network", False) else [])

    def section(self, q: dict) -> dict:
        ctx, body, _base, _meta, zinfo, node = self._resolve_body(q)
        x0, z0, x1, z1 = (float(q[k]) for k in ("x0", "z0", "x1", "z1"))
        nx = max(64, min(1200, int(q.get("nx", 512))))
        ny = max(64, min(600, int(q.get("ny", 260))))
        wm, _, method = water_at_date(ctx, zinfo, body, node, int(q.get("year", 0)), int(q.get("day", 85)),
                                      float(q.get("seconds", 27000)))
        bounds = {}
        if "y_min" in q or "y_max" in q:
            lo, hi = float(q["y_min"]), float(q["y_max"])
            if not np.isfinite([lo, hi]).all() or hi - lo < 0.01:
                raise ValueError("剖面高程范围无效")
            bounds = dict(y_min=lo, y_max=hi)
        sec = body.sample_cross_section(x0, z0, x1, z1, nx, ny, wm, **bounds)
        sw = sec["surface_water_y"]
        return {
            "source": method, "calendar_day": wm.day, "seconds": wm.seconds,
            "line": [round(float(v), 2) for v in sec["line"]],
            "length_m": round(float(sec["length_m"]), 2),
            "y_min": round(float(sec["y_min"]), 2),
            "y_max": round(float(sec["y_max"]), 2),
            "nx": int(sec["nx"]),
            "ny": int(sec["ny"]),
            "eval_ms": round(float(sec["eval_ms"]), 2),
            "dist_m": np.round(sec["dist_m"], 2).tolist(),
            "ground_y": np.round(sec["ground_y"], 2).tolist(),
            "rock_y": np.round(sec["rock_y"], 2).tolist(),
            "sed_base_y": np.round(sec["sed_base_y"], 2).tolist(),
            "gabbro_base_y": np.round(sec["gabbro_base_y"], 2).tolist(),
            "skel_top_y": np.round(sec["skel_top_y"], 2).tolist(),
            "bottom_y": np.round(sec["bottom_y"], 2).tolist(),
            "water_table_y": np.round(sec["water_table_y"], 2).tolist(),
            "surface_water_y": [round(float(v), 2) if np.isfinite(v) else None for v in sw],
            "mat_rle": _rle_encode_u8(sec["mat_grid"]),
            "sat_rle": _rle_encode_u8(sec["sat_grid"]),
        }

    def probe(self, q: dict) -> dict:
        ctx, body, _base, _meta, info, node = self._resolve_body(q)
        water = {}
        if getattr(body, "subsurface_network", False) and "day" in q:
            wm, _, _ = water_at_date(ctx, info, body, node, int(q.get("year", 0)), int(q["day"]),
                                     float(q.get("seconds", 27000)))
            water["water"] = wm
        x, z = float(q["x"]), float(q["z"])
        sf = body.sample_surface(x, z)
        top_gp = body.sample_geology_3d(x, float(sf["ground_y"]) - 0.03, z, **water)
        layers = []
        if sf["land"] and sf["ground_y"] > sf["bottom_y"]:
            gy = float(sf["ground_y"])
            ry = float(sf["rock_y"])
            by = float(sf["bottom_y"])
            # 精确加密松土-基岩界面与浅表层步距（0.05m~0.25m），深部以 1.5m 步距扫描全部互层、溶洞与矿脉
            y_parts = []
            if gy - ry >= 0.02:
                y_parts.append(np.linspace(gy - 0.005, ry + 0.005, max(3, min(40, int(np.ceil((gy - ry) / 0.15)) + 1))))
            if ry > by + 0.1:
                n_deep = max(120, min(650, int(np.ceil((ry - by) / 1.5))))
                y_parts.append(np.linspace(min(gy - 0.01, ry - 0.01), by + 0.05, n_deep))
            ys = np.concatenate(y_parts) if y_parts else np.array([gy - 0.01])

            cur_mat = None
            seg_top = gy
            cur_sat = False
            cur_cav = -1
            for idx_y, yv in enumerate(ys):
                gp = body.sample_geology_3d(x, float(yv), z, **water)
                m_id = int(gp["mat"])
                if m_id == 0:
                    continue
                if m_id != cur_mat:
                    if cur_mat is not None and 0 <= cur_mat < len(SUBSURFACE_MATS_ZH):
                        # 在变层区间二分逼近真实层界至厘米级精度
                        lo_y, hi_y = float(yv), float(ys[max(0, idx_y - 1)])
                        for _ in range(6):
                            mid_y = 0.5 * (lo_y + hi_y)
                            if int(body.sample_geology_3d(x, mid_y, z, **water)["mat"]) == cur_mat:
                                hi_y = mid_y
                            else:
                                lo_y = mid_y
                        boundary_y = 0.5 * (lo_y + hi_y)
                        info = SUBSURFACE_MATS_ZH[cur_mat]
                        layers.append({
                            "mat": cur_mat,
                            "name": info["name"],
                            "color": info["color"],
                            "mechanics": info["mechanics"],
                            "top_y": round(seg_top, 2),
                            "bot_y": round(boundary_y, 2),
                            "thick_m": round(max(0.01, seg_top - boundary_y), 2),
                            "saturated": cur_sat,
                            "cavity_id": cur_cav,
                        })
                        seg_top = boundary_y
                    cur_mat = m_id
                    cur_sat = bool(gp["saturated"])
                    cur_cav = int(gp["cavity_id"])
            if cur_mat is not None and 0 <= cur_mat < len(SUBSURFACE_MATS_ZH):
                info = SUBSURFACE_MATS_ZH[cur_mat]
                layers.append({
                    "mat": cur_mat,
                    "name": info["name"],
                    "color": info["color"],
                    "mechanics": info["mechanics"],
                    "top_y": round(seg_top, 2),
                    "bot_y": round(by, 2),
                    "thick_m": round(max(0.01, seg_top - by), 2),
                    "saturated": cur_sat,
                    "cavity_id": cur_cav,
                })
        return {
            "x": round(x, 2),
            "z": round(z, 2),
            "land": bool(sf["land"]),
            "coast_dist_m": round(float(sf["coast_dist_m"]), 2),
            "ground_y": round(float(sf["ground_y"]), 2),
            "rock_y": round(float(sf["rock_y"]), 2),
            "soil_m": round(float(sf["soil_m"]), 2),
            "alluvium_m": round(float(sf["alluvium_m"]), 2),
            "talus_m": round(float(sf["talus_m"]), 2),
            "water_table_y": round(float(sf["water_table_y"]), 2),
            "water_table_depth_m": round(max(0.0, float(sf["ground_y"] - sf["water_table_y"])), 2),
            "bottom_y": round(float(sf["bottom_y"]), 2),
            "total_thickness_m": round(max(0.0, float(sf["ground_y"] - sf["bottom_y"])), 2),
            "slope_deg": round(float(sf["slope_deg"]), 2),
            "surface_mat": int(sf["surface_mat"]),
            "surface_mat_name": SUBSURFACE_MATS_ZH[min(int(sf["surface_mat"]), 11)]["name"],
            "repose_deg": round(float(top_gp["repose_deg"]), 1),
            "tensile_mpa": round(float(top_gp["tensile_mpa"]), 1),
            "ksat_m_day": round(float(top_gp.get("ksat_m_day", 0.0)), 3),
            "sed_base_y": round(float(sf.get("sed_base_y", sf["rock_y"])), 2),
            "gabbro_base_y": round(float(sf.get("gabbro_base_y", sf["rock_y"])), 2),
            "skel_top_y": round(float(sf.get("skel_top_y", sf["bottom_y"])), 2),
            "layers": layers,
        }

    def voxels(self, q: dict) -> bytes:
        """采样局部三维实心方块地质体素（4字节头长 + UTF-8 JSON 元数据 + RG8UI 三维材质/饱水字节流，gzip 压缩传输）。"""
        import struct
        _ctx, body, _base, meta, _zinfo, _node = self._resolve_body(q)
        lo, hi = meta["surface_bounds"]
        cx = float(q.get("x", 0.5 * (lo[0] + hi[0])))
        cz = float(q.get("z", 0.5 * (lo[2] + hi[2])))
        span = max(64.0, min(640.0, float(q.get("span", 256.0))))
        voxel_m = max(1.0, min(12.0, float(q.get("voxel", 4.0))))
        max_ny = max(32, min(144, int(q.get("max_ny", 112))))
        vol = body.sample_voxel_geology(cx, cz, span, voxel_m, max_ny, 8)
        header = json.dumps({
            "center": [round(cx, 2), round(cz, 2)],
            "x0": round(float(vol["x0"]), 3),
            "y0": round(float(vol["y0"]), 3),
            "z0": round(float(vol["z0"]), 3),
            "voxel_m": round(float(vol["voxel_m"]), 3),
            "nx": int(vol["nx"]),
            "ny": int(vol["ny"]),
            "nz": int(vol["nz"]),
            "surface_min_y": round(float(vol["surface_min_y"]), 2),
            "surface_max_y": round(float(vol["surface_max_y"]), 2),
            "eval_ms": round(float(vol["eval_ms"]), 2),
            "mat_counts": [int(c) for c in vol["mat_counts"]],
        }, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        raw = struct.pack("<I", len(header)) + header + bytes(vol["rg_bytes"])
        return gzip.compress(raw, compresslevel=1)
