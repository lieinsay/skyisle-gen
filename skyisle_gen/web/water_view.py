"""只读显示产物。地形及水面共享原生顶点，GPU 按每个三角形的真实水深裁出湿边。"""
import gzip
import hashlib
import json
import os
import re
import struct
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

from ..cli import _ctx_from_run
from ..config import CONFIG_DIR
from .water_source import registered_source
from . import water_replay
from .water_calendar import analogue_result,reference_file


def write_array(stream, array, dtype):
    stream.write(np.ascontiguousarray(array, dtype=dtype).data)


def measure_stations(stations, xyz, triangles, depths):
    """在原生双精度三角面内取样；共有边和游戏一样取最高水面。"""
    answer = []
    for station in stations:
        x, z = station["x"], station["z"]
        ground, stage = np.inf, -np.inf
        for start in range(0, len(triangles), 65536):
            points = xyz[triangles[start:start + 65536, :3]]
            a, b, c = points.transpose(1, 0, 2)
            bx, bz, cx, cz = b[:, 0]-a[:, 0], b[:, 2]-a[:, 2], c[:, 0]-a[:, 0], c[:, 2]-a[:, 2]
            det = bx*cz - bz*cx
            u = ((x-a[:, 0])*cz - (z-a[:, 2])*cx)/det
            v = (bx*(z-a[:, 2]) - bz*(x-a[:, 0]))/det
            weights = np.column_stack((1-u-v, u, v))
            hits = np.flatnonzero(np.min(weights, axis=1) >= -1e-10)
            if len(hits):
                bed = points[hits, :, 1]
                ground = min(ground, np.sum(weights[hits]*bed, axis=1).min())
                if depths is not None:
                    stage = max(stage, np.sum(weights[hits]*(bed+depths[start+hits]), axis=1).max())
        if np.isfinite(ground):
            answer.append(dict(station, bed_m=float(ground), depth_m=max(0., float(stage-ground)) if depths is not None else None))
    return answer


def publish_view(target, selection, load, report):
    if (target/"scene.json").is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        product = Path(staging)/"view"
        product.mkdir()
        export_view(product, selection, load, report)
        try:
            os.rename(product, target)
        except OSError:
            if not (target/"scene.json").is_file():
                raise


CELL = struct.Struct("<dddI")
BODY = struct.Struct("<5d")
VIEW_FORMAT = 8


def write_cell_readings(path, faces, frame):
    """仅计实际穿过控制体边界的地表交换，不含雨、蒸发或地下源汇。"""
    volume, q = frame["moment_volume"], frame["moment_flow"]
    donor = np.where(q > 0, faces[:, 0], faces[:, 1])
    receiver = np.where(q > 0, faces[:, 1], faces[:, 0])
    incoming, outgoing = (receiver >= 0) & (q != 0), (donor >= 0) & (q != 0)
    readings = np.empty(len(volume), dtype=[("volume","<f8"), ("inflow","<f8"), ("outflow","<f8"), ("incoming","<u4")])
    readings["volume"] = volume
    for name, cells, valid in (("inflow", receiver, incoming), ("outflow", donor, outgoing)):
        readings[name] = np.bincount(cells[valid], np.abs(q[valid]), minlength=len(volume))
    readings["incoming"] = np.bincount(receiver[incoming], minlength=len(volume))
    readings.tofile(path)


def strongest_faces(cells, flux, count):
    valid = (cells >= 0) & (flux > 0)
    ids = np.flatnonzero(valid)
    peak = np.zeros(count)
    np.maximum.at(peak, cells[ids], flux[ids])
    best = np.full(count, -1, dtype=np.int32)
    ids = ids[flux[ids] == peak[cells[ids]]]
    best[cells[ids[::-1]]] = ids[::-1]
    return best


def flow_tracer(topology, frame):
    faces = topology["faces"]
    q = frame["moment_flow"]
    a, b = faces[:, 0], faces[:, 1]
    upstream, downstream = np.where(q > 0, a, b), np.where(q > 0, b, a)
    incoming = strongest_faces(downstream, np.abs(q), topology["cell_count"])
    outgoing = strongest_faces(upstream, np.abs(q), topology["cell_count"])
    xyz, stage = topology["xyz"], frame["moment_stage"]

    def follow(start, before):
        best, next_cell = (incoming, upstream) if before else (outgoing, downstream)
        cell = start
        cells, samples, seen = [], [], set()
        # 只标最强的连续实测分支，避免把整片有薄层径流的山坡涂成一条河。
        while cell >= 0 and cell not in seen and len(samples) < 128:
            seen.add(cell)
            face = int(best[cell])
            if face < 0:
                break
            cells.append(int(cell))
            u, v = xyz[faces[face, 2:]]
            donor = int(upstream[face])
            level = stage[donor if donor >= 0 else cell]
            # 有效过水边在供水头以下的湿区间；标线通过该区间的中点。
            t = .5
            if min(u[1], v[1]) < level < max(u[1], v[1]):
                shore = (level-u[1])/(v[1]-u[1])
                t = shore*.5 if u[1] < v[1] else (1+shore)*.5
            point = u + t*(v-u)
            samples.append([float(point[0]), float(level), float(point[2]), face, float(q[face])])
            cell = int(next_cell[face])
        if samples and cell >= 0:
            cells.append(cell)
        return {"cells": cells, "crossings": samples}
    return follow


def export_view(directory, selection, source, report):
    from .. import _core
    if getattr(_core, "WATER_VIEW_FORMAT", None) != VIEW_FORMAT:
        raise ValueError("请用当前生成器的 core/build.py 重新编译流域视图扩展")
    mesh, frame, records, provenance, config = source(report)
    report("正在按成熟河路、湖盆溢口和当刻湿边划分水域")
    topo = mesh.view_mesh()
    xyz, tri = topo["xyz"], topo["triangles"]
    if topo["island"] != selection["island"] or not len(tri):
        raise ValueError("水力网格与所选岛不符")
    low, high = xyz.min(axis=0), xyz.max(axis=0)
    origin = (low+high)*.5
    coast = topo["faces"][topo["faces"][:, 1] < 0, 2:]
    # 按地理瓦片排索引。远近镜头均使用源三角面，放大时只绘制可见瓦片。
    step = max(high[0]-low[0], high[2]-low[2], 1.) / 16
    first = xyz[tri[:, 0]]
    tx = np.minimum(15, ((first[:, 0]-low[0])/step).astype(int))
    tz = np.minimum(15, ((first[:, 2]-low[2])/step).astype(int))
    tile = tz*16+tx
    order = np.argsort(tile, kind="stable")
    counts = np.bincount(tile, minlength=256)
    offsets = np.r_[0, counts.cumsum()]
    chunks = []
    fields = ("moment_stage", "moment_volume", "moment_flow")
    missing = [key for key in fields if key not in frame]
    surface = mesh.water_view_surface(config, *(frame.get(key) if not missing else None for key in fields))
    catchments = surface["catchments"]
    for number, region in enumerate(catchments, 1):
        region["id"] = number
        region["outlet"] = xyz[region["outlet_node"]].tolist()
    bodies = surface["lakes"]
    large = bodies[:, 1] >= surface["lake_area_m2"]
    bodies.astype("<f8", copy=False).tofile(directory/"bodies.bin")
    follow = None if missing else flow_tracer(topo, frame)
    if not missing:
        write_cell_readings(directory/"cells.bin", topo["faces"], frame)
    water_at = 0
    split_shores = 0
    shore_depths = []
    report("正在分块写入地形、当刻湿面与地形河网")
    with gzip.open(directory/"terrain.gz", "wb", compresslevel=1) as land, \
            gzip.open(directory/"surface.gz", "wb", compresslevel=1) as water:
        write_array(land, xyz-origin, "<f4")
        for key in np.flatnonzero(counts):
            start, end = offsets[key:key+2]
            idx = order[start:end]
            vertices = tri[idx, :3]
            write_array(land, vertices, "<u4")
            points = xyz[vertices.ravel()]
            chunk = {"min": points.min(0).tolist(), "max": points.max(0).tolist(),
                     "land": [int(start*3), int(len(idx)*3)], "water": [water_at, 0]}
            if not missing:
                depth = surface["depth"][idx]
                wet = np.max(depth, axis=1) > 0
                if np.any(wet):
                    # 同一个地形节点在不同水力面可有不同水头，所以水深按三角面角点保存。
                    entry = np.empty((int(wet.sum()), 3), dtype=[("vertex","<u4"),("depth","<f4"),("meta","<u4")])
                    entry["vertex"] = vertices[wet]
                    entry["depth"] = depth[wet]
                    ids = idx[wet]
                    # 各角点的水深以及湖口高差都先用源 double 相减，再转成 f32。
                    # 先舍入两份高程会在近平坦湖口截断真实共享湿边。
                    entry["meta"][:, 0] = tri[ids, 3]
                    body = surface["body"][ids]
                    # 湖口跨界面还需携带溢口内侧的面积档。
                    lake_bit = np.zeros(len(ids), dtype=np.uint32)
                    measured = body >= 0
                    lake_bit[measured] = large[body[measured]].astype(np.uint32)*8
                    entry["meta"][:, 1] = (body+1)*16 + lake_bit + surface["kind"][ids]
                    spill = surface["spill"][ids]
                    split = np.isfinite(spill)
                    entry["meta"][:, 2] = 0xffffffff
                    if np.any(split):
                        end_split = split_shores + int(split.sum())
                        entry["meta"][split, 2] = np.arange(split_shores, end_split, dtype="<u4")
                        shore_depths.append((spill[split,None]-xyz[tri[ids[split], :3], 1]).astype("<f4"))
                        split_shores = end_split
                    water.write(entry.data)
                    chunk["water"][1] = entry.size
                    water_at += entry.size
                    stages = xyz[vertices[wet], 1]+depth[wet]
                    chunk["max"][1] = max(chunk["max"][1], float(stages.max()))
            chunks.append(chunk)
        write_array(land, coast, "<u4")
        write_array(land, surface["channels"], "<u4")
        write_array(land, surface["vertex_catchment"], "<u4")
        for values in shore_depths:
            write_array(water, values, "<f4")

    pipes = []
    for i, item in enumerate(records):
        inlet, spring = item["inlet_node"], item["spring_node"]
        a, b = int(topo["portal_cells"][inlet]), int(topo["portal_cells"][spring])
        if a != item.get("inlet", a) or b != item.get("spring", b):
            raise ValueError(f"通路 {i} 的地表单元与原生水力约束不符")
        pipe = dict(id=i, inlet_node=inlet, spring_node=spring, inlet=xyz[inlet].tolist(),
                    spring=xyz[spring].tolist(), inlet_cell=a, spring_cell=b,
                    length_m=item.get("length_m", item.get("mapped_length_m")), side_m=item.get("side_m"),
                    covered=item.get("covered", item.get("covered_flux_m_s", 0) > 0),
                    stock_m3=item.get("moment_m3"), return_m3s=item.get("moment_return_m3s"))
        if follow is not None:
            # 覆盖层由多个孔隙分块补给，登记入口不能指认其中某条地表河段。
            if not pipe["covered"]:
                pipe["before"] = follow(a, True)
            discharge = pipe["return_m3s"]
            pipe["after"] = follow(b, discharge is not None and discharge < 0)
        pipes.append(pipe)
    missing += [key for key, field in (("moment_m3","stock_m3"),("moment_return_m3s","return_m3s"))
                if pipes and any(p[field] is None for p in pipes)]
    info = dict(**selection, source=provenance, missing=missing, origin=origin.tolist(),
                bounds=[low.tolist(), high.tolist()], points=len(xyz), triangles=len(tri), coast_edges=len(coast),
                format=VIEW_FORMAT, catchments=catchments, channel_edges=len(surface["channels"]), lake_count=int(large.sum()),
                small_basin_count=int(len(bodies)-large.sum()),
                water_vertices=water_at, split_shores=split_shores, cell_count=topo["cell_count"], chunks=chunks, pipes=pipes)
    if "review_points" in selection:
        info["review_points"] = measure_stations(selection["review_points"], xyz, tri, None if missing else surface["depth"])
    (directory/"scene.json").write_text(json.dumps(info, ensure_ascii=False, separators=(",", ":"), allow_nan=False), "utf8")


class WaterViews:
    format = VIEW_FORMAT

    def __init__(self, out, catalog_path=None, cache=None):
        self.out = Path(out)
        self.cache = Path(cache) if cache else self.out/".water-views"
        self.replays = water_replay.ReplayCache(self.cache/"replay-states")
        self.catalog = {}
        if catalog_path:
            path = Path(catalog_path).resolve()
            self.catalog = dict(json.loads(path.read_bytes()), root=path.parent)
        self.lock = threading.Lock()
        self.jobs = {}
        self.waiting = []
        self.worker = None
        self.running = None
        self.annual_models = OrderedDict()
        self.annual_lock = threading.Lock()

    def calendar(self, rid, node, island, year=0, day=85, seconds=27000):
        if not rid or rid in (".","..") or Path(rid).name != rid or ":" in rid or "\\" in rid:
            raise ValueError("无效的行星产物名")
        ctx = _ctx_from_run(str(self.out/rid))
        from .body3d_views import build_zib_calendar_survey, find_zib_entry
        if find_zib_entry(ctx, self.catalog, node, island) is not None:
            return build_zib_calendar_survey(ctx, self.catalog, self.cache, rid, node, island, year, day, seconds)
        cal = ctx.load_json(1,"planet")["calendar"]
        days = round(cal["year_days_solar"])
        months = int(cal["months_per_season"]*cal["seasons"])
        path = reference_file(self.catalog,rid,node,island)
        review = self.catalog.get("runs",{}).get(rid,{}).get("review",{})
        index = json.loads(path.read_bytes()) if path and path.is_file() else {}
        return dict(year_days=days,months=months,estimate=bool(index),review_days=index.get("review_days",[]),
                    exact_year=0 if (review.get("node"),review.get("island"))==(node,island) else None)

    def prepare(self, q):
        rid = q["run"]
        if not rid or rid in (".","..") or Path(rid).name != rid or ":" in rid or "\\" in rid:
            raise ValueError("无效的行星产物名")
        node, island, year, day, seconds = (int(q.get(k, default)) for k, default in (
            ("node",-1),("island",-1),("year",0),("day",85),("seconds",27000)))
        if min(node, island, year, day, seconds) < 0 or seconds >= 86400:
            raise ValueError("岛群、岛号或历日参数无效")
        ctx = _ctx_from_run(str(self.out/rid))
        days = int(ctx.load_json(1, "planet")["calendar"]["year_days_solar"])
        if day >= days:
            raise ValueError(f"本行星年内日期应在 0 至 {days-1} 之间")
        sel = dict(run=rid, seed=ctx.seed, node=node, island=island, year=year, day=day, seconds=seconds)
        mode = q.get("mode", "exact")
        if mode not in ("exact","calendar") or year > 2147483647:
            raise ValueError("水情模式或年份无效")
        calendar_path = None
        if mode != "exact":
            calendar_path = reference_file(self.catalog,rid,node,island)
            if not calendar_path or not calendar_path.is_file():
                raise ValueError("该岛尚未登记历日估算参考库存")
            sel["mode"] = mode
        review = self.catalog.get("runs", {}).get(rid, {}).get("review", {})
        if (review.get("node"), review.get("island")) == (node, island):
            sel["review_points"] = review["points"]

        from . import body3d_views
        zib_info = body3d_views.find_zib_entry(ctx, self.catalog, node, island)
        if zib_info is not None:
            from .. import _core
            zfiles = [zib_info["zib_path"], ctx.out_dir / "manifest.json", Path(_core.__file__), Path(body3d_views.__file__)]
            if zib_info.get("weather_path") and Path(zib_info["weather_path"]).is_file():
                zfiles.append(Path(zib_info["weather_path"]))
            zident = ["zib-water", sel, [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in zfiles]]
            token = hashlib.sha256(json.dumps(zident, sort_keys=True).encode()).hexdigest()[:32]
            target = self.cache / token
            bed_sel = {k: v for k, v in sel.items() if k not in ("day", "seconds")}
            bed_token = hashlib.sha256(json.dumps(["zib-bed", bed_sel, zident[2]], sort_keys=True).encode()).hexdigest()[:32]

            def zib_export(product, selection, report):
                if not (self.cache / bed_token / "scene.json").is_file():
                    self.cache.mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryDirectory(dir=self.cache) as stg:
                        bp = Path(stg) / "bed"
                        bp.mkdir()
                        body3d_views.export_zib_water_view(bp, bed_sel, ctx, self.catalog, self.cache, True, report)
                        try:
                            os.rename(bp, self.cache / bed_token)
                        except OSError:
                            pass
                with self.lock:
                    if token in self.jobs:
                        self.jobs[token]["bed_view"] = bed_token
                body3d_views.export_zib_water_view(product, selection, ctx, self.catalog, self.cache, False, report)

            with self.lock:
                if not (target / "scene.json").is_file() and self.jobs.get(token, {}).get("state") != "pending":
                    self.jobs[token] = dict(state="pending", message="正在读取 ZIB1 三维连续岛体与当刻水情", updated=time.monotonic())
                    if (self.cache / bed_token / "scene.json").is_file():
                        self.jobs[token]["bed_view"] = bed_token
                    self.waiting.append((token, sel, ("zib", zib_export)))
                    if self.worker is None:
                        self.worker = threading.Thread(target=self._build_queued, daemon=True)
                        self.worker.start()
            return token

        files, source = registered_source(ctx,self.catalog,node,island,year,day,seconds,self.replays,calendar_path,mode)
        # 产物身份绑定到行星、成熟源、生产者和显示格式。新源或新内核不会沿用旧画面。
        from .. import _core
        from . import water_source
        files += [ctx.out_dir/"manifest.json", ctx.out_dir/"config.resolved.toml", CONFIG_DIR/"watershed_group.toml",
                  CONFIG_DIR/"default.toml", Path(_core.__file__), Path(water_source.__file__), Path(water_replay.__file__), Path(__file__)]
        identity = [sel, [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in files],
                    self.catalog.get("runs", {}).get(rid, {})]
        token = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:32]
        target = self.cache/token
        # 只有同一份正式床面可跨时刻复用。预览里没有上一天的湿面、库存或通路出流。
        bed_selection = {k: v for k, v in sel.items() if k not in ("day", "seconds")}
        bed_identity = ["bed", bed_selection, *identity[1:]]
        bed_token = hashlib.sha256(json.dumps(bed_identity, sort_keys=True).encode()).hexdigest()[:32]
        def load(report):
            def preview(mesh, config):
                publish_view(self.cache/bed_token, bed_selection,
                             lambda _: (mesh, {}, [], "成熟床面", config), report)
                with self.lock:
                    self.jobs[token]["bed_view"] = bed_token
            return source(report, preview)
        with self.lock:
            if not (target/"scene.json").is_file() and self.jobs.get(token, {}).get("state") != "pending":
                self.jobs[token] = dict(state="pending", message="正在排队读取水系源数据", updated=time.monotonic())
                if (self.cache/bed_token/"scene.json").is_file():
                    self.jobs[token]["bed_view"] = bed_token
                self.waiting.append((token, sel, load))
                if self.worker is None:
                    self.worker = threading.Thread(target=self._build_queued, daemon=True)
                    self.worker.start()
        return token

    def analogue(self, q):
        rid = q["run"]
        node,island,year,day,seconds = (int(q[k]) for k in ("node","island","year","day","seconds"))
        calendar = self.calendar(rid,node,island)
        if (not calendar["estimate"] or min(node,island,year,day,seconds)<0 or year>2147483647 or
                day>=calendar["year_days"] or seconds>=86400):
            raise ValueError("该岛未登记速查，或历日超出行星日历")
        path = reference_file(self.catalog,rid,node,island)
        ctx = _ctx_from_run(str(self.out/rid))
        files, read = registered_source(ctx,self.catalog,node,island,year,day,seconds,None,path,"analogue")
        key = (rid,node,island,year,tuple((p,p.stat().st_size,p.stat().st_mtime_ns) for p in files))
        with self.annual_lock:
            if key not in self.annual_models:
                _, model, _, _, _ = read(lambda _:None,None)
                self.annual_models[key] = model
                if len(self.annual_models)>12:
                    self.annual_models.popitem(last=False)
            else:
                self.annual_models.move_to_end(key)
            model = self.annual_models[key]
        return analogue_result(model["index"],model["response"],model["year_days"],day,seconds/model["day_seconds"])

    def _build_queued(self):
        while True:
            with self.lock:
                if not self.waiting:
                    self.worker = None
                    self.running = None
                    return
                token, selection, source = self.waiting.pop(0)
                self.running = token
            target = self.cache/token
            def report(message):
                with self.lock:
                    job=self.jobs[token]
                    if message!=job["message"]:
                        job.update(message=message,updated=time.monotonic())
            try:
                report("正在读取成熟床面与登记检查点")
                if isinstance(source, tuple) and source[0] == "zib":
                    if not (target / "scene.json").is_file():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with tempfile.TemporaryDirectory(dir=target.parent) as staging:
                            product = Path(staging) / "view"
                            product.mkdir()
                            source[1](product, selection, report)
                            try:
                                os.rename(product, target)
                            except OSError:
                                if not (target / "scene.json").is_file():
                                    raise
                else:
                    publish_view(target, selection, source, report)
                with self.lock:
                    del self.jobs[token]
            except Exception as exc:
                with self.lock:
                    self.jobs[token] = dict(state="error", message=str(exc))

    def status(self, token):
        if not re.fullmatch("[0-9a-f]{32}", token):
            raise ValueError("无效的水系视图编号")
        path = self.cache/token/"scene.json"
        with self.lock:
            if path.is_file():
                return path
            if token not in self.jobs:
                raise FileNotFoundError("水系任务已失效，请重新打开所选历日")
            job=dict(self.jobs[token],view=token)
            updated=job.pop("updated",None)
            if updated is not None:
                job["last_update_seconds"]=int(time.monotonic()-updated)
                job["phase"]="running" if token==self.running else "queued"
                if job["phase"]=="queued":
                    queued=[item[0] for item in self.waiting]
                    job["ahead"]=int(self.running is not None)+queued.index(token)
            return job

    def asset(self, token, name):
        if not re.fullmatch("[0-9a-f]{32}", token) or name not in ("terrain", "surface"):
            raise ValueError("无效的水系视图资源")
        return self.cache/token/(name+".gz")

    def cell(self, token, index, body=None):
        if not re.fullmatch("[0-9a-f]{32}", token) or index < 0:
            raise ValueError("无效的水系单元")
        with (self.cache/token/"cells.bin").open("rb") as source:
            if index >= os.fstat(source.fileno()).st_size // CELL.size:
                raise ValueError("单元超出该岛范围")
            source.seek(index*CELL.size)
            stock, inflow, outflow, incoming = CELL.unpack(source.read(CELL.size))
        result = dict(cell=index, volume_m3=stock, inflow_m3s=inflow, outflow_m3s=outflow, incoming_faces=incoming)
        if body is not None:
            with (self.cache/token/"bodies.bin").open("rb") as stream:
                if not 0 <= body < os.fstat(stream.fileno()).st_size // BODY.size:
                    raise ValueError("蓄水体超出该岛范围")
                stream.seek(body*BODY.size)
                ident, area, volume, spill, bottom = BODY.unpack(stream.read(BODY.size))
            result["body"] = dict(id=int(ident), area_m2=area, volume_m3=volume, spill_m=spill, bottom_m=bottom)
        return result
