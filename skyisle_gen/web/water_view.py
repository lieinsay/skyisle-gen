"""只读显示产物。地形及水面共享原生顶点，GPU 按每个三角形的真实水深裁出湿边。"""
import gzip
import hashlib
import json
import os
import re
import struct
import tempfile
import threading
from pathlib import Path

import numpy as np

from ..cli import _ctx_from_run
from ..config import CONFIG_DIR
from .water_source import registered_source


def write_array(stream, array, dtype):
    stream.write(np.ascontiguousarray(array, dtype=dtype).data)


CELL = struct.Struct("<dddI")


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


def export_view(directory, selection, source):
    mesh, frame, records, provenance = source()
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
    surface = None if missing else mesh.flow_surface_geometry(*(frame[key] for key in fields))
    follow = None if missing else flow_tracer(topo, frame)
    if surface is not None:
        write_cell_readings(directory/"cells.bin", topo["faces"], frame)
    water_at = 0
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
            if surface is not None:
                face = surface[idx, 2:].reshape(-1, 3, 4)
                depth = face[:, :, 3]-face[:, :, 2]
                wet = np.max(depth, axis=1) > 0
                if np.any(wet):
                    # 同一个地形节点在不同水力面可有不同水头，所以水深按三角面角点保存。
                    entry = np.empty((int(wet.sum()), 3), dtype=[("vertex","<u4"),("depth","<f4"),("cell","<u4")])
                    entry["vertex"] = vertices[wet]
                    entry["depth"] = depth[wet]
                    entry["cell"] = tri[idx[wet], 3, None]
                    water.write(entry.data)
                    chunk["water"][1] = entry.size
                    water_at += entry.size
                    chunk["max"][1] = max(chunk["max"][1], float(np.max(face[wet, :, 3])))
            chunks.append(chunk)
        write_array(land, coast, "<u4")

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
                water_vertices=water_at, cell_count=topo["cell_count"], chunks=chunks, pipes=pipes)
    (directory/"scene.json").write_text(json.dumps(info, ensure_ascii=False, separators=(",", ":"), allow_nan=False), "utf8")


class WaterViews:
    def __init__(self, out, catalog_path=None, cache=None):
        self.out = Path(out)
        self.cache = Path(cache) if cache else self.out/".water-views"
        self.catalog = {}
        if catalog_path:
            path = Path(catalog_path).resolve()
            self.catalog = dict(json.loads(path.read_bytes()), root=path.parent)
        self.lock = threading.Lock()

    def scene(self, q):
        rid = q["run"]
        if not rid or rid in (".","..") or Path(rid).name != rid or ":" in rid or "\\" in rid:
            raise ValueError("无效的行星产物名")
        node, island, year, day, seconds = (int(q.get(k, default)) for k, default in (
            ("node",-1),("island",-1),("year",0),("day",85),("seconds",27000)))
        if min(node, island, year, day, seconds) < 0 or seconds >= 86400:
            raise ValueError("岛群、岛号或历日参数无效")
        ctx = _ctx_from_run(str(self.out/rid))
        sel = dict(run=rid, seed=ctx.seed, node=node, island=island, year=year, day=day, seconds=seconds)
        files, source = registered_source(ctx, self.catalog, node, island, year, day, seconds)
        # 产物身份绑定到行星、成熟源、生产者和显示格式。新源或新内核不会沿用旧画面。
        from .. import _core
        from . import water_source
        files += [ctx.out_dir/"manifest.json", ctx.out_dir/"config.resolved.toml", CONFIG_DIR/"watershed_group.toml",
                  CONFIG_DIR/"default.toml", Path(_core.__file__), Path(water_source.__file__), Path(__file__)]
        identity = [sel, [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in files],
                    self.catalog.get("runs", {}).get(rid, {})]
        token = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:32]
        target = self.cache/token
        if (target/"scene.json").is_file():
            return token, target/"scene.json"
        with self.lock:
            if not (target/"scene.json").is_file():
                self.cache.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=self.cache) as staging:
                    product = Path(staging)/"view"
                    product.mkdir()
                    export_view(product, sel, source)
                    try:
                        os.rename(product, target)
                    except OSError:
                        if not (target/"scene.json").is_file():
                            raise
        return token, target/"scene.json"

    def asset(self, token, name):
        if not re.fullmatch("[0-9a-f]{32}", token) or name not in ("terrain", "surface"):
            raise ValueError("无效的水系视图资源")
        return self.cache/token/(name+".gz")

    def cell(self, token, index):
        if not re.fullmatch("[0-9a-f]{32}", token) or index < 0:
            raise ValueError("无效的水系单元")
        with (self.cache/token/"cells.bin").open("rb") as source:
            if index >= os.fstat(source.fileno()).st_size // CELL.size:
                raise ValueError("单元超出该岛范围")
            source.seek(index*CELL.size)
            stock, inflow, outflow, incoming = CELL.unpack(source.read(CELL.size))
        return dict(cell=index, volume_m3=stock, inflow_m3s=inflow, outflow_m3s=outflow, incoming_faces=incoming)
