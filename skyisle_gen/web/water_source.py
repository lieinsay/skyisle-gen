"""岛屿水系视图的源数据。归档只负责解码；地貌组网、泉口回放和水面均调用原生核心。"""
from __future__ import annotations

import hashlib
import json
import struct
import zlib
from pathlib import Path

import numpy as np

from ..config import CONFIG_DIR
from ..island import generate, resolve_island_settings, with_island_profile
from ..island.engine import flat_config


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def matches_manifest(path, entry):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() == entry["manifest_sha256"]:
        return True
    # 第十步只写地图、表和预览。同一批行星输入生成预览后仍可读取原检查点。
    manifest = json.loads(raw)
    manifest["stage_keys"].pop("s10_output", None)
    source = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(source).hexdigest() == entry.get("source_manifest_sha256")


def _recover_words(column):
    code=column[1:].copy()
    delta=(code>>1) ^ (np.zeros_like(code)-(code&1))
    column[1:]=np.cumsum(delta,axis=0,dtype=column.dtype)+column[0]


class Archive:
    """ZWB1 / ZWC1 / ZWW1 均使用小端头和 zlib，检查点另绑定两份原文件的 CRC。"""
    def __init__(self, path, magic, node, profile):
        data = path.read_bytes()
        header = struct.Struct("<4sq40sI")
        if len(data) < header.size:
            raise ValueError(f"{path.name} 文件头不完整")
        kind, group, signature, size = header.unpack_from(data)
        self.kind = kind
        compact = magic == b"ZWB1" and kind in (b"ZWB2",b"ZWB3")
        history = magic == b"ZWW1" and kind == b"ZWW2"
        if (not compact and not history and kind != magic) or group != node or signature != profile.encode("ascii"):
            raise ValueError(f"{path.name} 格式、岛群或配置指纹不符，请核对真实产物")
        self.crc = zlib.crc32(data)
        self.raw = zlib.decompress(data[header.size:])
        if len(self.raw) != size:
            raise ValueError(f"{path.name} 解压长度不符")
        if compact:
            self.raw = bytearray(self.raw)
            self.offset = struct.calcsize("<iiddB9d")
            for _ in range(2):
                self.array()
            def restore(count, width):
                values = self.array("u1", count * width)
                for pos in range(0, len(values), 4096 * width):
                    block = values[pos:pos + 4096 * width]
                    block[:] = block.reshape(width, -1).T.copy().reshape(-1)
                    if kind == b"ZWB3":
                        if width==84:
                            rows=block.view([("values","<u8",10),("source","<u4")])
                            _recover_words(rows["values"])
                            _recover_words(rows["source"])
                        else:
                            _recover_words(block.view("<u"+str(width)))
            restore(self.take("I")[0], 84)
            restore(self.take("I")[0], 8)
            self.take("I")
            restore((len(self.raw) - self.offset) // 4, 4)
            self.finish()
        self.offset = 0

    def take(self, fmt):
        result = struct.unpack_from("<" + fmt, self.raw, self.offset)
        self.offset += struct.calcsize("<" + fmt)
        return result

    def array(self, dtype="<f8", count=None):
        if count is None:
            count, = self.take("I")
        result = np.frombuffer(self.raw, dtype, count, self.offset)
        self.offset += result.nbytes
        return result

    def finish(self):
        if self.offset != len(self.raw):
            raise ValueError("水文归档尾部与记录长度不符")


def published_weather(source):
    seconds,rain,reference,lapse = source.take("4d")
    forcing = dict(day_seconds=seconds,climate_rain_mm=rain,reference_height_m=reference,lapse_c_km=lapse,
                   rain_mm=source.array().tolist(),temp_c=source.array().tolist(),reference_temp_c=source.array().tolist())
    if source.kind == b"ZWW2":
        rain,temp = source.array(),source.array()
        if not (len(rain) and len(rain)==len(temp) and np.isfinite(rain).all() and np.isfinite(temp).all() and (rain>=0).all()):
            raise ValueError("水文归档中的开局前天气无效")
        forcing.update(antecedent_rain_mm=rain.tolist(),antecedent_temp_c=temp.tolist())
    source.finish()
    return forcing


def published_bed(source, island, flat):
    from .. import _core
    ident, refinement, res, porosity, strat_on = source.take("iiddB")
    if ident != island:
        raise ValueError("成熟床面岛号不符")
    strat = dict(zip(("t_cap", "t_sed", "t_gab", "bed_lime", "bed_marl", "bed_phase", "exhume", "scale"),
                     source.take("8d"), strict=True))
    flat["num"]["local.seconds_per_year"], = source.take("d")
    for key in ("local.forming_flow_factors", "local.forming_flow_weights"):
        flat["vec"][key] = source.array().tolist()
    nodes = source.array(np.dtype([("columns", "<f8", (10,)), ("source", "<i4")]))
    alluvium = source.array()
    cells, = source.take("I")
    if len(alluvium) not in (0, len(nodes)) or not cells or not len(nodes):
        raise ValueError("成熟床面节点、单元或河积层数量无效")
    fans = source.array("<i4", (len(source.raw) - source.offset) // 4)
    source.finish()
    meta = dict(island=island, refinement=refinement, source_res=res, porosity=porosity,
                strat=strat, strat_on=bool(strat_on), cell_count=cells)
    return _core.local_mesh_from_fans(meta, np.ascontiguousarray(nodes["columns"]),
                                      np.ascontiguousarray(nodes["source"][:, None]), fans[:, None])


def published_frame(folder, profile, flat, node, island, day, seconds, report, publish_bed,
                    *, replay_cache=None, settings_id=None, calendar=None):
    from .. import _core
    bed_data = Archive(folder / f"bed-{island}.bin", b"ZWB1", node, profile)
    bed_crc = bed_data.crc
    bed = published_bed(bed_data, island, flat)
    del bed_data
    cfg = _core.make_config(flat)
    local = flat["num"]
    report("正在从成熟床面恢复地下通路与地表水力网格")
    mapping = bed.map_passages(cfg, local["local.specific_yield"], local["local.ground_speed_m_s"])
    mesh = bed.hydraulic_mesh(mapping["portal_nodes"])
    del bed
    absent = [label for name, label in (("weather.bin", "逐日天气"), (f"state-{island}.bin", "水文检查点"))
              if not (folder/name).is_file()]
    if absent:
        return mesh, {}, mapping["pipes"], "剧情成熟床面 · 缺少"+"、".join(absent), cfg
    weather = Archive(folder / "weather.bin", b"ZWW1", node, profile)
    if weather.kind == b"ZWW2" and getattr(_core,"watershed_weather_archive_version",1)<2:
        raise ValueError("当前原生水文核无法读取前期雨雪，请使用此样板配套的内核")
    forcing = dict(**published_weather(weather), seep_m_day=flat["vec"]["local.seep_m_day"],
                   resolve_surface=False, source_passages=True, finite_pipes=mapping["pipes"],
                   evaluation_start_day=0, end_at_moment=True, moment_day=day, moment_seconds=seconds)
    checkpoint = Archive(folder / f"state-{island}.bin", b"ZWC1", node, profile)
    if checkpoint.take("iII") != (island, bed_crc, weather.crc):
        raise ValueError("检查点与岛号、成熟床面或逐日天气不匹配")
    start_day, start_seconds, step = checkpoint.take("idd")
    stage, low, volume, flow = (checkpoint.array().copy() for _ in range(4))
    active = checkpoint.array("<i4")
    count, = checkpoint.take("I")
    if count != len(mapping["pipes"]):
        raise ValueError("检查点与成熟床面的通路数量不同")
    resume = calendar is None and (start_day, start_seconds) <= (day, seconds)
    for i, p in enumerate(mapping["pipes"]):
        order, inlet, spring, stock = checkpoint.take("iiid")
        patch_stock = checkpoint.array()
        if (order, inlet, spring) != (i, p["inlet_node"], p["spring_node"]) or stock < 0:
            raise ValueError(f"检查点通路 {i} 的端点或库存无效")
        if resume:
            p["initial_m3"] = stock
            if len(patch_stock):
                p["initial_patch_m3"] = patch_stock.tolist()
    checkpoint.finish()
    if (start_day, start_seconds) != (day, seconds) and publish_bed:
        publish_bed(mesh, cfg)
    if resume:
        forcing.update(start_day=start_day, start_seconds=start_seconds, initial_step_seconds=step,
                       initial_active=active.tolist(), initial_volumes=volume, initial_head_hi=stage, initial_head_lo=low)
    def progress(at_day, stock, elapsed):
        report(f"水文回放已到第 {at_day} 天 {int(elapsed)//3600:02d}:{int(elapsed)%3600//60:02d}，目标第 {day} 天")
    # 请求等于检查点时，原核在积分前 capture_moment，两端的水头和分块孔隙库存均来自这一刻。
    label = "剧情水文检查点" if resume else "剧情成熟床面回放"
    if calendar is not None:
        from .water_calendar import calendar_frame
        result,label = calendar_frame(calendar,folder,mesh,cfg,forcing,local["local.max_water_step_s"],len(volume),report)
        if calendar[-1]=="analogue":
            return None,result,[],label,None
    elif replay_cache is None:
        progress(start_day if resume else 0, 0, start_seconds if resume else 0)
        result = mesh.water(forcing, cfg, [], max_step_seconds=local["local.max_water_step_s"], progress=progress)
    else:
        from .water_replay import replay,trajectory_key
        if settings_id is None:
            settings_id = hashlib.sha256(json.dumps(flat,sort_keys=True).encode()).hexdigest()
        key=trajectory_key(folder,node,island,settings_id,_core.__file__,
                           forcing.get("start_day",0),forcing.get("start_seconds",0.))
        result=replay(mesh,cfg,forcing,local["local.max_water_step_s"],replay_cache,key,len(volume),report)
    if (result["moment_day"], result["moment_seconds"]) != (day, seconds):
        raise ValueError("原生水文未到达所选时刻")
    frame = {key: result[key] for key in ("moment_stage", "moment_volume", "moment_flow")}
    if calendar is None and (start_day, start_seconds) == (day, seconds):
        if not all(np.array_equal(actual, saved) for actual, saved in
                   ((frame["moment_stage"], stage), (frame["moment_volume"], volume), (frame["moment_flow"], flow))):
            raise ValueError("原时刻复测与检查点的水头、库存或边流量不符")
    records = result.get("finite_pipes", [])
    if len(records) != count:
        raise ValueError("原生水文返回的地下通路数量与成熟床面不符")
    return mesh, frame, records, label, cfg


def saved_frame(folder, entry, flat, island):
    from .. import _core
    for filename, expected in entry["sha256"].items():
        if digest(folder / filename) != expected:
            raise ValueError(f"{filename} 与登记的验收快照不符")
    state = json.loads((folder / "formed.json").read_bytes())
    if state["island"] != island:
        raise ValueError("快照的岛号不符")
    with np.load(folder / "formed.npz", allow_pickle=False) as arrays:
        state.update(arrays)
    bed = _core.local_mesh_restore(state)
    del state
    local = flat["num"]
    cfg = _core.make_config(flat)
    mapping = bed.map_passages(cfg, local["local.specific_yield"], local["local.ground_speed_m_s"])
    mesh = bed.hydraulic_mesh(mapping["portal_nodes"])
    with np.load(folder / entry["frame"], allow_pickle=False) as arrays:
        frame = {key: arrays[key] for key in ("moment_stage", "moment_flow", "moment_volume") if key in arrays}
    # 旧验收帧只存地表；端点和等效长度仍由这份成熟床面给出。
    return mesh, frame, mapping["pipes"], "成熟床面与历日快照", cfg


def registered_source(ctx, catalog, node, island, year, day, seconds, replay_cache=None, calendar_path=None, mode="exact"):
    ctx = with_island_profile(ctx, CONFIG_DIR / "watershed_group.toml")
    entry = catalog.get("runs", {}).get(ctx.out_dir.name, {})
    review = entry.get("review")
    if review and ((node, island) != (review["node"], review["island"]) or (year != 0 and calendar_path is None)):
        raise ValueError(f"此样板登记了第 0 年的 {review['node']} 群 {review['island']} 号岛，请选择登记岛查看水情")
    if "profile" in entry:
        ctx = with_island_profile(ctx, catalog["root"] / entry["profile"])
    settings = resolve_island_settings(ctx)
    flat = flat_config(settings.island)
    run = ctx.out_dir
    profile = hashlib.sha256(json.dumps(settings.island, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if (entry and (year == 0 or calendar_path) and profile == entry.get("settings_sha256", catalog.get("settings_sha256"))
            and matches_manifest(run / "manifest.json", entry)):
        root = catalog["root"]
        if "groups" in entry:
            group = root / entry["groups"] / str(node)
            folder = group / "watershed"
            if (folder / f"bed-{island}.bin").exists():
                stamp = json.loads((group / "stamp.json").read_bytes())
                if (stamp["node"], stamp["run"]["seed"], stamp["run"]["island_sha1"]) != (
                        node, ctx.seed, entry["island_sha1"]):
                    raise ValueError("剧情群包与所选行星或配置不符")
                files = [group / "stamp.json", folder / "weather.bin", folder / f"bed-{island}.bin",
                         folder / f"state-{island}.bin"]
                calendar = None
                if calendar_path:
                    from . import water_calendar
                    calendar = (ctx,calendar_path,node,island,year,profile,mode)
                    files.extend([calendar_path,group/"world.json",Path(water_calendar.__file__)])
                def read_published(report, preview):
                    mesh, frame, pipes, label, config = published_frame(
                        folder, entry["island_sha1"], flat, node, island, day, seconds, report, preview,
                        replay_cache=replay_cache,settings_id=profile,calendar=calendar)
                    if entry.get("source_label"):
                        label = f"{entry['source_label']} · {label}"
                    return mesh, frame, pipes, label, config
                return [p for p in files if p.is_file()], read_published
        for sample in entry.get("snapshots", []):
            if (sample["node"], sample["island"], sample["day"], sample["seconds"]) != (node, island, day, seconds):
                continue
            folder = root / sample["directory"]
            if folder.is_dir():
                return [folder / k for k in sample["sha256"]], lambda report, preview: saved_frame(folder, sample, flat, island)

    if review or calendar_path:
        raise ValueError("样板注册的行星、配置或正式床面不匹配，请重新准备验收目录")

    def generate_frame(report, preview):
        from .. import _core
        report("正在从原行星生成所选岛的成熟床面并回放水情")
        result = generate(ctx, node, year=year, steps=4, write=False, watershed_rock_islands=[island],
                          watershed_replay=dict(day=day, seconds=seconds), log=lambda msg: report(str(msg)))
        for row in result["watershed_replays"]:
            mesh = row["terrain"]
            if row["day"] == day and row["seconds"] == seconds and mesh.island == island:
                return mesh, row, row["finite_pipes"], "统一岛群生成器历日回放", _core.make_config(flat)
        raise ValueError(f"岛 {island} 缺少可生成流域的完整陆地方格")

    # 行星格、天气、交通或政体源更新时，派生视图也必须换身份。
    files = sorted(p for stage in ("s01_planet", "s03_islands", "s04_climate", "s06_routes", "s09_polity")
                   for p in (run/stage).glob("*") if p.suffix in (".npz", ".json"))
    return files, generate_frame
