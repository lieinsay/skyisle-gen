"""本机三维回放的完整水力检查点。日界用于续算，其他时刻只可复查本时刻。"""
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import zipfile

import numpy as np


@lru_cache(maxsize=128)
def _digest(path, size, modified, changed):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_identity(path):
    path = Path(path).resolve()
    st = path.stat()
    return _digest(path, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def trajectory_key(folder, node, island, settings_id, native, start_day, start_seconds):
    files = (f"bed-{island}.bin", "weather.bin", f"state-{island}.bin")
    values = ["published-midnight-v1", node, island, settings_id, file_identity(native),
              *[file_identity(folder / name) for name in files], int(start_day), float(start_seconds).hex()]
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def state_at(result, accepted):
    records = result.get("finite_pipes", ())
    patches = [p.get("final_patch_m3", ()) for p in records]
    return dict(moment_stage=result["moment_stage"], moment_low=result["moment_low"],
                moment_volume=result["moment_volume"], active=accepted["active"], step=accepted["step"],
                ends=np.asarray([(p["inlet_node"], p["spring_node"]) for p in records], dtype="<i4").reshape(-1, 2),
                stocks=np.asarray([p["final_m3"] for p in records]),
                offsets=np.r_[0, np.cumsum([len(a) for a in patches])].astype(np.int64),
                patches=np.concatenate(patches) if patches else np.empty(0))


_ARRAYS = ("moment_stage", "moment_low", "moment_volume", "active", "ends", "stocks", "offsets", "patches")


def validate_state(state, cells, pipes):
    for name in ("moment_stage", "moment_low", "moment_volume"):
        a = state[name]
        if a.shape != (cells,) or a.dtype.kind != "f" or a.itemsize!=8 or not np.isfinite(a).all():
            raise ValueError("检查点缺少完整的地表水头或库存")
    ids, stocks, offsets, patches = (state[k] for k in ("active", "stocks", "offsets", "patches"))
    ends = np.asarray([(p["inlet_node"], p["spring_node"]) for p in pipes], dtype=int).reshape(-1, 2)
    if (not math.isfinite(float(state["step"])) or float(state["step"]) <= 0 or
            np.any(state["moment_volume"] < 0) or ids.ndim != 1 or ids.dtype.kind not in "iu" or
            np.any(ids < 0) or np.any(ids >= cells) or state["ends"].dtype.kind not in "iu" or not np.array_equal(ends, state["ends"])):
        raise ValueError("检查点的步长、活动单元或地下端点不符")
    if (stocks.shape != (len(pipes),) or offsets.shape != (len(pipes) + 1,) or offsets.dtype.kind not in "iu" or
            offsets[0] != 0 or np.any(offsets[1:] < offsets[:-1]) or patches.ndim != 1 or offsets[-1] != len(patches) or
            stocks.dtype.kind!="f" or stocks.itemsize!=8 or patches.dtype.kind!="f" or patches.itemsize!=8 or
            not np.isfinite(stocks).all() or not np.isfinite(patches).all() or np.any(stocks < 0) or np.any(patches < 0)):
        raise ValueError("检查点缺少逐块地下库存")
    for i,(lo,hi) in enumerate(zip(offsets[:-1],offsets[1:])):
        if hi>lo and not math.isclose(float(patches[lo:hi].sum()),float(stocks[i]),rel_tol=1e-10,abs_tol=1e-7):
            raise ValueError("地下分块库存与通路总量不一致")


def restore(forcing, state, day, seconds):
    pipes = []
    for i, original in enumerate(forcing["finite_pipes"]):
        pipe = dict(original)
        pipe["initial_m3"] = float(state["stocks"][i])
        lo, hi = state["offsets"][i:i+2]
        if hi > lo:
            pipe["initial_patch_m3"] = state["patches"][lo:hi].tolist()
        else:
            pipe.pop("initial_patch_m3", None)
        pipes.append(pipe)
    return dict(forcing, start_day=day, start_seconds=seconds, initial_step_seconds=float(state["step"]),
                initial_active=state["active"].tolist(), initial_volumes=state["moment_volume"],
                initial_head_hi=state["moment_stage"], initial_head_lo=state["moment_low"], finite_pipes=pipes)


class ReplayCache:
    def __init__(self, directory, max_bytes=128*1024*1024):
        self.directory = Path(directory)
        self.max_bytes = max_bytes

    def _path(self, key, day, seconds):
        suffix = "midnight" if seconds == 0 else float(seconds).hex()
        return self.directory / f"{key}-{day}-{suffix}.npz"

    def save(self, key, day, seconds, state):
        path = self._path(key, day, seconds)
        self.directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as out:
            temporary = Path(out.name)
        try:
            with temporary.open("wb") as out:
                np.savez_compressed(out, key=key, day=day, seconds=seconds, step=state["step"],
                                    **{k: state[k] for k in _ARRAYS})
            if temporary.stat().st_size > self.max_bytes:
                return
            os.replace(temporary, path)
            entries = []
            for entry in self.directory.glob("*.npz"):
                if not re.fullmatch(r"[0-9a-f]{64}-[0-9]+-(?:midnight|0x[0-9a-f.]+p[+-][0-9]+)\.npz",entry.name):
                    continue
                try:
                    st = entry.stat()
                except FileNotFoundError:
                    continue
                entries.append((st.st_mtime_ns, entry, st.st_size))
            total = sum(e[2] for e in entries)
            for _, entry, size in sorted(entries):
                if total <= self.max_bytes:
                    break
                try:
                    entry.unlink(missing_ok=True)
                    total -= size
                except PermissionError:
                    continue
        finally:
            temporary.unlink(missing_ok=True)

    def find(self, key, origin, target, cells, pipes):
        # A partial-day observation must never change the trajectory of a later day.
        d, s = target
        candidates = [target] if s else []
        candidates.extend((day, 0.) for day in range(d, origin[0]-1, -1) if (day, 0.) >= origin)
        for day, seconds in candidates:
            path = self._path(key, day, seconds)
            if not path.is_file():
                continue
            try:
                with np.load(path, allow_pickle=False) as data:
                    if (str(data["key"]), int(data["day"]), float(data["seconds"])) != (key, day, seconds):
                        raise ValueError("检查点来源或时间戳不符")
                    state = {k: data[k] for k in _ARRAYS}
                    state["step"] = float(data["step"])
                validate_state(state, cells, pipes)
            except (OSError, ValueError, TypeError, IndexError, KeyError, EOFError, zipfile.BadZipFile):
                continue
            try:
                os.utime(path,None)
            except OSError:
                pass
            return day, seconds, state
        return None


def replay(mesh, cfg, forcing, max_step, cache, key, cells, report):
    origin = int(forcing.get("start_day", 0)), float(forcing.get("start_seconds", 0.))
    target = int(forcing["moment_day"]), float(forcing["moment_seconds"])
    cached = None if origin == target else cache.find(key, origin, target, cells, forcing["finite_pipes"])
    try:
        return _advance(mesh,cfg,forcing,max_step,cache,key,cells,report,origin,target,cached)
    except ValueError as error:
        restart_errors=("restart","checkpoint","representative","groundwater stock","patch stock")
        if cached is None or not any(word in str(error) for word in restart_errors):
            raise
        try:
            cache._path(key,cached[0],cached[1]).unlink(missing_ok=True)
        except OSError:
            pass
        report("本机库存未通过原生核对，正在从游戏源重新回放")
        return _advance(mesh,cfg,forcing,max_step,cache,key,cells,report,origin,target,None)


def _advance(mesh,cfg,forcing,max_step,cache,key,cells,report,origin,target,cached):
    start,w=origin,forcing
    if cached is not None:
        day, seconds, state = cached
        w = restore(forcing, state, day, seconds)
        start = day, seconds

    length = forcing["day_seconds"]
    first = start[0]*length+start[1]
    end = target[0]*length+target[1]
    def label(d, t):
        whole, remainder = divmod(max(0., t), length)
        seconds = int(remainder)
        return f"第 {d+int(whole)} 天 {seconds//3600:02d}:{seconds%3600//60:02d}"
    def progress(d, stock, t):
        fraction = (d*length+t-first)/(end-first) if end>first else 1.
        report(f"水文回放 {label(d,t)}，目标 {label(*target)}（已推进 {min(100,max(0,int(100*fraction)))}%）")

    if cached:
        report("读取同源存水 " + label(*start))
    else:
        progress(start[0],0.,start[1])
    # Bound cold work between complete checkpoints. The kernel already lands at every midnight.
    while start[0] < target[0]:
        boundary = min(start[0]+7, target[0])
        accepted = {}
        def capture(d, hi, vol, active, step, low, elapsed):
            if abs((d-boundary)*length+elapsed)<1e-6:
                accepted.update(active=active.copy(), step=step)
        result = mesh.water(dict(w,moment_day=boundary,moment_seconds=0.),cfg,[],
                            max_step_seconds=max_step, progress=progress, day_frame=capture)
        if (result["moment_day"],result["moment_seconds"])!=(boundary,0.) or not accepted:
            raise ValueError("水文回放没有到达完整日界")
        state=state_at(result,accepted)
        validate_state(state,cells,forcing["finite_pipes"])
        try:
            cache.save(key,boundary,0.,state)
        except OSError:
            pass  # The accepted in-memory state can still finish this request.
        if (boundary,0.)==target:
            return result
        w=restore(forcing,state,boundary,0.)
        start=boundary,0.
        del result
    return mesh.water(w,cfg,[],max_step_seconds=max_step,progress=progress)
