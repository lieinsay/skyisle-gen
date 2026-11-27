"""阶段框架：注册、缓存 key 链、产物 IO、run/stage 执行。

缓存规则：key_k = sha256(key_{k-1} ‖ config[s0k] ‖ config[shared] ‖ config[skeleton] ‖ seed ‖ STAGE_VERSION[‖ "+cpp"])。
命中（_meta.json 的 stage_key 相同）则跳过；任一 miss，其后全部重算。
①–⑨ 的 key 固定混入 "+cpp"（engine.CPP_STAGES；沿用 P6c / P6d 时 cpp 后端的 key，Python 参考后端 2026-09-30 删掉以后，
之前用 cpp 跑的 run 照旧命中；当年 python 后端跑的 run 会重算）。
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import __version__
from .config import canonical, dump_toml, section_hash
from .engine import CPP_STAGES, core, cpp_key_suffix, planet_config, put_part

STAGES = [
    (1, "s01_planet"),
    (2, "s02_wind"),
    (3, "s03_islands"),
    (4, "s04_climate"),
    (5, "s05_barriers"),
    (6, "s06_routes"),
    (7, "s07_centers"),
    (8, "s08_diffusion"),
    (9, "s09_polity"),
    (10, "s10_output"),
]

# 改动会使缓存失效的实现版本号（每阶段独立）
STAGE_VERSIONS = {i: "1" for i, _ in STAGES}
STAGE_VERSIONS[1] = "3"  # 骨架第二版：months_per_season 写进 calendar；零点与垂直结构写进 vertical（PLAN-NATURE A1）
STAGE_VERSIONS[3] = "11"  # 陆地 = 势力范围 × 陆地占比（R8）；可用地率（R9）；主岛/墙高（第三批 1）；板块密度与岛龄（第三批 2）；纬度密度剖面 + D 纬度域（骨架第二版）
STAGE_VERSIONS[2] = "3"  # 费雷尔 / 极地环流的经向分量；wind_profile / g_vortex 拆成函数供 ④ 复用（第三批 3）；G 锚定带界可配（骨架第二版）
STAGE_VERSIONS[4] = "9"  # ②b 岛对风的扰动与局部带界（第三批 3）；上风水汽追踪降水（第三批 4）；河流（第三批 1）；风暴按带界分幅度 + 季节强度场（骨架第二版）；摘要加岛面气压（A1）；四季各解一遍水汽 + 逆温层抬升率 + 岛群季风（A2）；毫米换算与降水线（A3）
STAGE_VERSIONS[5] = "5"  # perm_no_g；D 的 Φ 域与 s03 对齐；Φ 改读局部带界（第三批 3）；lat_band 障碍 + D 纬度域可配（骨架第二版）
STAGE_VERSIONS[6] = "5"  # betweenness_sources；cost_no_g；源权重改用集雨容量；读 ④ 扰动风 + 可靠局地风（第三批 3）
STAGE_VERSIONS[7] = "6"  # 适宜度含岛群陆地规模项；中心窗读局部带界（第三批 3）；次级极大每圈保底 secondary_per_circle；中心窗按纬度区间 + 谷物冬温门槛（骨架第二版）；降水项改按毫米的驼峰（A4）
STAGE_VERSIONS[9] = "3"  # ⑨ 政治层（第四批 R7）：人口、诸邦、采邑、名分/附庸、变法与兼并史；附庸判定按邦号查都城间距离（原先拿节点号查，附庸几乎为零）；人口读降水线后的可耕率、雨项改单产（A3）
STAGE_VERSIONS[10] = "8"  # ⑩ 输出（原 ⑨）：九格表 ⑤⑥⑧ 改写为邦级（第四批 R7）；九格表干旱口径可配（骨架第二版）；地质说法换来历（没有火山，PLAN-LAND P3）；「叠层堆叠」改「高低错落」（A1）；九格表干湿按毫米（A3）


class Context:
    """传给每个阶段的上下文：配置、seed、产物读写。"""

    def __init__(self, cfg: dict, seed: int, out_dir: Path):
        self.cfg = cfg
        self.seed = seed
        self.out_dir = Path(out_dir)
        self.summaries: dict[str, dict] = {}
        self.stage_keys: list[str] | None = None   # 管线里由 run() 填：按 key 缓存各步的 C++ 对象（engine.part）

    def stage_dir(self, idx: int) -> Path:
        name = dict(STAGES)[idx]
        d = self.out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ---- 产物 IO ----
    def save_npz(self, idx: int, name: str, **arrays) -> None:
        np.savez_compressed(self.stage_dir(idx) / f"{name}.npz", **arrays)

    def load_npz(self, idx: int, name: str) -> dict:
        with np.load(self.stage_dir(idx) / f"{name}.npz", allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def save_json(self, idx: int, name: str, obj) -> None:
        p = self.stage_dir(idx) / f"{name}.json"
        p.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1),
                     encoding="utf-8")

    def load_json(self, idx: int, name: str):
        p = self.stage_dir(idx) / f"{name}.json"
        return json.loads(p.read_text(encoding="utf-8"))

    def section(self, idx: int) -> dict:
        return self.cfg.get(f"s{idx:02d}", {})


# 独立配置文件只影响读它们的阶段：⑧ 由 slots/traits 生成特征表，⑨ 还要用生产模板写九格表。
# 不放进所有阶段的 key，否则改一句模板会让 ①–⑦ 全部失效。
STAGE_EXTRA_SECTIONS: dict[int, tuple[str, ...]] = {
    8: ("slots", "traits_manual"),
    10: ("slots", "traits_manual", "production_templates"),
}


def _stage_key_chain(cfg: dict, seed: int) -> list[str]:
    keys = []
    prev = "root"
    for idx, _name in STAGES:
        prev = section_hash(prev, cfg, f"s{idx:02d}", seed, STAGE_VERSIONS[idx] + cpp_key_suffix(cfg, idx),
                            STAGE_EXTRA_SECTIONS.get(idx, ()))
        keys.append(prev)
    return keys


def run(cfg: dict, seed: int, out_root: Path, upto: int = 10,
        force_from: int | None = None, explain: bool = False, log=print) -> Path:
    run_id = str(cfg.get("run", {}).get("id") or f"seed{seed}")
    out_dir = Path(out_root) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.resolved.toml").write_text(dump_toml(cfg), encoding="utf-8")

    ctx = Context(cfg, seed, out_dir)
    keys = _stage_key_chain(cfg, seed)
    ctx.stage_keys = keys
    from .stages import (s01_planet, s02_wind, s03_islands, s04_climate, s05_barriers,
                         s06_routes, s07_centers, s08_diffusion, s09_polity, s10_output)
    impls = {1: s01_planet, 2: s02_wind, 3: s03_islands, 4: s04_climate, 5: s05_barriers,
             6: s06_routes, 7: s07_centers, 8: s08_diffusion, 9: s09_polity, 10: s10_output}

    chain_broken = False
    config_for_core = None
    for idx, name in STAGES:
        if idx > upto:
            break
        sd = ctx.stage_dir(idx)
        meta_p = sd / "_meta.json"
        key = keys[idx - 1]
        if force_from is not None and idx >= force_from:
            chain_broken = True
        hit = False
        if meta_p.exists() and not chain_broken:
            hit = json.loads(meta_p.read_text(encoding="utf-8")).get("stage_key") == key
        if hit:
            if explain:
                log(f"[{name}] cache hit ({key[:8]})")
            continue
        chain_broken = True
        t0 = time.perf_counter()
        log(f"[{name}] running …")
        # 写到一半失败的阶段不能用上一次的完成标记命中缓存。
        meta_p.unlink(missing_ok=True)
        stage = impls[idx]
        product = None
        if idx in CPP_STAGES:
            if config_for_core is None:
                config_for_core = core().make_config(planet_config(ctx.cfg))
            product = stage.compute(ctx, config_for_core)
            summary = stage.write(ctx, product)
        else:
            summary = stage.run(ctx) or {}
        dt = time.perf_counter() - t0
        meta = {
            "stage_key": key,
            "upstream_key": keys[idx - 2] if idx > 1 else "root",
            "stage_version": STAGE_VERSIONS[idx],
            "generator_version": __version__,
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "seed": seed,
            "seconds": round(dt, 3),
            "summary": summary,
        }
        if cpp_key_suffix(cfg, idx):
            meta["engine"] = "cpp"
        meta_p.write_text(json.dumps(meta, ensure_ascii=False, sort_keys=True, indent=1),
                          encoding="utf-8")
        if product is not None:
            put_part(ctx, idx, product)
        line = "; ".join(f"{k}={v}" for k, v in summary.items() if not isinstance(v, (dict, list)))
        log(f"[{name}] done in {dt:.1f}s  {line}")

    manifest = {
        "run_id": run_id,
        "seed": seed,
        "generator_version": __version__,
        "numpy_version": np.__version__,
        "stage_keys": {name: keys[i - 1] for i, name in STAGES if i <= upto},
        "config_hash": section_hash("root", cfg, "__all__", seed, canonical(sorted(cfg.keys()))),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
    return out_dir
