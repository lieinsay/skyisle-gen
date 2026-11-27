"""集成测试：确定性（同 seed 同世界）与缓存链（docs/12 §七）。小规模，较慢。"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("skyisle_gen._core", reason="C++ 扩展没编：python core/build.py")

from skyisle_gen.config import load_config          # noqa: E402
from skyisle_gen.pipeline import run                # noqa: E402
from skyisle_gen.stages import s01_planet           # noqa: E402

# 小世界只测确定性、缓存链与归一化，不测原则庚：1600 岛的骨架窗内岛太少，τ_c 放宽到 0.3
SMALL = ["s03.islands.n_islands=1600", "s07.regions.n_regions=12",
         "s07.regions.max_regions=20", "s06.routes.betweenness_sources=48",
         "s08.k_sub=1", "s07.centers.tau_c=0.3"]


def _hash_dir(d: Path) -> dict:
    out = {}
    for p in sorted(d.rglob("*.npz")):
        out[p.relative_to(d).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


@pytest.fixture(scope="module")
def two_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("det")
    cfg = load_config(sets=SMALL + ["run.id=a"])
    out_a = run(cfg, 7, root, upto=8)
    cfg2 = load_config(sets=SMALL + ["run.id=b"])
    out_b = run(cfg2, 7, root, upto=8)
    return out_a, out_b


def test_determinism_bytewise(two_runs):
    a, b = two_runs
    ha, hb = _hash_dir(a), _hash_dir(b)
    assert ha == hb, "同 seed 双跑产物不一致"


def test_stage_retries_after_partial_write(tmp_path, monkeypatch):
    cfg = load_config()
    run_dir = run(cfg, 42, tmp_path, upto=1)
    stage_dir = run_dir / "s01_planet"
    planet = stage_dir / "planet.json"
    expected = planet.read_bytes()

    def fail_write(ctx, result):
        planet.write_text("{", encoding="utf-8")
        raise OSError("模拟写盘中断")

    with monkeypatch.context() as patch:
        patch.setattr(s01_planet, "write", fail_write)
        with pytest.raises(OSError, match="模拟写盘中断"):
            run(cfg, 42, tmp_path, upto=1, force_from=1)
    assert not (stage_dir / "_meta.json").exists()

    run(cfg, 42, tmp_path, upto=1)
    assert planet.read_bytes() == expected
    assert (stage_dir / "_meta.json").exists()


def test_stage8_param_change_keeps_upstream(two_runs, tmp_path):
    a, _ = two_runs
    before = _hash_dir(a)
    cfg = load_config(sets=SMALL + ["run.id=a", "s08.eps0=0.05"])
    run(cfg, 7, a.parent, upto=8)
    after = _hash_dir(a)
    for k in before:
        if k.startswith(("s01", "s02", "s03", "s04", "s05", "s06", "s07")):
            assert before[k] == after[k], f"只改 s08 参数却重算了 {k}"
    assert before["s08_diffusion/iso.npz"] != after["s08_diffusion/iso.npz"] or \
        before["s08_diffusion/fields.npz"] != after["s08_diffusion/fields.npz"]


def test_prehist_covers_everyone(two_runs):
    """原则己：史前扩散全覆盖。"""
    import numpy as np
    a, _ = two_runs
    with np.load(a / "s07_centers" / "prehist.npz") as z:
        assert np.isfinite(z["dist_pre"]).all()


def test_main_island_and_river_fields(two_runs):
    """第三批第 1 步：主岛 ≤ 群陆地、墙高 = max(0, 高度 − 间隙)、河的判定与配置一致、河默认不进集雨容量。"""
    import numpy as np
    a, _ = two_runs
    cfg = load_config(sets=SMALL)
    s3, c4 = cfg["s03"]["islands"], cfg["s04"]["climate"]
    with np.load(a / "s03_islands" / "islands.npz") as z:
        area, main, wall, h = z["area_km2"], z["main_area_km2"], z["wall_m"], z["height_m"]
        arable = z["arable_frac"]
    lo, hi = s3["main_frac_range"]
    assert np.all(main <= area * hi * (1 + 1e-5)) and np.all(main >= area * lo * (1 - 1e-5))  # float32：容差用相对量
    assert np.allclose(wall, np.maximum(0.0, h - s3["keel_clearance_m"]), atol=0.01)
    with np.load(a / "s04_climate" / "climate_islands.npz") as z:
        river, size, precip, catch, mm = z["has_river"], z["river_size"], z["precip"], z["catch"], z["precip_mm"]
    assert np.allclose(mm, c4["precip_mm_ref"] * precip.astype(np.float64), rtol=1e-6), "毫米 = precip_mm_ref × 相对降水（A3，线性）"
    expect = (main >= c4["river_main_area_km2"]) & (h >= c4["river_height_m"]) & (mm >= c4["river_min_mm"])
    assert np.array_equal(river, expect)
    assert np.all(size[~river] == 0) and np.all(size[river] > 0)
    assert np.allclose(catch, arable * area * precip, rtol=1e-4), "bonus = 0 时河不得进集雨容量"


def test_share_normalized(two_runs):
    import numpy as np
    a, _ = two_runs
    meta = json.loads((a / "s08_diffusion" / "traits.resolved.json").read_text(encoding="utf-8"))
    with np.load(a / "s08_diffusion" / "fields.npz") as z:
        share = z["share"]
    with np.load(a / "s08_diffusion" / "iso.npz") as z:
        local = z["local_share"]
    slot_of = {}
    for t in meta["traits"]:
        slot_of.setdefault(t["slot"], []).append(t["index"])
    for si, (slot, rows) in enumerate(sorted(slot_of.items())):
        tot = share[rows].sum(axis=0) + local[si]
        assert np.allclose(tot, 1.0, atol=2e-3), f"槽位 {slot} 未归一"


def test_polity_layer(two_runs):
    """⑨ 政治层（第四批 R7）：处处有政体、密接/中疏之邑必属某邦、船团不建国、人口公式、采邑树自洽、只有变法之国兼并。"""
    import numpy as np
    a, _ = two_runs
    cfg = load_config(sets=SMALL + ["run.id=a"])
    run(cfg, 7, a.parent, upto=9)          # ①–⑧ 命中缓存，只算 ⑨
    with np.load(a / "s03_islands" / "islands.npz") as z:
        cls, area, arable = z["cls"], z["area_km2"], z["arable_frac"]
    with np.load(a / "s04_climate" / "climate_islands.npz") as z:
        eff_mm, arable_eff = z["precip_eff_mm"], z["arable_frac_eff"]
    with np.load(a / "s09_polity" / "polity.npz") as z:
        pol = {k: z[k] for k in z.files}
    p = cfg["s09"]["polity"]
    p1 = cfg["shared"]["scale"]["people_per_arable_km2"]
    lo, hi = p["yield_mm"]
    yld = p["yield_floor"] + (1 - p["yield_floor"]) * np.clip((eff_mm - lo) / (hi - lo), 0.0, 1.0)
    assert np.allclose(pol["pop"], p1 * area * arable_eff * yld, rtol=1e-4), "人口 = P1 × 陆地 × 降水线后的可耕率 × 单产（A3）"
    assert np.all(arable_eff <= arable * (1 + 1e-6)), "降水线只减不增"
    assert (pol["polity"] >= 0).all(), "原则己：每个节点都属于某个政体"
    elig = (cls == 0) | (cls == 1)
    assert (pol["state"][elig] >= 0).all() and (pol["state"][~elig] < 0).all()
    assert (pol["kind"][cls == 2] == 1).all(), "稀疏岛链 = 船团，不建国"
    caps = pol["capital"]
    assert (pol["state"][caps] == np.arange(caps.size)).all(), "都城必属本邦"
    assert np.allclose(pol["control"][caps], 1.0)
    fief = pol["fief"]
    seats = fief >= 0
    assert (pol["state"][fief[seats]] == pol["state"][seats]).all(), "采邑之主必与所辖之邑同邦"
    meta = json.loads((a / "s09_polity" / "polities.json").read_text(encoding="utf-8"))
    states = [x for x in meta["polities"] if x["kind"] == "state"]
    assert len(states) == caps.size
    annexed = [x for x in states if x["annexed_by"] >= 0]
    r = meta["reformer"]["polity"]
    assert all(x["annexed_by"] == r for x in annexed), "只有变法之国能兼并"
    assert (pol["realm"] >= 0).all()
