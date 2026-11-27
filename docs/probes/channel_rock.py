"""局部岩床试验的源数据组织与量测；水力、物料和侵蚀均由 C++ 计算。

从生成器根目录运行，使用专用 venv：
python docs/probes/channel_rock.py --run out/seed42 --out <目录> --capture 4398 6068
python docs/probes/channel_rock.py --out <同目录> --node 4398 --spacing 10 --years 10
源地形仍为 100 m；计算步距不代表新测量。所有材料/洪水参数是条件试验。
"""
from pathlib import Path
from collections import defaultdict
import argparse
import hashlib
import json
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from skyisle_gen import _core


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def capture(run, out, nodes):
    from skyisle_gen.cli import _ctx_from_run
    from skyisle_gen.island import generate
    from skyisle_gen.island.rivernet import rivers_doc
    ctx = _ctx_from_run(run)
    sets = ["island.surface.enabled=true", "island.hydro.capture_topographic_v1=false",
            "island.hydro.reach_geometry_v1=false", "engine.threads=4"]
    for node in nodes:
        d = out / str(node)
        d.mkdir(parents=True, exist_ok=True)
        g = generate(ctx, node, sets=sets, steps=4, write=False)
        names = ("height", "island_id", "bed_m", "w_ch_m", "d_ch_m", "floor_w_m",
                 "lith", "loose_m", "slide_m", "surface_bed_flux_m3_y", "strat_top", "skel_top")
        np.savez_compressed(d / "fields.npz", **{k: g[k] for k in names})
        write_json(d / "rivers.json", rivers_doc(g))
        write_json(d / "island.json", g["json"])
        write_json(d / "source.json", dict(config=g["island_config"], sets=sets,
                   strat_raw=g["strat_raw"], pyd_sha=kernel_sha()))


def kernel_sha():
    return hashlib.sha256(Path(_core.__file__).read_bytes()).hexdigest()


def main_river(net, island):
    cols = net["cols"]
    qi, li = cols.index("q_mean"), cols.index("level")
    seg = {s["id"]: s for s in net["segments"] if s["island"] == island}
    root = max((s for s in seg.values() if s["exit"] == "崖边" and s["pts"][-1][li] >= 1),
               key=lambda s: s["pts"][-1][qi])
    upstream = defaultdict(list)
    for s in seg.values():
        if s["down"] >= 0:
            upstream[s["down"], s["join"]].append((s["id"], len(s["pts"]) - 1))
    at, path, seen = (root["id"], len(root["pts"]) - 1), [], set()
    while at is not None:
        if at in seen:
            raise RuntimeError("cyclic source river")
        seen.add(at)
        i, k = at
        path.append(seg[i]["pts"][k])
        choices = upstream[i, k] + ([(i, k-1)] if k else [])
        at = max(choices, key=lambda v: seg[v[0]]["pts"][v[1]][qi]) if choices else None
    return np.array(path[::-1]), np.array(net["basins"][root["basin"]]["index"])


def continuous(x, y, threshold):
    best = run = 0.
    for k, dx in enumerate(np.diff(x)):
        a, b = y[k:k+2]
        if min(a, b) < 0 or max(a, b) <= threshold:
            run = 0.
        elif min(a, b) > threshold:
            run += dx
        elif a > threshold:
            run += dx*(a-threshold)/(a-b)
            best, run = max(best, run), 0.
        else:
            run = dx*(b-threshold)/(b-a)
        best = max(best, run)
    return best


def trial(args):
    d = args.out / str(args.node)
    f = dict(np.load(d / "fields.npz"))
    src = json.loads((d / "source.json").read_text(encoding="utf-8"))
    net = json.loads((d / "rivers.json").read_text(encoding="utf-8"))
    cfg, h = src["config"], src["config"]["hydro"]
    a, days = main_river(net, 1 if args.node == 6068 else 0)
    points = a[:, :2].astype(int)
    x = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points*100., axis=0), axis=1))]
    values = {k: v[tuple(points.T)].astype(float) for k, v in f.items()}
    q = a[:, net["cols"].index("q_mean")]
    valid = np.isfinite(values["bed_m"]) & (values["w_ch_m"] > 0) & (q > 0)
    valid &= a[:, net["cols"].index("level")] >= 1
    start = 1 + max(np.flatnonzero(~valid), default=-1)
    keep = np.r_[True, np.diff(x[start:]) > 0]
    x, points, q = [v[start:][keep] for v in (x, points, q)]
    values = {k: v[start:][keep] for k, v in values.items()}
    x -= x[0]
    li = values["lith"].astype(int)-1
    side = 1/np.tan(np.deg2rad(np.array(cfg["strat"]["talus_deg"])[li]))
    bed, bank = values["bed_m"], values["height"]
    rock = np.minimum(bed, bank-values["loose_m"])
    bottom = values["w_ch_m"] - 2*side*(bank-bed)
    if np.any(bottom < 0):
        raise RuntimeError("source bank width and supplied slope disagree")
    rows = np.column_stack([x, bed, rock, bottom, bank, side, q*h["bf_ratio_channel"],
                            np.array(h["reach_lith_grain_mm"])[li]/1000])
    first = _core.channel_profile(rows.tolist(), h["reach_manning_n"])["first"]
    rows, q, points = [v[first:] for v in (rows, q, points)]
    values = {k: v[first:] for k, v in values.items()}
    rows[:, 0] -= rows[0, 0]
    xx = np.r_[np.arange(0, rows[-1, 0], args.spacing), rows[-1, 0]]
    r = np.column_stack([xx, *[np.interp(xx, rows[:, 0], rows[:, k]) for k in range(1, 8)]])
    v = {k: np.interp(xx, rows[:, 0], val) for k, val in values.items()}
    materials = []
    homogeneous = []
    for k in range(len(xx)):
        island = int(round(v["island_id"][k]))
        info = _core.channel_rock_source(r[k, 2], r[k, 4], v["strat_top"][k],
                                         v["skel_top"][k], src["strat_raw"][island])
        lith = info["lith"]-1
        tensile = cfg["surface"]["tensile_mpa"][lith]*1e6
        if tensile <= 0:
            raise RuntimeError("source has unsupported pumice material")
        top = r[k, 3]+2*r[k, 5]*(r[k, 4]-r[k, 1])
        homogeneous.append(info["homogeneous_bank"])
        materials.append(dict(young_pa=5e10, tensile_pa=tensile,
                              wear_coefficient=args.wear_coefficient,
                              minimum_rock_z=info["minimum_rock_z"],
                              max_top_width=max(top, v["floor_w_m"][k]),
                              bank_coarse_fraction=h["reach_lith_coarse"][lith],
                              bank_loose_depth=v["loose_m"][k],
                              relax_banks=info["homogeneous_bank"]))
    supply_y = float(f["surface_bed_flux_m3_y"][tuple(points[0])])
    supply = supply_y/(h["reach_transport_days"]*86400)
    duration = args.years*h["reach_transport_days"]*86400
    t = time.perf_counter()
    if args.baseline:
        e = _core.evolve_channel(r.tolist(), h["reach_manning_n"], cfg["surface"]["porosity"],
                                 supply, duration, 86400.)
    else:
        e = _core.evolve_rock_channel(r.tolist(), h["reach_manning_n"], cfg["surface"]["porosity"],
                                      supply, duration, 86400., materials)
    b = r.copy()
    b[:, 1], b[:, 2], b[:, 3] = e.pop("bed"), e.pop("rock"), e.pop("width")
    if np.any(b[:, 2] < np.array([m["minimum_rock_z"] for m in materials])-1e-8):
        raise RuntimeError("rock crossed its supported layer")
    if np.any(b[:, 3]+2*b[:, 5]*(b[:, 4]-b[:, 1]) > np.array([m["max_top_width"] for m in materials])+1e-8):
        raise RuntimeError("bank crossed its source corridor")
    if not np.array_equal(b[[0, -1]], r[[0, -1]]):
        raise RuntimeError("external controls moved")
    e["wall_seconds"] = time.perf_counter()-t
    e.update(node=args.node, spacing_m=args.spacing, requested_years=args.years,
             source_length_m=float(xx[-1]), source_sediment_m3_y=supply_y,
             forming_flow_ratio=h["bf_ratio_channel"], transport_days=h["reach_transport_days"],
             source_start_rowcol=points[0].tolist(), source_end_rowcol=points[-1].tolist(),
             kernel_sha256=kernel_sha(), wear_coefficient=args.wear_coefficient,
             max_rock_cut_m=float(max(r[:, 2]-b[:, 2])), max_bed_cut_m=float(max(r[:, 1]-b[:, 1])),
             max_top_width_change_m=float(max(b[:, 3]+2*b[:, 5]*(b[:, 4]-b[:, 1])
                                             -r[:, 3]-2*r[:, 5]*(r[:, 4]-r[:, 1]))),
             heterogeneous_bank_sections=int(sum(not u for u in homogeneous)))
    if abs(e["residual_m3"]) > 1e-7*max(1., e["supply_m3"], e["abrasion_m3"], e["bank_eroded_m3"]):
        raise RuntimeError("solid budget mismatch")
    mean_q = np.interp(xx, rows[:, 0], q)
    b[:, 6] = mean_q*np.sort(days)[167]  # Actual day at P50 of the 336-day year.
    initial = r.copy()
    initial[:, 6] = b[:, 6]
    initial_depth = np.maximum(.01, _core.channel_profile(initial.tolist(), h["reach_manning_n"])["depth"])
    flow = _core.channel_flow(b.tolist(), h["reach_manning_n"],
                              (initial_depth*args.initial_scale).tolist(), 60000., 1e-7)
    depth, discharge = np.array(flow.pop("depth")), flow.pop("discharge")
    if abs(flow["residual_m3"]) > 1e-7*max(1., flow["inflow_m3"], flow["outflow_m3"]):
        raise RuntimeError("water budget mismatch")
    flow.update(depth_max_m=float(max(depth)), continuous_gt_3_m=continuous(xx, depth, 3),
                initial_scale=args.initial_scale)
    e["normal"] = flow
    stem = f"{'baseline' if args.baseline else 'rock'}-{args.spacing:g}m-{args.years:g}y-k{args.wear_coefficient:g}"
    if args.initial_scale != 1:
        stem += f"-init{args.initial_scale:g}"
    np.savez_compressed(d / (stem+".npz"), rows=b, initial_rows=r, depth=depth,
                        discharge=discharge, max_top_width=[m["max_top_width"] for m in materials],
                        minimum_rock_z=[m["minimum_rock_z"] for m in materials], homogeneous=homogeneous,
                        bank_loose_depth=[m["bank_loose_depth"] for m in materials])
    write_json(d / (stem+".json"), e)
    print(json.dumps(e, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    assert np.__version__ == "2.5.2"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", default="out/seed42")
    parser.add_argument("--capture", nargs="+", type=int)
    parser.add_argument("--node", type=int)
    parser.add_argument("--spacing", type=float, default=10.)
    parser.add_argument("--years", type=float, default=10.)
    parser.add_argument("--wear-coefficient", type=float, default=3.3e6)
    parser.add_argument("--initial-scale", type=float, default=1.)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    if args.capture:
        capture(args.run, args.out, args.capture)
    if args.node:
        trial(args)
