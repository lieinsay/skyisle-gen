"""按游戏历日生成当年天气，从相似来水条件下的真实午夜库存估算当日水情。"""
import json
from pathlib import Path

import numpy as np

from .water_replay import file_identity, restore, trajectory_key, validate_state


def reference_file(catalog, run, node, island):
    root = catalog.get("root")
    return Path(root)/"water-calendar"/run/str(node)/str(island)/"index.json" if root else None


def history_signature(response, start):
    # All windows end before the target day. One week and one local month expose
    # recent runoff and lingering recharge separately from yesterday's input.
    return np.array([np.mean(response[start-width:start]) for width in (1, 7, 28)])


def match_history(reference, wanted):
    values = np.asarray([row["response"] for row in reference], dtype=float)
    if not len(values) or values.shape != (len(reference),3) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("历日参考库存的前期来水记录无效")
    distances = np.linalg.norm(np.log1p(values)-np.log1p(wanted), axis=1)
    order = sorted(range(len(values)),key=lambda i:(distances[i],reference[i]["day"]))
    pair = order[:2]
    # Inverse-distance interpolation of the island total. Per-cell stocks
    # for the analogue map stay together in one physically observed state.
    alpha = distances[pair[0]]/sum(distances[pair]) if len(pair)==2 and distances[pair[0]]>0 else 0.
    volume = (1-alpha)*reference[pair[0]]["surface_m3"]+alpha*reference[pair[-1]]["surface_m3"]
    return reference[order[0]], bool(np.any((wanted < values.min(0)) | (wanted > values.max(0)))),float(volume)


def weather_year(ctx, node, cfg, rim, year):
    from .. import _core
    from ..island.engine import inputs, planet_obj
    table = _core.weather_year(inputs(ctx, node, {}), planet_obj(ctx), cfg, rim, year)["weather"]
    return np.asarray(table["precip_mm"]), np.asarray(table["temp_c"])


def weather_and_response(ctx, node, mesh, cfg, forcing, rim, year):
    # Only three independently seeded weather years; the oldest warms the
    # reduced snow and runoff model for signatures spanning New Year's Day.
    past, previous, current = [weather_year(ctx,node,cfg,rim,y) for y in (year-2,year-1,year)]
    n = len(forcing["reference_temp_c"])
    if any(len(v) != n for pair in (past, previous, current) for v in pair):
        raise ValueError("所选年天气与该岛历法不一致")
    if year == 0 and any(not np.array_equal(a, b) for a,b in (
            (current[0],forcing["rain_mm"][:n]),(current[1],forcing["temp_c"][:n]),
            (previous[0],forcing["antecedent_rain_mm"]),(previous[1],forcing["antecedent_temp_c"]))):
        raise ValueError("生成的当地天气与群包登记年份不符")
    combined = dict(forcing, rain_mm=np.concatenate((previous[0],current[0])).tolist(),
                    temp_c=np.concatenate((previous[1],current[1])).tolist(),
                    antecedent_rain_mm=past[0].tolist(), antecedent_temp_c=past[1].tolist())
    response = np.asarray(mesh.forming_daily_factors(combined,cfg))
    return dict(forcing,rain_mm=current[0].tolist(),temp_c=current[1].tolist(),
                antecedent_rain_mm=previous[0].tolist(),antecedent_temp_c=previous[1].tolist()), response


def analogue_result(index, response, n, day, fraction):
    signature = history_signature(response,n+day)
    signature += fraction*(history_signature(response,n+day+1)-signature)
    row, outside, volume = match_history(index["references"],signature)
    return dict(reference=dict(year=0,day=row["day"],seconds=0),estimated_surface_m3=volume,outside=outside)


def calendar_frame(spec, folder, mesh, cfg, forcing, max_step, cells, report):
    from .. import _core
    from .water_replay import _ARRAYS
    ctx, path, node, island, year, settings, mode = spec
    index = json.loads(path.read_bytes())
    key = trajectory_key(folder,node,island,settings,_core.__file__,0,0.)
    if index["source"] != key or index["version"] != 2:
        raise ValueError("历日参考库存与当前床面、逐日天气或内核不符")
    rim = json.loads((folder.parent/"world.json").read_bytes())["hydro"]["watershed_weather_rim_m"]
    day = forcing["moment_day"]
    dates, response = weather_and_response(ctx,node,mesh,cfg,forcing,rim,year)
    n = len(dates["reference_temp_c"])
    if mode == "analogue":
        return dict(index=index,response=response,year_days=n,day_seconds=forcing["day_seconds"]), ""
    signature = history_signature(response,n+day)
    row, outside, _ = match_history(index["references"],signature)
    ref = path.parent/f"day-{int(row['day'])}-{row['sha256']}.npz"
    if file_identity(ref) != row["sha256"]:
        raise ValueError("参考日的完整存水文件已变化，请重建历日参考库存")
    with np.load(ref,allow_pickle=False) as data:
        if int(data["day"]) != row["day"] or float(data["seconds"]) != 0.:
            raise ValueError("参考日没有午夜库存")
        state = {name:data[name] for name in (*_ARRAYS,"step")}
    validate_state(state,cells,forcing["finite_pipes"])
    water = restore(dates,state,day,0.)
    def progress(d, _, t):
        report(f"历日估算 · 从当天午夜推进到 {int(t)//3600:02d}:{int(t)%3600//60:02d}")
    progress(day,0,0.)
    result = mesh.water(water,cfg,[],max_step_seconds=max_step,progress=progress)
    label = f"当日估算 · 第 {year} 年当地天气，午夜库存参考第 0 年第 {row['day']} 天"
    if outside:
        label += " · 前期来水超出参考范围"
    return result,label
