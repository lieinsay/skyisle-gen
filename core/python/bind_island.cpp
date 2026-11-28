// 第三层（岛群生成器）的绑定：build_terrain / build_hydro 与岛形、剖面、势力范围等公共件。
// 输入：inp（本群标量 dict）、planet（行星层网格 dict）、cfg（{"num": {键: 数}, "vec": {键: [数]}}，前端把 [island] 段展平）。
// 输出：原始的双精度数与数组；island.json 的拼装（键序、round 位数）在前端 skyisle_gen/island/engine.py。
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "bind_util.hpp"
#include "skyisle/island/build.hpp"
#include "skyisle/island/channel_evolution.hpp"
#include "skyisle/island/lake_storage.hpp"
#include "skyisle/island/lakes.hpp"
#include "skyisle/island/watershed_season.hpp"
#include "skyisle/island/channel_shape.hpp"
#include "skyisle/island/watershed_geometry.hpp"
#include "skyisle/island/climate.hpp"
#include "skyisle/island/generate.hpp"
#include "skyisle/island/landforms.hpp"
#include "skyisle/island/resources.hpp"
#include "skyisle/island/settle.hpp"
#include "skyisle/island/layout.hpp"
#include "skyisle/island/terrain.hpp"
#include "skyisle/island/territory.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace skyisle;
using namespace skyisle::island;

namespace {

using ArrAny = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using ArrAnyI = nb::ndarray<const int32_t, nb::c_contig, nb::device::cpu>;

std::vector<ChannelSection> channel_sections(const std::vector<std::vector<double>>& rows) {
    std::vector<ChannelSection> sections;
    for (const auto& r : rows) {
        if (r.size() != 8) throw std::invalid_argument("channel: need eight source fields per section");
        sections.push_back({r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]});
    }
    return sections;
}

double dget(const nb::dict& d, const char* k) { return nb::cast<double>(d[k]); }
StratRec channel_layers(const nb::dict& d) {
    StratRec s; s.on=true;
    s.t_cap=dget(d,"t_cap"); s.t_sed=dget(d,"t_sed"); s.t_gab=dget(d,"t_gab");
    s.bed_lime=dget(d,"bed_lime"); s.bed_marl=dget(d,"bed_marl");
    s.bed_phase=dget(d,"bed_phase"); s.scale=dget(d,"scale");
    return s;
}
std::vector<RockSection> rock_sections(const nb::list& rows) {
    std::vector<RockSection> out;
    for(auto item:rows) {
        const auto d=nb::cast<nb::dict>(item);
        RockSection r;
        r.abrasion={dget(d,"young_pa"),dget(d,"tensile_pa"),dget(d,"wear_coefficient")};
        r.minimum_rock_z=dget(d,"minimum_rock_z"); r.max_top_width=dget(d,"max_top_width");
        r.bank_coarse_fraction=dget(d,"bank_coarse_fraction");
        if(d.contains("bank_loose_depth")) r.bank_loose_depth=dget(d,"bank_loose_depth");
        r.relax_banks=nb::cast<bool>(d["relax_banks"]);
        if(d.contains("joints")) {
            const auto b=nb::cast<nb::dict>(d["joints"]);
            auto& j=r.joints; j.geometry_known=true;
            j.length=dget(b,"length"); j.width=dget(b,"width"); j.height=dget(b,"height");
            j.protrusion=dget(b,"protrusion"); j.sidewall_shear_pa=dget(b,"sidewall_shear_pa");
            j.friction_deg=dget(b,"friction_deg"); j.available_depth=dget(b,"available_depth");
            j.clearance_seconds=dget(b,"clearance_seconds");
            j.downstream_free=nb::cast<bool>(b["downstream_free"]);
            j.export_verified=nb::cast<bool>(b["export_verified"]);
        }
        out.push_back(r);
    }
    return out;
}
nb::dict evolution_dict(const ChannelEvolution& r) {
    nb::dict out;
    std::vector<double> bed,width,rock;
    for(const auto& s:r.sections) {bed.push_back(s.bed); width.push_back(s.width); rock.push_back(s.rock);}
    out["bed"]=bed; out["width"]=width; out["rock"]=rock;
    out["status"]=r.status; out["steps"]=r.steps; out["elapsed_seconds"]=r.elapsed_seconds;
    out["supply_m3"]=r.supply_m3; out["export_m3"]=r.export_m3;
    out["abrasion_m3"]=r.abrasion_m3; out["plucked_m3"]=r.plucked_m3;
    out["bank_eroded_m3"]=r.bank_eroded_m3; out["fines_export_m3"]=r.fines_export_m3;
    out["bank_eroded_bulk_m3"]=r.bank_eroded_bulk_m3;
    out["missing_joints"]=r.missing_joints;
    out["stored_change_m3"]=r.stored_change_m3; out["residual_m3"]=r.residual_m3;
    return out;
}
std::vector<double> vget(const nb::dict& d, const char* k) {
    ArrAny a = nb::cast<ArrAny>(d[k]);
    return std::vector<double>(a.data(), a.data() + a.size());
}
std::vector<int32_t> iget(const nb::dict& d, const char* k) {
    ArrAnyI a = nb::cast<ArrAnyI>(d[k]);
    return std::vector<int32_t>(a.data(), a.data() + a.size());
}

}  // namespace

Config cfg_from(const nb::dict& d) {
    Config c;
    c.num = nb::cast<std::map<std::string, double>>(d["num"]);
    c.vec = nb::cast<std::map<std::string, std::vector<double>>>(d["vec"]);
    if (d.contains("str")) c.str = nb::cast<std::map<std::string, std::string>>(d["str"]);   // 行星层（P6c）有字符串键
    return c;
}

namespace {

NodeInputs inp_from(const nb::dict& d) {
    NodeInputs x;
    x.node = nb::cast<int64_t>(d["node"]);
    x.seed = nb::cast<uint64_t>(d["seed"]);
    x.lat = dget(d, "lat");
    x.lon = dget(d, "lon");
    x.area_km2 = dget(d, "area_km2");
    x.main_area_km2 = dget(d, "main_area_km2");
    x.height_m = dget(d, "height_m");
    x.age = dget(d, "age");
    x.layered = nb::cast<bool>(d["layered"]);
    x.keel_clearance_m = dget(d, "keel_clearance_m");
    x.area_median_km2 = dget(d, "area_median_km2");
    x.precip = dget(d, "precip");
    x.temp_sea = dget(d, "temp_sea");
    x.lapse_c_per_km = dget(d, "lapse_c_per_km");
    x.arable_frac = dget(d, "arable_frac");
    x.river_size = dget(d, "river_size");
    x.has_river = nb::cast<bool>(d["has_river"]);
    // P6b：气候与聚落用（旧调用方没给就用缺省）
    auto opt = [&](const char* k, double& dst) {
        if (d.contains(k)) dst = dget(d, k);
    };
    opt("temp", x.temp);
    opt("storm", x.storm);
    opt("window", x.window);
    opt("season_range", x.season_range);
    opt("season_range_sea", x.season_range_sea);
    opt("temp_winter", x.temp_winter);
    opt("temp_summer", x.temp_summer);
    opt("people_per_arable_km2", x.people_per_arable_km2);
    opt("precip_mm_ref", x.precip_mm_ref);
    if (d.contains("precip_share") && !d["precip_share"].is_none()) x.precip_share = nb::cast<std::vector<double>>(d["precip_share"]);
    if (d.contains("pop") && !d["pop"].is_none()) x.pop = dget(d, "pop");
    if (d.contains("capital") && !d["capital"].is_none()) {
        nb::dict cap = nb::cast<nb::dict>(d["capital"]);
        x.is_capital = true;
        x.state = nb::cast<int64_t>(cap["state"]);
        x.state_pop = dget(cap, "state_pop");
        x.reformer = nb::cast<bool>(cap["reformer"]);
    }
    // P7：⑥ 的邻边与本群是不是枢纽（market.node_routes / _core.node_routes 的形；没有 ⑥ 给 None）
    if (d.contains("routes") && !d["routes"].is_none()) {
        nb::dict r = nb::cast<nb::dict>(d["routes"]);
        x.hub = nb::cast<bool>(r["hub"]);
        for (nb::handle h : nb::cast<nb::list>(r["edges"])) {
            nb::dict e = nb::cast<nb::dict>(h);
            RouteEdge q;
            q.node = nb::cast<int64_t>(e["node"]);
            q.bearing = dget(e, "bearing");
            q.days = dget(e, "days");
            q.cost_out = dget(e, "cost_out");
            q.cost_in = dget(e, "cost_in");
            q.flow_out = dget(e, "flow_out");
            q.flow_in = dget(e, "flow_in");
            q.hub = nb::cast<bool>(e["hub"]);
            x.routes.push_back(q);
        }
    }
    return x;
}

LatLonGrid llg_from(const nb::dict& d) {
    LatLonGrid g;
    g.lat0 = dget(d, "lat0");
    g.dlat = dget(d, "dlat");
    g.lon0 = dget(d, "lon0");
    g.dlon = dget(d, "dlon");
    g.nlat = nb::cast<int>(d["nlat"]);
    g.nlon = nb::cast<int>(d["nlon"]);
    return g;
}

PlanetView planet_from(const nb::dict& d) {
    PlanetView p;
    p.radius_km = dget(d, "radius_km");
    p.year_s = dget(d, "year_s");
    if(d.contains("surface_radius_km"))p.surface_radius_km=dget(d,"surface_radius_km");
    if(d.contains("land_frac_cap"))p.land_frac_cap=dget(d,"land_frac_cap");
    if (d.contains("plates")) {
        nb::dict q = nb::cast<nb::dict>(d["plates"]);
        p.plate_grid = llg_from(q);
        p.plate_K = vget(q, "K");
        p.plate_btype = iget(q, "btype");
        p.plate_lats = vget(q, "lats");
        p.plate_lons = vget(q, "lons");
    }
    if (d.contains("islands")) {
        nb::dict q = nb::cast<nb::dict>(d["islands"]);
        p.isl_lat = vget(q, "lat");
        p.isl_lon = vget(q, "lon");
        p.isl_area = vget(q, "area");
    }
    if (d.contains("wind")) {
        nb::dict q = nb::cast<nb::dict>(d["wind"]);
        p.wind_grid = llg_from(q);
        p.wind_u = vget(q, "u");
        p.wind_v = vget(q, "v");
    }
    if (d.contains("climate")) {   // ④ 的气候网格、局部带界、行星常数与历法（5.4 四季）
        nb::dict q = nb::cast<nb::dict>(d["climate"]);
        p.cg_grid = llg_from(q);
        p.cg_precip = vget(q, "precip");
        p.cg_storm = vget(q, "storm");
        p.cg_window = vget(q, "window");
        if (q.contains("continentality") && !q["continentality"].is_none()) p.cg_cont = vget(q, "continentality");
        p.band_lons = vget(q, "band_lons");
        p.band_eq_n = vget(q, "band_eq_n");
        p.band_eq_s = vget(q, "band_eq_s");
        p.tilt_deg = dget(q, "tilt_deg");
        p.tau_land = dget(q, "tau_land");
        p.tau_ocean = dget(q, "tau_ocean");
        p.alt_cont = dget(q, "alt_cont");
        if (q.contains("season_shift") && !q["season_shift"].is_none()) p.season_shift = nb::cast<std::vector<double>>(q["season_shift"]);
        if (q.contains("band_shift_k")) p.band_shift_k = dget(q, "band_shift_k");
        nb::dict cal = nb::cast<nb::dict>(q["calendar"]);
        p.cal.seasons = nb::cast<int>(cal["seasons"]);
        p.cal.months_per_season = nb::cast<int>(cal["months_per_season"]);
        p.cal.days_per_month = dget(cal, "days_per_month");
        p.cal.days_per_season = dget(cal, "days_per_season");
        p.cal.year_days = dget(cal, "year_days");
        p.cal.offset = dget(cal, "day_offset_solstice_n");
    }
    return p;
}

// JSON 值 → Python 对象（dict / list / str / int / float / bool / None）
nb::object json_py(const Json& j) {
    switch (j.type()) {
        case Json::NUL: return nb::none();
        case Json::BOOL: return nb::bool_(j.as_bool());
        case Json::INT: return nb::int_(j.as_int());
        case Json::NUM: return nb::float_(j.as_num());
        case Json::STR: return nb::str(j.as_str().c_str());
        case Json::ARR: {
            nb::list l;
            for (const Json& x : j.items()) l.append(json_py(x));
            return l;
        }
        case Json::OBJ: {
            nb::dict d;
            for (const auto& kv : j.fields()) d[kv.first.c_str()] = json_py(kv.second);
            return d;
        }
    }
    return nb::none();
}

template <class T>
nb::ndarray<nb::numpy, T> vec_np(const std::vector<T>& v) {
    return to_np(std::vector<T>(v), {v.size()});
}

template <class T>
nb::ndarray<nb::numpy, float> f32_np(const Grid<T>& g) {
    std::vector<float> v(g.v.size());
    for (size_t k = 0; k < v.size(); ++k) v[k] = static_cast<float>(g.v[k]);
    return to_np(std::move(v), {static_cast<size_t>(g.H), static_cast<size_t>(g.W)});
}

nb::dict terrain_dict(Group& g) {
    nb::dict d;
    d["H"] = g.H;
    d["W"] = g.W;
    d["n"] = g.n;
    d["res_km"] = g.res_km;
    d["x0"] = g.x0;
    d["y0"] = g.y0;
    d["origin_x"] = g.origin_x;
    d["origin_y"] = g.origin_y;
    d["axis"] = g.axis;
    d["kernel"] = g.kernel;
    d["btype"] = g.btype;
    d["node_kind"] = age_name(g.node_kind);
    d["height"] = grid_np(GridD(g.height));
    d["island_id"] = grid_np(Grid<int16_t>(g.island_id));
    d["cliff"] = mask_np(Mask(g.cliff));
    d["rims"] = to_np(std::vector<double>(g.rims), {g.rims.size()});
    nb::list isl;
    for (const IslandRec& r : g.islands) {
        nb::dict e;
        e["id"] = r.id;
        e["area_cells"] = r.area_cells;
        e["area_target"] = r.area_target;
        e["cx"] = r.cx;
        e["cy"] = r.cy;
        e["surface"] = r.surface;
        e["relief_target"] = r.relief_target;
        e["rim"] = r.rim;
        e["peak"] = r.peak;
        e["keel"] = r.keel;
        e["float"] = r.fl;
        e["age"] = r.age;
        e["kind"] = age_name(r.kind);
        e["bbox"] = nb::make_tuple(r.r0, r.c0, r.m, r.m);
        // 多核嵌合（P4）：局部栅格 km 的原始数，前端（terrain.cores_json）加 gc 换成群坐标、四舍五入
        nb::list cl;
        for (const CoreRec& q : r.cores) {
            nb::dict x;
            x["seed"] = nb::make_tuple(q.seed_x, q.seed_y);
            x["strength"] = q.strength;
            x["cells"] = q.cells;
            x["peak"] = q.peak;
            x["load"] = q.load;
            x["load_xy"] = nb::make_tuple(q.load_x, q.load_y);
            x["mean_above"] = q.mean_above;
            cl.append(x);
        }
        e["cores"] = cl;
        e["gc"] = nb::make_tuple(r.gcx, r.gcy);
        if (r.strat.on) {   // B2 岩层（拟合前的米；scale 换成最终高程）
            nb::dict st;
            st["t_cap"] = r.strat.t_cap;
            st["t_sed"] = r.strat.t_sed;
            st["t_gab"] = r.strat.t_gab;
            st["bed_lime"] = r.strat.bed_lime;
            st["bed_marl"] = r.strat.bed_marl;
            st["bed_phase"] = r.strat.bed_phase;
            st["exhume"] = r.strat.exhume;
            st["scale"] = r.strat.scale;
            e["strat"] = st;
        }
        isl.append(e);
    }
    d["islands"] = isl;
    if (!g.coast_dist.v.empty()) d["coast_dist_m"] = f32_np(g.coast_dist);
    // B2 层面（地形与水系分两次调时，build_hydro 的 state 原样带回去：谷坡角、lith 都读它）
    if (!g.strat_top.v.empty()) {
        d["strat_top"] = grid_np(GridD(g.strat_top));
        d["skel_top"] = grid_np(GridD(g.skel_top));
    }
    if (!g.loose0.v.empty()) d["loose0_m"] = grid_np(GridD(g.loose0));   // 近期地表过程窗口的初始松散层（分两次调时交回 build_hydro）
    nb::list lfl;
    for (size_t q = 0; q < g.landforms.size(); ++q) lfl.append(json_py(landform_json(g, g.landforms[q], static_cast<int>(q))));
    d["landforms"] = lfl;
    nb::list lk;
    for (const Link& e : g.links) {
        nb::dict x;
        x["a"] = e.a;
        x["b"] = e.b;
        x["gap"] = e.gap;
        x["dh"] = e.dh;
        x["fallback"] = e.fallback;
        lk.append(x);
    }
    d["links"] = lk;
    nb::list mp;
    for (MaskPos& m : g.masks_pos) mp.append(nb::make_tuple(mask_np(Mask(m.mask)), m.r0, m.c0));
    d["masks_pos"] = mp;
    nb::dict t;
    const TerritoryRec& T = g.territory;
    t["neighbours"] = T.neighbours;
    t["gap_km"] = T.gap_km;
    t["constrained"] = T.constrained;
    t["off_x"] = T.off_x;
    t["off_y"] = T.off_y;
    t["turn_deg"] = T.turn_deg;
    t["stretch"] = T.stretch;
    t["before"] = T.before;
    t["after"] = T.after;
    t["has_violation"] = T.has_violation;
    t["violation"] = T.violation;
    d["territory"] = t;
    d["seconds"] = nb::make_tuple(g.sec_layout, g.sec_paste, g.sec_total);
    return d;
}

nb::dict hydro_dict(Group& g) {
    nb::dict d;
    d["height"] = grid_np(GridD(g.height));
    d["filled"] = grid_np(GridD(g.filled));
    d["route_h"] = grid_np(GridD(g.route_h));
    d["flowacc_km2"] = f32_np(g.acc_km2);
    d["river"] = grid_np(Grid<uint8_t>(g.river));
    d["stream"] = grid_np(Grid<uint8_t>(g.stream));
    d["lake"] = mask_np(Mask(g.lake));
    d["floodplain"] = mask_np(Mask(g.floodplain));
    d["landcover"] = grid_np(Grid<uint8_t>(g.landcover));
    d["arable"] = grid_np(Grid<uint8_t>(g.arable));
    if (!g.cultivable.v.empty()) d["cultivable"] = grid_np(Grid<uint8_t>(g.cultivable));
    d["w_ch_m"] = f32_np(g.width_m);        // 河道（**平岸**）宽 / 深：年均口径 × (bf_ratio_channel)^站内指数（river.cpp；四点五十一）
    d["d_ch_m"] = f32_np(g.depth_m);        // 逐点、按真实平岸流量的宽深在 rivers.json 的 segments（w_bf_m / d_bf_m），年均水面宽是 w_mean_m
    d["cut_m"] = f32_np(g.cut_m);
    if (!g.loose.v.empty()) d["loose_m"] = f32_np(g.loose);   // 近期地表过程窗口之后的松散层厚（surface.hpp）
    if (!g.surface_bed_flux.v.empty()) d["surface_bed_flux_m3_y"] = grid_np(GridD(g.surface_bed_flux));
    if(!g.surface_fluvial_cut.v.empty()) {
        d["surface_fluvial_cut_m"]=grid_np(GridD(g.surface_fluvial_cut));
        d["surface_ground_m"]=grid_np(GridD(g.surface_ground));
        d["surface_loose_m"]=grid_np(GridD(g.surface_loose));
    }
    if (!g.slide_dep.v.empty()) d["slide_m"] = f32_np(g.slide_dep);   // 其中崩塌堆积的厚度
    if (!g.karst.v.empty()) d["karst"] = grid_np(Grid<uint8_t>(g.karst));   // 岩溶：1 落水（干）/ 2 泉口 / 3 岩溶洼地
    if (!g.karst_out.v.empty()) d["karst_out"] = grid_np(GridD(g.karst_out));   // 岩溶：崖壁出泉离岛的年径流（mm·km²）
    if (!g.sed_source.v.empty()) {
        d["sed_source_kg_y"] = grid_np(GridD(g.sed_source));
        d["sed_flux_kg_y"] = grid_np(GridD(g.sed_flux));
        d["sed_deposit_kg_y"] = grid_np(GridD(g.sed_deposit));
        d["sed_grain_m"] = f32_np(g.sed_grain);
    }
    d["slope_deg"] = f32_np(g.slope);
    d["rain_mm"] = f32_np(g.rain);
    d["runoff_mm"] = f32_np(g.runoff);
    d["pet_mm"] = grid_np(GridD(g.pet));
    if(g.annual_lakes) {
        nb::list basins;
        for(const auto& l:g.annual_lakes->lakes) {
            nb::dict b;
            b["id"]=l.id;b["island"]=l.island;b["down"]=l.down;b["cells"]=l.cells;
            b["spill_z"]=l.spill_z;b["bottom_z"]=l.bottom_z;
            b["level_z"]=l.level_z;b["volume_m3"]=l.volume_m3;
            b["area_m2"]=l.area_m2;b["catchment_km2"]=l.catchment_km2;
            b["q_catch_m3_y"]=l.q_catch;b["q_up_m3_y"]=l.q_up;
            b["q_out_m3_y"]=l.q_out;b["channel_cells"]=l.channel_cells;
            b["q_shore_m3_y"]=l.q_shore;b["p_lake_m3_y"]=l.p_lake;
            b["e_lake_m3_y"]=l.e_lake;b["volume_full_m3"]=l.volume_full_m3;
            std::vector<double> floor;
            for(int32_t q:l.cells) floor.push_back(g.height.v[q]);
            b["floor_z"]=floor;basins.append(b);
        }
        d["storage_basins"]=basins;
    }
    d["runoff_ratio"] = g.runoff_ratio;
    if (g.annual_lakes) d["lake_runoff_adjustment_m3_yr"] = g.lake_runoff_adjustment_m3_yr;
    if (!g.lith.v.empty() && !g.strat_top.v.empty()) d["lith"] = grid_np(Grid<uint8_t>(g.lith));
    // C1 / C2：河床、谷底宽、限制度、记成水的河道格
    if (!g.bed_m.v.empty()) {
        d["bed_m"] = f32_np(g.bed_m);
        d["floor_w_m"] = f32_np(g.floor_w);
        d["confine"] = grid_np(Grid<uint8_t>(g.confine));
    }
    if (!g.river_water.v.empty()) d["river_water"] = mask_np(Mask(g.river_water));
    if (!g.recharge.v.empty()) {
        d["bfi"] = f32_np(g.bfi);
        d["recharge_mm"] = f32_np(g.recharge);
        d["recharge_acc"] = grid_np(GridD(g.recharge_acc));
        if (!g.wt.v.empty()) d["wt"] = f32_np(g.wt);          // B：水位面（潜水面，m，零点口径；虚空 NaN）
        if (!g.wt_outlet.v.empty()) d["wt_outlet"] = mask_np(Mask(g.wt_outlet));   // 水位面上流向的出口（IS-water 的补水口）
        nb::list sl;
        for (const SpringSeg& s : g.springline) {
            nb::dict e;
            e["island"] = s.island;
            e["cell"] = nb::make_tuple(s.ci, s.cj);
            e["q_ls"] = s.q_ls;
            e["height_m"] = s.height_m;
            e["length_km"] = s.length_km;
            e["aquifer_m"] = s.aquifer_m;                    // 段内含水层厚度均值（水位 − 骨架顶面，m）
            e["kind"] = s.kind;                              // 0 弥散渗出 / 1 泉 / 2 崖瀑（A 判据）
            e["fall"] = s.fall;
            sl.append(e);
        }
        d["springline"] = sl;
    }
    d["year_s"] = g.year_s;
    d["runoff_acc"] = grid_np(GridD(g.runoff_acc));
    d["recv_i"] = grid_np(GridI(g.recv_i));
    d["recv_j"] = grid_np(GridI(g.recv_j));
    d["P_mm"] = g.P_mm;
    d["river_thr"] = g.river_thr;
    d["dz"] = g.dz;
    d["wind"] = nb::make_tuple(g.wind_u, g.wind_v);
    d["n_falls"] = g.n_falls;
    d["max_cut"] = g.max_cut;
    d["seconds"] = g.sec_hydro;
    nb::list isl;
    for (const IslandRec& r : g.islands) {
        if (!r.hydro) {
            isl.append(nb::none());
            continue;
        }
        nb::dict e;
        e["n_lakes"] = r.n_lakes;
        e["lake_cells"] = r.lake_cells;
        e["max_flowacc"] = r.max_flowacc;
        e["has_perennial"] = r.has_perennial;
        e["has_stream"] = r.has_stream;
        e["cap_ran"] = r.cap_ran;
        e["captures"] = r.captures;
        if (r.surf.on) {
            const SurfaceLedger& s = r.surf;
            nb::dict f;
            f["window_yr"] = s.window_yr;
            f["steps"] = s.steps;
            f["rock_fluvial_m3"] = s.rock_fluvial;
            f["rock_weather_m3"] = s.rock_weather;
            f["rock_slide_m3"] = s.rock_slide;
            f["dissolved_m3"] = s.dissolved;
            f["fines_out_m3"] = s.fines_out;
            f["bed_out_m3"] = s.bed_out;
            f["store0_m3"] = s.store0;
            f["store1_m3"] = s.store1;
            f["lake_trap_m3"] = s.lake_trap;
            f["pumice_cells"] = s.pumice_cells;
            f["slides"] = s.slides;
            f["dams"] = s.dams;
            f["dams_breached"] = s.dams_breached;
            f["init_cut_m3"] = s.init_cut;
            f["init_cut_cells"] = s.init_cut_cells;
            f["closed_basins"] = s.closed_basins;
            f["max_gs_dz_m"] = s.max_gs_dz_m;
            f["gs_passes"] = s.gs_passes;
            f["gs_retries"] = s.gs_retries;
            f["min_dt_yr"] = s.min_dt_yr;
            f["karst_cells"] = s.karst_cells;
            f["karst_springs"] = s.karst_springs;
            f["karst_sunk_m3_yr"] = s.karst_sunk;
            f["karst_cliff_m3_yr"] = s.karst_cliff;
            e["surface"] = f;
        }
        isl.append(e);
    }
    d["islands"] = isl;
    nb::list rv;
    for (const RiverRec& r : g.rivers) {
        nb::dict e;
        e["mouth"] = nb::make_tuple(r.mouth_r, r.mouth_c);
        e["basin_km2"] = r.basin_km2;
        e["length_km"] = r.length_km;
        e["discharge"] = r.discharge;
        e["width"] = r.width;
        e["depth"] = r.depth;
        e["level"] = r.level;
        e["waterfall"] = r.waterfall;
        e["incision"] = r.incision;
        rv.append(e);
    }
    d["rivers"] = rv;
    nb::dict b;
    b["present"] = g.basins.present;
    b["total_km2"] = g.basins.total_km2;
    b["thr_km2"] = g.basins.thr_km2;
    nb::list bm;
    for (const auto& m : g.basins.mouths) bm.append(nb::make_tuple(static_cast<int>(m[0]), static_cast<int>(m[1]), m[2]));
    b["mouths"] = bm;
    d["basins"] = b;
    nb::list ln;
    for (const RiverLine& L : g.lines) {
        std::vector<double> pts(L.pts.size() * 5);
        for (size_t q = 0; q < L.pts.size(); ++q) {
            pts[5 * q] = L.pts[q].r;
            pts[5 * q + 1] = L.pts[q].c;
            pts[5 * q + 2] = L.pts[q].w;
            pts[5 * q + 3] = L.pts[q].lvl;
            pts[5 * q + 4] = L.pts[q].acc;
        }
        ln.append(nb::make_tuple(L.island, to_np(std::move(pts), {L.pts.size(), static_cast<size_t>(5)})));
    }
    d["lines"] = ln;
    return d;
}

nb::dict resources_dict(Group& g) {
    nb::dict d;
    const size_t H = g.H, W = g.W;
    if (!g.rockwall_m.v.empty()) {   // B3 崖层
        d["rockwall_m"] = f32_np(g.rockwall_m);
        d["rockwall_dir"] = grid_np(Grid<uint8_t>(g.rockwall_dir));
    }
    nb::list lfl;
    for (size_t q = 0; q < g.landforms.size(); ++q) lfl.append(json_py(landform_json(g, g.landforms[q], static_cast<int>(q))));
    d["landforms"] = lfl;
    d["terrain_zone"] = grid_np(Grid<uint8_t>(g.zone));
    d["patch_id"] = grid_np(GridI(g.patch_id));
    d["resource"] = grid_np(Grid<uint8_t>(g.resource));
    std::vector<uint8_t> rf(static_cast<size_t>(FK_COUNT) * H * W);
    for (int f = 0; f < FK_COUNT; ++f) std::copy(g.res_field[f].v.begin(), g.res_field[f].v.end(), rf.begin() + static_cast<size_t>(f) * H * W);
    d["res_field"] = to_np(std::move(rf), {static_cast<size_t>(FK_COUNT), H, W});
    nb::list occ_lab;
    for (int f = 0; f < FK_COUNT; ++f) occ_lab.append(grid_np(GridI(g.occ_lab[f])));
    d["occ_lab"] = occ_lab;
    nb::list deps, occs, works, cells;
    for (const Deposit& x : g.res.deposits) deps.append(json_py(deposit_json(x)));
    for (const Occurrence& x : g.res.occ) {
        occs.append(json_py(occurrence_json(x)));
        cells.append(vec_np(x.cells));
    }
    for (const Working& x : g.res.works) works.append(json_py(working_json(x)));
    d["deposits"] = deps;
    d["occurrences"] = occs;
    d["workings"] = works;
    d["occ_cells"] = cells;
    d["geo_ore"] = g.res.geo_ore;
    d["fs_rate"] = g.res.fs_rate;
    d["kernel"] = g.res.kernel_j;
    d["r_cells"] = g.res.r_cells;
    nb::list thr;
    for (double t : g.res.thr) thr.append(t);
    d["thr"] = thr;
    d["seconds"] = g.sec_resources;
    return d;
}

nb::dict daily_dict(const Daily& D) {
    nb::dict d;
    d["day"] = vec_np(D.day);
    d["temp_c"] = vec_np(D.temp_c);
    d["season"] = vec_np(D.season);
    d["precip_rel"] = vec_np(D.precip_rel);
    d["precip_mm"] = vec_np(D.precip_mm);
    d["storm"] = vec_np(D.storm);
    d["window"] = vec_np(D.window);
    d["wind_u"] = vec_np(D.wind_u);
    d["wind_v"] = vec_np(D.wind_v);
    return d;
}

// C3 河的数据：逐点按列（numpy），段 / 瀑布 / 流域是 dict 的 list（前端 decode 与写 rivers.json）
nb::dict rivernet_dict(const RiverNet& R) {
    nb::dict d;
    d["cell"] = vec_np(R.cell);
    d["level"] = vec_np(R.level);
    d["d50c"] = vec_np(R.d50c);
    d["planform"] = vec_np(R.planform);
    d["confine"] = vec_np(R.confine);
    d["acc"] = vec_np(R.acc);
    d["q_mean"] = vec_np(R.q_mean);
    d["q_bf"] = vec_np(R.q_bf);
    d["w"] = vec_np(R.w);              // 平岸宽（同上式，代平岸流量 q_bf）
    d["d"] = vec_np(R.d);
    d["w_mean"] = vec_np(R.w_mean);    // 年均流量下的水面宽 / 深（栅格 terrain.npz 的 w_ch_m 是河道 = 平岸口径）
    d["d_mean"] = vec_np(R.d_mean);
    d["surf"] = vec_np(R.surf);
    d["bed"] = vec_np(R.bed);
    d["slope"] = vec_np(R.slope);
    d["d50_mm"] = vec_np(R.d50_mm);
    d["ssc"] = vec_np(R.ssc);
    d["fp_l"] = vec_np(R.fp_l);
    d["fp_r"] = vec_np(R.fp_r);
    nb::list segs, falls, basins;
    for (const RiverNet::Seg& s : R.segs) {
        nb::dict e;
        e["island"] = s.island;
        e["down"] = s.down;
        e["join"] = s.join;
        e["start"] = s.start;
        e["n"] = s.n;
        e["basin"] = s.basin;
        e["level"] = s.level;
        e["exit"] = static_cast<int>(s.exit);
        e["length_km"] = s.length_km;
        segs.append(e);
    }
    for (const RiverNet::Fall& f : R.falls) {
        nb::dict e;
        e["seg"] = f.seg;
        e["idx"] = f.idx;
        e["cell"] = nb::make_tuple(f.ci, f.cj);
        e["level"] = f.level;
        e["kind"] = static_cast<int>(f.kind);
        e["drop_m"] = f.drop_m;
        e["length_m"] = f.length_m;
        e["q_mean"] = f.q_mean;
        falls.append(e);
    }
    for (const RiverNet::Basin& b : R.basins) {
        nb::dict e;
        e["seg"] = b.seg;
        e["island"] = b.island;
        e["mouth"] = nb::make_tuple(b.ci, b.cj);
        e["area_km2"] = b.area_km2;
        e["q_mean"] = b.q_mean;
        e["bfi"] = b.bfi;
        e["recession_days"] = b.recession_days;
        e["quick_days"] = b.quick_days;
        e["snow_frac"] = b.snow_frac;
        e["cond_frac"] = b.cond_frac;
        e["bf_ratio"] = b.bf_ratio;
        e["index"] = vec_np(b.index);
        basins.append(e);
    }
    d["segs"] = segs;
    d["falls"] = falls;
    d["basins"] = basins;
    return d;
}

nb::dict weather_dict(const WeatherYear& Y, const std::vector<SeasonParams>& P) {
    nb::dict d;
    d["day"] = vec_np(Y.day);
    d["season"] = vec_np(Y.season);
    d["month"] = vec_np(Y.month);
    d["day_of_month"] = vec_np(Y.day_of_month);
    d["type"] = vec_np(Y.type);
    d["precip_mm"] = vec_np(Y.precip_mm);
    d["temp_c"] = vec_np(Y.temp_c);
    d["wind_from_deg"] = vec_np(Y.wind_from_deg);
    d["wind_ms"] = vec_np(Y.wind_ms);
    d["sailable"] = bool_np(std::vector<uint8_t>(Y.sailable), {Y.sailable.size()});
    d["storm_event"] = vec_np(Y.storm_event);
    d["wet"] = bool_np(std::vector<uint8_t>(Y.wet), {Y.wet.size()});
    d["temp_rim_c"] = vec_np(Y.temp_rim_c);
    d["snow"] = bool_np(std::vector<uint8_t>(Y.snow), {Y.snow.size()});
    nb::list pl;
    for (const SeasonParams& p : P) {
        nb::dict e;
        e["f_wet"] = p.f_wet;
        e["f_rain_days"] = p.f_rain_days;
        e["p_ww"] = p.p_ww;
        e["p_dw"] = p.p_dw;
        e["mean_wet_mm"] = p.mean_wet_mm;
        e["storm_frac"] = p.storm_frac;
        e["p_calm"] = p.p_calm;
        e["wind_u"] = p.wind_u;
        e["wind_v"] = p.wind_v;
        e["speed"] = p.speed;
        pl.append(e);
    }
    d["params"] = pl;
    return d;
}

nb::dict lod_dict(LodBlock&& B) {
    nb::dict d;
    const size_t H = B.H, W = B.W;
    d["land"] = to_np(std::move(B.land), {H, W});
    d["height"] = to_np(std::move(B.height), {H, W});
    d["peak"] = to_np(std::move(B.peak), {H, W});
    d["island"] = to_np(std::move(B.island), {H, W});
    d["landcover"] = to_np(std::move(B.landcover), {H, W});
    d["water"] = to_np(std::move(B.water), {H, W});
    return d;
}

using ArrU2 = nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

// planet / cfg 参数：make_planet / make_config 转好的对象直接用，dict 就当场转
const PlanetView& pv_of(nb::handle h, PlanetView& tmp) {
    if (nb::isinstance<PlanetView>(h)) return nb::cast<const PlanetView&>(h);
    tmp = planet_from(nb::cast<nb::dict>(h));
    return tmp;
}
}  // namespace

const Config& cfg_of(nb::handle h, Config& tmp) {
    if (nb::isinstance<Config>(h)) return nb::cast<const Config&>(h);
    tmp = cfg_from(nb::cast<nb::dict>(h));
    return tmp;
}

void bind_island(nb::module_& m) {
    m.def("source_grid_samples", [](ArrD2 input,ArrS2 ids,const std::vector<double>& rows,
            const std::vector<double>& cols,const std::vector<int>& islands,bool triangles,bool quantize) {
        if(rows.size()!=cols.size() || rows.size()!=islands.size()) throw std::invalid_argument("source samples: query sizes differ");
        auto h=grid_from(input);Grid<int16_t> land(int(ids.shape(0)),int(ids.shape(1)));
        std::copy(ids.data(),ids.data()+ids.size(),land.v.begin());std::vector<double> values(rows.size());
        {nb::gil_scoped_release release;for(size_t k=0;k<rows.size();++k) values[k]=sample_source_grid(h,land,rows[k],cols[k],islands[k],triangles,quantize);}
        return values;
    });
    m.def("watershed_geometry_faces",[](ArrD2 background,ArrS2 ids,double x0,double z0,double res,
            nb::list rows,const std::vector<std::array<int32_t,2>>& edges,const std::vector<double>& stages) {
        auto h=grid_from(background);Grid<int16_t> land(int(ids.shape(0)),int(ids.shape(1)));
        std::copy(ids.data(),ids.data()+ids.size(),land.v.begin());std::vector<SourceShape> sections;
        for(auto row:rows) {
            const auto d=nb::cast<nb::dict>(row);SourceShape s;s.cell=nb::cast<int32_t>(d["cell"]);
            s.center_x=dget(d,"cx");s.center_z=dget(d,"cz");s.normal_x=dget(d,"nx");s.normal_z=dget(d,"nz");
            s.x=nb::cast<std::vector<double>>(d["x"]);s.bed=nb::cast<std::vector<double>>(d["bed"]);
            s.background=nb::cast<std::vector<double>>(d["background"]);sections.push_back(std::move(s));
        }
        std::vector<WaterBedFace> faces;
        {nb::gil_scoped_release release;faces=watershed_strip_faces(h,land,x0,z0,res,sections,edges,stages);}
        std::vector<double> raw;for(const auto& f:faces) {raw.insert(raw.end(),{double(f.island),double(f.kind)});for(const auto&v:f.v)raw.insert(raw.end(),{v.x,v.z,v.bed,v.stage});}
        return to_np(std::move(raw),{faces.size(),14});
    });
    m.def("watershed_geometry_probe",[](ArrD2 background,ArrS2 ids,double x0,double z0,double res,ArrD2 raw,
            ArrD2 queries) {
        if(raw.shape(1)!=14 || queries.shape(1)!=3)throw std::invalid_argument("watershed probe: invalid face/query columns");
        WatershedGeometry g;g.background=grid_from(background);g.islands=Grid<int16_t>(int(ids.shape(0)),int(ids.shape(1)));
        std::copy(ids.data(),ids.data()+ids.size(),g.islands.v.begin());g.x0=x0;g.z0=z0;g.res=res;
        for(size_t k=0;k<raw.shape(0);++k) {
            const auto*p=raw.data()+k*14;WaterBedFace f;f.island=int(p[0]);f.kind=int(p[1]);
            for(int j=0;j<3;++j)f.v[j]={p[2+j*4],p[3+j*4],p[4+j*4],p[5+j*4]};g.faces.push_back(f);
        }
        std::vector<double> out;
        {nb::gil_scoped_release release;g.index();for(size_t k=0;k<queries.shape(0);++k) {
            const auto*p=queries.data()+k*3;out.push_back(g.ground(p[0],p[1],int(p[2])));out.push_back(g.stage(p[0],p[1],int(p[2])));
        }}
        return to_np(std::move(out),{queries.shape(0),2});
    });
    m.def("watershed_protect_lakes",[](ArrD2 raw) {
        if(raw.shape(1)!=14)throw std::invalid_argument("watershed lakes: invalid face columns");
        std::vector<WaterBedFace> faces;
        for(size_t k=0;k<raw.shape(0);++k) {
            const auto*p=raw.data()+k*14;WaterBedFace f;f.island=int(p[0]);f.kind=int(p[1]);
            for(int j=0;j<3;++j)f.v[j]={p[2+j*4],p[3+j*4],p[4+j*4],p[5+j*4]};faces.push_back(f);
        }
        {nb::gil_scoped_release release;faces=protect_lake_geometry(faces);}
        std::vector<double> values;for(const auto&f:faces) {values.insert(values.end(),{double(f.island),double(f.kind)});for(const auto&v:f.v)values.insert(values.end(),{v.x,v.z,v.bed,v.stage});}
        return to_np(std::move(values),{faces.size(),14});
    });
    m.def("watershed_wet_faces",[](ArrD2 raw) {
        if(raw.shape(1)!=14)throw std::invalid_argument("watershed wet faces: invalid columns");
        std::vector<WaterBedFace> faces;
        for(size_t k=0;k<raw.shape(0);++k) {
            const auto*p=raw.data()+k*14;WaterBedFace f;f.island=int(p[0]);f.kind=int(p[1]);
            for(int j=0;j<3;++j)f.v[j]={p[2+j*4],p[3+j*4],p[4+j*4],p[5+j*4]};faces.push_back(f);
        }
        {nb::gil_scoped_release release;faces=wet_faces(faces);}
        std::vector<double> values;for(const auto&f:faces) {values.insert(values.end(),{double(f.island),double(f.kind)});for(const auto&v:f.v)values.insert(values.end(),{v.x,v.z,v.bed,v.stage});}
        return to_np(std::move(values),{faces.size(),14});
    });
    m.def("channel_shapes_from_source", [](nb::dict fields,const std::vector<int32_t>& cells,
            ArrD2 flow,const std::vector<double>& slopes,nb::handle config,nb::dict origin,int iterations,int points) {
        Group g;ArrAnyC shape=nb::cast<ArrAnyC>(fields["height"]);
        if(shape.ndim()!=2 || flow.shape(0)!=cells.size()) throw std::invalid_argument("source shapes: invalid matrix shape");
        g.H=int(shape.shape(0));g.W=int(shape.shape(1));
        auto grid=[&](const char* key) {GridD v(g.H,g.W);v.v=dv(fields,key);return v;};
        g.height=grid("height");g.surface_ground=grid("surface_ground_m");g.surface_loose=grid("surface_loose_m");
        g.surface_fluvial_cut=grid("surface_fluvial_cut_m");g.skel_top=grid("skel_top");g.acc_km2=grid("flowacc_km2");
        g.island_id=Grid<int16_t>(g.H,g.W);g.island_id.v=anyvec<int16_t>(fields["island_id"]);
        g.recv_i=GridI(g.H,g.W);g.recv_j=GridI(g.H,g.W);
        g.recv_i.v=anyvec<int32_t>(fields["recv_i"]);g.recv_j.v=anyvec<int32_t>(fields["recv_j"]);
        g.res_km=dget(origin,"res_m")/1000;g.x0=dget(origin,"x0_km");g.y0=dget(origin,"y0_km");
        std::vector<double> values(flow.data(),flow.data()+flow.size());Config temp;
        const auto& cfg=cfg_of(config,temp);std::vector<SourceShape> sections;
        {nb::gil_scoped_release release;sections=channel_shapes_from_source(g,cells,values,flow.shape(1),slopes,cfg,iterations,points);}
        std::vector<double> xx,bed,rock,background,position,budget,errors;nb::list status;
        for(const auto& s:sections) {
            xx.insert(xx.end(),s.x.begin(),s.x.end());bed.insert(bed.end(),s.bed.begin(),s.bed.end());
            rock.insert(rock.end(),s.rock.begin(),s.rock.end());background.insert(background.end(),s.background.begin(),s.background.end());
            position.insert(position.end(),{s.center_x,s.center_z,s.normal_x,s.normal_z});
            budget.insert(budget.end(),{s.source_ground_m,s.source_cut_m,s.source_loose_m,s.background_mean_m});
            errors.insert(errors.end(),{s.rock_area_residual_m2,s.ground_area_residual_m2,s.max_slope_excess,double(s.boundary_samples)});
            status.append(s.status);
        }
        nb::dict out;const size_t count=sections.size();
        out["x"]=to_np(std::move(xx),{count,size_t(points)});out["bed"]=to_np(std::move(bed),{count,size_t(points)});
        out["rock"]=to_np(std::move(rock),{count,size_t(points)});out["background"]=to_np(std::move(background),{count,size_t(points)});
        out["position"]=to_np(std::move(position),{count,4});out["budget"]=to_np(std::move(budget),{count,4});
        out["errors"]=to_np(std::move(errors),{count,4});out["status"]=status;return out;
    });
    m.def("channel_shape_budget", [](nb::dict p,const std::vector<double>& discharge,int iterations,int points) {
        const auto background=p.contains("background") ? nb::cast<std::vector<double>>(p["background"]) : std::vector<double>{};
        const double ground=dget(p,"ground"),cut=dget(p,"fluvial_cut"),loose=dget(p,"loose"),width=dget(p,"width");
        const double floor=dget(p,"rock_floor"),slope=dget(p,"slope"),rough=dget(p,"manning");
        const double cohesion=dget(p,"cohesion_pa"),friction=dget(p,"friction_deg"),density=dget(p,"rock_density");
        BudgetSection r;
        {nb::gil_scoped_release release;r=channel_shape_budget(ground,cut,loose,width,floor,discharge,slope,rough,
            cohesion,friction,density,iterations,points,background);}
        nb::dict out;out["x"]=r.x;out["bed"]=r.bed;out["rock"]=r.rock;out["status"]=r.status;
        out["rock_area_residual_m2"]=r.rock_area_residual_m2;
        out["ground_area_residual_m2"]=r.ground_area_residual_m2;out["max_slope_excess"]=r.max_slope_excess;return out;
    });
    auto read_sections=[](nb::list rows){
        std::vector<ShapeSection> sections;
        for(auto item:rows) {
            const auto d=nb::cast<nb::dict>(item);ShapeSection s;
            s.station=dget(d,"station");s.flow=dget(d,"flow");
            s.x=nb::cast<std::vector<double>>(d["x"]);s.bed=nb::cast<std::vector<double>>(d["bed"]);sections.push_back(std::move(s));
        }
        return sections;
    };
    m.def("channel_critical_depths",[read_sections](nb::list rows){
        const auto sections=read_sections(rows);std::vector<double> depth;
        {nb::gil_scoped_release release;depth=channel_critical_depths(sections);}
        return depth;
    });
    m.def("channel_shape_flow", [read_sections](nb::list rows,double n,const std::vector<double>& initial,
            double seconds,double tolerance,double outlet) {
        const auto sections=read_sections(rows);
        ShapeFlow r;{nb::gil_scoped_release release;r=channel_shape_flow(sections,n,initial,seconds,tolerance,outlet);}
        nb::dict out;out["stage_z"]=r.stage_z;out["depth"]=r.depth;
        out["area_m2"]=r.area_m2;out["top_width_m"]=r.top_width_m;out["discharge"]=r.discharge;
        out["status"]=r.status;out["steps"]=r.steps;out["elapsed_seconds"]=r.elapsed_seconds;
        out["inflow_m3"]=r.inflow_m3;out["outflow_m3"]=r.outflow_m3;out["lateral_m3"]=r.lateral_m3;
        out["storage_change_m3"]=r.storage_change_m3;out["residual_m3"]=r.residual_m3;
        out["max_stage_rate"]=r.max_stage_rate;out["unavailable_lateral_withdrawal_m3"]=r.unavailable_lateral_withdrawal_m3;return out;
    });
    m.def("channel_mobile_event",[read_sections](nb::list rows,double n,const std::vector<double>&initial,
            double seconds,double outlet,nb::dict p){
        const auto sections=read_sections(rows);MobileShapeInput mobile;
        for(auto item:rows)mobile.immobile_z.push_back(nb::cast<std::vector<double>>(nb::cast<nb::dict>(item)["immobile_z"]));
        mobile.grain_m=dget(p,"grain_m");mobile.porosity=dget(p,"porosity");mobile.skin_fraction=dget(p,"skin_fraction");
        mobile.sediment_in_m3s=dget(p,"sediment_in_m3s");mobile.geometry_tolerance_m=dget(p,"geometry_tolerance_m");
        if(p.contains("inlet_capacity_fraction"))mobile.inlet_capacity_fraction=dget(p,"inlet_capacity_fraction");
        if(p.contains("inlet_stock_m3"))mobile.inlet_stock_m3=dget(p,"inlet_stock_m3");
        if(p.contains("inlet_recharge_m3s"))mobile.inlet_recharge_m3s=dget(p,"inlet_recharge_m3s");
        if(p.contains("inlet_stage_z"))mobile.inlet_stage_z=dget(p,"inlet_stage_z");
        if(p.contains("curvature_per_m")){
            mobile.curvature_per_m=nb::cast<std::vector<double>>(p["curvature_per_m"]);
            mobile.secondary_strength=dget(p,"secondary_strength");mobile.transverse_gravity=dget(p,"transverse_gravity");
        }
        if(p.contains("initial_area"))mobile.initial_area=nb::cast<std::vector<double>>(p["initial_area"]);
        if(p.contains("initial_flow"))mobile.initial_flow=nb::cast<std::vector<double>>(p["initial_flow"]);
        if(p.contains("terrain_area")){
            mobile.terrain_area=nb::cast<std::vector<double>>(p["terrain_area"]);
            mobile.terrain_rock=nb::cast<std::vector<double>>(p["terrain_rock"]);
            mobile.terrain_soil=nb::cast<std::vector<double>>(p["terrain_soil"]);
            mobile.terrain_immobile_soil=nb::cast<std::vector<double>>(p["terrain_immobile_soil"]);
            mobile.terrain_vertices=nb::cast<std::vector<std::vector<std::array<int,3>>>>(p["terrain_vertices"]);
            mobile.terrain_barycentric=nb::cast<std::vector<std::vector<std::array<double,3>>>>(p["terrain_barycentric"]);
            if(p.contains("owner_offsets")){
                mobile.owner_offsets=nb::cast<std::vector<int>>(p["owner_offsets"]);mobile.owner_vertices=nb::cast<std::vector<int>>(p["owner_vertices"]);
                mobile.owner_area=nb::cast<std::vector<double>>(p["owner_area"]);
            }
        }
        ShapeFlow r;
        {nb::gil_scoped_release release;r=channel_shape_flow(sections,n,initial,seconds,1.e-5,outlet,&mobile);}
        nb::dict out;out["status"]=r.status;out["elapsed_seconds"]=r.elapsed_seconds;out["steps"]=r.steps;
        out["stage_z"]=r.stage_z;out["depth"]=r.depth;out["area_m2"]=r.area_m2;out["top_width_m"]=r.top_width_m;out["discharge"]=r.discharge;
        out["inflow_m3"]=r.inflow_m3;out["outflow_m3"]=r.outflow_m3;out["lateral_m3"]=r.lateral_m3;
        out["storage_change_m3"]=r.storage_change_m3;out["residual_m3"]=r.residual_m3;
        out["sediment_in_m3"]=r.sediment_in_m3;out["sediment_out_m3"]=r.sediment_out_m3;
        if(std::isfinite(mobile.inlet_stock_m3))out["final_inlet_stock_m3"]=r.final_inlet_stock_m3;
        if(!mobile.curvature_per_m.empty()){out["internal_transverse_solid_m3"]=r.internal_transverse_solid_m3;out["max_width_times_curvature"]=r.max_width_times_curvature;}
        out["bed_change_m3"]=r.bed_change_m3;out["sediment_residual_m3"]=r.sediment_residual_m3;
        out["bed"]=r.final_bed;out["max_single_update_m"]=r.max_single_update_m;
        out["unavailable_lateral_withdrawal_m3"]=r.unavailable_lateral_withdrawal_m3;
        if(!r.final_terrain_soil.empty()){
            out["terrain_soil"]=r.final_terrain_soil;out["owned_terrain_area_m2"]=r.owned_terrain_area_m2;out["nominal_strip_area_m2"]=r.nominal_strip_area_m2;
        }
        return out;
    });
    m.def("watershed_season", [](nb::dict fields,nb::list source_basins,nb::dict weather,
            nb::handle config,const std::vector<int32_t>& stations,const std::vector<double>& seep,double initial) {
        Group g;
        ArrAnyC shape=nb::cast<ArrAnyC>(fields["height"]);
        if(shape.ndim()!=2) throw std::invalid_argument("watershed season: need 2-D source grids");
        g.H=int(shape.shape(0));g.W=int(shape.shape(1));
        auto grid=[&](const char* key) {GridD v(g.H,g.W);v.v=dv(fields,key);return v;};
        g.height=grid("height");g.rain=grid("rain_mm");g.runoff=grid("runoff_mm");
        g.pet=grid("pet_mm");g.bfi=grid("bfi");g.width_m=grid("w_ch_m");
        g.island_id=Grid<int16_t>(g.H,g.W);g.island_id.v=anyvec<int16_t>(fields["island_id"]);
        g.lith=Grid<uint8_t>(g.H,g.W);g.lith.v=anyvec<uint8_t>(fields["lith"]);
        g.recv_i=GridI(g.H,g.W);g.recv_j=GridI(g.H,g.W);
        g.recv_i.v=anyvec<int32_t>(fields["recv_i"]);g.recv_j.v=anyvec<int32_t>(fields["recv_j"]);
        if(fields.contains("karst")) {g.karst=Grid<uint8_t>(g.H,g.W);g.karst.v=anyvec<uint8_t>(fields["karst"]);}
        g.res_km=dget(weather,"res_m")/1000;
        WatershedWeather w;
        w.rain_mm=nb::cast<std::vector<double>>(weather["rain_mm"]);
        w.temp_c=nb::cast<std::vector<double>>(weather["temp_c"]);
        w.reference_temp_c=nb::cast<std::vector<double>>(weather["reference_temp_c"]);
        w.climate_rain_mm=dget(weather,"climate_rain_mm");
        w.reference_height_m=dget(weather,"reference_height_m");
        w.lapse_c_km=dget(weather,"lapse_c_km");w.day_seconds=dget(weather,"day_seconds");
        if(weather.contains("evaluation_start_day")) w.evaluation_start_day=nb::cast<size_t>(weather["evaluation_start_day"]);
        g.year_s=w.day_seconds*w.reference_temp_c.size();
        LakeSet basins;
        for(auto item:source_basins) {
            const auto b=nb::cast<nb::dict>(item);LakeRec l;
            l.id=nb::cast<int>(b["id"]);l.cells=nb::cast<std::vector<int32_t>>(b["cells"]);
            l.spill_z=dget(b,"spill_z");l.volume_m3=dget(b,"volume_m3");
            l.q_catch=dget(b,"q_catch_m3_y");l.q_up=dget(b,"q_up_m3_y");
            if(b.contains("q_shore_m3_y")) l.q_shore=dget(b,"q_shore_m3_y");
            if(b.contains("p_lake_m3_y")) l.p_lake=dget(b,"p_lake_m3_y");
            basins.lakes.push_back(std::move(l));
        }
        Config temp;const auto& cfg=cfg_of(config,temp);WatershedSeason r;
        {nb::gil_scoped_release release;r=watershed_season(g,basins,w,cfg,stations,seep,initial);}
        nb::dict out;nb::list lakes;
        const size_t days=w.rain_mm.size();
        for(size_t k=0;k<r.storage.lakes.size();++k) {
            auto& l=r.storage.lakes[k];nb::dict d;
            d["source_id"]=r.source_ids[k];d["outlet_cell"]=r.outlets[k];
            d["down"]=r.geometry[k].down;d["outlet_width_m"]=r.geometry[k].outlet_width_m;
            d["triangles"]=r.lake_triangles[k];
            d["geometry_spill_z"]=r.geometry[k].spill_z;
            const auto full=lake_geometry_state(r.geometry[k],r.geometry[k].spill_z);
            d["mapped_area_m2"]=full.mapped_area_m2;d["capacity_at_spill_m3"]=full.volume_m3;
            d["level_z"]=to_np(std::move(l.level_z),{days});d["volume_m3"]=to_np(std::move(l.volume_m3),{days});
            d["area_m2"]=to_np(std::move(l.area_m2),{days});d["outflow_m3"]=to_np(std::move(l.outflow_m3),{days});
            d["seepage_m3"]=to_np(std::move(l.seepage_m3),{days});
            d["initial_m3"]=l.initial_m3;d["final_m3"]=l.final_m3;
            d["inflow_m3"]=l.inflow_m3;d["precipitation_m3"]=l.precipitation_m3;
            d["evaporation_m3"]=l.evaporation_m3;d["seep_m3"]=l.seep_m3;
            d["outlet_m3"]=l.outlet_m3;d["residual_m3"]=l.residual_m3;
            d["max_stage_excess_m"]=l.max_stage_excess_m;lakes.append(d);
        }
        out["lakes"]=lakes;out["basin_at"]=to_np(std::move(r.basin_at),{size_t(g.H),size_t(g.W)});
        out["station_flow_m3s"]=to_np(std::move(r.station_flow_m3s),{stations.size(),days});
        out["surface_exit_m3"]=to_np(std::move(r.surface_exit_m3),{days});
        out["underground_exit_m3"]=to_np(std::move(r.underground_exit_m3),{days});
        out["flow_receivers"]=to_np(std::move(r.flow_receivers),{size_t(g.H),size_t(g.W)});
        out["mean_transfer_m3s"]=to_np(std::move(r.mean_transfer_m3s),{size_t(g.H),size_t(g.W)});
        out["surface_input_m3"]=r.surface_input_m3;out["shore_input_m3"]=r.shore_input_m3;
        out["precipitation_m3"]=r.storage.precipitation_m3;out["evaporation_m3"]=r.storage.evaporation_m3;
        out["seep_m3"]=r.storage.seep_m3;out["stored_change_m3"]=r.storage.stored_change_m3;
        out["residual_m3"]=r.residual_m3;return out;
    });
    m.def("lake_storage_network", [](nb::list basins,nb::list weather,
                                     const std::vector<double>& initial,double day_seconds) {
        std::vector<LakeStorageGeometry> geometry;
        std::vector<LakeStorageForcing> forcing;
        for(auto item:basins) {
            const auto d=nb::cast<nb::dict>(item);
            geometry.push_back({nb::cast<std::vector<double>>(d["floor_z"]),dget(d,"cell_m2"),
                dget(d,"spill_z"),dget(d,"outlet_width_m"),nb::cast<int>(d["down"])});
            if(d.contains("triangles")) for(auto item:nb::cast<nb::list>(d["triangles"])) {
                const auto a=nb::cast<std::vector<double>>(item);
                if(a.size()!=4) throw std::invalid_argument("lake triangles: expected z0,z1,z2,area");
                geometry.back().triangles.push_back({{a[0],a[1],a[2]},a[3]});
            }
            if(d.contains("outlet_edges")) for(auto item:nb::cast<nb::list>(d["outlet_edges"])) {
                const auto a=nb::cast<std::vector<double>>(item);
                if(a.size()!=3 || a[2]<=0) throw std::invalid_argument("lake outlet edges: expected z0,z1,length");
                geometry.back().outlet_edges.push_back({a[0],a[1],a[2]});
            }
        }
        for(auto item:weather) {
            const auto d=nb::cast<nb::dict>(item);
            forcing.push_back({nb::cast<std::vector<double>>(d["inflow_m3"]),
                nb::cast<std::vector<double>>(d["rain_m"]),nb::cast<std::vector<double>>(d["pet_m"]),
                nb::cast<std::vector<double>>(d["land_runoff_m"]),nb::cast<std::vector<double>>(d["seep_m"])});
        }
        LakeStorageNetwork r;
        {nb::gil_scoped_release release;r=lake_storage_network(geometry,forcing,initial,day_seconds);}
        nb::dict out;nb::list lakes;
        for(const auto& l:r.lakes) {
            nb::dict d;
            d["level_z"]=l.level_z;d["volume_m3"]=l.volume_m3;d["area_m2"]=l.area_m2;
            d["outflow_m3"]=l.outflow_m3;d["seepage_m3"]=l.seepage_m3;
            d["initial_m3"]=l.initial_m3;d["final_m3"]=l.final_m3;d["inflow_m3"]=l.inflow_m3;
            d["precipitation_m3"]=l.precipitation_m3;d["evaporation_m3"]=l.evaporation_m3;
            d["seep_m3"]=l.seep_m3;d["outlet_m3"]=l.outlet_m3;d["residual_m3"]=l.residual_m3;
            d["max_stage_excess_m"]=l.max_stage_excess_m;lakes.append(d);
        }
        out["lakes"]=lakes;out["external_inflow_m3"]=r.external_inflow_m3;
        out["precipitation_m3"]=r.precipitation_m3;out["evaporation_m3"]=r.evaporation_m3;
        out["seep_m3"]=r.seep_m3;out["external_outlet_m3"]=r.external_outlet_m3;
        out["stored_change_m3"]=r.stored_change_m3;out["residual_m3"]=r.residual_m3;
        return out;
    });
    m.def("lake_geometry_state",[](const std::vector<std::vector<double>>& triangles,double spill,double level) {
        LakeStorageGeometry g;g.spill_z=spill;g.outlet_width_m=1;
        for(const auto& a:triangles) {
            if(a.size()!=4) throw std::invalid_argument("lake triangles: expected z0,z1,z2,area");
            g.triangles.push_back({{a[0],a[1],a[2]},a[3]});
        }
        const auto r=lake_geometry_state(g,level);nb::dict d;
        d["area_m2"]=r.area_m2;d["volume_m3"]=r.volume_m3;d["mapped_area_m2"]=r.mapped_area_m2;return d;
    });
    m.def("next_rock_boundary", [](double h,double top,double skeleton,nb::dict d) {
        return next_rock_boundary(h,top,skeleton,channel_layers(d));
    });
    m.def("channel_rock_source", [](double h,double bank,double top,double skeleton,nb::dict d) {
        const auto s=channel_layers(d);
        nb::dict out;
        out["minimum_rock_z"]=next_rock_boundary(h,top,skeleton,s);
        out["lith"]=int(lith_at(h,top,skeleton,s));
        out["homogeneous_bank"]=next_rock_boundary(bank,top,skeleton,s)<=h;
        return out;
    });
    m.def("evolve_rock_channel", [](const std::vector<std::vector<double>>& rows, double n,
              double porosity,double supply,double seconds,double max_step,nb::list material) {
        const auto s=channel_sections(rows); const auto rock=rock_sections(material);
        if(rock.size()!=s.size()) throw std::invalid_argument("channel rock: explicit materials required");
        ChannelEvolution r;
        { nb::gil_scoped_release release; r=evolve_channel(s,n,porosity,supply,seconds,max_step,rock); }
        return evolution_dict(r);
    });
    nb::class_<PlanetView>(m, "Planet", "行星层的网格与全体群（make_planet 转好，按 run 缓存）");
    nb::class_<Config>(m, "Config", "展平的配置：[island] 段或行星层的 shared / skeleton / s01–s04（make_config 转好）");
    m.def("channel_flow", [](const std::vector<std::vector<double>>& rows, double n,
                             const std::vector<double>& initial, double seconds, double tolerance) {
        ChannelFlow r;
        const auto s=channel_sections(rows);
        { nb::gil_scoped_release release; r=channel_flow(s,n,initial,seconds,tolerance); }
        nb::dict out;
        out["depth"]=r.depth; out["discharge"]=r.discharge;
        out["status"]=r.status; out["steps"]=r.steps; out["elapsed_seconds"]=r.elapsed_seconds;
        out["residual_m3"]=r.residual_m3; out["storage_change_m3"]=r.storage_change_m3;
        out["inflow_m3"]=r.inflow_m3; out["outflow_m3"]=r.outflow_m3;
        out["lateral_m3"]=r.lateral_m3; out["max_stage_rate"]=r.max_stage_rate;
        return out;
    });
    m.def("channel_profile", [](const std::vector<std::vector<double>>& rows, double n) {
        const auto s = channel_sections(rows);
        ChannelProfile p;
        { nb::gil_scoped_release release; p = channel_profile(s, n); }
        nb::dict out;
        out["first"] = p.first; out["depth"] = p.depth;
        out["area"] = p.area; out["friction"] = p.friction;
        return out;
    });
    m.def("evolve_channel", [](const std::vector<std::vector<double>>& rows, double n, double porosity,
                                double supply, double seconds, double max_step) {
        const auto s = channel_sections(rows);
        ChannelEvolution r;
        { nb::gil_scoped_release release; r = evolve_channel(s, n, porosity, supply, seconds, max_step); }
        return evolution_dict(r);
    });
    m.def("make_planet", [](nb::dict planet) { return planet_from(planet); });
    m.def("make_config", [](nb::dict cfg) { return cfg_from(cfg); });

    // ---------------------------------------------------------------- 整群生成（P6b）：地形 → 水系 → 资源 → 四季 → 天气 → 聚落
    // Inspect the same complete source group consumed by the game exporter.
    // Return counters rather than transferring a world's worth of rasters to Python.
    m.def("audit_group_water", [](nb::dict inp, nb::handle planet, nb::handle cfg, int threads) {
        const NodeInputs ni=inp_from(inp);PlanetView pv_tmp;Config c_tmp;
        const auto& pv=pv_of(planet,pv_tmp);const auto& c=cfg_of(cfg,c_tmp);
        size_t land=0,invalid_ground=0,river_points=0,invalid_river=0,stems=0,lakes=0,drawn=0,invalid_lake=0,wet_cells=0;
        size_t flow_basins=0,daily_samples=0,invalid_basin_references=0,invalid_daily_values=0;
        int islands=0,cycles=0;double worst_balance=0.,resolution=0.;
        {
            nb::gil_scoped_release release;
            const Group g=generate(ni,pv,c,0,5,0.,threads);
            islands=int(g.islands.size());resolution=g.res_km*1000.;
            for(size_t i=0;i<g.height.size();++i)if(g.island_id.v[i]>=0) {
                ++land;if(!std::isfinite(g.height.v[i]))++invalid_ground;
            }
            const auto& r=g.rnet;river_points=r.cell.size();stems=r.segs.size();
            flow_basins=r.basins.size();
            for(const auto& seg:r.segs)
                if(seg.basin < -1 || (seg.basin>=0 && size_t(seg.basin)>=flow_basins))++invalid_basin_references;
            for(const auto& basin:r.basins) {
                if(basin.index.size()!=g.weather.day.size())++invalid_basin_references;
                daily_samples+=basin.index.size();
                for(double value:basin.index)if(!(value>=0. && std::isfinite(value)))++invalid_daily_values;
            }
            for(const auto* column:{&r.surf,&r.bed,&r.w,&r.d,&r.w_mean,&r.d_mean})
                if(column->size()!=river_points)throw std::runtime_error("water source audit: incomplete river section");
            for(size_t i=0;i<river_points;++i) {
                const int cell=r.cell[i];
                if(cell<0 || size_t(cell)>=g.height.size() || g.island_id.v[cell]<0 ||
                   !std::isfinite(r.surf[i]) || !std::isfinite(r.bed[i]) || r.surf[i]<r.bed[i] ||
                   !(r.w[i]>=0 && r.d[i]>=0 && std::isfinite(r.w[i]) && std::isfinite(r.d[i])) ||
                   !(r.w_mean[i]>=0 && r.d_mean[i]>=0 && std::isfinite(r.w_mean[i]) && std::isfinite(r.d_mean[i])))++invalid_river;
            }
            const auto water=lake_balance(g);lakes=water.lakes.size();cycles=water.cycles_cut;
            for(const auto& lake:water.lakes) {
                const double input=lake.q_catch+lake.q_shore+lake.q_up+lake.p_lake;
                const double residual=std::abs(input-lake.e_lake-lake.q_out)/std::max(1.,std::abs(input));
                worst_balance=std::max(worst_balance,residual);
                bool bad=!(lake.bottom_z<=lake.level_z+1e-9 && lake.level_z<=lake.spill_z+1e-9 &&
                           std::isfinite(lake.level_z) && lake.area_m2>=0 && lake.volume_m3>=0 &&
                           std::isfinite(lake.area_m2) && std::isfinite(lake.volume_m3) && std::isfinite(residual));
                if(lake.status!=LAKE_DRY && lake.channel_cells==0 && lake.area_m2>0)++drawn;
                for(int cell:lake.cells) {
                    if(cell<0 || size_t(cell)>=g.height.size() || g.island_id.v[cell]!=lake.island)bad=true;
                    else if(g.height.v[cell]<lake.level_z)++wet_cells;
                }
                if(bad)++invalid_lake;
            }
        }
        nb::dict out;out["islands"]=islands;out["land_cells"]=land;out["resolution_m"]=resolution;
        out["river_stems"]=stems;out["river_points"]=river_points;out["basins"]=lakes;out["drawn_lakes"]=drawn;
        out["flow_basins"]=flow_basins;out["daily_flow_samples"]=daily_samples;
        out["invalid_basin_references"]=invalid_basin_references;out["invalid_daily_flow"]=invalid_daily_values;
        out["wet_basin_cells"]=wet_cells;out["invalid_ground"]=invalid_ground;out["invalid_river"]=invalid_river;
        out["invalid_lake"]=invalid_lake;out["cycles_cut"]=cycles;out["maximum_relative_water_residual"]=worst_balance;
        return out;
    },"inp"_a,"planet"_a,"cfg"_a,"threads"_a=1);
    m.def("generate", [](nb::dict inp, nb::handle planet, nb::handle cfg, int year, int steps, double res_m, int threads,
                        const std::vector<double>& lod_resolutions, int watershed_refinement, int watershed_years,
                        const std::optional<std::vector<int>>& watershed_rock_islands,
                        std::optional<int> watershed_formation_spinup, const std::optional<nb::dict>& watershed_replay,
                        int watershed_detail_refinement) {
        const NodeInputs ni = inp_from(inp);
        PlanetView pv_tmp;
        Config c_tmp;
        const PlanetView& pv = pv_of(planet, pv_tmp);
        const Config& c = cfg_of(cfg, c_tmp);
        GenerationOptions options{year, steps, res_m, threads, lod_resolutions, watershed_refinement,
                                        watershed_years, watershed_rock_islands, watershed_formation_spinup};
        options.watershed_detail_refinement = watershed_detail_refinement;
        if (watershed_replay) {
            const auto& request = *watershed_replay;
            WatershedReplayOptions replay;
            replay.day = nb::cast<int>(request["day"]);
            replay.seconds = num(request, "seconds");
            const bool configured = c.has("local.max_water_step_s");
            if (configured) replay = watershed_moment(c, replay.day, replay.seconds);
            if (!configured || request.contains("max_step_seconds")) replay.max_step_seconds = num(request, "max_step_seconds");
            if (!configured || request.contains("specific_yield")) replay.specific_yield = num(request, "specific_yield");
            if (!configured || request.contains("ground_speed_m_s")) replay.ground_speed_m_s = num(request, "ground_speed_m_s");
            if (!configured || request.contains("seep_m_day")) replay.seep_m_day = nb::cast<std::vector<double>>(request["seep_m_day"]);
            if (request.contains("refinement")) replay.refinement = nb::cast<int>(request["refinement"]);
            options.watershed_replay = std::move(replay);
        }
        options = resolve_group_watershed(c, std::move(options));
        GeneratedGroup result;
        {
            nb::gil_scoped_release rel;
            result = generate(ni, pv, c, options);
        }
        Group& g = result.group;
        nb::dict d;
        d["terrain"] = terrain_dict(g);
        if (g.has_hydro) d["hydro"] = hydro_dict(g);
        if (g.has_resources) d["resources"] = resources_dict(g);
        if (g.has_climate) {
            d["climate"] = json_py(climate_json(g.clim));
            d["daily"] = daily_dict(g.daily);
        }
        if (g.has_weather) d["weather"] = weather_dict(g.weather, g.wparams);
        if (g.has_settle) {
            d["settle"] = json_py(g.settle);
            d["settle_raster"] = grid_np(Grid<uint8_t>(g.settle_raster));
            d["settle_fields"] = grid_np(GridI(g.settle_fields));
            d["settle_cultivated"] = grid_np(Grid<uint8_t>(g.cultivated));
            d["settle_fallow"] = grid_np(Grid<uint8_t>(g.fallow_years));
            d["settle_polder"] = grid_np(GridI(g.polder_id));
            d["settle_landcover_natural"] = grid_np(Grid<uint8_t>(g.landcover_natural));   // P6b：没有人以前的地表、人工改造
            d["settle_landuse"] = grid_np(Grid<uint8_t>(g.landuse));
            d["settle_pop"] = g.settle_pop;
        }
        if (g.has_rnet) d["rivernet"] = rivernet_dict(g.rnet);
        if (options.watershed_refinement > 0) d["watershed_initial"] = nb::cast(std::move(result.watershed_initial));
        if (options.watershed_rock_islands) {
            nb::list observations;
            for (auto& island : result.watershed_rock) {
                nb::list surveys;
                for (auto& observed : island) {
                    const size_t points = observed.subgrid.size();
                    nb::dict survey;
                    survey["subgrid"] = to_np(std::move(observed.subgrid), {points});
                    survey["native_band"] = to_np(std::move(observed.native_band), {points});
                    survey["native_support"] = to_np(std::move(observed.native_support), {points});
                    surveys.append(survey);
                }
                observations.append(surveys);
            }
            d["watershed_rock"] = std::move(observations);
        }
        if (result.watershed_weather) {
            const auto& forcing = *result.watershed_weather;
            nb::dict weather;
            weather["climate_rain_mm"] = forcing.climate_rain_mm;
            weather["reference_height_m"] = forcing.reference_height_m;
            weather["lapse_c_km"] = forcing.lapse_c_km;
            weather["day_seconds"] = forcing.day_seconds;
            weather["reference_temp_c"] = nb::cast(forcing.reference_temp_c);
            weather["rain_mm"] = nb::cast(forcing.rain_mm);
            weather["temp_c"] = nb::cast(forcing.temp_c);
            d["watershed_weather"] = std::move(weather);
        }
        if (options.watershed_formation_spinup) {
            const auto rock_ledger = [](const RockDetailLedger& measured) {
                nb::dict row;
                row["redistributed_m3"] = measured.redistributed_m3;
                row["residual_m3"] = measured.residual_m3;
                row["maximum_cut_m"] = measured.maximum_cut_m;
                row["maximum_rise_m"] = measured.maximum_rise_m;
                row["changed_nodes"] = measured.changed_nodes;
                return row;
            };
            nb::list beds;
            for (auto& bed : result.watershed_beds) {
                nb::dict row;
                row["terrain"] = nb::cast(std::move(bed.terrain));
                row["subgrid_rock"] = rock_ledger(bed.subgrid_rock);
                row["exposed_rock"] = rock_ledger(bed.exposed_rock);
                row["years"] = bed.solid.years;
                row["steps"] = bed.solid.steps;
                row["residual_m3"] = bed.solid.residual;
                row["structural_fraction"] = bed.solid.structural_fraction;
                row["structural_shift_integral_m3"] = bed.solid.structural_shift_integral_m3;
                row["forming_config"] = nb::cast(std::move(bed.forming_config));
                beds.append(row);
            }
            d["watershed_beds"] = std::move(beds);
        }
        if (watershed_replay) {
            nb::list replays;
            for (auto& replay : result.watershed_replays) {
                auto& water = replay.water;
                nb::dict row;
                row["terrain"] = nb::cast(std::move(replay.terrain));
                row["day"] = water.moment_day;
                row["seconds"] = water.moment_seconds;
                row["pipe_count"] = water.finite_pipes.size();
                row["input_m3"] = water.input;
                row["outlet_m3"] = water.outlet;
                row["final_m3"] = water.final;
                row["residual_m3"] = water.residual;
                row["moment_stage"] = arr(water.moment_stage);
                row["moment_low"] = arr(water.moment_low);
                row["moment_volume"] = arr(water.moment_volume);
                row["moment_flow"] = arr(water.moment_flow);
                replays.append(row);
            }
            d["watershed_replays"] = std::move(replays);
        }
        if (!lod_resolutions.empty()) {
            nb::list entries;
            for (LodBlock& b : result.lods) {
                const double res = g.res_km * 1000.0 * b.f;
                nb::dict entry = lod_dict(std::move(b));
                entry["res_m"] = res;
                entries.append(entry);
            }
            d["lods"] = entries;
        }
        d["seconds"] = nb::make_tuple(g.sec_total, g.sec_hydro, g.sec_resources, g.sec_climate, g.sec_settle);
        return d;
    }, "inp"_a, "planet"_a, "cfg"_a, "year"_a = 0, "steps"_a = 5, "res_m"_a = 0.0, "threads"_a = 1,
       "lod_resolutions"_a = std::vector<double>{}, "watershed_refinement"_a = 0, "watershed_years"_a = 0,
       "watershed_rock_islands"_a = nb::none(), "watershed_formation_spinup"_a = nb::none(), "watershed_replay"_a = nb::none(),
       "watershed_detail_refinement"_a = 0);

    // 粗版的块降采样（lod._block_reduce）：输入群栅格的 island_id / height / landcover / river / lake
    m.def("block_reduce", [](ArrS2 island_id, ArrD2 height, ArrU2 landcover, ArrU2 river, ArrB2 lake, int f) {
        Group g;
        g.H = static_cast<int>(island_id.shape(0));
        g.W = static_cast<int>(island_id.shape(1));
        g.island_id = Grid<int16_t>(g.H, g.W);
        std::memcpy(g.island_id.v.data(), island_id.data(), g.island_id.v.size() * sizeof(int16_t));
        g.height = grid_from(height);
        g.landcover = Grid<uint8_t>(g.H, g.W);
        std::memcpy(g.landcover.v.data(), landcover.data(), g.landcover.v.size());
        g.river = Grid<uint8_t>(g.H, g.W);
        std::memcpy(g.river.v.data(), river.data(), g.river.v.size());
        g.lake = mask_from(lake);
        LodBlock B;
        {
            nb::gil_scoped_release rel;
            B = block_reduce(g, f);
        }
        return lod_dict(std::move(B));
    });

    // 只算四季（island stats 全量季型用）与多年逐日天气（IS-daily）
    m.def("climate_only", [](nb::dict inp, nb::handle planet, nb::handle cfg) {
        const NodeInputs ni = inp_from(inp);
        PlanetView pv_tmp;
        Config c_tmp;
        const PlanetView& pv = pv_of(planet, pv_tmp);
        const Config& c = cfg_of(cfg, c_tmp);
        return json_py(climate_json(build_climate(ni, pv, c)));
    });
    m.def("weather_years", [](nb::dict inp, nb::handle planet, nb::handle cfg, double rim_m, int years) {
        const NodeInputs ni = inp_from(inp);
        PlanetView pv_tmp;
        Config c_tmp;
        const PlanetView& pv = pv_of(planet, pv_tmp);
        const Config& c = cfg_of(cfg, c_tmp);
        std::vector<double> P, F;
        std::vector<SeasonParams> par;
        {
            nb::gil_scoped_release rel;
            const Climate clim = build_climate(ni, pv, c);
            const Daily daily = daily_curves(clim, ni);
            par = season_params(clim, c);
            multi_year(ni, clim, daily, par, rim_m, c, years, P, F);
        }
        const size_t ns = par.size();
        std::vector<double> frd;
        for (const SeasonParams& p : par) frd.push_back(p.f_rain_days);
        return nb::make_tuple(to_np(std::move(P), {static_cast<size_t>(years), ns}), to_np(std::move(F), {static_cast<size_t>(years), ns}),
                              to_np(std::move(frd), {ns}));
    });
    // 一年的四季 + 逐日曲线 + 逐日天气（island lod --weather：粗版顺带出天气）：与 generate 的第 3、4 步同式、同随机流（weather:{year}）；
    // rim_m 是水系之后主岛的岸缘（island.json 的 rim_m，= generate 里的 islands[0].rim_j）
    m.def("weather_year", [](nb::dict inp, nb::handle planet, nb::handle cfg, double rim_m, int year) {
        const NodeInputs ni = inp_from(inp);
        PlanetView pv_tmp;
        Config c_tmp;
        const PlanetView& pv = pv_of(planet, pv_tmp);
        const Config& c = cfg_of(cfg, c_tmp);
        Climate clim;
        Daily daily;
        std::vector<SeasonParams> par;
        WeatherYear Y;
        {
            nb::gil_scoped_release rel;
            clim = build_climate(ni, pv, c);
            daily = daily_curves(clim, ni);
            par = season_params(clim, c);
            Rng r = part_rng(ni, "weather:" + std::to_string(year));
            Y = simulate_year(r, clim, daily, par, ni.height_m, c, rim_m, ni.lapse_c_per_km);
        }
        nb::dict d;
        d["climate"] = json_py(climate_json(clim));
        d["daily"] = daily_dict(daily);
        d["weather"] = weather_dict(Y, par);
        return d;
    }, "inp"_a, "planet"_a, "cfg"_a, "rim_m"_a, "year"_a = 0);
    m.def("kmeans_split", [](uint64_t seed, const std::string& key, std::vector<int32_t> ii, std::vector<int32_t> jj, int k) {
        Rng r = entity_rng(seed, ISLAND_STREAM, key);
        return vec_np(kmeans_split(r, ii, jj, k));
    });

    m.def("build_terrain", [](nb::dict inp, nb::handle planet, nb::handle cfg, double res_m, int threads) {
        const NodeInputs ni = inp_from(inp);
        PlanetView pv_tmp;
        Config c_tmp;
        const PlanetView& pv = pv_of(planet, pv_tmp);
        const Config& c = cfg_of(cfg, c_tmp);
        Group g;
        {
            nb::gil_scoped_release rel;
            g = build_terrain(ni, pv, c, res_m, threads);
        }
        return terrain_dict(g);
    }, "inp"_a, "planet"_a, "cfg"_a, "res_m"_a = 0.0, "threads"_a = 1);

    // 只完成同一原生布局，用于认证旧几何是否可保留；不计算地形与水文。
    m.def("layout_summary", [](nb::dict inp,nb::handle planet,nb::handle cfg,double res_m,bool audit_only) {
        const NodeInputs ni=inp_from(inp);PlanetView pv_tmp;Config c_tmp;
        const PlanetView& pv=pv_of(planet,pv_tmp);const Config& c=cfg_of(cfg,c_tmp);Group g;
        LayoutCertification cert;cert.audit_only=audit_only;std::string failure;
        {nb::gil_scoped_release rel;try {g=build_terrain(ni,pv,c,res_m,1,true,&cert);}catch(const std::runtime_error& e){failure=e.what();}}
        nb::dict d;d["changed"]=g.layout_changed;d["fingerprint"]=g.layout_fingerprint;
        d["proposed_violation"]=cert.proposed_violation;d["proposed_gap300"]=cert.proposed_gap300;d["proposed_gap1000"]=cert.proposed_gap1000;
        d["requires_repair"]=cert.requires_repair;d["audit_only"]=audit_only;
        if(!failure.empty())d["error"]=failure;
        d["proposed_fingerprint"]=g.proposed_fingerprint;d["res_km"]=g.res_km;
        d["shape"]=nb::make_tuple(g.H,g.W);d["origin"]=nb::make_tuple(g.origin_x,g.origin_y);
        d["seconds"]=g.sec_total;nb::list centers;
        for(const auto& r:g.islands)centers.append(nb::make_tuple(r.cx,r.cy));d["centers"]=centers;
        return d;
    }, "inp"_a,"planet"_a,"cfg"_a,"res_m"_a=0.,"audit_only"_a=false);

    m.def("build_hydro", [](nb::dict state, nb::handle planet, nb::handle cfg, int threads) {
        Group g;
        g.inp = inp_from(nb::cast<nb::dict>(state["inp"]));
        const ArrD2 h = nb::cast<ArrD2>(state["height"]);
        g.H = static_cast<int>(h.shape(0));
        g.W = static_cast<int>(h.shape(1));
        g.height = grid_from(h);
        const ArrS2 ii = nb::cast<ArrS2>(state["island_id"]);
        g.island_id = Grid<int16_t>(g.H, g.W);
        std::memcpy(g.island_id.v.data(), ii.data(), g.island_id.v.size() * sizeof(int16_t));
        g.cliff = mask_from(nb::cast<ArrB2>(state["cliff"]));
        g.res_km = dget(state, "res_km");
        g.origin_x = dget(state, "origin_x");
        g.origin_y = dget(state, "origin_y");
        nb::list isl = nb::cast<nb::list>(state["islands"]);
        for (size_t k = 0; k < isl.size(); ++k) {
            nb::dict e = nb::cast<nb::dict>(isl[k]);
            IslandRec r;
            r.id = static_cast<int>(k);
            r.rim_j = dget(e, "rim_m");
            r.keel_j = dget(e, "keel_m");
            if (e.contains("peak_m")) r.peak_j = dget(e, "peak_m");   // C4 凝结按高出岸缘的比例（峰 − 岸缘）
            r.age_j = dget(e, "age");
            // 谷收拢（P4）看岛龄档与是不是多核岛：新岛 × capture_young、多核岛不收（多核的核在这里只要「有没有」）
            if (e.contains("young") && nb::cast<bool>(e["young"])) r.kind = YOUNG;
            if (e.contains("multicore") && nb::cast<bool>(e["multicore"])) r.cores.resize(1);
            if (e.contains("strat") && !e["strat"].is_none()) {   // B2 岩层（build_terrain 交出来的原数）
                nb::dict st = nb::cast<nb::dict>(e["strat"]);
                r.strat.on = true;
                r.strat.t_cap = dget(st, "t_cap");
                r.strat.t_sed = dget(st, "t_sed");
                r.strat.t_gab = dget(st, "t_gab");
                r.strat.bed_lime = dget(st, "bed_lime");
                r.strat.bed_marl = dget(st, "bed_marl");
                r.strat.bed_phase = dget(st, "bed_phase");
                r.strat.exhume = dget(st, "exhume");
                r.strat.scale = dget(st, "scale");
            }
            g.islands.push_back(r);
        }
        if (state.contains("strat_top") && !state["strat_top"].is_none()) {
            g.strat_top = grid_from(nb::cast<ArrD2>(state["strat_top"]));
            g.skel_top = grid_from(nb::cast<ArrD2>(state["skel_top"]));
        }
        if (state.contains("loose0_m") && !state["loose0_m"].is_none()) g.loose0 = grid_from(nb::cast<ArrD2>(state["loose0_m"]));
        PlanetView pv_tmp;
        Config c_tmp;
        const PlanetView& pv = pv_of(planet, pv_tmp);
        const Config& c = cfg_of(cfg, c_tmp);
        {
            nb::gil_scoped_release rel;
            build_hydro(g, pv, c, threads);
        }
        return hydro_dict(g);
    }, "state"_a, "planet"_a, "cfg"_a, "threads"_a = 1);

    // ---------------------------------------------------------------- 公共件（测试对照用）
    m.def("island_shape", [](uint64_t seed, const std::string& key, double area, double res_km, double elong, double theta, nb::dict cfg) {
        Rng r = entity_rng(seed, ISLAND_STREAM, key);
        Shape s = island_shape(r, area, res_km, elong, theta, cfg_from(cfg));
        const size_t n = s.xs.size();
        return nb::make_tuple(mask_np(std::move(s.mask)), grid_np(std::move(s.inside)), to_np(std::move(s.xs), {n}));
    });
    m.def("radial_profile", [](ArrB2 mask, double res_km) {
        std::array<double, 2> ctr;
        std::vector<double> prof;
        radial_profile(mask_from(mask), res_km, ctr, prof);
        const size_t n = prof.size();
        return nb::make_tuple(nb::make_tuple(ctr[0], ctr[1]), to_np(std::move(prof), {n}));
    });
    m.def("sculpt_island", [](uint64_t seed, const std::string& shape_key, const std::string& key, double area, double res_km, double elong,
                              double theta, double age, double surface, double relief, double rim_min, bool is_main, nb::dict cfg) {
        const Config c = cfg_from(cfg);
        Rng rs = entity_rng(seed, ISLAND_STREAM, shape_key);
        Shape s = island_shape(rs, area, res_km, elong, theta, c);
        Rng rt = entity_rng(seed, ISLAND_STREAM, key);
        Sculpt sc = sculpt_island(rt, s, age, area, res_km, surface, relief, rim_min, is_main, c);
        return nb::make_tuple(grid_np(std::move(sc.h)), age_name(sc.kind), sc.rim, sc.peak);
    });
    // 多核岛（P4）：cores_key 是这座岛的核随机流（island:<节点>:cores:<岛号>），kernel / btype 是板块边界；返回同 sculpt_island 外加各核的原始数
    m.def("sculpt_island_cores", [](uint64_t seed, const std::string& shape_key, const std::string& key, const std::string& cores_key, double area,
                                    double res_km, double elong, double theta, double age, double surface, double relief, double rim_min, bool is_main,
                                    double kernel, int btype, nb::dict cfg) {
        const Config c = cfg_from(cfg);
        Rng rs = entity_rng(seed, ISLAND_STREAM, shape_key);
        Shape s = island_shape(rs, area, res_km, elong, theta, c);
        Rng rc = entity_rng(seed, ISLAND_STREAM, cores_key);
        CoreSpec sp = multicore_spec(rc, area, age, kernel, btype, c);
        Rng rt = entity_rng(seed, ISLAND_STREAM, key);
        Sculpt sc = sculpt_island(rt, s, age, area, res_km, surface, relief, rim_min, is_main, c, sp.on ? &sp : nullptr);
        nb::list cl;
        for (const CoreRec& q : sc.cores)
            cl.append(nb::make_tuple(q.seed_x, q.seed_y, q.strength, q.cells, q.peak, q.load, q.load_x, q.load_y, q.mean_above));
        return nb::make_tuple(grid_np(std::move(sc.h)), age_name(sc.kind), sc.rim, sc.peak, cl);
    });
    m.def("territory_capacity", [](nb::handle planet,double gap_km,double reach,double reach_km) {
        PlanetView tmp;const auto& pv=pv_of(planet,tmp);const CapacityModel* model;
        {nb::gil_scoped_release rel;model=&capacity_model(pv,gap_km,reach,reach_km);}
        nb::dict d;d["pressure_km"]=vec_np(model->pressure_km);d["usable_area_km2"]=vec_np(model->usable_area_km2);
        d["radius_bound_km"]=vec_np(model->radius_bound_km);d["sweeps"]=model->sweeps;d["certificates"]=model->certificates;
        d["added_pairs"]=model->added_pairs;d["worst_relative"]=model->worst_relative;d["max_pressure_km"]=model->max_pressure_km;
        d["surface_radius_km"]=pv.surface_radius_km>0?pv.surface_radius_km:pv.radius_km;
        std::vector<int32_t> counts;for(const auto& e:model->boundaries)counts.push_back(int32_t(e.size()));d["neighbours"]=vec_np(std::move(counts));return d;
    });
    m.def("territory_limits", [](nb::handle planet, int64_t node, double gap_km, double reach, double reach_km) {
        PlanetView tmp;const PlanetView& pv=pv_of(planet,tmp);
        nb::list out;
        for (const Limit& L : limits(pv, node, gap_km, reach, reach_km)) {
            nb::dict e;
            e["node"] = L.node;
            e["dist_km"] = L.dist_km;
            e["u"] = nb::make_tuple(L.ux, L.uy);
            e["limit_km"] = L.limit_km;
            out.append(e);
        }
        return out;
    });
    m.def("nearest_fit", [](std::vector<double> support, std::vector<std::vector<double>> lims) {   // lims：[(ux, uy, limit_km)]
        std::vector<Limit> lim;
        for (const auto& L : lims) lim.push_back({0, 0.0, L[0], L[1], L[2]});
        double ox, oy;
        const double v = nearest_fit(support, lim, ox, oy);
        return nb::make_tuple(ox, oy, v);
    });
    m.def("boundary_axis", [](nb::dict planet, double lat, double lon) {
        const PlanetView pv = planet_from(planet);
        double axis, kernel;
        int btype;
        boundary_axis(pv, lat, lon, axis, kernel, btype);
        return nb::make_tuple(axis, kernel, btype);
    });
}
