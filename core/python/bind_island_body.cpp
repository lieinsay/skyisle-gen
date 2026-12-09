#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "bind_util.hpp"
#include "skyisle/island/island_body_3d.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace skyisle;
using namespace skyisle::island;

namespace {

NodeInputs parse_node_inputs(const nb::dict& d) {
    NodeInputs x;
    x.node = nb::cast<int64_t>(d["node"]);
    x.seed = nb::cast<uint64_t>(d["seed"]);
    x.lat = num(d, "lat");
    x.lon = num(d, "lon");
    x.area_km2 = num(d, "area_km2");
    x.main_area_km2 = num(d, "main_area_km2");
    x.height_m = num(d, "height_m");
    x.age = num(d, "age");
    x.layered = nb::cast<bool>(d["layered"]);
    x.keel_clearance_m = num(d, "keel_clearance_m");
    x.area_median_km2 = num(d, "area_median_km2");
    x.precip = num(d, "precip");
    x.temp_sea = num(d, "temp_sea");
    x.lapse_c_per_km = num(d, "lapse_c_per_km");
    x.arable_frac = num(d, "arable_frac");
    x.river_size = num(d, "river_size");
    x.has_river = nb::cast<bool>(d["has_river"]);
    auto opt = [&](const char* k, double& dst) {
        if (d.contains(k) && !d[k].is_none()) dst = num(d, k);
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
    if (d.contains("precip_share") && !d["precip_share"].is_none()) {
        x.precip_share = nb::cast<std::vector<double>>(d["precip_share"]);
    }
    return x;
}

LocalWaterForcing parse_weather_dict(const nb::dict& weather) {
    LocalWaterForcing w;
    w.rain_mm = nb::cast<std::vector<double>>(weather["rain_mm"]);
    w.temp_c = nb::cast<std::vector<double>>(weather["temp_c"]);
    w.reference_temp_c = nb::cast<std::vector<double>>(weather["reference_temp_c"]);
    w.climate_rain_mm = num(weather, "climate_rain_mm");
    w.lapse_c_km = num(weather, "lapse_c_km");
    w.reference_height_m = num(weather, "reference_height_m");
    if (weather.contains("antecedent_rain_mm")) w.antecedent_rain_mm = nb::cast<std::vector<double>>(weather["antecedent_rain_mm"]);
    if (weather.contains("antecedent_temp_c")) w.antecedent_temp_c = nb::cast<std::vector<double>>(weather["antecedent_temp_c"]);
    if (weather.contains("day_seconds")) w.day_seconds = num(weather, "day_seconds");
    return w;
}

nb::dict mesh_to_dict(ChunkSurfaceMesh&& m) {
    const size_t nv = m.rock_y.size();
    const size_t nt = m.hard_face.size();
    const size_t ne = m.constrained_edges.size();
    std::vector<int32_t> flat_edges;
    flat_edges.reserve(ne * 2);
    for (const auto& e : m.constrained_edges) {
        flat_edges.push_back(e[0]);
        flat_edges.push_back(e[1]);
    }

    nb::dict d;
    d["bounds"] = std::array<double, 4>{m.west, m.north, m.east, m.south};
    d["build_ms"] = m.build_ms;
    d["vertex_count"] = nv;
    d["triangle_count"] = nt;
    d["xyz"] = to_np(std::move(m.xyz), {nv, 3});
    d["rock_y"] = to_np(std::move(m.rock_y), {nv});
    d["soil_m"] = to_np(std::move(m.soil_m), {nv});
    d["water_stage_m"] = to_np(std::move(m.water_stage_m), {nv});
    d["signed_depth_m"] = to_np(std::move(m.signed_depth_m), {nv});
    d["water_table_y"] = to_np(std::move(m.water_table_y), {nv});
    d["normals"] = to_np(std::move(m.normals), {nv, 3});
    d["lith"] = to_np(std::move(m.lith), {nv});
    d["mat"] = to_np(std::move(m.mat), {nv});
    d["hard_vertex"] = to_np(std::move(m.hard_vertex), {nv});
    d["triangles"] = to_np(std::move(m.triangles), {nt, 3});
    d["face_normals"] = to_np(std::move(m.face_normals), {nt, 3});
    d["hard_face"] = to_np(std::move(m.hard_face), {nt});
    d["face_zone"] = to_np(std::move(m.face_zone), {nt});
    d["constrained_edges"] = to_np(std::move(flat_edges), {ne, 2});
    return d;
}

}  // namespace

void bind_island_body(nb::module_& m) {
    nb::class_<WaterMomentState>(m, "WaterMomentState")
        .def_ro("day", &WaterMomentState::day)
        .def_ro("seconds", &WaterMomentState::seconds)
        .def_ro("runoff_factor", &WaterMomentState::runoff_factor)
        .def_ro("baseflow_factor", &WaterMomentState::baseflow_factor)
        .def_ro("total_outflow_m3s", &WaterMomentState::total_outflow_m3s)
        .def_ro("total_surface_water_m3", &WaterMomentState::total_surface_water_m3)
        .def_ro("lake_stage_m", &WaterMomentState::lake_stage_m)
        .def_ro("lake_volume_m3", &WaterMomentState::lake_volume_m3)
        .def_ro("lake_area_m2", &WaterMomentState::lake_area_m2)
        .def_ro("lake_outflow_m3s", &WaterMomentState::lake_outflow_m3s)
        .def_ro("cavity_flow_m3s", &WaterMomentState::cavity_flow_m3s);

    nb::class_<IslandBody3D>(m, "IslandBody3D")
        .def_ro("seed", &IslandBody3D::seed)
        .def_ro("node_id", &IslandBody3D::node_id)
        .def_ro("island_id", &IslandBody3D::island_id)
        .def_ro("rows", &IslandBody3D::rows)
        .def_ro("cols", &IslandBody3D::cols)
        .def_ro("x0_m", &IslandBody3D::x0_m)
        .def_ro("z0_m", &IslandBody3D::z0_m)
        .def_ro("spacing_m", &IslandBody3D::spacing_m)
        .def_ro("rim_m", &IslandBody3D::rim_m)
        .def_ro("peak_m", &IslandBody3D::peak_m)
        .def_ro("cliff_m", &IslandBody3D::cliff_m)
        .def_ro("max_shore_m", &IslandBody3D::max_shore_m)
        .def_ro("build_seconds", &IslandBody3D::build_seconds)
        .def_static("build_from_planet", [](nb::dict inp, const PlanetView& pv, nb::handle cfg, int target_island, int threads) {
            const NodeInputs ni = parse_node_inputs(inp);
            Config c_tmp;
            const Config& c = cfg_of(cfg, c_tmp);
            nb::gil_scoped_release rel;
            return IslandBody3D::build_from_planet(ni, pv, c, target_island, threads);
        }, "inp"_a, "planet"_a, "cfg"_a, "target_island"_a = 1, "threads"_a = 8)
        .def("serialize_zib1", [](const IslandBody3D& self) {
            std::vector<uint8_t> bytes;
            {
                nb::gil_scoped_release rel;
                bytes = self.serialize_zib1();
            }
            return nb::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        })
        .def_static("deserialize_zib1", [](nb::bytes b) {
            const auto* ptr = reinterpret_cast<const uint8_t*>(b.c_str());
            const size_t len = b.size();
            double ms = 0.0;
            IslandBody3D out;
            {
                nb::gil_scoped_release rel;
                const auto t0 = std::chrono::steady_clock::now();
                out = IslandBody3D::deserialize_zib1(ptr, len);
                ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            return nb::make_tuple(std::move(out), ms);
        })
        .def("solve_water_moment", [](const IslandBody3D& self, nb::dict weather, int day, double seconds) {
            const LocalWaterForcing w = parse_weather_dict(weather);
            WaterMomentState st;
            double ms = 0.0;
            {
                nb::gil_scoped_release rel;
                const auto t0 = std::chrono::steady_clock::now();
                st = self.solve_water_moment(w, day, seconds);
                ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            return nb::make_tuple(std::move(st), ms);
        }, "weather"_a, "day"_a, "seconds"_a = 27000.0)
        .def("measure_deep_reaches", [](const IslandBody3D& self, const WaterMomentState& water, double threshold_m) {
            std::vector<DeepReachMetric> metrics;
            {
                nb::gil_scoped_release rel;
                metrics = self.measure_deep_reaches(water, threshold_m);
            }
            nb::list out;
            for (const auto& m : metrics) {
                nb::dict d;
                d["reach_id"] = m.reach_id;
                d["threshold_m"] = m.threshold_m;
                d["max_continuous_len_m"] = m.max_continuous_len_m;
                d["mid_wet_width_m"] = m.mid_wet_width_m;
                d["peak_depth_m"] = m.peak_depth_m;
                d["inflow_m3s"] = m.inflow_m3s;
                d["outflow_m3s"] = m.outflow_m3s;
                d["center"] = std::array<double, 2>{m.center_x, m.center_z};
                out.append(d);
            }
            return out;
        }, "water"_a, "threshold_m"_a = 3.0)
        .def("build_chunk_mesh", [](const IslandBody3D& self, int cx, int cz, const WaterMomentState* water, double detail_scale) {
            ChunkSurfaceMesh mesh;
            {
                nb::gil_scoped_release rel;
                mesh = self.build_chunk_mesh(cx, cz, water, detail_scale);
            }
            return mesh_to_dict(std::move(mesh));
        }, "chunk_x"_a, "chunk_z"_a, "water"_a = nb::none(), "detail_scale"_a = 1.0)
        .def("build_window_mesh", [](const IslandBody3D& self, double west, double north, double east, double south,
                                     const WaterMomentState* water, double detail_scale) {
            ChunkSurfaceMesh mesh;
            {
                nb::gil_scoped_release rel;
                mesh = self.build_window_mesh(west, north, east, south, water, detail_scale);
            }
            return mesh_to_dict(std::move(mesh));
        }, "west"_a, "north"_a, "east"_a, "south"_a, "water"_a = nb::none(), "detail_scale"_a = 1.0)
        .def("sample_geology_3d", [](const IslandBody3D& self, double x, double y, double z) {
            const auto gp = self.sample_geology_3d(x, y, z);
            nb::dict d;
            d["mat"] = int(gp.mat);
            d["mat_name"] = std::string(subsurface_mat_name(gp.mat));
            d["inside_island"] = gp.inside_island;
            d["saturated"] = gp.saturated;
            d["ground_y"] = gp.ground_y;
            d["rock_y"] = gp.rock_y;
            d["water_table_y"] = gp.water_table_y;
            d["bottom_y"] = gp.bottom_y;
            d["pore_head_m"] = gp.pore_head_m;
            d["tensile_mpa"] = gp.tensile_mpa;
            d["repose_deg"] = gp.repose_deg;
            d["cavity_id"] = gp.cavity_id;
            return d;
        }, "x"_a, "y"_a, "z"_a)
        .def("sample_cross_section", [](const IslandBody3D& self, double x0, double z0, double x1, double z1,
                                        int nx, int ny, const WaterMomentState* water) {
            GeologicalCrossSection sec;
            {
                nb::gil_scoped_release rel;
                sec = self.sample_cross_section(x0, z0, x1, z1, nx, ny, water);
            }
            nb::dict d;
            d["line"] = std::array<double, 4>{sec.x0, sec.z0, sec.x1, sec.z1};
            d["length_m"] = sec.length_m;
            d["y_min"] = sec.y_min;
            d["y_max"] = sec.y_max;
            d["nx"] = sec.nx;
            d["ny"] = sec.ny;
            d["eval_ms"] = sec.eval_ms;
            const size_t unx = size_t(sec.nx), uny = size_t(sec.ny);
            d["dist_m"] = to_np(std::move(sec.dist_m), {unx});
            d["ground_y"] = to_np(std::move(sec.ground_y), {unx});
            d["rock_y"] = to_np(std::move(sec.rock_y), {unx});
            d["sed_base_y"] = to_np(std::move(sec.sed_base_y), {unx});
            d["gabbro_base_y"] = to_np(std::move(sec.gabbro_base_y), {unx});
            d["skel_top_y"] = to_np(std::move(sec.skel_top_y), {unx});
            d["bottom_y"] = to_np(std::move(sec.bottom_y), {unx});
            d["water_table_y"] = to_np(std::move(sec.water_table_y), {unx});
            d["surface_water_y"] = to_np(std::move(sec.surface_water_y), {unx});
            d["mat_grid"] = to_np(std::move(sec.mat_grid), {uny, unx});
            d["sat_grid"] = to_np(std::move(sec.sat_grid), {uny, unx});
            return d;
        }, "x0"_a, "z0"_a, "x1"_a, "z1"_a, "nx"_a = 320, "ny"_a = 180, "water"_a = nb::none())
        .def("sample_overview_raster", [](const IslandBody3D& self, double west, double north, double east, double south,
                                          int width, int height, const WaterMomentState* water) {
            OverviewRaster ras;
            {
                nb::gil_scoped_release rel;
                ras = self.sample_overview_raster(west, north, east, south, width, height, water);
            }
            const size_t uw = size_t(ras.width), uh = size_t(ras.height);
            nb::dict d;
            d["width"] = ras.width;
            d["height"] = ras.height;
            d["eval_ms"] = ras.eval_ms;
            d["land"] = to_np(std::move(ras.land), {uh, uw});
            d["ground_y"] = to_np(std::move(ras.ground_y), {uh, uw});
            d["soil_m"] = to_np(std::move(ras.soil_m), {uh, uw});
            d["normals"] = to_np(std::move(ras.normals), {uh, uw, 3});
            d["hard_mask"] = to_np(std::move(ras.hard_mask), {uh, uw});
            d["water_depth"] = to_np(std::move(ras.water_depth), {uh, uw});
            d["water_cov"] = to_np(std::move(ras.water_cov), {uh, uw});
            return d;
        }, "west"_a, "north"_a, "east"_a, "south"_a, "width"_a = 960, "height"_a = 576, "water"_a = nb::none())
        .def("summary", [](const IslandBody3D& self) {
            nb::dict d;
            d["seed"] = self.seed;
            d["node_id"] = self.node_id;
            d["island_id"] = self.island_id;
            d["grid_shape"] = std::array<int, 2>{self.rows, self.cols};
            d["origin_m"] = std::array<double, 2>{self.x0_m, self.z0_m};
            d["spacing_m"] = self.spacing_m;
            d["rim_m"] = self.rim_m;
            d["peak_m"] = self.peak_m;
            d["build_seconds"] = self.build_seconds;
            d["reach_count"] = self.reaches.size();
            d["lake_count"] = self.lakes.size();
            d["cavity_count"] = self.cavities.size();
            d["breakline_count"] = self.breaklines.size();

            nb::list rlist;
            for (const auto& r : self.reaches) {
                nb::dict rd;
                rd["id"] = r.id;
                rd["order"] = r.order;
                rd["is_main_stem"] = r.is_main_stem;
                rd["length_m"] = r.length_m;
                rd["into_lake"] = r.into_lake;
                rd["from_lake"] = r.from_lake;
                std::vector<double> pts;
                pts.reserve(r.stations.size() * 6);
                for (const auto& s : r.stations) {
                    pts.insert(pts.end(), {s.x, s.z, s.z_thalweg, s.w_bf_m, s.d_max_m, s.q_mean_m3s});
                }
                rd["stations"] = to_np(std::move(pts), {r.stations.size(), 6});
                rlist.append(rd);
            }
            d["reaches"] = rlist;

            nb::list llist;
            for (const auto& lk : self.lakes) {
                nb::dict ld;
                ld["id"] = lk.id;
                ld["center"] = std::array<double, 2>{lk.cx, lk.cz};
                ld["bounds"] = std::array<double, 4>{lk.west, lk.north, lk.east, lk.south};
                ld["floor_m"] = lk.floor_m;
                ld["spill_m"] = lk.spill_m;
                ld["max_area_m2"] = lk.max_area_m2;
                ld["max_volume_m3"] = lk.max_volume_m3;
                std::vector<double> sh;
                sh.reserve(lk.shoreline.size() * 2);
                for (const auto& p : lk.shoreline) { sh.push_back(p[0]); sh.push_back(p[1]); }
                ld["shoreline"] = to_np(std::move(sh), {lk.shoreline.size(), 2});
                llist.append(ld);
            }
            d["lakes"] = llist;

            nb::list clist;
            for (const auto& cv : self.cavities) {
                nb::dict cd;
                cd["id"] = cv.id;
                cd["kind"] = int(cv.kind);
                cd["open_inlet"] = cv.open_inlet;
                cd["open_outlet"] = cv.open_outlet;
                cd["flow_mean_m3s"] = cv.flow_mean_m3s;
                cd["strike_deg"] = cv.strike_deg;
                cd["dip_deg"] = cv.dip_deg;
                std::vector<double> nds;
                nds.reserve(cv.nodes.size() * 6);
                for (const auto& n : cv.nodes) {
                    nds.insert(nds.end(), {n.x, n.y, n.z, n.rx_m, n.ry_m, n.water_depth_m});
                }
                cd["nodes"] = to_np(std::move(nds), {cv.nodes.size(), 6});
                clist.append(cd);
            }
            d["cavities"] = clist;

            nb::list blist;
            for (const auto& bl : self.breaklines) {
                std::vector<double> bpts;
                bpts.reserve(bl.pts.size() * 3);
                for (const auto& p : bl.pts) bpts.insert(bpts.end(), {p[0], p[1], p[2]});
                blist.append(to_np(std::move(bpts), {bl.pts.size(), 3}));
            }
            d["breaklines"] = blist;
            return d;
        });
}
