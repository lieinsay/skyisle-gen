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
#include "skyisle/island/hydro_input.hpp"
#include "skyisle/island/island_body_3d.hpp"
#include "skyisle/island/island_body_survey.hpp"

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

std::string_view byte_view(const nb::bytes& b) { return {b.c_str(),b.size()}; }

void bind_hydro(nb::module_& m) {
    nb::class_<HydroSource>(m,"HydroSource")
        .def("__init__",[](HydroSource* self,nb::bytes zib,nb::bytes weather,uint64_t seed,int64_t node,
                           int island,std::string sha1,int day,double seconds) {
            const auto inflate=[](const uint8_t* data,size_t size,size_t expected) {
                auto stream=nb::module_::import_("zlib").attr("decompressobj")();
                auto raw=nb::cast<nb::bytes>(stream.attr("decompress")(nb::bytes(data,size),expected+1));
                if (!nb::cast<bool>(stream.attr("eof")) || nb::cast<nb::bytes>(stream.attr("unused_data")).size())
                    throw std::invalid_argument("ZWW: incomplete or trailing compressed data");
                return std::vector<uint8_t>(raw.c_str(),raw.c_str()+raw.size());
            };
            new (self) HydroSource({seed,node,island,sha1,day,seconds},byte_view(zib),byte_view(weather),inflate);
        },"zib"_a,"weather"_a,"seed"_a,"node"_a,"island"_a,"island_sha1"_a,"start_day"_a,"start_seconds"_a)
        .def_ro("zib_sha256",&HydroSource::zib_sha256)
        .def_ro("weather_sha256",&HydroSource::weather_sha256)
        .def("baseline",[](const HydroSource& src,int d,double s) {
            nb::gil_scoped_release rel;
            return src.body.solve_water_moment(src.weather,d,s);
        })
        .def("build",&HydroInput::build,nb::call_guard<nb::gil_scoped_release>())
        .def("decode",[](const HydroSource& src,nb::bytes archive) {
            const auto input=byte_view(archive);
            nb::gil_scoped_release rel;
            return HydroInput::decode(input,src);
        });

    nb::class_<HydroSupply>(m,"HydroSupply")
        .def_ro("rain_mm",&HydroSupply::rain_mm)
        .def_ro("melt_mm",&HydroSupply::melt_mm)
        .def_ro("rain_m3",&HydroSupply::rain_m3)
        .def_ro("fast_m3",&HydroSupply::fast_m3)
        .def_ro("base_m3",&HydroSupply::base_m3)
        .def_ro("lake_rain_m3",&HydroSupply::lake_rain_m3)
        .def_prop_ro("supply_m3",&HydroSupply::supply_m3);
    nb::class_<HydroInput>(m,"HydroInput")
        .def("encode",[](const HydroInput& h) {
            const auto data=h.encode();
            return nb::bytes(data.data(),data.size());
        })
        .def("integrate",&HydroInput::integrate)
        .def("integrate_cell",&HydroInput::integrate_cell)
        .def("integrate_catchment",&HydroInput::integrate_catchment)
        .def("year_budget",[](const HydroInput& h,size_t year) {
            const auto b=h.year_budget(year);
            nb::dict d;
            d["river_m3"]=b.river_m3;
            d["rim_m3"]=b.rim_m3;
            d["unlinked_spill_m3"]=b.unlinked_spill_m3;
            d["lake_loss_m3"]=b.lake_loss_m3;
            d["land_loss_m3"]=b.land_loss_m3;
            d["lake_storage_change_m3"]=b.lake_storage_change_m3;
            d["snow_change_m3"]=b.snow_change_m3;
            d["groundwater_change_m3"]=b.groundwater_change_m3;
            return d;
        })
        .def("summary",[](const HydroInput& h) {
            nb::dict d;
            d["year_days"]=h.year_days;
            d["day_seconds"]=h.day_seconds;
            d["start_day"]=h.identity().start_day;
            d["start_seconds"]=h.identity().start_seconds;
            d["land_m2"]=h.area().land_m2;
            d["lake_m2"]=h.area().lake_m2;
            d["effective_m2"]=h.area().effective_m2;
            d["reference_runoff_ratio"]=h.reference_runoff_ratio();
            d["mean_runoff_mm"]=h.parameters().mean_runoff_mm;
            d["mean_rain_mm"]=h.parameters().mean_rain_mm;
            d["lake_loss_m_day"]=h.parameters().lake_loss_m_day;
            d["rows"]=h.grid().rows;
            d["cols"]=h.grid().cols;
            d["spacing_m"]=h.grid().spacing_m;
            d["cells"]=h.cells().size();
            std::vector<double> catchment_m2;
            for (const auto& a:h.areas()) catchment_m2.push_back(a.land_m2+a.lake_m2);
            d["catchment_m2"]=catchment_m2;
            d["reaches"]=h.reaches();
            d["lakes"]=h.lakes();
            nb::list links;
            for (const auto& e:h.transfers())
                links.append(nb::make_tuple(e.from,e.from_station,e.to,e.to_station,e.cavity,e.fraction));
            d["links"]=links;
            std::vector<std::array<double,3>> rates;
            for (const auto& day:h.days()) rates.push_back(day.rate);
            d["rates"]=rates;
            return d;
        })
        .def("moment",[](const HydroInput& h,int day,double seconds) {
            const auto x=h.moment(day,seconds);
            nb::dict d;
            d["snow_mm"]=x.stores.snow_mm;
            d["fast_mm"]=x.stores.fast_mm*h.area().effective_m2/h.area().land_m2;
            d["slow_mm"]=x.stores.slow_mm*h.area().effective_m2/h.area().land_m2;
            d["rain_mm_day"]=x.rain_mm_day;
            d["runoff_m3s"]=x.runoff_m3s;
            d["base_m3s"]=x.base_m3s;
            d["lake_rain_m3s"]=x.lake_rain_m3s;
            d["lake_loss_m3s"]=x.lake_loss_m3s;
            d["lake_change_m3s"]=x.lake_change_m3s;
            d["lake_volume_m3"]=x.lake_volume_m3;
            d["lake_stage_m"]=x.lake_stage_m;
            d["lake_outflow_m3s"]=x.lake_outflow_m3s;
            d["transfer_m3s"]=x.transfer_m3s;
            d["river_out_m3s"]=x.river_out_m3s;
            d["rim_out_m3s"]=x.rim_out_m3s;
            d["unlinked_spill_m3s"]=x.unlinked_spill_m3s;
            return d;
        });
}

}  // namespace

void bind_island_body(nb::module_& m) {
    nb::class_<WholeIslandBase3D>(m, "WholeIslandBase3D")
        .def_ro("build_ms", &WholeIslandBase3D::build_ms)
        .def_ro("vertex_count", &WholeIslandBase3D::vertex_count)
        .def_ro("triangle_count", &WholeIslandBase3D::triangle_count)
        .def_ro("origin", &WholeIslandBase3D::origin)
        .def_ro("surface_low", &WholeIslandBase3D::surface_low)
        .def_ro("surface_high", &WholeIslandBase3D::surface_high)
        .def_ro("full_low", &WholeIslandBase3D::full_low)
        .def_ro("full_high", &WholeIslandBase3D::full_high)
        .def_ro("hard_cliff_tri_count", &WholeIslandBase3D::hard_cliff_tri_count)
        .def_ro("hard_cliff_area_m2", &WholeIslandBase3D::hard_cliff_area_m2)
        .def("channel_samples", [](const WholeIslandBase3D& self) {
            const size_t n = self.channel_edge_reach.size();
            std::vector<int32_t> rows(n * 4);
            for (size_t i=0; i<n; ++i) {
                rows[4*i] = self.channel_edges[2*i]; rows[4*i+1] = self.channel_edges[2*i+1];
                rows[4*i+2] = self.channel_edge_reach[i]; rows[4*i+3] = self.channel_edge_station[i];
            }
            return to_np(std::move(rows), {n, 4});
        })
        .def("export_water_terrain_bytes", [](const WholeIslandBase3D& self) {
            // 逐字节对齐官方 water_view.py 的 terrain.gz 解压内容：
            //   rel_xyz_f32 [3*N*4] + triangles [3*T*4] + coast_edges [2*Ec*4] + channel_edges [2*Eh*4] + vertex_catchment [N*4]
            const size_t b_xyz = self.rel_xyz_f32.size() * sizeof(float);
            const size_t b_tri = self.triangles.size() * sizeof(uint32_t);
            const size_t b_cst = self.coast_edges.size() * sizeof(uint32_t);
            const size_t b_chn = self.channel_edges.size() * sizeof(uint32_t);
            const size_t b_own = self.vertex_catchment.size() * sizeof(uint32_t);
            std::vector<uint8_t> buf(b_xyz + b_tri + b_cst + b_chn + b_own);
            uint8_t* p = buf.data();
            if (b_xyz) { std::memcpy(p, self.rel_xyz_f32.data(), b_xyz); p += b_xyz; }
            if (b_tri) { std::memcpy(p, self.triangles.data(), b_tri); p += b_tri; }
            if (b_cst) { std::memcpy(p, self.coast_edges.data(), b_cst); p += b_cst; }
            if (b_chn) { std::memcpy(p, self.channel_edges.data(), b_chn); p += b_chn; }
            if (b_own) { std::memcpy(p, self.vertex_catchment.data(), b_own); p += b_own; }
            return nb::bytes(reinterpret_cast<const char*>(buf.data()), buf.size());
        })
        .def("export_water_normals", [](const WholeIslandBase3D& self) {
            // 与地形台同一批实床解析法线。WebGL 归一化有符号字节，顶点索引不变。
            std::vector<int8_t> normals(self.normals_f32.size());
            std::transform(self.normals_f32.begin(), self.normals_f32.end(), normals.begin(),
                [](float f) { return int8_t(std::lround(127.f * std::clamp(f, -1.f, 1.f))); });
            return nb::bytes(reinterpret_cast<const char*>(normals.data()), normals.size());
        })
        .def("export_terrain3d_surface_bytes", [](const WholeIslandBase3D& self) {
            // 地形与地下 3D 透视地表二进制包（FORMAT = 2，含 C++ 连续成因过渡场 vertex_blend_f32）：
            //   rel_xyz_f32 [3*N*4] + soil_wt_f32 [2*N*4] + normals_f32 [3*N*4] + vertex_meta [N*4] +
            //   triangles [3*T*4] + coast_edges [2*Ec*4] + channel_edges [2*Eh*4] + vertex_blend_f32 [4*N*4]
            const size_t b0 = self.rel_xyz_f32.size() * sizeof(float);
            const size_t b1 = self.soil_wt_f32.size() * sizeof(float);
            const size_t b2 = self.normals_f32.size() * sizeof(float);
            const size_t b3 = self.vertex_meta.size() * sizeof(uint32_t);
            const size_t b4 = self.triangles.size() * sizeof(uint32_t);
            const size_t b5 = self.coast_edges.size() * sizeof(uint32_t);
            const size_t b6 = self.channel_edges.size() * sizeof(uint32_t);
            const size_t b7 = self.vertex_blend_f32.size() * sizeof(float);
            std::vector<uint8_t> buf(b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7);
            uint8_t* p = buf.data();
            auto push = [&](const void* src, size_t n) { if (n) { std::memcpy(p, src, n); p += n; } };
            push(self.rel_xyz_f32.data(), b0);
            push(self.soil_wt_f32.data(), b1);
            push(self.normals_f32.data(), b2);
            push(self.vertex_meta.data(), b3);
            push(self.triangles.data(), b4);
            push(self.coast_edges.data(), b5);
            push(self.channel_edges.data(), b6);
            push(self.vertex_blend_f32.data(), b7);
            return nb::bytes(reinterpret_cast<const char*>(buf.data()), buf.size());
        })
        .def("export_terrain3d_subsurface_bytes", [](const WholeIslandBase3D& self) {
            // 地下三维实体二进制包：
            //   1. 空岛底壳与临空壁：bottom_xyz [3*Nb*4], bottom_norm [3*Nb*4], bottom_mat_u32 [Nb*4], bottom_tris [3*Tb*4]
            //   2. 地下三维空间（溶洞/暗河/矿脉/巨洞）：cav_xyz [3*Nc*4], cav_norm [3*Nc*4], cav_meta [Nc*4], cav_tris [3*Tc*4]
            //   3. 地下连续潜水面：wt_xyz [3*Nw*4], wt_norm [3*Nw*4], wt_tris [3*Tw*4]
            //   4. 硬岩山崖特征折线：breakline_xyz [Eb*2*3*4]
            std::vector<uint32_t> bmat32(self.bottom_mat_u8.size());
            for (size_t i = 0; i < bmat32.size(); ++i) bmat32[i] = uint32_t(self.bottom_mat_u8[i]);

            const size_t s_bx = self.bottom_rel_xyz_f32.size() * 4;
            const size_t s_bn = self.bottom_normals_f32.size() * 4;
            const size_t s_bm = bmat32.size() * 4;
            const size_t s_bt = self.bottom_tris.size() * 4;
            const size_t s_cx = self.cavity_rel_xyz_f32.size() * 4;
            const size_t s_cn = self.cavity_normals_f32.size() * 4;
            const size_t s_cm = self.cavity_meta_u32.size() * 4;
            const size_t s_ct = self.cavity_tris.size() * 4;
            const size_t s_wx = self.wt_rel_xyz_f32.size() * 4;
            const size_t s_wn = self.wt_normals_f32.size() * 4;
            const size_t s_wt = self.wt_tris.size() * 4;
            const size_t s_bl = self.breakline_rel_xyz_f32.size() * 4;
            const size_t s_sx = self.strata_xz_f32.size() * 4;
            const size_t s_sy = self.strata_y_f32.size() * 4;
            const size_t s_sa = self.strata_aux_f32.size() * 4;
            const size_t s_sm = self.strata_mat_u32.size() * 4;
            const size_t s_st = self.strata_tris.size() * 4;
            const size_t s_sr = self.strata_rim_edges.size() * 4;

            std::vector<uint8_t> buf(s_bx + s_bn + s_bm + s_bt + s_cx + s_cn + s_cm + s_ct +
                                     s_wx + s_wn + s_wt + s_bl + s_sx + s_sy + s_sa + s_sm + s_st + s_sr);
            uint8_t* p = buf.data();
            auto push = [&](const void* src, size_t n) { if (n) { std::memcpy(p, src, n); p += n; } };
            push(self.bottom_rel_xyz_f32.data(), s_bx);
            push(self.bottom_normals_f32.data(), s_bn);
            push(bmat32.data(), s_bm);
            push(self.bottom_tris.data(), s_bt);
            push(self.cavity_rel_xyz_f32.data(), s_cx);
            push(self.cavity_normals_f32.data(), s_cn);
            push(self.cavity_meta_u32.data(), s_cm);
            push(self.cavity_tris.data(), s_ct);
            push(self.wt_rel_xyz_f32.data(), s_wx);
            push(self.wt_normals_f32.data(), s_wn);
            push(self.wt_tris.data(), s_wt);
            push(self.breakline_rel_xyz_f32.data(), s_bl);
            push(self.strata_xz_f32.data(), s_sx);
            push(self.strata_y_f32.data(), s_sy);
            push(self.strata_aux_f32.data(), s_sa);
            push(self.strata_mat_u32.data(), s_sm);
            push(self.strata_tris.data(), s_st);
            push(self.strata_rim_edges.data(), s_sr);
            return nb::bytes(reinterpret_cast<const char*>(buf.data()), buf.size());
        })
        .def("metadata", [](const WholeIslandBase3D& self) {
            nb::dict d;
            d["build_ms"] = self.build_ms;
            d["origin"] = self.origin;
            d["surface_bounds"] = std::array<std::array<double, 3>, 2>{self.surface_low, self.surface_high};
            d["full_bounds"] = std::array<std::array<double, 3>, 2>{self.full_low, self.full_high};
            d["points"] = self.vertex_count;
            d["triangles"] = self.triangle_count;
            d["coast_edges"] = self.coast_edges.size() / 2;
            d["channel_edges"] = self.channel_edges.size() / 2;
            d["hard_cliff_triangles"] = self.hard_cliff_tri_count;
            d["hard_cliff_area_m2"] = self.hard_cliff_area_m2;
            d["landform_area_m2"] = self.landform_area_m2;
            d["landform_tri_count"] = self.landform_tri_count;
            d["surface_mat_area_m2"] = self.surface_mat_area_m2;
            d["bedrock_mat_area_m2"] = self.bedrock_mat_area_m2;

            d["bottom_vertices"] = self.bottom_mat_u8.size();
            d["bottom_triangles"] = self.bottom_tris.size() / 3;
            d["cavity_vertices"] = self.cavity_meta_u32.size();
            d["cavity_triangles"] = self.cavity_tris.size() / 3;
            d["wt_vertices"] = self.wt_rel_xyz_f32.size() / 3;
            d["wt_triangles"] = self.wt_tris.size() / 3;
            d["breakline_segments"] = self.breakline_rel_xyz_f32.size() / 6;
            d["strata_vertices"] = self.strata_vertex_count;
            d["strata_triangles"] = self.strata_tri_count;
            d["strata_rim_edges"] = self.strata_rim_edge_count;
            d["strata_mean_thick_m"] = self.strata_mean_thick_m;
            d["strata_max_thick_m"] = self.strata_max_thick_m;
            d["strata_volume_km3"] = self.strata_volume_km3;

            nb::list chunks;
            for (int k = 0; k < 256; ++k) {
                const uint32_t s = self.chunk_tri_offsets[k], e = self.chunk_tri_offsets[k + 1];
                if (e <= s) continue;
                nb::dict ck;
                ck["key"] = k;
                ck["min"] = self.chunk_min[k];
                ck["max"] = self.chunk_max[k];
                ck["land"] = std::array<uint32_t, 2>{s * 3, (e - s) * 3};
                chunks.append(ck);
            }
            d["chunks"] = chunks;

            nb::list cats;
            for (const auto& c : self.catchments) {
                nb::dict cd;
                cd["id"] = c.id;
                cd["outlet_node"] = c.outlet_node;
                cd["outlet"] = std::array<double, 3>{
                    self.xyz[size_t(c.outlet_node) * 3],
                    self.xyz[size_t(c.outlet_node) * 3 + 1],
                    self.xyz[size_t(c.outlet_node) * 3 + 2]
                };
                cd["channel_rank"] = c.channel_rank;
                cd["major_scale"] = c.major_scale;
                cd["stream_order"] = c.stream_order;
                cd["headwaters"] = c.headwaters;
                cd["longest_channel_m"] = c.longest_channel_m;
                cd["area_m2"] = c.area_m2;
                cats.append(cd);
            }
            d["catchments"] = cats;

            nb::list hots;
            for (const auto& h : self.hotspots) {
                nb::dict hd;
                hd["landform"] = int(h.landform);
                hd["x"] = h.x; hd["y"] = h.y; hd["z"] = h.z;
                hd["span_m"] = h.span_m;
                hd["metric_value"] = h.metric_value;
                hots.append(hd);
            }
            d["hotspots"] = hots;

            nb::list cavs;
            for (const auto& cv : self.cavity_summaries) {
                nb::dict cd;
                cd["id"] = cv.id;
                cd["kind"] = int(cv.kind);
                cd["open_inlet"] = cv.open_inlet;
                cd["open_outlet"] = cv.open_outlet;
                cd["length_m"] = cv.length_m;
                cd["max_span_m"] = cv.max_span_m;
                cd["vertical_extent_m"] = cv.vertical_extent_m;
                cd["branch_count"] = cv.branch_count;
                cd["min_y"] = cv.min_y;
                cd["max_y"] = cv.max_y;
                cd["mean_burial_m"] = cv.mean_burial_m;
                cd["flow_mean_m3s"] = cv.flow_mean_m3s;
                cd["water_volume_m3"] = cv.water_volume_m3;
                cd["center"] = cv.center;
                cd["inlet"] = cv.inlet;
                cd["outlet"] = cv.outlet;
                cavs.append(cd);
            }
            d["cavities"] = cavs;
            return d;
        });

    nb::class_<WaterMomentState>(m, "WaterMomentState")
        .def_ro("day", &WaterMomentState::day)
        .def_ro("seconds", &WaterMomentState::seconds)
        .def_ro("snow_mm",&WaterMomentState::snow_mm)
        .def_ro("fast_mm",&WaterMomentState::fast_mm)
        .def_ro("slow_mm",&WaterMomentState::slow_mm)
        .def_ro("runoff_mm_day",&WaterMomentState::runoff_mm_day)
        .def_ro("baseflow_mm_day",&WaterMomentState::baseflow_mm_day)
        .def_ro("runoff_factor", &WaterMomentState::runoff_factor)
        .def_ro("baseflow_factor", &WaterMomentState::baseflow_factor)
        .def_ro("total_outflow_m3s", &WaterMomentState::total_outflow_m3s)
        .def_ro("total_surface_water_m3", &WaterMomentState::total_surface_water_m3)
        .def_ro("lake_stage_m", &WaterMomentState::lake_stage_m)
        .def_ro("lake_volume_m3", &WaterMomentState::lake_volume_m3)
        .def_ro("lake_area_m2", &WaterMomentState::lake_area_m2)
        .def_ro("lake_outflow_m3s", &WaterMomentState::lake_outflow_m3s)
        .def_ro("reach_flow_m3s", &WaterMomentState::reach_flow_m3s)
        .def_ro("reach_stage_m", &WaterMomentState::reach_stage_m)
        .def_ro("reach_max_depth_m", &WaterMomentState::reach_max_depth_m)
        .def_ro("topsoil_saturation", &WaterMomentState::topsoil_saturation)
        .def_ro("cavity_flow_m3s", &WaterMomentState::cavity_flow_m3s);

    bind_hydro(m);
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
        .def_ro("mean_rain_mm", &IslandBody3D::mean_rain_mm)
        .def_ro("ref_height_m", &IslandBody3D::ref_height_m)
        .def_ro("lapse_c_km", &IslandBody3D::lapse_c_km)
        .def_ro("peak_m", &IslandBody3D::peak_m)
        .def_ro("alluvial_banks", &IslandBody3D::alluvial_banks)
        .def_ro("subsurface_network", &IslandBody3D::subsurface_network)
        .def("stream_edges", &IslandBody3D::stream_edges, "water"_a)
        .def_prop_ro("sediment_beds_m", [](const IslandBody3D& b) {
            const auto& s=b.strat;
            return std::array<double,4>{s.t_cap*s.scale,s.bed_lime*s.scale,s.bed_marl*s.scale,s.bed_phase*s.scale};
        })
        .def("bank_lines", &IslandBody3D::bank_lines)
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
        .def("serialize_zib1", [](const IslandBody3D& self, bool paged) {
            std::vector<uint8_t> bytes;
            {
                nb::gil_scoped_release rel;
                bytes = self.serialize_zib1(paged);
            }
            return nb::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        }, "paged"_a=false)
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
        .def("lake_profile_path", &lake_profile_path, "lake"_a, "x"_a, "z"_a,
             nb::call_guard<nb::gil_scoped_release>())
        .def("river_axis", [](const IslandBody3D& self, int id, ArrD1 arc) {
            const auto& reach = self.reaches.at(id);
            const size_t n = arc.shape(0);
            std::vector<double> rows(n * 4);
            for (size_t i = 0; i < n; ++i) {
                const auto p = sample_river_axis(reach, arc(i));
                rows[i*4] = p.x; rows[i*4+1] = p.z; rows[i*4+2] = p.nx; rows[i*4+3] = p.nz;
            }
            return to_np(std::move(rows), {n, 4});
        }, "reach"_a, "arc"_a)
        .def("water_profile", [](const IslandBody3D& self, ArrD2 points, const WaterMomentState& water) {
            if (points.shape(1) != 2) throw std::invalid_argument("expected x,z pairs");
            const size_t count = points.shape(0);
            std::vector<double> rows(count * 4);
            {
                nb::gil_scoped_release release;
                for (size_t i = 0; i < count; ++i) {
                    const double x = points(i, 0), z = points(i, 1);
                    if (!std::isfinite(x) || !std::isfinite(z)) throw std::invalid_argument("nonfinite profile");
                    const auto s = self.sample_hydraulic_surface(x, z);
                    const auto w = self.evaluate_continuous_water(x, z, s, water);
                    double* row = rows.data() + i * 4;
                    row[0] = s.original_rock_y; row[1] = s.ground_y;
                    row[2] = w.first; row[3] = s.land ? w.second : -1.;
                }
            }
            return to_np(std::move(rows), {count, 4});
        }, "points"_a, "water"_a)
        .def("survey_rivers", [](const IslandBody3D& self, const WaterMomentState& water, double x, double z) {
            RiverSurvey survey;
            {
                nb::gil_scoped_release rel;
                survey = survey_island_rivers(self, water, x, z);
            }
            nb::dict result;
            nb::list rivers;
            for (const auto& line : survey.sections) {
                nb::list sections;
                for (const auto& s : line) {
                    nb::dict item;
                    item["along_m"] = s.along_m;
                    item["width_m"] = s.width_m;
                    item["max_depth_m"] = s.max_depth_m;
                    sections.append(item);
                }
                nb::dict river;
                river["reach"] = line.front().reach;
                river["stations"] = sections;
                rivers.append(river);
            }
            result["rivers"] = rivers;
            if (std::isfinite(x) && std::isfinite(z)) {
                const auto& p = survey.pool;
                nb::dict pool;
                pool["continuous_3m_len_m"] = p.max_continuous_len_m;
                pool["mid_width_m"] = p.mid_wet_width_m;
                pool["peak_depth_m"] = p.peak_depth_m;
                pool["flow_m3s"] = p.inflow_m3s;
                pool["outflow_m3s"] = p.outflow_m3s;
                result["deep_pool"] = pool;
            }
            return result;
        }, "water"_a, "x"_a, "z"_a)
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
        .def("sample_surface", [](const IslandBody3D& self, double x, double z) {
            const auto s = self.sample_surface(x, z);
            nb::dict d;
            d["land"] = s.land;
            d["coast_dist_m"] = s.coast_dist_m;
            d["ground_y"] = s.ground_y;
            d["rock_y"] = s.rock_y;
            d["soil_m"] = s.soil_m;
            d["alluvium_m"] = s.alluvium_m;
            d["talus_m"] = s.talus_m;
            const double sc = std::max(1e-6, self.strat.scale);
            const double sed_base_y = std::min(s.rock_y, std::max(s.skel_top_y, s.strat_top_y - self.strat.t_sed * sc));
            const double gab_base_y = std::min(sed_base_y, std::max(s.skel_top_y, s.strat_top_y - (self.strat.t_sed + self.strat.t_gab) * sc));
            d["water_table_y"] = s.water_table_y;
            d["strat_top_y"] = s.strat_top_y;
            d["sed_base_y"] = sed_base_y;
            d["gabbro_base_y"] = gab_base_y;
            d["skel_top_y"] = s.skel_top_y;
            d["bottom_y"] = s.bottom_y;
            d["slope_deg"] = s.slope_deg;
            d["macro_slope_deg"] = s.macro_slope_deg;
            d["ridge_convex_m"] = s.ridge_convex_m;
            d["chan_valley_w"] = s.chan_valley_w;
            d["lake_basin_w"] = s.lake_basin_w;
            d["normal"] = std::array<double, 3>{s.nx, s.ny, s.nz};
            d["surface_mat"] = int(s.surface_mat);
            d["bedrock_lith"] = int(s.bedrock_lith);
            d["zone"] = int(s.zone);
            d["reach_id"] = s.reach_id;
            d["reach_s_m"] = s.reach_s_m;
            d["reach_n_m"] = s.reach_n_m;
            d["lake_id"] = s.lake_id;
            return d;
        }, "x"_a, "z"_a)
        .def("evaluate_water_at", [](const IslandBody3D& self, double x, double z, const WaterMomentState& water, double query_bed_y) {
            const auto s = self.sample_surface(x, z);
            int32_t lake = -1;
            const auto [stg, sdep] = self.evaluate_continuous_water(x, z, s, water, &lake, query_bed_y);
            nb::dict d;
            d["ground_y"] = s.ground_y;
            d["stage_m"] = stg;
            d["signed_depth_m"] = sdep;
            d["depth_m"] = std::max(0.0, sdep);
            d["lake_id"] = lake;
            return d;
        }, "x"_a, "z"_a, "water"_a, "query_bed_y"_a = std::numeric_limits<double>::quiet_NaN())
        // 同一实床、同一水情，独立量取河槽下切和合成前的湖面，不能按合成后的水体标签筛掉水墙。
        .def("survey_shores", [](const IslandBody3D& self, ArrD2 points, const WaterMomentState& water, bool dynamic, bool source) {
            if (points.shape(1) != 2) throw std::invalid_argument("expected x,z pairs");
            const size_t count = points.shape(0);
            const size_t stride = source ? 14 : dynamic ? 10 : 7;
            std::vector<double> rows(count * stride);
            {
                nb::gil_scoped_release release;
                for (size_t i = 0; i < count; ++i) {
                    const double x = points(i, 0), z = points(i, 1);
                    if (!std::isfinite(x) || !std::isfinite(z)) throw std::invalid_argument("nonfinite survey point");
                    WaterSection section;
                    const auto s = (source || dynamic) ? self.sample_hydraulic_surface(x, z) : self.sample_surface(x, z);
                    double current = 1.;
                    int32_t lake = -1;
                    int flooded = 0;
                    const auto w = self.evaluate_continuous_water(x, z, s, water, &lake,
                        std::numeric_limits<double>::quiet_NaN(), false, &flooded, &current, source ? &section : nullptr);
                    double* row = rows.data() + i * stride;
                    row[0] = s.ground_y; row[1] = s.slope_deg; row[2] = s.reach_id;
                    row[3] = w.first; row[4] = w.second; row[5] = lake; row[6] = flooded;
                    if (source) {
                        row[10] = section.reach; row[11] = section.along_m;
                        row[12] = section.lateral_m; row[13] = section.stage_m;
                    }
                    if (dynamic || source) {
                        row[7] = s.reach_s_m; row[8] = s.reach_n_m; row[9] = current;
                    }
                }
            }
            return to_np(std::move(rows), {count, stride});
        }, "points"_a, "water"_a, "dynamic"_a = false, "source"_a = false)
        .def("undiverted_moment", [](const IslandBody3D& self, nb::dict forcing, int day, double seconds) {
            auto control = self;
            for (auto& r : control.reaches) r.into_cavity = r.from_cavity = -1;
            return control.solve_water_moment(parse_weather_dict(forcing), day, seconds);
        })
        .def("survey_water", [](const IslandBody3D& self, ArrD2 points, const WaterMomentState& water) {
            if (points.shape(1) != 2) throw std::invalid_argument("expected x,z pairs");
            const size_t count = points.shape(0);
            std::vector<double> rows(count * 7);
            {
                nb::gil_scoped_release release;
                for (size_t i = 0; i < count; ++i) {
                    const double x = points(i, 0), z = points(i, 1);
                    if (!std::isfinite(x) || !std::isfinite(z)) throw std::invalid_argument("nonfinite survey point");
                    auto s = self.sample_hydraulic_surface(x, z);
                    int32_t lake = -1;
                    const auto w = self.evaluate_continuous_water(x, z, s, water, &lake);
                    double* row = rows.data() + i * 7;
                    row[0] = s.ground_y; row[1] = s.river_cut_m; row[2] = s.reach_id;
                    row[3] = w.first; row[4] = w.second;
                    if (s.reach_id >= 0) {
                        s.reach_id = -1;
                        self.evaluate_continuous_water(x, z, s, water, &lake);
                    }
                    row[5] = lake; row[6] = s.reach_s_m;
                }
            }
            return to_np(std::move(rows), {count, 7});
        }, "points"_a, "water"_a)
        .def("build_whole_island_base", [](const IslandBody3D& self, int threads, double tile_size_m) {
            WholeIslandBase3D out;
            {
                nb::gil_scoped_release rel;
                out = self.build_whole_island_base(threads, tile_size_m);
            }
            return out;
        }, "threads"_a = 8, "tile_size_m"_a = 512.0)
        .def("evaluate_water_view_frame", [](const IslandBody3D& self, const WholeIslandBase3D& base,
                                             const WaterMomentState& water, double rain_today_mm) {
            WholeWaterFrame3D fr;
            {
                nb::gil_scoped_release rel;
                fr = self.evaluate_water_view_frame(base, water, rain_today_mm);
            }
            nb::dict d;
            d["eval_ms"] = fr.eval_ms;
            d["cell_count"] = fr.cell_count;
            d["water_vertices"] = fr.water_vertices;
            d["split_shores"] = fr.split_shores;
            d["lake_count"] = fr.lake_count;
            d["small_basin_count"] = fr.small_basin_count;
            d["river_area_gt_1cm_m2"] = fr.river_area_gt_1cm_m2;
            d["river_area_gt_1m_m2"] = fr.river_area_gt_1m_m2;
            d["river_area_gt_3m_m2"] = fr.river_area_gt_3m_m2;
            d["surface_bytes"] = nb::bytes(reinterpret_cast<const char*>(fr.surface_payload.data()), fr.surface_payload.size());
            d["cells_bytes"] = nb::bytes(reinterpret_cast<const char*>(fr.cells_payload.data()), fr.cells_payload.size());
            d["bodies_bytes"] = nb::bytes(reinterpret_cast<const char*>(fr.bodies_f64.data()), fr.bodies_f64.size() * sizeof(double));
            d["chunk_water_offset"] = fr.chunk_water_offset;
            d["chunk_water_count"] = fr.chunk_water_count;
            d["chunk_max_y"] = fr.chunk_max_y;
            d["catchment_flowing_edges"] = fr.catchment_flowing_edges;
            d["catchment_wet_area_m2"] = fr.catchment_wet_area_m2;

            nb::list plist;
            for (const auto& p : fr.pipes) {
                nb::dict pd;
                pd["id"] = p.id;
                pd["inlet_node"] = p.inlet_node;
                pd["spring_node"] = p.spring_node;
                pd["inlet"] = p.inlet;
                pd["spring"] = p.spring;
                pd["inlet_cell"] = p.inlet_cell;
                pd["spring_cell"] = p.spring_cell;
                pd["length_m"] = p.length_m;
                pd["side_m"] = p.side_m;
                pd["covered"] = p.covered;
                pd["stock_m3"] = p.stock_m3;
                pd["return_m3s"] = p.return_m3s;
                if (!p.covered) {
                    nb::dict bef;
                    bef["cells"] = p.before_cells;
                    bef["crossings"] = p.before_crossings;
                    pd["before"] = bef;
                }
                nb::dict aft;
                aft["cells"] = p.after_cells;
                aft["crossings"] = p.after_crossings;
                pd["after"] = aft;
                plist.append(pd);
            }
            d["pipes"] = plist;
            return d;
        }, "base"_a, "water"_a, "rain_today_mm"_a = 0.0)
        .def("sample_geology_3d", [](const IslandBody3D& self, double x, double y, double z, const WaterMomentState* water) {
            const auto gp = self.sample_geology_3d(x, y, z, water);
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
            d["ksat_m_day"] = gp.ksat_m_day;
            d["cavity_id"] = gp.cavity_id;
            return d;
        }, "x"_a, "y"_a, "z"_a, "water"_a = nb::none())
        .def("sample_voxel_geology", [](const IslandBody3D& self, double cx, double cz,
                                        double span_xz_m, double voxel_m, int max_ny, int threads) {
            VoxelGeologyVolume vol;
            {
                nb::gil_scoped_release rel;
                vol = self.sample_voxel_geology(cx, cz, span_xz_m, voxel_m, max_ny, threads);
            }
            nb::dict d;
            d["x0"] = vol.x0;
            d["y0"] = vol.y0;
            d["z0"] = vol.z0;
            d["voxel_m"] = vol.voxel_m;
            d["nx"] = vol.nx;
            d["ny"] = vol.ny;
            d["nz"] = vol.nz;
            d["surface_min_y"] = vol.surface_min_y;
            d["surface_max_y"] = vol.surface_max_y;
            d["eval_ms"] = vol.eval_ms;
            d["mat_counts"] = vol.mat_counts;
            d["rg_bytes"] = nb::bytes(reinterpret_cast<const char*>(vol.rg_vol.data()), vol.rg_vol.size());
            return d;
        }, "center_x"_a, "center_z"_a, "span_xz_m"_a = 256.0, "voxel_m"_a = 4.0, "max_ny"_a = 112, "threads"_a = 8)
        .def("sample_cross_section", [](const IslandBody3D& self, double x0, double z0, double x1, double z1,
                                        int nx, int ny, const WaterMomentState* water, double y_min, double y_max) {
            GeologicalCrossSection sec;
            {
                nb::gil_scoped_release rel;
                sec = self.sample_cross_section(x0, z0, x1, z1, nx, ny, water, y_min, y_max);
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
        }, "x0"_a, "z0"_a, "x1"_a, "z1"_a, "nx"_a = 320, "ny"_a = 180, "water"_a = nb::none(),
           "y_min"_a = 0., "y_max"_a = 0.)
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
                rd["is_ephemeral"] = r.is_ephemeral;
                rd["length_m"] = r.length_m;
                rd["into_lake"] = r.into_lake;
                rd["from_lake"] = r.from_lake;
                rd["into_cavity"] = r.into_cavity;
                rd["from_cavity"] = r.from_cavity;
                rd["sink_station"] = r.sink_station;
                rd["spring_station"] = r.spring_station;
                rd["down_reach"] = r.down_reach;
                rd["down_station"] = r.down_station;
                std::vector<double> pts, ground;
                pts.reserve(r.stations.size() * 6);
                ground.reserve(r.stations.size());
                for (const auto& s : r.stations) {
                    pts.insert(pts.end(), {s.x, s.z, s.z_thalweg, s.w_bf_m, s.d_max_m, s.q_mean_m3s});
                    ground.push_back(s.z_orig);
                }
                rd["stations"] = to_np(std::move(pts), {r.stations.size(), 6});
                rd["station_ground_m"] = to_np(std::move(ground), {r.stations.size()});
                std::vector<double> sections;
                sections.reserve(r.stations.size() * 6);
                for (const auto& s : r.stations)
                    sections.insert(sections.end(), {s.s_m, s.d_bf_m, s.w_fp_m, s.q_bf_m3s, s.curvature, s.asymmetry});
                rd["sections"] = to_np(std::move(sections), {r.stations.size(), 6});
                std::vector<double> sediment;
                for (const auto& s:r.stations)
                    sediment.insert(sediment.end(),{s.d50_mm,double(s.hard_left),double(s.hard_right)});
                rd["bank_material"] = to_np(std::move(sediment), {r.stations.size(),3});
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
                ld["out_reach"] = lk.out_reach;
                ld["outlet_crest_s_m"] = lk.outlet_crest_s_m;
                ld["outlet_width_m"] = lk.outlet_width_m;
                ld["mean_inflow_m3s"] = lk.mean_inflow_m3s;
                ld["level_curve_m"] = lk.level_curve_m;
                ld["area_curve_m2"] = lk.area_curve_m2;
                ld["vol_curve_m3"] = lk.vol_curve_m3;
                ld["natural_flood_ceiling_m"] = lk.natural_flood_ceiling_m();
                ld["outlet"] = std::array<double, 2>{lk.outlet_x, lk.outlet_z};
                ld["max_area_m2"] = lk.max_area_m2;
                ld["max_volume_m3"] = lk.max_volume_m3;
                std::vector<double> sh;
                sh.reserve(lk.shoreline.size() * 2);
                for (const auto& p : lk.shoreline) { sh.push_back(p[0]); sh.push_back(p[1]); }
                ld["shoreline"] = to_np(std::move(sh), {lk.shoreline.size(), 2});
                ld["shore_loops"] = lk.shore_loops;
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
                nb::list branches;
                for (const auto& branch : cv.branches) {
                    std::vector<double> xyz;
                    for (const auto& a : branch)
                        xyz.insert(xyz.end(), {a.x,a.y,a.z,a.rx_m,a.ry_m,a.water_depth_m});
                    branches.append(to_np(std::move(xyz), {branch.size(),6}));
                }
                cd["branches"] = branches;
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
            nb::list kinds;
            for (const auto &bl:self.breaklines) kinds.append(int(bl.kind));
            d["breakline_kinds"]=kinds;
            return d;
        });

    nb::class_<IslandWaterCalendar>(m, "IslandWaterCalendar")
        .def("__init__", [](IslandWaterCalendar* calendar, const IslandBody3D& body, nb::dict weather, int first_day) {
            new (calendar) IslandWaterCalendar(body, parse_weather_dict(weather), first_day);
        }, "body"_a, "weather"_a, "first_day"_a = 0, nb::keep_alive<1, 2>())
        .def_prop_ro("indexed_days", &IslandWaterCalendar::indexed_days)
        .def("solve", [](IslandWaterCalendar& calendar, int day, double seconds) {
            nb::gil_scoped_release rel;
            return calendar.solve(day, seconds);
        }, "day"_a, "seconds"_a);
}
