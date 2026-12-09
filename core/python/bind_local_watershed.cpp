#include <nanobind/nanobind.h>
#include "skyisle/island/bank_curve.hpp"
#include <nanobind/stl/array.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <numeric>
#include <memory>
#include "bind_util.hpp"
#include "skyisle/island/local_watershed.hpp"
#include "skyisle/island/local_lakes.hpp"
#include "skyisle/island/local_passages.hpp"
#include "skyisle/island/local_bedload.hpp"
#include "skyisle/island/reach_landform.hpp"
#include "skyisle/island/colluvial_storm.hpp"
#include "skyisle/island/local_rock_detail.hpp"
#include "skyisle/island/generate.hpp"
#include "skyisle/island/contact_solution.hpp"
namespace nb=nanobind;
using namespace skyisle;using namespace skyisle::island;
namespace {
nb::list lake_readings(const std::vector<RetainedLake>& lakes) {
    nb::list result;
    for (const auto& l:lakes) {
        nb::dict row;
        row["id"]=l.id; row["x"]=l.x; row["z"]=l.z; row["cells"]=l.cells;
        row["level_m"]=l.level; row["spill_m"]=l.spill; row["bottom_m"]=l.bottom;
        row["area_m2"]=l.area; row["volume_m3"]=l.volume;
        row["bounds"]=std::array<double,4>{l.min_x,l.max_x,l.min_z,l.max_z};
        result.append(row);
    }
    return result;
}
nb::dict exposed_rock_ledger(const RockDetailLedger& r) {
    nb::dict out;
    out["redistributed_m3"]=r.redistributed_m3;out["residual_m3"]=r.residual_m3;
    out["maximum_cut_m"]=r.maximum_cut_m;out["maximum_rise_m"]=r.maximum_rise_m;
    out["area_weighted_rms_m"]=r.area_weighted_rms_m;out["changed_nodes"]=r.changed_nodes;
    out["unused_positive_m3"]=r.unused_positive_m3;out["unused_negative_m3"]=r.unused_negative_m3;
    return out;
}
LocalWaterForcing climate_forcing(const nb::dict&weather){
    LocalWaterForcing w;w.rain_mm=nb::cast<std::vector<double>>(weather["rain_mm"]);w.temp_c=nb::cast<std::vector<double>>(weather["temp_c"]);
    w.reference_temp_c=nb::cast<std::vector<double>>(weather["reference_temp_c"]);
    w.climate_rain_mm=num(weather,"climate_rain_mm");w.lapse_c_km=num(weather,"lapse_c_km");w.reference_height_m=num(weather,"reference_height_m");
    if(weather.contains("antecedent_rain_mm"))w.antecedent_rain_mm=nb::cast<std::vector<double>>(weather["antecedent_rain_mm"]);
    if(weather.contains("antecedent_temp_c"))w.antecedent_temp_c=nb::cast<std::vector<double>>(weather["antecedent_temp_c"]);
    if(weather.contains("day_seconds"))w.day_seconds=num(weather,"day_seconds");
    return w;
}
nb::dict mapped_passages_dict(const LocalMappedPassages& mapped) {
    nb::list pipes;
    for (const auto& pipe : mapped.pipes) {
        nb::dict item;
        item["inlet_node"] = pipe.inlet_node;
        item["spring_node"] = pipe.spring_node;
        item["mapped_length_m"] = pipe.mapped_length_m;
        item["side_m"] = pipe.side_m;
        item["manning_n"] = pipe.manning_n;
        if (pipe.covered_flux_m_s > 0) {
            item["covered_flux_m_s"] = pipe.covered_flux_m_s;
            item["specific_yield"] = pipe.specific_yield;
            item["ground_speed_m_s"] = pipe.ground_speed_m_s;
            item["covered_nodes"] = nb::cast(pipe.covered_nodes);
            if (!pipe.covered_weights.empty()) {
                item["covered_weights"] = nb::cast(pipe.covered_weights);
                item["covered_soil_per_area"] = nb::cast(pipe.covered_soil_per_area);
            }
        }
        pipes.append(item);
    }
    nb::dict result;
    result["pipes"] = std::move(pipes);
    result["portal_nodes"] = nb::cast(mapped.portal_nodes);
    return result;
}
StratRec strat(const nb::dict&d) {
    StratRec s;s.on=true;
    s.t_cap=num(d,"t_cap");s.t_sed=num(d,"t_sed");s.t_gab=num(d,"t_gab");
    s.bed_lime=num(d,"bed_lime");s.bed_marl=num(d,"bed_marl");s.bed_phase=num(d,"bed_phase");
    s.scale=num(d,"scale");if(d.contains("exhume"))s.exhume=num(d,"exhume");return s;
}
nb::dict strat_dict(const StratRec&s) {
    nb::dict d;d["t_cap"]=s.t_cap;d["t_sed"]=s.t_sed;d["t_gab"]=s.t_gab;d["bed_lime"]=s.bed_lime;d["bed_marl"]=s.bed_marl;d["bed_phase"]=s.bed_phase;d["scale"]=s.scale;d["exhume"]=s.exhume;return d;
}
nb::dict state(const LocalMesh&m) {
    std::vector<double>nodes,ta,edge_metrics,cell_metrics,face_metrics;std::vector<int32_t>triangles,edges,cell_offsets{0},cell_vertices,faces;
    for(const auto&v:m.nodes)nodes.insert(nodes.end(),{v.x,v.z,v.rock,v.soil,v.top,v.floor,v.area,v.runoff_mm,v.rain_mm,v.pet_mm,v.bfi,double(v.source_cell),double(v.boundary)});
    for(const auto&t:m.triangles){triangles.insert(triangles.end(),{t.a,t.b,t.c,t.cell});ta.push_back(t.area);}
    for(const auto&e:m.edges){edges.insert(edges.end(),{e.a,e.b});edge_metrics.insert(edge_metrics.end(),{e.length,e.width});}
    for(const auto&c:m.cells){cell_metrics.insert(cell_metrics.end(),{c.x,c.z,c.area,double(c.source_cell)});cell_vertices.insert(cell_vertices.end(),c.vertices.begin(),c.vertices.end());cell_offsets.push_back(int(cell_vertices.size()));}
    for(const auto&f:m.faces){faces.insert(faces.end(),{f.a,f.b,f.u,f.v});face_metrics.insert(face_metrics.end(),{f.length,f.distance});}
    nb::dict d;d["nodes"]=to_np(std::move(nodes),{m.nodes.size(),13});d["triangles"]=to_np(std::move(triangles),{m.triangles.size(),4});d["triangle_area"]=arr(ta);
    d["edges"]=to_np(std::move(edges),{m.edges.size(),2});d["edge_metrics"]=to_np(std::move(edge_metrics),{m.edges.size(),2});
    d["cell_metrics"]=to_np(std::move(cell_metrics),{m.cells.size(),4});d["cell_offsets"]=arr(cell_offsets);d["cell_vertices"]=arr(cell_vertices);
    d["faces"]=to_np(std::move(faces),{m.faces.size(),4});d["face_metrics"]=to_np(std::move(face_metrics),{m.faces.size(),2});
    d["island"]=m.island;d["refinement"]=m.refinement;d["source_res"]=m.source_res;d["porosity"]=m.porosity;d["strat"]=strat_dict(m.strat);d["hydraulic"]=m.hydraulic;d["hydraulic_split_cells"]=m.hydraulic_split_cells;return d;
}
LocalMesh restore(const nb::dict&d) {
    LocalMesh m;m.island=nb::cast<int>(d["island"]);m.refinement=nb::cast<int>(d["refinement"]);m.source_res=num(d,"source_res");m.porosity=num(d,"porosity");m.strat=strat(nb::cast<nb::dict>(d["strat"]));
    if(d.contains("hydraulic"))m.hydraulic=nb::cast<bool>(d["hydraulic"]);if(d.contains("hydraulic_split_cells"))m.hydraulic_split_cells=nb::cast<int>(d["hydraulic_split_cells"]);
    auto nodes=dv(d,"nodes"),areas=dv(d,"triangle_area"),em=dv(d,"edge_metrics"),cm=dv(d,"cell_metrics"),fm=dv(d,"face_metrics");
    auto triangles=anyvec<int32_t>(d["triangles"]),edges=anyvec<int32_t>(d["edges"]),offset=anyvec<int32_t>(d["cell_offsets"]),vertices=anyvec<int32_t>(d["cell_vertices"]),faces=anyvec<int32_t>(d["faces"]);
    if(nodes.size()%13 || triangles.size()%4 || edges.size()%2 || cm.size()%4 || faces.size()%4 || areas.size()*4!=triangles.size() || edges.size()!=em.size() || faces.size()!=fm.size()*2 || offset.size()!=cm.size()/4+1)
        throw std::invalid_argument("local state: invalid array sizes");
    for(size_t j=0;j<nodes.size();j+=13){const auto*p=nodes.data()+j;LocalNode n;n.x=p[0];n.z=p[1];n.rock=p[2];n.soil=p[3];n.top=p[4];n.floor=p[5];n.area=p[6];n.runoff_mm=p[7];n.rain_mm=p[8];n.pet_mm=p[9];n.bfi=p[10];n.source_cell=int(p[11]);n.boundary=p[12]!=0;m.nodes.push_back(n);}
    for(size_t j=0;j<cm.size();j+=4){LocalCell c;c.x=cm[j];c.z=cm[j+1];c.area=cm[j+2];c.source_cell=int(cm[j+3]);const int k=int(j/4);if(offset[k]<0 || offset[k+1]>int(vertices.size()))throw std::invalid_argument("local state: invalid cell offsets");c.vertices.assign(vertices.begin()+offset[k],vertices.begin()+offset[k+1]);m.cells.push_back(std::move(c));}
    for(size_t j=0;j<triangles.size();j+=4){const int cell=triangles[j+3];if(cell<0 || cell>=int(m.cells.size()))throw std::invalid_argument("local state: invalid triangle cell");m.cells[cell].triangles.push_back(int(m.triangles.size()));m.triangles.push_back({triangles[j],triangles[j+1],triangles[j+2],cell,areas[j/4]});}
    m.offsets.assign(m.nodes.size()+1,0);
    for(size_t j=0;j<edges.size();j+=2){const int a=edges[j],b=edges[j+1];if(a<0 || b<0 || a>=int(m.nodes.size()) || b>=int(m.nodes.size()))throw std::invalid_argument("local state: invalid edge");m.edges.push_back({a,b,em[j],em[j+1]});++m.offsets[a+1];++m.offsets[b+1];}
    std::partial_sum(m.offsets.begin(),m.offsets.end(),m.offsets.begin());auto cursor=m.offsets;m.adjacent.resize(m.offsets.back());m.edge_index.resize(m.offsets.back());
    for(size_t j=0;j<m.edges.size();++j){const auto&e=m.edges[j];for(auto p:{std::pair<int,int>{e.a,e.b},{e.b,e.a}}){const int at=cursor[p.first]++;m.adjacent[at]=p.second;m.edge_index[at]=int(j);}}
    for(size_t j=0;j<faces.size();j+=4)m.faces.push_back({faces[j],faces[j+1],faces[j+2],faces[j+3],fm[j/2],fm[j/2+1]});
    return m;
}
}
nb::dict watershed_water_dict(const LocalWaterResult& water) {
    nb::dict row;
    row["day"] = water.moment_day;
    row["seconds"] = water.moment_seconds;
    row["pipe_count"] = water.finite_pipes.size();
    nb::list pipes;
    for (const auto& p : water.finite_pipes) {
        nb::dict item;
        item["inlet_node"] = p.inlet_node;
        item["spring_node"] = p.spring_node;
        item["inlet"] = p.inlet;
        item["spring"] = p.spring;
        item["length_m"] = p.length_m;
        item["side_m"] = p.side_m;
        item["covered"] = p.covered;
        item["moment_m3"] = p.moment_m3;
        item["moment_return_m3s"] = p.moment_return_m3s;
        pipes.append(item);
    }
    row["finite_pipes"] = std::move(pipes);
    row["initial_m3"] = water.initial;
    row["input_m3"] = water.input;
    row["outlet_m3"] = water.outlet;
    row["final_m3"] = water.final;
    row["residual_m3"] = water.residual;
    row["moment_stage"] = arr(water.moment_stage);
    row["moment_low"] = arr(water.moment_low);
    row["moment_volume"] = arr(water.moment_volume);
    row["moment_flow"] = arr(water.moment_flow);
    return row;
}

void watershed_sediment_fields(nb::dict& fields, const LocalSolidLedger& ledger) {
    if (!ledger.final_sediment_receiver.empty()) {
        fields["final_sediment_receiver"] = arr(ledger.final_sediment_receiver);
        fields["final_bed_solid_in_m3yr"] = arr(ledger.final_bed_solid_in_m3yr);
        fields["final_bed_solid_out_m3yr"] = arr(ledger.final_bed_solid_out_m3yr);
        fields["final_lake_bed_transfer_m3yr"] = arr(ledger.final_lake_bed_transfer_m3yr);
    }
    if (!ledger.final_sediment_secondary.empty()) {
        fields["final_sediment_secondary"] = arr(ledger.final_sediment_secondary);
        fields["final_sediment_secondary_fraction"] = arr(ledger.final_sediment_secondary_fraction);
    }
    if (!ledger.final_washload_source_m3yr.empty()) fields["final_washload_source_m3yr"] = arr(ledger.final_washload_source_m3yr);
    if (!ledger.direct_alluvium_m.empty()) {
        fields["direct_alluvium_m"] = arr(ledger.direct_alluvium_m);
        fields["labeled_solid_added_m3"] = ledger.labeled_solid_added_m3;
        fields["labeled_solid_removed_m3"] = ledger.labeled_solid_removed_m3;
    }
}

void bind_local_watershed(nb::module_& module) {
    module.attr("watershed_weather_archive_version")=2;
    module.attr("WATER_VIEW_FORMAT")=8;
    module.def("carbonate_remaining_deficit",&carbonate_remaining_deficit);
    module.def("survey_reach_water",[](nb::handle station,nb::handle lateral,nb::handle bed,double q,double roughness,double slope){
        const auto s=anyvec<double>(station),x=anyvec<double>(lateral),z=anyvec<double>(bed);
        ReachWaterSurvey result;
        {nb::gil_scoped_release release;result=survey_reach_water(s,x,z,q,roughness,slope);}
        nb::dict out;out["stage"]=arr(result.stage);out["area"]=arr(result.area);out["width"]=arr(result.width);
        out["velocity"]=arr(result.velocity);return out;
    });
    module.def("form_reach_landform",[](const nb::dict& data,const nb::dict& options,
                                        double years,double step_years,double max_change_m){
        ReachLandformSurvey s;
        s.stations=dv(data,"station");s.lateral=dv(data,"x");s.area=dv(data,"area");
        s.rock=dv(data,"rock");s.soil=dv(data,"soil");s.immobile=dv(data,"immobile");
        s.carbonate=dv(data,"carbonate");s.offsets=anyvec<int>(data["owner_offsets"]);
        s.owners=anyvec<int>(data["owner_node"]);s.owned_area=dv(data,"owner_area");
        if(data.contains("drain_edges")){
            const auto e=anyvec<int>(data["drain_edges"]);if(e.size()%2)throw std::invalid_argument("reach formation: invalid drainage edge pairs");
            s.drainage.outlet=nb::cast<int>(data["drain_outlet"]);s.drainage.vertices=nb::cast<int>(data["drain_vertices"]);s.drainage.saddle=dv(data,"drain_saddle");
            for(size_t i=0;i<e.size();i+=2)s.drainage.edges.push_back({e[i],e[i+1]});
        }
        const auto vertices=anyvec<int>(data["sample_node"]);const auto weights=dv(data,"sample_weight");
        if(vertices.size()!=weights.size() || vertices.size()%3)
            throw std::invalid_argument("reach formation: invalid survey sample triples");
        for(size_t j=0;j<vertices.size();j+=3){
            s.samples.push_back({vertices[j],vertices[j+1],vertices[j+2]});
            s.weights.push_back({weights[j],weights[j+1],weights[j+2]});
        }
        ReachLandformForcing f;
        if(options.contains("repose_degrees")){
            f.repose_degrees=num(options,"repose_degrees");f.repose_tolerance_m=num(options,"repose_tolerance_m");
            const auto e=anyvec<int>(data["slope_edges"]);if(e.size()%2)throw std::invalid_argument("gravel repose: invalid edge pairs");
            for(size_t i=0;i<e.size();i+=2)s.slope_edges.push_back({e[i],e[i+1]});s.slope_lengths=dv(data,"slope_lengths");
            s.slope_frontier=anyvec<int>(data["slope_frontier"]);s.slope_rim=anyvec<int>(data["slope_rim"]);}
        f.discharge=dv(options,"discharge");f.frequency=dv(options,"frequency");
        if(data.contains("local_section"))s.local_section=anyvec<int>(data["local_section"]);
        if(data.contains("curvature_per_m")){
            s.curvature_per_m=dv(data,"curvature_per_m");f.secondary_flow_factor=num(options,"secondary_flow_factor");
            f.grain_friction_tangent=num(options,"grain_friction_tangent");}
        if(options.contains("local_discharge"))f.local_discharge=dv(options,"local_discharge");
        if(options.contains("downstream_stage"))f.downstream_stage=dv(options,"downstream_stage");
        if(options.contains("measured_solid_inflow"))f.measured_solid_inflow=nb::cast<bool>(options["measured_solid_inflow"]);
        if(options.contains("checkpoint_on_migration"))f.checkpoint_on_migration=nb::cast<bool>(options["checkpoint_on_migration"]);
        if(options.contains("area_sections"))f.area_sections=nb::cast<bool>(options["area_sections"]);
        if(options.contains("gravel_routing")){
            const auto mode=nb::cast<std::string>(options["gravel_routing"]);
            if(mode=="stream_tubes")f.gravel_routing=ReachGravelRouting::stream_tubes;
            else if(mode=="mixed_strips")f.gravel_routing=ReachGravelRouting::mixed_strips;
            else if(mode!="section_mean")throw std::invalid_argument("unknown reach gravel routing");
        }
        if(options.contains("integrate_strip_capacity"))f.integrate_strip_capacity=nb::cast<bool>(options["integrate_strip_capacity"]);
        if(options.contains("tributary_solid_m3yr"))f.tributary_solid_m3yr=dv(options,"tributary_solid_m3yr");
        f.manning=num(options,"manning");f.grain_m=num(options,"grain_m");
        f.skin_fraction=num(options,"skin_fraction");f.gravel_porosity=num(options,"gravel_porosity");
        f.mineral_porosity=num(options,"mineral_porosity");f.seconds_per_year=num(options,"seconds_per_year");
        f.bedload_supply_m3yr=num(options,"bedload_supply_m3yr");f.carbonate_kg_m3=num(options,"carbonate_kg_m3");
        f.equilibrium_kg_m3=num(options,"equilibrium_kg_m3");f.mineral_transfer_m_s=num(options,"mineral_transfer_m_s");
        f.upstream_activated_fraction=num(options,"upstream_activated_fraction");f.outlet_slope=num(options,"outlet_slope");
        f.mineral_wear_m3_j=num(options,"mineral_wear_m3_j");f.move_gravel=nb::cast<bool>(options["move_gravel"]);
        if(options.contains("record_stages"))f.record_stages=nb::cast<bool>(options["record_stages"]);
        ReachLandformResult r;
        {nb::gil_scoped_release release;r=form_reach_landform(s,f,years,step_years,max_change_m);}
        nb::dict result;
        result["soil"]=arr(r.soil);result["carbonate"]=arr(r.carbonate);result["years"]=r.years;result["steps"]=r.steps;
        result["gravel_in"]=r.gravel_in;result["gravel_out"]=r.gravel_out;result["gravel_residual"]=r.gravel_residual;
        result["mineral_in_kg"]=r.mineral_in_kg;result["mineral_out_kg"]=r.mineral_out_kg;
        result["mineral_precipitated_m3"]=r.mineral_precipitated_m3;result["mineral_eroded_m3"]=r.mineral_eroded_m3;
        result["mineral_residual"]=r.mineral_residual;result["max_single_change"]=r.max_single_change;
        result["wet_lateral_edge_ratio"]=r.wet_lateral_edge_ratio;
        result["transverse_solid_m3"]=r.transverse_solid_m3;
        result["gravel_from_tributaries_m3"]=r.gravel_from_tributaries_m3;
        result["migration_station"]=r.migration_station;
        result["gravity_transfer_m3"]=r.gravity_transfer_m3;result["gravity_export_m3"]=r.gravity_export_m3;result["maximum_gravity_adjustment_m"]=r.maximum_gravity_adjustment_m;
        if(f.record_stages){result["stages"]=arr(r.stages);result["spill_controls"]=arr(r.spill_controls);}
        return result;
    });
    nb::class_<LocalMesh>(module,"LocalWatershed")
        .def_ro("island", &LocalMesh::island)
        .def("state",[](const LocalMesh&m){return state(m);})
        .def("view_mesh", [](const LocalMesh& m) {
            std::vector<double> xyz;
            std::vector<int32_t> triangles, faces;
            xyz.reserve(3*m.nodes.size());
            triangles.reserve(4*m.triangles.size());
            faces.reserve(4*m.faces.size());
            for (const auto& v : m.nodes) xyz.insert(xyz.end(), {v.x, v.rock+v.soil, v.z});
            for (const auto& t : m.triangles) triangles.insert(triangles.end(), {t.a,t.b,t.c,t.cell});
            for (const auto& f : m.faces) faces.insert(faces.end(), {f.a,f.b,f.u,f.v});
            std::vector<double> bottom(m.cells.size(),INFINITY);
            for (const auto& t : m.triangles) for (int k : {t.a,t.b,t.c})
                bottom[t.cell] = std::min(bottom[t.cell],xyz[3*size_t(k)+1]);
            nb::dict out;
            out["portal_cells"] = arr(local_portal_cells(m,bottom));
            out["xyz"] = to_np(std::move(xyz), {m.nodes.size(),3});
            out["triangles"] = to_np(std::move(triangles), {m.triangles.size(),4});
            out["faces"] = to_np(std::move(faces), {m.faces.size(),4});
            out["island"] = m.island;
            out["cell_count"] = m.cells.size();
            return out;
        })
        .def("hydraulic_mesh",[](const LocalMesh&m,const std::vector<int>&portals){nb::gil_scoped_release release;return local_hydraulic_mesh(m,portals);},nb::arg("portal_nodes")=std::vector<int>{})
        .def("replay_moments", [](const LocalMesh& bed, nb::handle config, const nb::dict& climate,
                const std::vector<std::pair<int,double>>& times) {
            Config temporary;
            const auto& cfg = cfg_of(config, temporary);
            const auto weather = climate_forcing(climate);
            WatershedReplay source;
            nb::list moments;
            for (const auto& [day, seconds] : times) {
                auto options = watershed_moment(cfg, day, seconds);
                {
                    nb::gil_scoped_release release;
                    if (source.water.moment_day < 0) source = replay_watershed(bed, cfg, weather, options);
                    else seek_watershed(source, cfg, weather, options);
                }
                moments.append(watershed_water_dict(source.water));
            }
            return moments;
        }, nb::arg("forming_config"), nb::arg("weather"), nb::arg("times"))
        .def("coarsen_water",[](const LocalMesh&m,double span,const std::vector<int>&preserve,const std::vector<int>&portals){nb::gil_scoped_release release;return local_coarsen_water(m,span,preserve,portals);},nb::arg("span_m"),nb::arg("preserved_source_quads"),nb::arg("portal_nodes"))
        .def("project_terrain",[](LocalMesh& target,const LocalMesh& source){LocalTerrainProjection p;{nb::gil_scoped_release release;p=local_project_terrain(source,target);}
            std::vector<int32_t> ids;std::vector<double> w;ids.reserve(p.vertices.size()*3);w.reserve(p.weights.size()*3);
            for(const auto& row:p.vertices)ids.insert(ids.end(),row.begin(),row.end());for(const auto& row:p.weights)w.insert(w.end(),row.begin(),row.end());
            nb::dict out;out["vertices"]=to_np(std::move(ids),{p.vertices.size(),3});out["weights"]=to_np(std::move(w),{p.weights.size(),3});
            out["max_quad_rock_error_m3"]=p.max_quad_rock_error_m3;out["max_quad_soil_error_m3"]=p.max_quad_soil_error_m3;return out;})
        .def("node_lith",[](const LocalMesh&m){std::vector<uint8_t>lith;for(const auto&v:m.nodes)lith.push_back(uint8_t(lith_at(v.rock,v.top,v.floor,m.strat)));return arr(lith);})
        .def("apply_registered_rock",[](LocalMesh& target,const LocalMesh& source,nb::handle values){
            const auto change=anyvec<double>(values);RegisteredRockProjection result;
            {nb::gil_scoped_release release;result=apply_registered_rock(source,change,target);}
            nb::dict r;r["max_native_volume_error_m3"]=result.max_native_volume_error_m3;
            r["maximum_redistribution_m"]=result.maximum_redistribution_m;r["adjusted_quads"]=result.adjusted_quads;return r;
        },nb::arg("source"),nb::arg("correction_m"))
        .def("condition_early_rock",[](LocalMesh&m,ArrD2 height,ArrD2 top,ArrS2 mask,double fx,double fz,double step,double cx,double cz,bool erosion,bool include_native_band){
            const auto h=grid_from(height),t=grid_from(top);Grid<int16_t> land(int(mask.shape(0)),int(mask.shape(1)));std::copy(mask.data(),mask.data()+mask.size(),land.v.begin());
            RockDetailLedger r;{nb::gil_scoped_release release;r=condition_early_rock(m,h,t,land,fx,fz,step,cx,cz,erosion,include_native_band);}
            nb::dict out;out["redistributed_m3"]=r.redistributed_m3;out["residual_m3"]=r.residual_m3;out["maximum_cut_m"]=r.maximum_cut_m;
            out["maximum_rise_m"]=r.maximum_rise_m;out["area_weighted_rms_m"]=r.area_weighted_rms_m;out["changed_nodes"]=r.changed_nodes;
            out["missing_overlap_nodes"]=r.missing_overlap_nodes;out["unused_positive_m3"]=r.unused_positive_m3;out["unused_negative_m3"]=r.unused_negative_m3;return out;
        },nb::arg("height"),nb::arg("strat_top"),nb::arg("land"),nb::arg("fine_x"),nb::arg("fine_z"),
          nb::arg("spacing"),nb::arg("source_x"),nb::arg("source_z"),nb::arg("differential_erosion"),nb::arg("include_native_band")=false)
        .def("common_early_rock",[](LocalMesh& m,nb::handle first,nb::handle second){
            const auto a=anyvec<double>(first),b=anyvec<double>(second);RockDetailLedger r;
            {nb::gil_scoped_release release;r=common_early_rock(m,a,b);}
            nb::dict out;out["redistributed_m3"]=r.redistributed_m3;out["residual_m3"]=r.residual_m3;out["maximum_cut_m"]=r.maximum_cut_m;
            out["maximum_rise_m"]=r.maximum_rise_m;out["area_weighted_rms_m"]=r.area_weighted_rms_m;out["changed_nodes"]=r.changed_nodes;return out;
        })
        .def("condition_exposed_source_rock",[](LocalMesh& m,nb::handle first,nb::handle second,double scale,nb::object coverage){
            const auto a=anyvec<double>(first),b=anyvec<double>(second);RockDetailLedger r;
            const auto support=coverage.is_none() ? std::vector<uint8_t>{} : anyvec<uint8_t>(coverage);
            {nb::gil_scoped_release release;r=condition_exposed_source_rock(m,a,b,scale,support);}
            return exposed_rock_ledger(r);
        },nb::arg("first_rock_m"),nb::arg("second_rock_m"),nb::arg("cover_scale_m"),nb::arg("support")=nb::none())
        .def("condition_exposed_basin_rock",[](LocalMesh& m,nb::handle first,nb::handle second,const LocalMesh& pilot,double scale){
            const auto a=anyvec<double>(first),b=anyvec<double>(second);RockDetailLedger r;
            {nb::gil_scoped_release release;r=condition_exposed_basin_rock(m,a,b,pilot,scale);}
            return exposed_rock_ledger(r);
        },nb::arg("first_rock_m"),nb::arg("second_rock_m"),nb::arg("pilot"),nb::arg("cover_scale_m"))
        .def("colluvial_storm",[](const LocalMesh&m,nb::handle config,const nb::dict& weather,const nb::dict& material){
            Config tmp;const auto& c=cfg_of(config,tmp);const auto w=climate_forcing(weather);ColluvialMaterial p;
            p.cohesion_pa=num(material,"cohesion_pa");p.friction_deg=num(material,"friction_deg");p.conductivity_m_s=num(material,"conductivity_m_s");
            p.specific_yield=num(material,"specific_yield");p.grain_density=num(material,"grain_density");p.tolerance_m=num(material,"tolerance_m");
            p.recharge_scale=num(material,"recharge_scale");p.subdivisions_per_day=nb::cast<int>(material["subdivisions_per_day"]);
            ColluvialResponse r;{nb::gil_scoped_release release;r=colluvial_storm(m,c,w,p);}
            nb::dict out;out["soil"]=arr(r.soil);out["soil_water_m3"]=arr(r.soil_water_m3);out["snow_m3"]=arr(r.snow_m3);
            out["peak_saturation"]=arr(r.peak_saturation);out["moved_from_m3"]=arr(r.moved_from_m3);out["moved_to_m3"]=arr(r.moved_to_m3);
            out["daily_transfer_m3"]=arr(r.daily_transfer_m3);out["initial_soil_m3"]=r.initial_soil_m3;out["final_soil_m3"]=r.final_soil_m3;
            out["solid_export_m3"]=r.solid_export_m3;out["solid_residual_m3"]=r.solid_residual_m3;out["rain_and_snow_m3"]=r.rain_and_snow_m3;
            out["drainage_m3"]=r.drainage_m3;out["surface_excess_m3"]=r.surface_excess_m3;out["water_residual_m3"]=r.water_residual_m3;
            out["dry_solid_transfer_m3"]=r.dry_solid_transfer_m3;out["wet_solid_transfer_m3"]=r.wet_solid_transfer_m3;return out;
        })
        .def("reach_drainage_support",[](const LocalMesh&m,nb::handle ids){
            const auto vertices=anyvec<int>(ids);ReachDrainageSupport r;
            {nb::gil_scoped_release release;r=reach_drainage_support(m,vertices);}
            std::vector<int> edges;edges.reserve(2*r.edges.size());for(const auto& e:r.edges){edges.push_back(e[0]);edges.push_back(e[1]);}
            nb::dict out;out["drain_edges"]=to_np(std::move(edges),{r.edges.size(),2});out["drain_saddle"]=arr(r.saddle);
            out["drain_outlet"]=r.outlet;out["drain_vertices"]=r.vertices;return out;
        })
        .def("reach_ownership",[](const LocalMesh&m,const std::vector<std::array<double,2>>&centers,const std::vector<double>&stations,const std::vector<double>&x,double sampling){
            LocalReachOwnership o;{nb::gil_scoped_release release;o=local_reach_ownership(m,centers,stations,x,sampling);}
            nb::dict d;d["offsets"]=arr(o.offsets);d["vertices"]=arr(o.vertices);d["area_m2"]=arr(o.area);return d;
        })
        .def("settle_gravel",[](const LocalMesh&m,nb::handle stock,nb::handle fixed,nb::handle seeds,double friction,double tolerance){
            const auto soil=anyvec<double>(stock),floor=anyvec<double>(fixed);const auto changed=anyvec<int>(seeds);GravelReposeResult r;
            {nb::gil_scoped_release release;r=settle_native_gravel(m,soil,floor,changed,friction,tolerance);}
            nb::dict d;d["soil"]=arr(r.soil);d["transferred_m3"]=r.moved;d["export_m3"]=r.out;d["residual_m3"]=r.residual;d["remaining_excess_m"]=r.excess;return d;
        })
        .def("mobile_bed_step",[](LocalMesh&m,nb::dict state,double seconds,double grain,double manning,double skin,double limit){
            const auto stage=dv(state,"stage"),volume=dv(state,"volume"),flow=dv(state,"face_flow"),floor=dv(state,"immobile_soil_m");
            LocalBedloadStep r;
            {nb::gil_scoped_release release;r=local_bedload_step(m,stage,volume,flow,floor,seconds,grain,manning,skin,limit);}
            nb::dict d;
            d["seconds"]=r.seconds;d["moved_m3"]=r.moved_m3;d["export_m3"]=r.export_m3;
            d["bed_loss_m3"]=r.bed_loss_m3;d["bed_gain_m3"]=r.bed_gain_m3;d["residual_m3"]=r.residual_m3;
            d["max_bed_change_m"]=r.max_bed_change_m;d["max_relative_change"]=r.max_relative_change;
            d["unjoined_water_m3s"]=r.unjoined_water_m3s;d["mobile_faces"]=r.mobile_faces;d["limited_sources"]=r.limited_sources;
            d["node_change_m"]=arr(r.node_change_m);return d;
        },nb::arg("state"),nb::arg("seconds"),nb::arg("grain_m"),nb::arg("manning_n"),nb::arg("skin_fraction"),nb::arg("relative_limit"))
        .def("routing",[](const LocalMesh&m){
            std::vector<double>ground;ground.reserve(m.nodes.size());for(const auto&v:m.nodes)ground.push_back(v.rock+v.soil);LocalRoute route;
            {nb::gil_scoped_release release;route=local_routes(m,ground);}nb::dict d;d["receiver"]=arr(route.receiver);d["order"]=arr(route.order);d["filled"]=arr(route.filled);d["length"]=arr(route.length);d["annual_water_m3"]=arr(route.water);return d;
        })
        .def("facet_routing",[](const LocalMesh&m){std::vector<double> z;z.reserve(m.nodes.size());for(const auto& n:m.nodes)z.push_back(n.rock+n.soil);
            LocalRoute r;{nb::gil_scoped_release release;r=local_facet_routes(m,z);}nb::dict d;d["receiver"]=arr(r.receiver);d["secondary"]=arr(r.secondary);
            d["secondary_fraction"]=arr(r.secondary_fraction);d["order"]=arr(r.order);d["filled"]=arr(r.filled);d["length"]=arr(r.length);d["annual_water_m3"]=arr(r.water);return d;})
        .def("depression_at",[](const LocalMesh&m,int node){LocalDepression result;{nb::gil_scoped_release release;result=local_depression(m,node);}nb::dict d;d["spill_level_m"]=result.spill_level;d["bottom_m"]=result.bottom;d["nodes"]=arr(result.nodes);return d;})
        .def("forming_daily_factors",[](const LocalMesh&m,nb::dict weather,nb::handle config){
            Config tmp;const auto&c=cfg_of(config,tmp);
            const auto w=climate_forcing(weather);
            std::vector<double> factors;
            {nb::gil_scoped_release release;factors=local_runoff_factors(m,c,w);}
            return arr(factors);
        })
        .def("forming_weather", [](const LocalMesh& mesh, nb::dict weather, nb::handle config, int spinup_days) {
            Config tmp, formed;
            const auto& cfg = cfg_of(config, tmp);
            auto forcing = climate_forcing(weather);
            if(cfg.get("watershed.lake_banks",0)!=0) {
                if(!weather.contains("wind_ms") || !weather.contains("wind_from_deg"))
                    throw std::invalid_argument("lake shore formation requires daily wind speed and direction");
                forcing.wind_ms=nb::cast<std::vector<double>>(weather["wind_ms"]);
                forcing.wind_from_deg=nb::cast<std::vector<double>>(weather["wind_from_deg"]);
            }
            {
                nb::gil_scoped_release release;
                formed = local_forming_weather(mesh, cfg, forcing, spinup_days);
            }
            nb::dict result;
            result["seconds_per_year"] = formed.get("local.seconds_per_year");
            result["factors"] = nb::cast(formed.list("local.forming_flow_factors"));
            result["weights"] = nb::cast(formed.list("local.forming_flow_weights"));
            if(formed.has_list("local.shore_wind_ms")) {
                result["wind_ms"]=nb::cast(formed.list("local.shore_wind_ms"));
                result["wind_from_deg"]=nb::cast(formed.list("local.shore_from_deg"));
                result["temp_c"]=nb::cast(formed.list("local.shore_temp_c"));
            }
            return result;
        })
        .def("fast_supply",[](const LocalMesh&m,nb::dict weather,nb::handle config,const std::vector<int>&gauges){
            Config tmp;const auto&c=cfg_of(config,tmp);const auto w=climate_forcing(weather);LocalSupplySeries r;
            {nb::gil_scoped_release release;r=local_fast_supply(m,c,w,gauges);}
            nb::dict d;d["flow_m3s"]=r.flow_m3s;d["topographic_area_m2"]=r.topographic_area_m2;
            d["geometric_pond_m3"]=r.geometric_pond_m3;d["input_m3"]=r.input_m3;d["exit_m3"]=r.exit_m3;
            d["final_pipe_m3"]=r.final_pipe_m3;d["max_day_residual_m3"]=r.max_day_residual_m3;d["graph_nodes"]=r.graph_nodes;
            return d;
        })
        .def("lake_supply",[](const LocalMesh&m,nb::dict weather,nb::handle config,const std::vector<int>& lake,const std::vector<double>& footprint){
            auto w=climate_forcing(weather);Config tmp;const auto& c=cfg_of(config,tmp);LocalSupplySeries r;
            {nb::gil_scoped_release release;r=local_fast_supply(m,c,w,{},lake,footprint);}
            nb::dict d;d["lake_in_m3"]=arr(r.lake_in_m3);d["land_runoff_m3"]=arr(r.lake_land_runoff_m3);d["internal_conduits"]=r.lake_internal_conduits;
            d["input_m3"]=r.input_m3;d["exit_m3"]=r.exit_m3;d["final_pipe_m3"]=r.final_pipe_m3;d["max_day_residual_m3"]=r.max_day_residual_m3;return d;
        })
        .def("passage_routing",[](const LocalMesh&m,nb::handle config){
            Config tmp;const auto&c=cfg_of(config,tmp);
            LocalPassageRouting route;
            {
                nb::gil_scoped_release release;
                route=local_route_passages(m,c);
            }
            nb::dict d;
            d["destination"]=arr(route.destination);d["capacity_m3s"]=arr(route.capacity_m3s);d["length_m"]=arr(route.length_m);
            d["covered_inlet"]=arr(route.covered_inlet);d["cover_owner"]=arr(route.cover_owner);
            d["surface_m3yr"]=arr(route.surface_m3yr);d["captured_m3yr"]=arr(route.captured_m3yr);
            d["area_power"]=arr(route.area_power);d["input_m3yr"]=route.input_m3yr;d["exit_m3yr"]=route.exit_m3yr;
            d["max_budget_difference_m3yr"]=route.max_budget_difference_m3yr;d["contacts"]=route.contacts;d["depressions"]=route.depressions;
            d["bounded_bank_sections"]=route.bounded_bank_sections;d["unconfined_bank_sections"]=route.unconfined_bank_sections;
            d["unresolved_open_candidates"]=route.unresolved_open_candidates;
            return d;
        })
        .def("map_passages", [](const LocalMesh& mesh, nb::handle config, double specific_yield, double ground_speed_m_s) {
            Config tmp;
            const auto& cfg = cfg_of(config, tmp);
            LocalMappedPassages mapped;
            {
                nb::gil_scoped_release release;
                mapped = local_map_passages(mesh, cfg, specific_yield, ground_speed_m_s);
            }
            return mapped_passages_dict(mapped);
        })
        .def("curve_passages",[](const LocalMesh& target,const LocalMesh& source,nb::handle parent,nb::handle config,
                                 double specific_yield,double ground_speed_m_s){
            Config tmp;const auto& cfg=cfg_of(config,tmp);const auto faces=anyvec<int>(parent);
            LocalMappedPassages mapped;
            {nb::gil_scoped_release release;mapped=bank_curve_passages(source,target,faces,cfg,specific_yield,ground_speed_m_s);}
            return mapped_passages_dict(mapped);
        })
        .def("project_watershed", [](const LocalMesh& target, const LocalMesh& source, nb::handle config,
                                     double specific_yield, double ground_speed_m_s) {
            Config tmp;
            const auto& cfg = cfg_of(config, tmp);
            LocalMesh finer;
            LocalMappedPassages mapped;
            {
                nb::gil_scoped_release release;
                finer = target;
                const auto projection = local_project_terrain(source, finer);
                mapped = local_project_passages(source, finer, projection,
                    local_map_passages(source, cfg, specific_yield, ground_speed_m_s));
            }
            auto result = mapped_passages_dict(mapped);
            result["terrain"] = nb::cast(std::move(finer));
            return result;
        })
        .def("face_flux",[](const LocalMesh&m,int face,double ah,double al,double bh,double bl,double n){const auto q=local_face_flux(m,face,ah,al,bh,bl,n);return arr(std::vector<double>(q.begin(),q.end()));})
        .def("face_discharges",[](const LocalMesh&m,nb::handle faces,nb::handle a_high,nb::handle a_low,nb::handle b_high,nb::handle b_low,double roughness){
            const auto ids=anyvec<int>(faces);const auto ah=anyvec<double>(a_high),al=anyvec<double>(a_low),bh=anyvec<double>(b_high),bl=anyvec<double>(b_low);
            if(ids.size()!=ah.size() || ids.size()!=al.size() || ids.size()!=bh.size() || ids.size()!=bl.size())throw std::invalid_argument("face observations: inconsistent arrays");
            std::vector<double> q(ids.size());{nb::gil_scoped_release release;
                for(size_t i=0;i<ids.size();++i)q[i]=local_face_flux(m,ids[i],ah[i],al[i],bh[i],bl[i],roughness)[0];}
            return arr(q);
        })
        .def("coefficient_bound",[](const LocalMesh&m,nb::handle config){Config tmp;const auto&c=cfg_of(config,tmp);return local_coefficient_bound(m,c,c.get("surface.dt_yr"));})
        .def("gravel_on_faces",[](const LocalMesh&m,nb::handle faces,nb::handle head_a,nb::handle head_b,nb::handle water,double grain,double roughness,double skin){
            const auto ids=anyvec<int>(faces);const auto a=anyvec<double>(head_a),b=anyvec<double>(head_b),q=anyvec<double>(water);const size_t size=ids.size();
            if(a.size()!=size || b.size()!=size || q.size()!=size)throw std::invalid_argument("gravel face: inconsistent observation arrays");
            std::vector<double> values(size*4);{nb::gil_scoped_release release;for(size_t i=0;i<size;++i){
                if(ids[i]<0 || size_t(ids[i])>=m.faces.size())throw std::invalid_argument("gravel face: unknown interface");
                const auto& f=m.faces[ids[i]];const auto& u=m.nodes[f.u];const auto& v=m.nodes[f.v];
                const auto r=gravel_face_observation(f.length,u.rock+u.soil,v.rock+v.soil,a[i],b[i],f.b>=0,q[i],grain,roughness,skin);
                values[4*i]=r.signed_solid_m3s;values[4*i+1]=r.froude;values[4*i+2]=r.joined;values[4*i+3]=r.free_overfall;}}
            return to_np(std::move(values),{size,4});
        })
        .def("evolve",[](LocalMesh&m,nb::handle config,uint64_t seed,nb::object callback){
            Config tmp;const auto&c=cfg_of(config,tmp);LocalSolidLedger l;
            {nb::gil_scoped_release release;l=local_evolve(m,c,seed,[&](int step,double time){if(!callback.is_none()){nb::gil_scoped_acquire acquire;callback(step,time);}});}
            nb::dict d;
#define LEDGER_FIELD(x) d[#x]=l.x
            LEDGER_FIELD(years);LEDGER_FIELD(rock0);LEDGER_FIELD(rock1);LEDGER_FIELD(soil0);LEDGER_FIELD(soil1);LEDGER_FIELD(fluvial);LEDGER_FIELD(weather);LEDGER_FIELD(failed);LEDGER_FIELD(bed_out);LEDGER_FIELD(fines_out);LEDGER_FIELD(dissolved);LEDGER_FIELD(residual);LEDGER_FIELD(geometry_rock_error);LEDGER_FIELD(geometry_soil_error);LEDGER_FIELD(max_iteration_error);LEDGER_FIELD(steps);LEDGER_FIELD(retries);LEDGER_FIELD(bank_events);
            LEDGER_FIELD(max_local_fluvial_residual_m3);LEDGER_FIELD(max_step_solid_residual_m3);
            if(c.has_list("local.fold_displacement_m")){LEDGER_FIELD(structural_fraction);LEDGER_FIELD(structural_shift_integral_m3);}
            LEDGER_FIELD(lateral_rock_m3);LEDGER_FIELD(lateral_loose_m3);LEDGER_FIELD(lateral_fines_m3);LEDGER_FIELD(lateral_contacts);
            LEDGER_FIELD(gravity_out);LEDGER_FIELD(loose_face_transfer);LEDGER_FIELD(max_loose_slope_excess_m);LEDGER_FIELD(loose_transfers);
            LEDGER_FIELD(max_loose_transfer_residual_m3);
            LEDGER_FIELD(max_fluvial_intermediate_reversal_m);LEDGER_FIELD(fluvial_reversal_before_drop_m);
            LEDGER_FIELD(fluvial_reversal_x_m);LEDGER_FIELD(fluvial_reversal_z_m);LEDGER_FIELD(fluvial_reversal_receiver_soil_m);
            LEDGER_FIELD(fluvial_reversal_time_yr);LEDGER_FIELD(fluvial_reversal_step_yr);LEDGER_FIELD(fluvial_intermediate_reversal_observations);
            LEDGER_FIELD(karst_in_solid_m3);LEDGER_FIELD(karst_deposited_solid_m3);LEDGER_FIELD(karst_out_solid_m3);LEDGER_FIELD(karst_cap_bypass_solid_m3);
            LEDGER_FIELD(fluvial_losing_layer_stop_events);
            if(c.has("local.passage_side_m")){
                LEDGER_FIELD(max_forming_water_error_m3yr);LEDGER_FIELD(last_passage_contacts);LEDGER_FIELD(last_passage_depressions);
            }
            if(c.get("local.slope_runout",0)!=0){
                LEDGER_FIELD(max_slide_mass_error_m3);LEDGER_FIELD(max_slide_travel_m);
                LEDGER_FIELD(deposited_slides);LEDGER_FIELD(exported_slides);
                std::vector<double> rows;
                for(const auto&e:l.slide_events)rows.insert(rows.end(),{e.year,e.toe_x,e.toe_z,e.deposit_x,e.deposit_z,e.distance_m,e.scar_m2,e.rock_m3,e.loose_solid_m3,e.deposit_m3,e.export_m3});
                d["slide_events"]=to_np(std::move(rows),{l.slide_events.size(),11});
            }
            watershed_sediment_fields(d, l);
            if(!l.contact_solution_lowering_m.empty()){
                d["contact_solution_lowering_m"]=arr(l.contact_solution_lowering_m);LEDGER_FIELD(contact_solution_dissolved_m3);
                LEDGER_FIELD(contact_solution_captured_m3);LEDGER_FIELD(max_contact_solute_error_kg);
            }
#undef LEDGER_FIELD
            return d;
        },nb::arg("config"),nb::arg("seed"),nb::arg("callback").none()=nb::none())
        .def("geometry",[](const LocalMesh&m,const std::vector<double>&stage){
            std::vector<WaterBedFace>faces;{nb::gil_scoped_release release;faces=local_faces(m,stage);}std::vector<double>v;
            for(const auto&f:faces){v.insert(v.end(),{double(f.island),double(f.kind)});for(const auto&p:f.v)v.insert(v.end(),{p.x,p.z,p.bed,p.stage});}return to_np(std::move(v),{faces.size(),14});
        })
        .def("retained_lakes",[](const LocalMesh &mesh,nb::handle heads,nb::handle volumes,nb::handle fluxes) {
            LocalWaterResult water;
            water.moment_stage=anyvec<double>(heads);
            water.moment_volume=anyvec<double>(volumes);
            const auto flow=anyvec<double>(fluxes);
            std::vector<RetainedLake> lakes;
            {
                nb::gil_scoped_release release;
                const auto basins=survey_local_basins(mesh);
                auto faces=local_flow_surface(mesh,water.moment_stage,water.moment_volume,flow,&basins);
                lakes=measure_local_lakes(mesh,basins,water,faces);
            }
            return lake_readings(lakes);
        })
        .def("water_view_surface",[](const LocalMesh& mesh,nb::handle config,nb::handle heads,
                                     nb::handle volumes,nb::handle fluxes) {
            Config scratch;
            const auto& cfg=cfg_of(config,scratch);
            const bool observed=!heads.is_none();
            if (observed==volumes.is_none() || observed==fluxes.is_none())
                throw std::invalid_argument("水域分类需要同一时刻的完整水头、库存和边流量");
            LocalWaterResult water;
            std::vector<double> flow;
            if (observed) {
                water.moment_stage=anyvec<double>(heads);
                water.moment_volume=anyvec<double>(volumes);
                flow=anyvec<double>(fluxes);
            }
            std::vector<double> depth,spill;
            std::vector<uint8_t> kinds;
            std::vector<int> bodies,indices;
            std::vector<RetainedLake> lakes;
            LocalCatchments catchments;
            {
                nb::gil_scoped_release release;
                std::vector<std::array<int,2>> edges;
                const auto channels=survey_local_channels(mesh,cfg,&edges,&catchments);
                for (const auto& e:edges) indices.insert(indices.end(),e.begin(),e.end());
                if (observed) {
                    const auto basins=survey_local_basins(mesh);
                    const double roughness=cfg.get("watershed.direct_formation",0)>=2?cfg.get("hydro.reach_manning_n"):0.;
                    auto faces=local_flow_surface(mesh,water.moment_stage,water.moment_volume,flow,&basins,roughness);
                    lakes=measure_local_lakes(mesh,basins,water,faces,&bodies);
                    mark_local_channel_flow(mesh,channels,flow,faces,&catchments);
                    measure_catchment_wet_area(mesh,faces,catchments);
                    depth.reserve(faces.size()*3); spill.reserve(faces.size()); kinds.reserve(faces.size());
                    for (const auto& f:faces) {
                        for (const auto& v:f.v) depth.push_back(v.stage-v.bed);
                        spill.push_back(f.retained_spill);
                        kinds.push_back(uint8_t(surface_water_class(f,std::numeric_limits<double>::infinity())));
                    }
                }
            }
            const size_t count=kinds.size(), edges=indices.size()/2;
            nb::dict result;
            result["depth"]=to_np(std::move(depth),{count,3});
            result["kind"]=to_np(std::move(kinds),{count});
            result["spill"]=to_np(std::move(spill),{count});
            result["body"]=to_np(std::move(bodies),{count});
            result["channels"]=to_np(std::move(indices),{edges,2});
            const size_t vertices=catchments.vertex_id.size();
            result["vertex_catchment"]=to_np(std::move(catchments.vertex_id),{vertices});
            nb::list regions;
            for (const auto& region:catchments.regions) {
                nb::dict item;
                item["outlet_node"]=region.outlet;
                item["channel_rank"]=region.channel_rank;
                item["major_scale"]=region.major_scale;
                item["stream_order"]=region.stream_order;
                item["headwaters"]=region.headwaters;
                item["longest_channel_m"]=region.longest_channel_m;
                item["number"]=region.flowing_edges>0 ? region.channel_rank : 0;
                if (observed) item["flowing_edges"]=region.flowing_edges;
                else item["flowing_edges"]=nb::none();
                item["area_m2"]=region.area_m2;
                if (observed) item["wet_area_m2"]=region.wet_area_m2;
                else item["wet_area_m2"]=nb::none();
                regions.append(item);
            }
            result["catchments"]=regions;
            std::vector<double> readings;
            readings.reserve(lakes.size()*5);
            for (const auto& l:lakes)
                readings.insert(readings.end(),{double(l.id),l.area,l.volume,l.spill,l.bottom});
            result["lakes"]=to_np(std::move(readings),{lakes.size(),5});
            result["lake_area_m2"]=LAKE_AREA_M2;
            return result;
        },nb::arg("config"),nb::arg("stage").none(),nb::arg("volume").none(),nb::arg("flow").none())
        .def("flow_surface_geometry",[](const LocalMesh&m,nb::handle heads,nb::handle volumes,nb::handle fluxes,double roughness){
            const auto h=anyvec<double>(heads),v=anyvec<double>(volumes),q=anyvec<double>(fluxes);
            std::vector<WaterBedFace> faces;
            {nb::gil_scoped_release release;faces=local_flow_surface(m,h,v,q,nullptr,roughness);}
            std::vector<double> values;values.reserve(faces.size()*14);
            for(const auto& f:faces){values.insert(values.end(),{double(f.island),double(f.kind)});for(const auto& p:f.v)values.insert(values.end(),{p.x,p.z,p.bed,p.stage});}
            return to_np(std::move(values),{faces.size(),14});
        },nb::arg("stage"),nb::arg("volume"),nb::arg("flow"),nb::arg("runoff_manning_n")=0.)
        .def("terrain_appearance",[](const LocalMesh&m,nb::handle traced,double scale){
            const auto thickness=anyvec<double>(traced);std::vector<std::array<float,5>> values;
            {nb::gil_scoped_release release;values=local_terrain_appearance(m,thickness,scale);}
            std::vector<float> table;table.reserve(5*values.size());
            for(const auto& row:values)table.insert(table.end(),row.begin(),row.end());
            return to_np(std::move(table),{values.size(),5});
        })
        .def("surface_current",[](const LocalMesh&m,nb::handle heads,nb::handle volumes,nb::handle fluxes){
            const auto h=anyvec<double>(heads),v=anyvec<double>(volumes),q=anyvec<double>(fluxes);
            std::vector<std::array<double,3>> current;
            {nb::gil_scoped_release release;current=local_surface_current(m,h,v,q);}
            std::vector<double> values;values.reserve(3*current.size());
            for(const auto& row:current)values.insert(values.end(),row.begin(),row.end());
            return to_np(std::move(values),{current.size(),3});
        })
        .def("dry_levels",[](const LocalMesh&m){std::vector<double>h(m.cells.size(),1e100);for(const auto&t:m.triangles)for(int k:{t.a,t.b,t.c})h[t.cell]=std::min(h[t.cell],m.nodes[k].rock+m.nodes[k].soil);return arr(h);})
        .def("water",[](const LocalMesh&m,nb::dict weather,nb::handle config,const std::vector<int>&snapshots,double initial,double max_step,nb::object progress,nb::object frame){
            LocalWaterForcing w=climate_forcing(weather);
            w.day_seconds=num(weather,"day_seconds");w.evaluation_start_day=nb::cast<int>(weather["evaluation_start_day"]);w.seep_m_day=nb::cast<std::vector<double>>(weather["seep_m_day"]);
            if(weather.contains("initial_level_z"))w.initial_level_z=num(weather,"initial_level_z");
            if(weather.contains("start_day"))w.start_day=nb::cast<int>(weather["start_day"]);
            if(weather.contains("start_seconds"))w.start_seconds=num(weather,"start_seconds");
            if(weather.contains("initial_volumes"))w.initial_volumes=dv(weather,"initial_volumes");
            if(weather.contains("initial_head_hi"))w.initial_head_hi=dv(weather,"initial_head_hi");
            if(weather.contains("initial_head_lo"))w.initial_head_lo=dv(weather,"initial_head_lo");
            if(weather.contains("initial_active"))w.initial_active=nb::cast<std::vector<int>>(weather["initial_active"]);
            if(weather.contains("initial_step_seconds"))w.initial_step_seconds=num(weather,"initial_step_seconds");
            if(weather.contains("duration_seconds"))w.duration_seconds=num(weather,"duration_seconds");
            if(weather.contains("resolve_surface"))w.resolve_surface=nb::cast<bool>(weather["resolve_surface"]);
            if(weather.contains("audit_cells"))w.audit_cells=nb::cast<std::vector<int>>(weather["audit_cells"]);
            if(weather.contains("audit_daily"))w.audit_daily=nb::cast<bool>(weather["audit_daily"]);
            if(weather.contains("bedload_gauge_faces")){
                w.bedload_gauge_faces=anyvec<int>(weather["bedload_gauge_faces"]);w.bedload_gauge_signs=anyvec<int>(weather["bedload_gauge_signs"]);
                w.grain_m=num(weather,"grain_m");w.skin_fraction=num(weather,"skin_fraction");}
            if(weather.contains("sediment_cells")){
                w.sediment_cells=anyvec<int>(weather["sediment_cells"]);w.sediment_feed_faces=anyvec<int>(weather["sediment_feed_faces"]);
                w.immobile_soil_m=dv(weather,"immobile_soil_m");w.grain_m=num(weather,"grain_m");
                w.skin_fraction=num(weather,"skin_fraction");w.feed_solid_m3_per_water_m3=num(weather,"feed_solid_m3_per_water_m3");}
            if(weather.contains("closed_return_cells"))w.closed_return_cells=nb::cast<std::vector<int>>(weather["closed_return_cells"]);
            if(weather.contains("source_passages"))w.source_passages=nb::cast<bool>(weather["source_passages"]);
            if(weather.contains("finite_pipes")){
                for(nb::handle value:nb::cast<nb::list>(weather["finite_pipes"])){
                    auto spec=nb::cast<nb::dict>(value);
                    LocalPipeSpec p;
                    if(spec.contains("spring"))p.spring=nb::cast<int>(spec["spring"]);
                    if(spec.contains("inlet"))p.inlet=nb::cast<int>(spec["inlet"]);
                    if(spec.contains("inlet_node"))p.inlet_node=nb::cast<int>(spec["inlet_node"]);
                    if(spec.contains("spring_node"))p.spring_node=nb::cast<int>(spec["spring_node"]);
                    if(spec.contains("mapped_length_m"))p.mapped_length_m=num(spec,"mapped_length_m");
                    p.side_m=num(spec,"side_m");p.manning_n=num(spec,"manning_n");
                    if(spec.contains("length_factor"))p.length_factor=num(spec,"length_factor");
                    if(spec.contains("initial_m3"))p.initial_m3=num(spec,"initial_m3");
                    if(spec.contains("covered_flux_m_s")){
                        p.covered_flux_m_s=num(spec,"covered_flux_m_s");p.specific_yield=num(spec,"specific_yield");
                        p.ground_speed_m_s=num(spec,"ground_speed_m_s");
                        if(spec.contains("covered_nodes"))p.covered_nodes=nb::cast<std::vector<int>>(spec["covered_nodes"]);
                        if(spec.contains("covered_weights"))p.covered_weights=nb::cast<std::vector<double>>(spec["covered_weights"]);
                        if(spec.contains("covered_soil_per_area"))p.covered_soil_per_area=nb::cast<std::vector<double>>(spec["covered_soil_per_area"]);
                        if(spec.contains("initial_patch_m3"))p.initial_patch_m3=nb::cast<std::vector<double>>(spec["initial_patch_m3"]);
                    }
                    w.finite_pipes.push_back(p);
                }
            }
            if(weather.contains("study_points"))w.study_points=nb::cast<std::vector<double>>(weather["study_points"]);
            if(weather.contains("include_largest_surface_basin"))w.include_largest_surface_basin=nb::cast<bool>(weather["include_largest_surface_basin"]);
            if(weather.contains("extra_basins"))w.extra_basins=nb::cast<std::vector<int>>(weather["extra_basins"]);
            if(weather.contains("moment_day"))w.moment_day=nb::cast<int>(weather["moment_day"]);
            if(weather.contains("moment_seconds"))w.moment_seconds=num(weather,"moment_seconds");
            if(weather.contains("end_at_moment"))w.end_at_moment=nb::cast<bool>(weather["end_at_moment"]);
            Config tmp;const auto&c=cfg_of(config,tmp);LocalWaterResult r;
            {nb::gil_scoped_release release;r=local_water(m,w,c,snapshots,initial,max_step,
                [&](int day,double volume,double seconds){if(!progress.is_none()){nb::gil_scoped_acquire acquire;progress(day,volume,seconds);}},
                [&](int day,const std::vector<double>&h,const std::vector<double>&v,const std::vector<int>&active,double step,const std::vector<double>&low,double seconds){if(!frame.is_none()){nb::gil_scoped_acquire acquire;frame(day,arr(h),arr(v),arr(active),step,arr(low),seconds);}});}
            nb::dict d;d["snapshot_days"]=r.snapshot_days;d["stages"]=r.stages;d["volumes"]=r.volumes;
            d["stages_low"]=r.stages_low;d["head_precision"]="compensated";
            d["snapshot_time"]=w.duration_seconds>0?"end_of_accepted_interval":"end_of_day";d["comparison_frame_time"]="midday";d["moment_day"]=r.moment_day;d["moment_seconds"]=r.moment_seconds;d["moment_stage"]=arr(r.moment_stage);d["moment_low"]=arr(r.moment_low);d["moment_volume"]=arr(r.moment_volume);d["moment_flow"]=arr(r.moment_flow);
            d["linear_solver"]=c.get("local.water_scc_linear",LOCAL_WATER_SCC_LINEAR_DEFAULT)!=0?"jacobian-scc-blocks-with-global-fallback":"global-sparse-newton";
            d["evaluation_cache"]=c.get("local.water_exact_evaluation_cache",LOCAL_WATER_EXACT_CACHE_DEFAULT)!=0?"same-evaluation-satisfied-rows-and-dry-groups":"disabled";
            if(!r.region_audit.cells.empty()){
                nb::dict region;region["model_id"]=LOCAL_WATER_REGION_AUDIT_MODEL_ID;region["cells"]=r.region_audit.cells;
#define REGION_FIELD(x) region[#x]=r.region_audit.x
                REGION_FIELD(initial);REGION_FIELD(final);REGION_FIELD(input);REGION_FIELD(evap);REGION_FIELD(seep);REGION_FIELD(surface_in);REGION_FIELD(surface_out);REGION_FIELD(ground_in);REGION_FIELD(ground_out);REGION_FIELD(residual);REGION_FIELD(max_step_residual);
#undef REGION_FIELD
                if(w.audit_daily)region["daily_cumulative"]=r.region_audit.daily_cumulative;
                d["region_audit"]=region;
            }
            d["complete_forcing_interval"]=w.duration_seconds<=0 || w.start_day*w.day_seconds+w.start_seconds+w.duration_seconds>=w.rain_mm.size()*w.day_seconds-1e-6;
            d["total_storage"]=arr(r.total_storage);d["exit_m3"]=arr(r.exit_m3);d["input_m3"]=arr(r.input_m3);d["evap_m3"]=arr(r.evap_m3);d["seep_m3"]=arr(r.seep_m3);d["outlet_faces"]=r.outlet_faces;d["outlet_volumes"]=r.outlet_volumes;
            d["mean_transfer_m3s"]=arr(r.mean_transfer_m3s);d["face_from"]=arr(r.face_from);d["face_to"]=arr(r.face_to);
            d["mean_absolute_transfer_m3s"]=arr(r.mean_absolute_transfer_m3s);
            if(!r.bedload_gauge_days.empty()){d["bedload_gauge_days"]=arr(r.bedload_gauge_days);d["bedload_gauge_totals"]=r.bedload_gauge_totals;}
            if(!r.sediment_change_m.empty()){
                d["sediment_change_m"]=arr(r.sediment_change_m);d["sediment_in_m3"]=r.sediment_in_m3;d["sediment_out_m3"]=r.sediment_out_m3;
                d["sediment_routed_m3"]=r.sediment_routed_m3;d["sediment_residual_m3"]=r.sediment_residual_m3;d["sediment_max_change_m"]=r.sediment_max_change_m;
                d["sediment_supercritical_water_m3"]=r.sediment_supercritical_water_m3;d["sediment_wet_face_water_m3"]=r.sediment_wet_face_water_m3;
                d["sediment_feed_water_m3"]=r.sediment_feed_water_m3;d["sediment_free_overfall_water_m3"]=r.sediment_free_overfall_water_m3;}
            d["conduit_return"]=arr(r.conduit_return);d["ground_from"]=arr(r.ground_from);d["ground_to"]=arr(r.ground_to);d["mean_ground_transfer_m3s"]=arr(r.mean_ground_transfer_m3s);
            if(!w.closed_return_cells.empty())d["closed_return_cells"]=w.closed_return_cells;
            if(w.source_passages)d["source_passages"]=true;
            if(!r.finite_pipes.empty()){
                nb::list records;
                for(const auto&p:r.finite_pipes){
                    nb::dict row;
                    row["inlet"]=p.inlet;row["spring"]=p.spring;row["inlet_z"]=p.inlet_z;row["spring_z"]=p.spring_z;
                    row["length_m"]=p.length_m;row["side_m"]=p.side_m;row["capacity_m3"]=p.capacity_m3;
                    row["initial_m3"]=p.initial_m3;row["final_m3"]=p.final_m3;row["intake_m3"]=p.intake_m3;
                    row["return_m3"]=p.return_m3;row["moment_m3"]=p.moment_m3;row["moment_return_m3s"]=p.moment_return_m3s;
                    row["day_end_m3"]=p.day_end_m3;
                    row["inlet_node"]=p.inlet_node;row["spring_node"]=p.spring_node;
                    row["inlet_to_cell_floor_m"]=p.inlet_to_cell_floor_m;row["spring_to_cell_floor_m"]=p.spring_to_cell_floor_m;
                    row["covered"]=p.covered;row["recharge_area_m2"]=p.recharge_area_m2;row["mean_cover_m"]=p.mean_cover_m;
                    row["residence_s"]=p.residence_s;
                    if(p.covered){row["covered_cells"]=p.covered_cells;row["patch_capacity_m3"]=p.patch_capacity_m3;row["final_patch_m3"]=p.final_patch_m3;row["moment_patch_m3"]=p.moment_patch_m3;}
                    records.append(row);
                }
                d["finite_pipes"]=records;
            }
            d["ground_external_m3"]=arr(r.ground_external_m3);d["direct_runoff_outlet_m3"]=arr(r.direct_runoff_outlet_m3);
            d["runoff_inlet"]=arr(r.runoff_inlet);d["runoff_source_model"]=LOCAL_RUNOFF_SOURCE_MODEL_ID;d["surface_controls"]=w.resolve_surface?"all_included":"wet_front";
            d["minimum_volume"]=arr(r.minimum_volume);d["minimum_stage"]=arr(r.minimum_stage);d["minimum_low"]=arr(r.minimum_low);d["minimum_sampling"]="accepted_substep_boundaries_including_evaluation_start";
            d["model_cells"]=arr(r.model_cells);d["selected_basins"]=r.selected_basins;
            d["modeled_area_m2"]=r.modeled_area_m2;d["full_domain_area_m2"]=r.full_domain_area_m2;d["minimum_divide_freeboard_m"]=r.minimum_divide_freeboard_m;d["divide_tests"]=r.divide_tests;
            d["maximum_surface_froude"]=r.maximum_surface_froude;d["surface_face_transfer_m3"]=r.surface_face_transfer_m3;d["supercritical_face_transfer_m3"]=r.supercritical_face_transfer_m3;
            d["smoothing_seconds"]=r.smoothing_seconds;d["linear_seconds"]=r.linear_seconds;d["line_search_seconds"]=r.line_search_seconds;
            d["direct_factorizations"]=r.direct_factorizations;d["direct_failures"]=r.direct_failures;
#define WATER_FIELD(x) d[#x]=r.x
            WATER_FIELD(initial);WATER_FIELD(final);WATER_FIELD(input);WATER_FIELD(evap);WATER_FIELD(seep);WATER_FIELD(outlet);WATER_FIELD(residual);WATER_FIELD(max_local_residual);WATER_FIELD(max_surface_jump);WATER_FIELD(substeps);WATER_FIELD(retries);WATER_FIELD(iterations);
            WATER_FIELD(minimum_sampled_states);WATER_FIELD(spring_mode_changes);WATER_FIELD(max_surface_balance_error);WATER_FIELD(max_junction_balance_error);WATER_FIELD(max_spring_head_violation);WATER_FIELD(max_storage_scatter_error);
            WATER_FIELD(generated_runoff_m3);WATER_FIELD(direct_precip_m3);WATER_FIELD(max_source_balance_error_m3);
            WATER_FIELD(setup_seconds);WATER_FIELD(simulated_seconds);WATER_FIELD(scc_linear_solves);WATER_FIELD(scc_linear_fallbacks);
            WATER_FIELD(cached_storage_checks);WATER_FIELD(cached_satisfied_smoother_rows);WATER_FIELD(cached_dry_member_queries);
#undef WATER_FIELD
            return d;
        },nb::arg("weather"),nb::arg("config"),nb::arg("snapshots"),nb::arg("initial_depth")=0.,nb::arg("max_step_seconds")=3600.,nb::arg("progress").none()=nb::none(),nb::arg("day_frame").none()=nb::none());
    module.def("local_mesh_restore",[](nb::dict d){return restore(d);});
    // Published beds store the centre and perimeter of each fan. Use the same
    // assembly as the producer, including its face order for signed discharges.
    module.def("local_mesh_from_fans", [](const nb::dict& meta, ArrD2 columns, ArrI2 sources,
                                         ArrI2 fans) {
        LocalMesh m;
        m.island = nb::cast<int>(meta["island"]);
        m.refinement = nb::cast<int>(meta["refinement"]);
        m.source_res = num(meta,"source_res");
        m.porosity = num(meta,"porosity");
        m.strat = strat(nb::cast<nb::dict>(meta["strat"]));
        m.strat.on = nb::cast<bool>(meta["strat_on"]);
        const size_t cell_count = nb::cast<size_t>(meta["cell_count"]);
        if (columns.shape(1)!=10 || sources.shape(1)!=1 || columns.shape(0)!=sources.shape(0)
                || fans.shape(1)!=1) throw std::invalid_argument("invalid bed columns");
        nb::gil_scoped_release release;
        m.nodes.reserve(columns.shape(0));
        m.cells.reserve(cell_count);
        for (size_t i=0; i<columns.shape(0); ++i) {
            const auto* p = columns.data()+10*i;
            LocalNode v;
            v.x=p[0]; v.z=p[1]; v.rock=p[2]; v.soil=p[3]; v.top=p[4]; v.floor=p[5];
            v.runoff_mm=p[6]; v.rain_mm=p[7]; v.pet_mm=p[8]; v.bfi=p[9]; v.source_cell=sources.data()[i];
            m.nodes.push_back(v);
        }
        std::vector<int> centers;
        const auto* words = fans.data();
        const size_t count = fans.shape(0);
        for (size_t i=0; i<count;) {
            if (count-i<3 || words[i+2]<3 || size_t(words[i+2])>count-i-3)
                throw std::invalid_argument("invalid bed perimeter");
            LocalCell cell;
            cell.source_cell=words[i]; centers.push_back(words[i+1]);
            const size_t end=i+3+words[i+2];
            cell.vertices.assign(words+i+3,words+end);
            m.cells.push_back(std::move(cell));
            i=end;
        }
        if (m.cells.size()!=cell_count) throw std::invalid_argument("invalid bed cell count");
        assemble_local_fans(m,centers);
        return m;
    });
    module.def("local_water_model_id",[]{return std::string(LOCAL_WATER_MODEL_ID);});
    module.def("local_water_return_control_id",[]{return std::string("mapped-return-closure-v1");});
    module.def("local_finite_pipe_model_id",[]{return std::string("bounded-sloping-passage-v1");});
    module.def("local_slope_runout_model_id",[]{return std::string("source-support-frictional-runout-v1");});
    module.def("local_fixed_runoff_model_id",[]{return std::string(LOCAL_RUNOFF_SOURCE_MODEL_ID);});
    module.def("local_water_region_audit_model_id",[]{return std::string(LOCAL_WATER_REGION_AUDIT_MODEL_ID);});
    module.def("local_submerged_bedload_model_id",[]{return std::string(LOCAL_SUBMERGED_BEDLOAD_MODEL_ID);});
    module.def("local_water_exact_cache_model_id",[]{return std::string("same-evaluation-pure-query-cache-v1");});
    module.def("local_water_dry_block_cache_model_id",[]{return std::string("bit-preserving-dry-composite-blocks-v1");});
    module.def("local_hydraulic_geometry_model_id",[]{return std::string(LOCAL_HYDRAULIC_GEOMETRY_MODEL_ID);});
    module.def("local_scc_linear_model_id",[]{return std::string("jacobian-dependency-blocks-v1");});
    module.def("local_water_default_linear_solver",[]{return std::string(LOCAL_WATER_SCC_LINEAR_DEFAULT?"blocks":"global");});
    module.def("local_water_interval_model_id",[]{return std::string("actual-forcing-interval-v1");});
    module.def("local_water_block_linear_probe",[]{const auto r=local_water_block_linear_probe();return arr(std::vector<double>(r.begin(),r.end()));});
    module.def("local_water_parallel_model_id",[]{return std::string("ordered-parallel-evaluator-v1");});
    module.def("local_loose_repose_model_id",[]{return std::string(LOCAL_LOOSE_REPOSE_MODEL_ID);});
    module.def("local_mesh_levels_model_id",[]{return std::string("conforming-quad-levels-v1");});
    module.def("local_karst_sender_cap_model_id",[]{return std::string("coupled-post-erosion-sender-ceiling-v1");});
    module.def("local_solid_model_id",[]{return std::string("layer-bounded-source-sediment-and-karst-ceiling-v1");});
    module.def("local_water_precision_probe",[](double datum){const auto q=local_water_precision_probe(datum);return arr(std::vector<double>(q.begin(),q.end()));});
    module.def("local_water_empty_storage_probe",&local_water_empty_storage_probe);
    module.def("local_mesh_create",[](nb::dict initial,nb::dict pilot,nb::dict layer,int island,int refinement,nb::dict origin){
        Group g,p;const ArrAnyC shape=nb::cast<ArrAnyC>(initial["height"]);g.H=p.H=int(shape.shape(0));g.W=p.W=int(shape.shape(1));
        auto field=[&](const char*name){GridD out(g.H,g.W);out.v=dv(initial,name);return out;};
        g.height=field("height");g.strat_top=field("strat_top");g.skel_top=field("skel_top");
        if(initial.contains("loose0_m"))g.loose0=field("loose0_m");g.runoff=field("runoff_mm");g.rain=field("rain_mm");g.pet=field("pet_mm");g.bfi=field("bfi");
        g.island_id=Grid<int16_t>(g.H,g.W);g.island_id.v=anyvec<int16_t>(initial["island_id"]);
        p.river=Grid<uint8_t>(g.H,g.W,0);p.lake=Grid<uint8_t>(g.H,g.W,0);std::vector<uint8_t>levels;
        if(pilot.contains("levels")){
            if(pilot.contains("refine"))throw std::invalid_argument("local mesh: choose a binary hint or explicit levels, not both");
            const auto a=nb::cast<ArrAnyC>(pilot["levels"]);
            if(a.dtype()!=nb::dtype<uint8_t>() || a.ndim()!=2 || a.shape(0)!=size_t(g.H-1) || a.shape(1)!=size_t(g.W-1))throw std::invalid_argument("local mesh: levels must be a uint8 source-quad raster");
            levels=anyvec<uint8_t>(pilot["levels"]);
        }else p.river.v=anyvec<uint8_t>(pilot["refine"]);
        g.res_km=num(origin,"res_m")/1000;g.x0=num(origin,"x0_km");g.y0=num(origin,"y0_km");g.islands.resize(island+1);g.islands[island].strat=strat(layer);
        GridD structural_shift;
        if(initial.contains("column_shift_m")){
            const auto a=nb::cast<ArrAnyC>(initial["column_shift_m"]);
            if(a.ndim()!=2 || a.shape(0)!=size_t(g.H) || a.shape(1)!=size_t(g.W))
                throw std::invalid_argument("local mesh: column_shift_m must match source dimensions");
            structural_shift=field("column_shift_m");
        }
        LocalMesh out;{nb::gil_scoped_release release;out=local_mesh(g,p,island,refinement,levels,
            structural_shift.size()?&structural_shift:nullptr);}return out;
    });
}
