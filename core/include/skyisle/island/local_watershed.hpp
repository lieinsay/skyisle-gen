#pragma once
#include "skyisle/island/types.hpp"
#include "skyisle/island/watershed_geometry.hpp"
#include <atomic>
#include <functional>
namespace skyisle::island {
inline constexpr const char* LOCAL_WATER_MODEL_ID="pl-fv-dwe-v6-dry-storage-head";
inline constexpr const char* LOCAL_RUNOFF_SOURCE_MODEL_ID="fixed-geometry-source-inlets-v1";
inline constexpr const char* LOCAL_HYDRAULIC_GEOMETRY_MODEL_ID="connected-pl-sublevel-storage-v1";
inline constexpr const char* LOCAL_WATER_REGION_AUDIT_MODEL_ID="accepted-physical-surface-region-ledger-v1";
inline constexpr bool LOCAL_WATER_SCC_LINEAR_DEFAULT=true;
inline constexpr bool LOCAL_WATER_EXACT_CACHE_DEFAULT=true;
inline constexpr const char* LOCAL_LOOSE_REPOSE_MODEL_ID="pl-fv-loose-repose-v1";
inline constexpr const char* LOCAL_SUBMERGED_BEDLOAD_MODEL_ID="delivered-gravel-through-pools-v1";
struct LocalNode {
    double x=0,z=0,rock=0,soil=0,top=0,floor=0,area=0;
    double runoff_mm=0,rain_mm=0,pet_mm=0,bfi=0;
    int source_cell=-1;bool boundary=false;
};
struct LocalTriangle {int a=0,b=0,c=0,cell=0;double area=0;};
std::array<double,3> local_wet_vertex_areas(const LocalTriangle&,const std::array<double,3>& bed,double head);
struct LocalEdge {int a=0,b=0;double length=0,width=0;};
struct LocalCell {std::vector<int> vertices,triangles;double x=0,z=0,area=0;int source_cell=-1;};
struct LocalFace {int a=-1,b=-1,u=0,v=0;double length=0,distance=0;};
struct LocalMesh {
    int island=0,refinement=1;
    double source_res=100,porosity=.3;
    StratRec strat;
    bool hydraulic=false;
    int hydraulic_split_cells=0;
    std::vector<LocalNode> nodes;
    std::vector<LocalTriangle> triangles;
    std::vector<LocalEdge> edges;
    std::vector<int> offsets,adjacent,edge_index;
    std::vector<LocalCell> cells;
    std::vector<LocalFace> faces;
};
// Numerical selection uses pilot footprints or explicit per-source-quad
// subdivision levels. Heights and stocks always start from the pre-window PL.
LocalMesh local_mesh(const Group& initial,const Group& pilot,int island,int refinement,
    const std::vector<uint8_t>& quad_levels={},const GridD* common_column_shift=nullptr,
    std::vector<double>* sampled_column_shift=nullptr);
// 按原顺序从各单元的中心和周界重建固体网格。生成和读取成熟床面共用这套三角面、面积及相邻关系。
void assemble_local_fans(LocalMesh& terrain,const std::vector<int>& centers);
// Build geometric edges and adjacency from an already conforming triangulation.
void assemble_local_edges(LocalMesh& terrain);
std::vector<int> local_portal_cells(const LocalMesh& mesh,const std::vector<double>& cell_floor);
LocalMesh local_hydraulic_mesh(const LocalMesh& terrain,const std::vector<int>& portal_nodes={});
LocalMesh local_coarsen_water(const LocalMesh& hydraulic,double span_m,const std::vector<int>& preserved_quads,
                             const std::vector<int>& portal_nodes);
struct LocalTerrainProjection {
    std::vector<std::array<int,3>> vertices;
    std::vector<std::array<double,3>> weights;
    double max_quad_rock_error_m3=0,max_quad_soil_error_m3=0;
};
LocalTerrainProjection local_project_terrain(const LocalMesh& parent,LocalMesh& target);
struct RegisteredRockProjection {
    double max_native_volume_error_m3=0,maximum_redistribution_m=0;
    size_t adjusted_quads=0;
};
RegisteredRockProjection apply_registered_rock(const LocalMesh& survey,const std::vector<double>& correction,LocalMesh& target);
struct LocalRoute {
    std::vector<int> receiver,order,secondary;
    std::vector<double> filled,length,water,secondary_fraction;
    struct OutletShare { int node; double fraction; };
    std::vector<int> flooded_offsets;
    std::vector<OutletShare> flooded_outlets;
    double part(int k) const { return secondary_fraction.empty() ? 0. : secondary_fraction[k]; }
    bool spreads(int k) const {
        return !flooded_offsets.empty() && flooded_offsets[k]<flooded_offsets[k+1];
    }
    template<class F> void receivers(int k, F&& action) const {
        if (receiver[k] < 0) return;
        if (spreads(k)) {
            for (int i=flooded_offsets[k];i<flooded_offsets[k+1];++i)
                action(flooded_outlets[i].node,flooded_outlets[i].fraction);
            return;
        }
        const double fraction = part(k);
        action(receiver[k], 1. - fraction);
        if (fraction > 0) action(secondary[k], fraction);
    }
    void deliver(int k, double quantity, std::vector<double>& result) const {
        if (receiver[k] < 0) return;
        if (spreads(k)) {
            const int last=flooded_offsets[k+1]-1;
            double remaining=quantity;
            for (int i=flooded_offsets[k];i<last;++i) {
                const auto& outlet=flooded_outlets[i];
                const double share=quantity*outlet.fraction;
                result[outlet.node]+=share;
                remaining-=share;
            }
            result[flooded_outlets[last].node]+=remaining;
            return;
        }
        const double second = quantity * part(k);
        result[receiver[k]] += quantity - second;
        if (second != 0) result[secondary[k]] += second;
    }
};
// Distribute formative transport across connected flooded openings. Surface
// replay still resolves actual hydraulic heads and fluxes on the native faces.
int route_flooded_conveyance(const LocalMesh&,const std::vector<double>& bed,const std::vector<double>& spill,
                             const std::vector<uint8_t>& wet,LocalRoute&);
LocalRoute local_routes(const LocalMesh& mesh,const std::vector<double>& ground);
LocalRoute local_facet_routes(const LocalMesh& mesh,const std::vector<double>& ground);
struct LocalCatchment {
    int outlet=-1;
    double area_m2=0,wet_area_m2=0;
    int channel_rank=0; // 按面积预留的河网顺序；只有当刻存在实测过水河段才显示编号。
    int flowing_edges=0;
    int stream_order=0,headwaters=0;
    double longest_channel_m=0;
    bool major_scale=false;
};
struct LocalCatchments {
    std::vector<int> vertex_id; // 各顶点所属出口分区的下标加一，包含直排坡面。
    std::vector<LocalCatchment> regions;
};
LocalCatchments delineate_local_catchments(const LocalMesh& mesh,const LocalRoute& routes);
void rank_catchment_channels(const LocalMesh& mesh,const LocalRoute& routes,const std::vector<double>& contributing_m2,
        double min_m2,LocalCatchments& survey,const std::vector<uint8_t>* surveyed_edges=nullptr);
void measure_catchment_wet_area(const LocalMesh& mesh,const std::vector<WaterBedFace>& faces,LocalCatchments& survey);
std::vector<DrainagePoint> survey_local_channels(const LocalMesh& mesh,const Config& config,
        std::vector<std::array<int,2>>* channel_edges=nullptr,LocalCatchments* catchments=nullptr);
std::vector<uint8_t> pilot_valley_stations(const LocalMesh& mesh,const Config& config);
void mark_local_channel_flow(const LocalMesh& mesh,const std::vector<DrainagePoint>& channels,
        const std::vector<double>& flow,std::vector<WaterBedFace>& faces,LocalCatchments* survey=nullptr);
struct LocalDepression {double spill_level=0,bottom=0;std::vector<int> nodes;};
// Read-only exact minimax escape height on the PL terrain graph. No artificial
// drainage gradient is added; a flat or directly draining point has no basin.
LocalDepression local_depression(const LocalMesh& mesh,int node);
std::vector<double> local_escape_levels(const LocalMesh& mesh,const std::vector<double>& ground,int stop_at=-1);
struct LocalSlideRecord {
    double year=0,toe_x=0,toe_z=0,deposit_x=0,deposit_z=0,distance_m=0;
    double scar_m2=0,rock_m3=0,loose_solid_m3=0,deposit_m3=0,export_m3=0;
};
struct ShoreExchange {
    double rock_m3=0,loose_m3=0,settled_m3=0,exported_m3=0,bar_m3=0;
    double peak_cut_m=0,peak_x=0,peak_z=0;
    int64_t contacts=0;
    void observe_cut(const LocalNode& node,double cut) {
        if(cut>peak_cut_m){peak_cut_m=cut;peak_x=node.x;peak_z=node.z;}
    }
};
struct LocalSolidLedger {
    int64_t delta_basins=0, delta_inlets=0;
    double delta_retained_solid_m3=0.;
    double backwater_reassigned_solid_m3=0; // Part of retained incoming sediment, not a new source.
    double lateral_rock_m3=0,lateral_loose_m3=0,lateral_fines_m3=0;
    int64_t lateral_contacts=0;
    double years=0,rock0=0,rock1=0,soil0=0,soil1=0;
    double structural_shift_integral_m3=0,structural_fraction=0;
    double fluvial=0,weather=0,failed=0,bed_out=0,fines_out=0,dissolved=0,residual=0;
    double geometry_rock_error=0,geometry_soil_error=0,max_iteration_error=0;
    double max_local_fluvial_residual_m3=0,max_step_solid_residual_m3=0;
    // gravity_out is a subset of bed_out; loose_face_transfer counts every
    // conservative face transfer, including repeated passage of material.
    double gravity_out=0,loose_face_transfer=0,max_loose_slope_excess_m=0;
    double creep_solid_transfer_m3=0;
    int64_t creep_substeps=0;
    int64_t shore_weather_steps=0;
    double submerged_lime_recharge_m3=0,submerged_lime_dissolved_m3=0;
    double max_recharge_survey_error_m3yr=0;
    ShoreExchange river_banks,lake_banks;
    double lake_max_fetch_m=0,lake_max_shields=0;
    double max_loose_transfer_residual_m3=0;
    int64_t loose_transfers=0;
    // Diagnostic before the fast loose transfer, never a final water depth.
    double max_fluvial_intermediate_reversal_m=0,fluvial_reversal_before_drop_m=0;
    double fluvial_reversal_x_m=0,fluvial_reversal_z_m=0,fluvial_reversal_receiver_soil_m=0;
    double fluvial_reversal_time_yr=0,fluvial_reversal_step_yr=0;
    int64_t fluvial_intermediate_reversal_observations=0;
    // Throughput subsets, not additional export or newly created material.
    double karst_in_solid_m3=0,karst_deposited_solid_m3=0,karst_out_solid_m3=0,karst_cap_bypass_solid_m3=0;
    int64_t fluvial_losing_layer_stop_events=0;
    double max_forming_water_error_m3yr=0;
    int last_passage_contacts=0,last_passage_depressions=0;
    std::vector<LocalSlideRecord> slide_events;
    double max_slide_mass_error_m3=0,max_slide_travel_m=0;
    int deposited_slides=0,exported_slides=0;
    std::vector<int> final_sediment_receiver;
    std::vector<int> final_sediment_secondary;
    std::vector<double> final_sediment_secondary_fraction;
    std::vector<double> final_bed_solid_in_m3yr,final_bed_solid_out_m3yr;
    // Signed share of this step's settled solids received across submerged bed elements.
    std::vector<double> final_lake_bed_transfer_m3yr;
    std::vector<double> final_washload_source_m3yr;
    // Lower bound on directly fluvial deposits still in place. Later removal
    // consumes this label first; colluvial emplacement receives no such label.
    std::vector<double> direct_alluvium_m;
    double labeled_solid_added_m3=0,labeled_solid_removed_m3=0;
    void remove_alluvium(int k,double thickness,double solid_area);
    std::vector<double> contact_solution_lowering_m;
    double contact_solution_dissolved_m3=0,contact_solution_captured_m3=0,max_contact_solute_error_kg=0;
    int steps=0,retries=0,bank_events=0;
};
LocalSolidLedger local_evolve(LocalMesh& mesh,const Config& cfg,uint64_t seed,
    const std::function<void(int,double)>& progress={});
void transport_hillslope_soil(LocalMesh& mesh,const Config& config,double years,LocalSolidLedger& ledger);
void local_relax_loose(LocalMesh&,const Config&,LocalSolidLedger&,const std::vector<int>* disturbed=nullptr,
                       std::vector<int>* changed=nullptr);
double local_coefficient_bound(const LocalMesh& mesh,const Config& cfg,double dt);
// One possible mapped underground passage, expressed as a square equivalent
// section. Dimensions are explicit scenario inputs, not inferred from rain.
struct LocalPipeSpec {
    int spring=-1,inlet=-1;
    double side_m=0,manning_n=0,length_factor=1,initial_m3=0;
    int inlet_node=-1,spring_node=-1;
    double mapped_length_m=0;
    double covered_flux_m_s=0,specific_yield=0,ground_speed_m_s=0;
    std::vector<int> covered_nodes;
    // A refined source vertex can belong fractionally to neighbouring fields.
    // The soil value is already weighted, in m3 of bulk sediment per m2.
    std::vector<double> covered_weights,covered_soil_per_area;
    std::vector<double> initial_patch_m3;
};
struct LocalPipeRecord {
    int spring=-1,inlet=-1,order_index=-1;
    double length_m=0,inlet_z=0,spring_z=0,side_m=0,capacity_m3=0,manning_n=0;
    double initial_m3=0,final_m3=0,intake_m3=0,return_m3=0;
    double moment_m3=0,moment_return_m3s=0;
    std::vector<double> day_end_m3;
    int inlet_node=-1,spring_node=-1;
    double inlet_to_cell_floor_m=0,spring_to_cell_floor_m=0;
    bool covered=false;
    double recharge_area_m2=0,mean_cover_m=0,residence_s=0;
    std::vector<int> covered_cells;
    std::vector<double> patch_capacity_m3,final_patch_m3,moment_patch_m3;
};
struct LocalWaterForcing {
    std::vector<double> rain_mm,temp_c,reference_temp_c;
    // Observed days before calendar day zero, for snow and delayed land runoff.
    std::vector<double> antecedent_rain_mm,antecedent_temp_c;
    void validate_antecedent() const;
    double climate_rain_mm=0,reference_height_m=0,lapse_c_km=0,day_seconds=86400;
    int evaluation_start_day=0;
    int start_day=0;
    double start_seconds=0;
    double initial_level_z=std::numeric_limits<double>::quiet_NaN();
    std::vector<double> initial_volumes;
    std::vector<double> initial_head_hi,initial_head_lo;
    std::vector<int> initial_active;
    double initial_step_seconds=0;
    double duration_seconds=0; // Optional actual-time interval, not a forcing rescale.
    // Numerical control-set choice; catchment source targets do not depend on it.
    bool resolve_surface=true;
    std::vector<double> study_points;
    bool include_largest_surface_basin=true;
    std::vector<int> extra_basins;
    int moment_day=-1;
    double moment_seconds=0;
    bool end_at_moment=false; // Stop at this absolute source time, including the initial midnight.
    std::vector<double> seep_m_day;
    // Passive physical-surface control region. It never changes the solve.
    std::vector<int> audit_cells;
    bool audit_daily=false;
    // Optional finite coarse-material inventory on selected physical cells.
    std::vector<int> sediment_cells,sediment_feed_faces;
    std::vector<int> bedload_gauge_faces,bedload_gauge_signs;
    std::vector<double> immobile_soil_m;
    double grain_m=0,skin_fraction=0,feed_solid_m3_per_water_m3=0;
    // Diagnostic interception of a complete mapped fast path. Its existing
    // rainfall / hillslope inlets stay fixed while the surface is released.
    std::vector<int> closed_return_cells;
    std::vector<LocalPipeSpec> finite_pipes;
    // Weather observations used only by the formative wave survey.
    std::vector<double> wind_from_deg,wind_ms;
    bool source_passages=false;
};
struct LocalWaterRegionLedger {
    std::vector<int> cells;
    std::vector<std::array<double,8>> daily_cumulative;
    double initial=0,final=0,input=0,evap=0,seep=0;
    double surface_in=0,surface_out=0,ground_in=0,ground_out=0;
    double residual=0,max_step_residual=0;
};
struct LocalWaterResult {
    LocalWaterRegionLedger region_audit;
    std::vector<double> sediment_change_m;
    double sediment_in_m3=0,sediment_out_m3=0,sediment_routed_m3=0,sediment_residual_m3=0;
    double sediment_max_change_m=0,sediment_supercritical_water_m3=0,sediment_wet_face_water_m3=0;
    double sediment_feed_water_m3=0,sediment_free_overfall_water_m3=0;
    std::vector<int> bedload_gauge_days;
    std::vector<std::array<double,9>> bedload_gauge_totals;
    std::vector<LocalPipeRecord> finite_pipes;
    std::vector<int> snapshot_days;
    std::vector<std::vector<double>> stages,volumes;
    std::vector<std::vector<double>> stages_low;
    std::vector<double> total_storage,exit_m3,input_m3,evap_m3,seep_m3;
    std::vector<std::vector<int>> outlet_faces;
    std::vector<std::vector<double>> outlet_volumes;
    std::vector<double> mean_transfer_m3s;
    std::vector<double> mean_absolute_transfer_m3s;
    std::vector<int> face_from,face_to;
    std::vector<int> conduit_return,ground_from,ground_to;
    std::vector<double> mean_ground_transfer_m3s;
    std::vector<double> ground_external_m3,direct_runoff_outlet_m3;
    std::vector<int> runoff_inlet;
    double generated_runoff_m3=0,direct_precip_m3=0,max_source_balance_error_m3=0;
    std::vector<double> minimum_volume,minimum_stage,minimum_low;
    int minimum_sampled_states=0,spring_mode_changes=0;
    double max_surface_balance_error=0,max_junction_balance_error=0;
    double max_spring_head_violation=0,max_storage_scatter_error=0;
    std::vector<int> model_cells,selected_basins;
    double modeled_area_m2=0,full_domain_area_m2=0,minimum_divide_freeboard_m=1e100;
    int divide_tests=0;
    double maximum_surface_froude=0,surface_face_transfer_m3=0,supercritical_face_transfer_m3=0;
    int moment_day=-1;
    double moment_seconds=0;
    std::vector<double> moment_stage,moment_low,moment_volume,moment_flow;
    std::vector<int> moment_active;
    double moment_next_step_seconds=0;
    double smoothing_seconds=0,linear_seconds=0,line_search_seconds=0;
    double setup_seconds=0,simulated_seconds=0;
    int scc_linear_solves=0,scc_linear_fallbacks=0;
    int64_t cached_storage_checks=0,cached_satisfied_smoother_rows=0,cached_dry_member_queries=0;
    int direct_factorizations=0,direct_failures=0;
    double initial=0,final=0,input=0,evap=0,seep=0,outlet=0,residual=0;
    double max_local_residual=0,max_surface_jump=0;
    int substeps=0,retries=0,iterations=0;
};
// cancel 仅由调用方单向置位，取消时返回空结果，不能用作已完成的水账。
LocalWaterResult local_water(const LocalMesh& mesh,const LocalWaterForcing& forcing,
    const Config& cfg,const std::vector<int>& snapshot_days,double initial_depth=0,
    double max_step_seconds=3600,const std::function<void(int,double,double)>& progress={},
    const std::function<void(int,const std::vector<double>&,const std::vector<double>&,const std::vector<int>&,double,const std::vector<double>&,double)>& day_frame={},
    const std::atomic<bool>* cancel=nullptr);
std::array<double,3> local_water_precision_probe(double datum);
std::array<double,3> local_water_block_linear_probe();
std::array<double,3> local_water_empty_storage_probe();
std::array<double,3> local_face_flux(const LocalMesh& mesh,int face,double head_a_hi,double head_a_lo,double head_b_hi,double head_b_lo,double manning_n);
std::vector<WaterBedFace> local_faces(const LocalMesh& mesh,const std::vector<double>& stage={});
// Reconstruct moving water on a resolved slope from one accepted hydraulic state.
// Output keeps the original bed and storage per control. Kind 3 denotes slope runoff.
struct LocalBasinSurvey;
std::vector<WaterBedFace> local_flow_surface(const LocalMesh& mesh, const std::vector<double>& head,
    const std::vector<double>& volume, const std::vector<double>& signed_flux,const LocalBasinSurvey* basins=nullptr,
    double runoff_manning_n=0.);
// Horizontal mean velocity (m/s) and whether the measured faces resolve both components.
std::vector<std::array<double,3>> local_surface_current(const LocalMesh& mesh,
    const std::vector<double>& head,const std::vector<double>& volume,const std::vector<double>& signed_flux);
std::vector<std::array<float,5>> local_terrain_appearance(const LocalMesh& mesh,
    const std::vector<double>& fluvial_thickness,double cover_scale);
}
