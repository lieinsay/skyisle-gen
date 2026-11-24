#pragma once
#include <array>
#include <vector>

namespace skyisle::island {
struct LocalMesh;
enum class ReachGravelRouting { section_mean, mixed_strips, stream_tubes };
struct ReachDrainageSupport {
    int outlet=-1, vertices=0;
    std::vector<std::array<int,2>> edges;
    std::vector<double> saddle;
};
ReachDrainageSupport reach_drainage_support(const LocalMesh&,const std::vector<int>& mobile_vertices);
// The survey is an observation of one native terrain. Material moves between
// its shared vertices; cross sections never acquire independent sediment stores.
struct ReachLandformSurvey {
    std::vector<double> stations, lateral, area, rock, soil, immobile, carbonate;
    std::vector<std::array<int,3>> samples;
    std::vector<std::array<double,3>> weights;
    std::vector<int> offsets, owners;
    std::vector<double> owned_area;
    ReachDrainageSupport drainage;
    std::vector<int> local_section;
    std::vector<double> curvature_per_m;
    std::vector<std::array<int,2>> slope_edges;
    std::vector<double> slope_lengths;
    std::vector<int> slope_frontier,slope_rim;
};
struct ReachLandformForcing {
    std::vector<double> discharge, frequency;
    std::vector<double> downstream_stage, local_discharge;
    std::vector<double> tributary_solid_m3yr;
    double manning=.035, grain_m=.04, skin_fraction=1, gravel_porosity=.3, mineral_porosity=.4;
    double seconds_per_year=336.*86400., bedload_supply_m3yr=0;
    double carbonate_kg_m3=0, equilibrium_kg_m3=0, mineral_transfer_m_s=0;
    double upstream_activated_fraction=0, outlet_slope=0, mineral_wear_m3_j=0;
    double secondary_flow_factor=0, grain_friction_tangent=0;
    double repose_degrees=0,repose_tolerance_m=.001;
    ReachGravelRouting gravel_routing=ReachGravelRouting::section_mean;
    bool integrate_strip_capacity=false;
    bool move_gravel=true,record_stages=false,measured_solid_inflow=false,checkpoint_on_migration=false,area_sections=false;
};
struct ReachLandformResult {
    std::vector<double> soil,carbonate;
    std::vector<double> stages,spill_controls;
    double years=0, gravel_in=0, gravel_out=0, mineral_in_kg=0, mineral_out_kg=0;
    double mineral_precipitated_m3=0,mineral_eroded_m3=0,gravel_residual=0,mineral_residual=0;
    double max_single_change=0, wet_lateral_edge_ratio=0;
    double transverse_solid_m3=0;
    double gravel_from_tributaries_m3=0;
    double gravity_transfer_m3=0,gravity_export_m3=0,maximum_gravity_adjustment_m=0;
    int migration_station=-1;
    int steps=0;
};
struct ReachWaterSurvey {
    std::vector<double> stage, area, width, velocity;
};
ReachWaterSurvey survey_reach_water(const std::vector<double>& station,const std::vector<double>& lateral,
                                    const std::vector<double>& bed,double discharge,double manning,double outlet_slope);
ReachLandformResult form_reach_landform(const ReachLandformSurvey&,const ReachLandformForcing&,
                                       double years,double step_years,double max_change_m);
}
