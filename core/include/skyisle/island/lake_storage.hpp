#pragma once
#include <vector>
#include <array>

namespace skyisle::island {
struct LakeBedTriangle { std::array<double,3> z; double area_m2=0; };
struct LakeOutletEdge {double z0=0,z1=0,length_m=0;};
// A level-pool reservoir. floor_z and cell_m2 define finite basin hypsometry;
// above the mapped spill level only the full mapped plan area is retained.
struct LakeStorageGeometry {
    std::vector<double> floor_z;
    double cell_m2=0, spill_z=0, outlet_width_m=0;
    int down=-1;
    std::vector<LakeBedTriangle> triangles; // Optional exact PL bed, replaces the coarse floor list.
    std::vector<LakeOutletEdge> outlet_edges; // Optional actual PL control perimeter.
};
struct LakeGeometryState {double area_m2=0,volume_m3=0,mapped_area_m2=0,bottom_z=0;};
LakeGeometryState lake_geometry_state(const LakeStorageGeometry& geometry,double level_z);
struct LakeStorageForcing {
    // Per model day. Inflow excludes precipitation on the mapped lake basin.
    // Land runoff is applied to the dry fraction of its mapped basin area.
    std::vector<double> inflow_m3, rain_m, pet_m, land_runoff_m, seep_m;
};
struct LakeStorageResult {
    std::vector<double> level_z, volume_m3, area_m2, outflow_m3, seepage_m3;
    double initial_m3=0, final_m3=0, inflow_m3=0, precipitation_m3=0;
    double evaporation_m3=0, seep_m3=0, outlet_m3=0, residual_m3=0;
    double max_stage_excess_m=0;
};
struct LakeStorageNetwork {
    std::vector<LakeStorageResult> lakes;
    double external_inflow_m3=0, precipitation_m3=0, evaporation_m3=0;
    double seep_m3=0, external_outlet_m3=0, stored_change_m3=0, residual_m3=0;
};
LakeStorageNetwork lake_storage_network(const std::vector<LakeStorageGeometry>& geometry,
    const std::vector<LakeStorageForcing>& forcing,const std::vector<double>& initial_volume_m3,
    double seconds_per_day);
} // namespace skyisle::island
