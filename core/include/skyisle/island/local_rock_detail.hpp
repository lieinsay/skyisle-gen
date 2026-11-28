#pragma once
#include "skyisle/island/local_watershed.hpp"
namespace skyisle::island {
struct RockDetailLedger {
    double unused_positive_m3=0,unused_negative_m3=0,redistributed_m3=0,residual_m3=0;
    double maximum_cut_m=0,maximum_rise_m=0,area_weighted_rms_m=0;
    int changed_nodes=0,missing_overlap_nodes=0;
};

struct EarlyRockObservation {
    std::vector<double> subgrid;
    std::vector<double> native_band;
    std::vector<uint8_t> native_support;
};
// 同源独立细格岩面相对母网格的两种观测。两者都从地表扣去实际松散层。
EarlyRockObservation observe_early_rock(const LocalMesh& mesh, const Group& original, const Group& fine);
// A finer early terrain is a second generated observation. Retain only its
// unresolved relief before long-term erosion, sediment routing or water replay.
// include_native_band also tests the native samples against a registered local
// datum. Those candidates can be compared using condition_exposed_basin_rock.
RockDetailLedger condition_early_rock(LocalMesh&,const GridD& height,const GridD& strat_top,
    const Grid<int16_t>& land,double fine_x,double fine_z,double fine_spacing,
    double source_x,double source_z,bool differential_erosion,bool include_native_band=false,
    std::vector<uint8_t>* observed=nullptr);
RockDetailLedger common_early_rock(LocalMesh&,const std::vector<double>& first,const std::vector<double>& second);
// Both surveys describe the early bed. Register exposed rock while conserving its
// native column before evolving either drainage or cover.
RockDetailLedger condition_exposed_source_rock(LocalMesh&,const std::vector<double>& first,
    const std::vector<double>& second,double cover_scale_m,const std::vector<uint8_t>& support={});
RockDetailLedger condition_exposed_basin_rock(LocalMesh&,const std::vector<double>& first,const std::vector<double>& second,
                                             const LocalMesh& pilot,double cover_scale_m);
}
