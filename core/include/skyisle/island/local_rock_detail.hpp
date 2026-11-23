#pragma once
#include "skyisle/island/local_watershed.hpp"
namespace skyisle::island {
struct RockDetailLedger {
    double unused_positive_m3=0,unused_negative_m3=0,redistributed_m3=0,residual_m3=0;
    double maximum_cut_m=0,maximum_rise_m=0,area_weighted_rms_m=0;
    int changed_nodes=0,missing_overlap_nodes=0;
};
// A finer early terrain is a second generated observation. Retain only its
// unresolved relief, conditioned on the existing source grid. This is performed
// on initial rock, before long-term erosion, sediment routing or water replay.
RockDetailLedger condition_early_rock(LocalMesh&,const GridD& height,const GridD& strat_top,
    const Grid<int16_t>& land,double fine_x,double fine_z,double fine_spacing,
    double source_x,double source_z,bool differential_erosion);
RockDetailLedger common_early_rock(LocalMesh&,const std::vector<double>& first,const std::vector<double>& second);
}
