#pragma once
#include "skyisle/island/reach_landform.hpp"

namespace skyisle::island {
// Signed solid volumes across consecutive lateral strips. Every strip owns
// disjoint shares of the native triangle volumes. No material crosses the
// outside of the supplied survey and the same grain cannot be spent twice.
double apply_lateral_bedload(const ReachLandformSurvey&,const ReachLandformResult&,
    const std::vector<double>& annual_flux,const std::vector<double>& bin_area,
    double solid,double years,std::vector<double>& vertex_solid_change);
}
