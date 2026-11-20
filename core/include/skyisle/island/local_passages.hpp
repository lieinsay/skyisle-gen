#pragma once
#include "skyisle/island/local_watershed.hpp"

namespace skyisle::island {

// Undisturbed climate supply on the source mesh by actual weather day. The
// coefficients below are diagnostic scenarios for mapped openings.
std::vector<double> local_runoff_factors(const LocalMesh& mesh,const Config& cfg,
                                        const LocalWaterForcing& weather);

struct LocalPassageRouting {
    std::vector<int> destination;
    std::vector<double> capacity_m3s, length_m, surface_m3yr, captured_m3yr, area_power;
    double input_m3yr=0,exit_m3yr=0,max_budget_difference_m3yr=0;
    int contacts=0,depressions=0;
};

LocalPassageRouting local_route_passages(const LocalMesh& mesh,const LocalRoute& route,
    const std::vector<uint8_t>& lith,const std::vector<double>& ground,const Config& cfg,
    double reference_runoff_m_yr);

}
