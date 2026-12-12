#pragma once

#include "skyisle/island/island_body_3d.hpp"

namespace skyisle::island {

struct RiverAxisPoint {
    double x, z, nx, nz;
    size_t next;
    double fraction;
};

RiverAxisPoint sample_river_axis(const ContinuousReach& reach, double s);

// 仅为纵剖选线。优先直达，遇半岛时通过实测可达的深水骨架，不改变水面或床高。
std::vector<std::array<double, 2>> lake_profile_path(const IslandBody3D& body, int lake, double x, double z);

// 对天然水面点查，不以水力断面的估算宽度代替岸线。
struct RiverSectionReading {
    int reach = -1;
    double along_m = 0., width_m = 0., max_depth_m = 0.;
};

struct RiverSurvey {
    std::vector<std::array<RiverSectionReading, 3>> sections;
    DeepReachMetric pool;
};

RiverSurvey survey_island_rivers(const IslandBody3D& body, const WaterMomentState& water,
                                 double anchor_x, double anchor_z);

} // namespace skyisle::island
