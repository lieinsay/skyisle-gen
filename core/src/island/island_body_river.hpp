#pragma once

#include "skyisle/island/island_body_3d.hpp"
#include <functional>

namespace skyisle::island {

struct LakeFloorGrid {
    double west, north;
    int cols, rows;
    std::vector<double> ground;
    std::vector<int> toward_deep;
    double spacing = ContinuousLake::basin_step_m;
    std::vector<double> flood_crest;
    double step() const { return spacing; }

    std::array<double, 2> point(int k) const {
        return {west + (k % cols) * step(), north + (k / cols) * step()};
    }
};

enum class LakeDrainage : uint8_t { ocean, exterior, catchment, depression };

double bounded_lake_grid_step(double width, double height, double minimum_step);

std::vector<int> calibrate_lake_floor(ContinuousLake& lake, LakeFloorGrid& grid,
                                     const std::vector<LakeDrainage>& drainage,
                                     const std::function<double(double, double)>& ground,
                                     const std::function<bool(double, double)>& accepts_escape = {});

void settle_lake_inlet(ContinuousReach& reach, double shore, int outlet_station);
bool restrict_dam_projection(const IslandBody3D& body, const WaterMomentState& water,
                             int rid, int sid, double x, double z, double& t);

}  // namespace skyisle::island
