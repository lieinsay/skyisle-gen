#pragma once

#include "skyisle/island/island_body_3d.hpp"
#include <cmath>
#include <functional>

namespace skyisle::island {

// 年均来水决定成槽尺度。断面改变后的输水能力另由曼宁公式给出，不改写来水。
constexpr double kBankfullMult = 3.25;
inline double channel_roughness(double slope) {
    return std::clamp(0.34 * std::pow(std::max(0.0008, slope), 0.36), 0.040, 0.138);
}

inline double channel_conveyance(double width, double depth, double slope) {
    const double area = width * depth;
    const double radius = area / std::max(1.e-6, width + 2.0 * depth);
    return area * std::pow(radius, 2.0 / 3.0) / channel_roughness(slope);
}

inline double bankfull_capacity(const RiverStation& st) {
    return channel_conveyance(st.w_bf_m, st.d_bf_m, st.slope) * std::sqrt(st.slope);
}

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
