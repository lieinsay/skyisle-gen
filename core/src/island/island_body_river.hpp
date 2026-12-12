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

// 三次 Hermite 的位置、一次与二次导数，参数范围为 [0,1]。
struct RiverCurvePoint {
    double x, z, dx, dz, ddx, ddz;

    double curvature() const {
        const double v2 = dx*dx + dz*dz;
        return (dx*ddz - dz*ddx) / std::max(1.e-12, v2 * std::sqrt(v2));
    }
};

inline RiverCurvePoint river_curve(const RiverStation& a, const RiverStation& b, double t) {
    const double span = b.s_m - a.s_m;
    const double ux = a.tx * span, uz = a.tz * span;
    const double vx = b.tx * span, vz = b.tz * span;
    const double ax = ux + vx - 2.0 * (b.x - a.x), az = uz + vz - 2.0 * (b.z - a.z);
    const double bx = b.x - a.x - ux - ax, bz = b.z - a.z - uz - az;
    return {a.x + t * (ux + t * (bx + t * ax)), a.z + t * (uz + t * (bz + t * az)),
            ux + t * (2 * bx + 3 * t * ax), uz + t * (2 * bz + 3 * t * az),
            2 * bx + 6 * t * ax, 2 * bz + 6 * t * az};
}

// 用弦投影作初值。若迭代离开区间，沿共享切线进入相邻弧段再解，保留全河两端的径向端盖。
inline RiverCurvePoint project_river_curve(const std::vector<RiverStation>& st, double x, double z,
                                            int& sid, double& t, double& n, double& d2) {
    for (int pass = 0; pass < 2; ++pass) {
        bool moved = false;
        for (int k = 0; k < 2; ++k) {
            const auto p = river_curve(st[sid], st[sid + 1], t);
            const double dx = p.x - x, dz = p.z - z;
            const double den = p.dx*p.dx + p.dz*p.dz + dx*p.ddx + dz*p.ddz;
            if (den <= 1.e-10) break;
            const double next = t - (dx*p.dx + dz*p.dz) / den;
            t = std::clamp(next, 0.0, 1.0);
            if (next == t) continue;
            if (pass == 0 && ((next < 0.0 && sid > 0) || (next > 1.0 && sid + 2 < int(st.size())))) {
                sid += next < 0.0 ? -1 : 1;
                t = 1.0 - t;
                moved = true;
            }
            break;
        }
        if (!moved) break;
    }
    const auto p = river_curve(st[sid], st[sid + 1], t);
    const double dx = x - p.x, dz = z - p.z;
    d2 = dx * dx + dz * dz;
    n = std::copysign(std::sqrt(d2), p.dx*dz - p.dz*dx);
    return p;
}

struct LakeFloorGrid {
    double west, north;
    int cols, rows;
    std::vector<double> ground;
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

void settle_lake_inlet(ContinuousReach& reach, double shore, const ContinuousLake& lake, int outlet_station);
bool restrict_dam_projection(const IslandBody3D& body, const WaterMomentState& water,
                             int rid, int sid, double x, double z, double& t);

}  // namespace skyisle::island
