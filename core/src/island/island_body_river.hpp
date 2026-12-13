#pragma once

#include "skyisle/island/island_body_3d.hpp"
#include <algorithm>
#include <cmath>
#include <functional>

namespace skyisle::island {

// 年均来水决定成槽尺度。断面改变后的输水能力另由曼宁公式给出，不改写来水。
// 年内造床洪峰约为平均流量的五倍。临时沟和长期曲流的迁移尺度仍用频发洪水。
constexpr double kBankfullMult = 5.;
constexpr double kFrequentFlood = 3.25;
constexpr double kValleySlope = .0004;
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

// 漫滩从平岸线向两侧升高，沿用原湿宽估计。无槽三角洲按平坦漫滩处理。
constexpr double kFloodplainRiseRatio = .65;
inline double inundated_fraction(double above_bank, double max_depth) {
    return max_depth > 0. ? std::clamp(above_bank / (kFloodplainRiseRatio * max_depth), 0., 1.)
                          : (above_bank > 0. ? 1. : 0.);
}

// 入湖缓流段以本段上游断面代表输水能力。忽略惯性，解 Q² ds = K(H)² (H - H下)。
// 主槽和漫滩在同一水头下并联输水，增加来水不会触发整段从窄槽跳成宽浅水。
inline double backwater_stage(const RiverStation& st, double q, double ds, double downstream) {
    double lo = std::max(downstream, st.z_thalweg);
    if (q <= 0. || ds <= 0.) return lo;
    const double mean = std::clamp(st.d_bf_m, 0., st.d_max_m);
    const double bank = st.z_thalweg + st.d_max_m;
    const double width = std::max(0.1, st.w_bf_m);
    const double n = channel_roughness(st.slope);
    // 主槽漫岸后保持平岸湿周，新增湿周归两侧漫滩。槽深趋零时连续退化为宽浅漫流。
    const double core = width / n * std::pow(width / (width + 2. * mean), 2. / 3.);
    const double flood = std::max(0., st.w_fp_m - width) / n;
    const double bank_k = core * std::pow(mean, 5. / 3.);
    const double rhs = q * q * ds;
    const auto carries_flow = [&](double stage) {
        const double rise = stage - bank;
        double k = 0.;
        if (rise >= 0.) {
            const double f = inundated_fraction(rise, st.d_max_m);
            const double sheet_depth = rise - .5 * f * kFloodplainRiseRatio * st.d_max_m;
            k = core * std::pow(mean + rise, 5. / 3.) + flood * f * std::pow(sheet_depth, 5. / 3.);
        } else if (rise > -mean) {
            // 反解已有内槽流量关系，深泓超出平岸均深的部分只蓄水。
            k = bank_k * std::pow(1. + rise / mean, 1. / .432);
        }
        return k * k * (stage - downstream) >= rhs;
    };
    // 超过平岸和下游水位 u 后，K ≥ core u^(5/3)，水头差 ≥ u，故下式给出有界的上括点。
    double hi = std::max(bank, lo) + std::pow(rhs / (core * core), 3. / 13.);
    for (int i = 0; i < 32 && hi - lo > 1.e-7; ++i) {
        const double mid = (lo + hi) * .5;
        if (carries_flow(mid)) hi = mid;
        else lo = mid;
    }
    return hi;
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

enum class LakeDrainage : uint8_t { ocean, exterior, catchment, depression, neighbor };

double bounded_lake_grid_step(double width, double height, double minimum_step);

std::vector<int> calibrate_lake_floor(ContinuousLake& lake, LakeFloorGrid& grid,
                                     const std::vector<LakeDrainage>& drainage,
                                     const std::function<double(double, double)>& ground,
                                     const std::function<bool(double, double)>& accepts_escape = {});

void trace_lake_basin(ContinuousLake& lake, const LakeFloorGrid& grid, const std::vector<int>& frontier,
                      const std::vector<LakeDrainage>& drainage, const std::function<double(double, double)>& ground);

void settle_lake_inlet(ContinuousReach& reach, double shore, const ContinuousLake& lake, int outlet_station,
                       const std::function<double(double,double)>& ground);
bool restrict_dam_projection(const IslandBody3D& body, const WaterMomentState& water,
                             int rid, int sid, double x, double z, double& t);

}  // namespace skyisle::island
