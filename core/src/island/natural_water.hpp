#pragma once

#include "skyisle/island/island_body_3d.hpp"
#include <cmath>

// Shared by the original water calendar and the independent forcing archive.
namespace skyisle::island::natural_water {
constexpr double fast_days = 2.6, slow_days = 65., bfi = 0.55;
constexpr double snow_c = 0.5, melt_mm_c_day = 3.6;
constexpr int year_days = 336;
inline double yield_ratio(double runoff_mm, double rain_mm) {
    return std::clamp(runoff_mm / std::max(50., rain_mm), 0.15, 0.85);
}

constexpr double kLakeLossMDay = 0.0028; // 蒸发与湖底渗漏
constexpr size_t kLakeSpillKnot = 7;

struct LakeCurveBracket {
    size_t lower;
    double fraction;

    double sample(const std::array<double, 9>& values) const {
        return values[lower] + fraction * (values[lower + 1] - values[lower]);
    }
};

inline LakeCurveBracket bracket_lake_curve(const std::array<double, 9>& keys, double value, double max_fraction = 1.0) {
    const auto next = std::lower_bound(keys.begin() + 1, keys.end() - 1, value);
    const auto lower = size_t(next - keys.begin() - 1);
    const double span = keys[lower + 1] - keys[lower];
    const double fraction = span > 0.0 ? std::clamp((value - keys[lower]) / span, 0.0, max_fraction) : 0.0;
    return {lower, fraction};
}

inline double lake_balance_level(const ContinuousLake& lake, double inflow_m3s, double net_loss_ms) {
    // 低于溢口时，入流 = 净蒸渗率 × 湖面面积。盈余则到溢口后由堰排出。
    if (net_loss_ms <= 0.0) return lake.spill_m;
    if (inflow_m3s <= 0.0) return lake.floor_m;
    const double area = inflow_m3s / net_loss_ms;
    return std::min(lake.spill_m, bracket_lake_curve(lake.area_curve_m2, area).sample(lake.level_curve_m));
}

template<class Basin>
inline double lake_weir_discharge(const Basin& lake, double stage_m) {
    const double head = std::max(0.0, stage_m - lake.spill_m);
    return 1.705 * lake.outlet_width_m * head * std::sqrt(head);
}

} // namespace skyisle::island::natural_water
