#include "skyisle/island/island_body_3d.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>
#include <utility>

namespace skyisle::island {
namespace lake_storage {

// 低于溢口的盆内水面等势。过槛后的开敞泄流沿床损失水头，低谷不能被
// 位于溢口另一侧的种子重新解释为蓄水湖盆。小泄流槽更浅，沿程耗散较强。
constexpr double kOutletEnergySlope = 0.032;
constexpr double kStorageShelf = 88.0;
constexpr double kShelfBlend = 24.0;
constexpr double kOutletApron = 144.0;

// 蓄水种子附近允许低坡度的岸滩扩展。离开已测湖盆后，越槛下坡按开敞河槽耗散。
static double spill_slope(double seed_distance, double outlet_distance) {
    const double t = std::clamp(std::max((seed_distance - kStorageShelf) / kShelfBlend,
                                         (outlet_distance - kOutletApron) / (2.0 * kShelfBlend)), 0.0, 1.0);
    const double drainage = std::clamp((outlet_distance - kOutletApron - 2.0 * kShelfBlend) / kOutletApron, 0.0, 1.0);
    return 0.00010 + (kOutletEnergySlope - 0.00010) * t * t * (3.0 - 2.0 * t) +
           0.012 * drainage * drainage * (3.0 - 2.0 * drainage);
}

double lake_access_head(const ContinuousLake& lk, double head, double bed, double step, double slope, bool beyond_shelf) {
    // 开敞排泄谷的槛线可能落在采样点之间，用半步水头损失校正其位置误差。
    const double datum_tolerance = 0.5 * step * std::min(slope, kOutletEnergySlope);
    if (beyond_shelf && slope >= 0.024 && bed < lk.spill_m && head + datum_tolerance >= lk.spill_m) {
        head = std::max(head, lk.spill_m);
    }
    if (head >= lk.spill_m && bed < lk.spill_m) head += step * slope;
    return std::max(head, bed);
}

void rebuild_lake_access(ContinuousLake& lk, const std::function<double(double, double)>& ground) {
    constexpr double margin = 96.0;
    const double max_span = std::max(lk.east - lk.west, lk.south - lk.north) + 2.0 * margin;
    const double step = std::clamp(max_span / 180.0, 18.0, 30.0);
    const double west = lk.west - margin, north = lk.north - margin;
    const int cols = int(std::ceil((lk.east - west + margin) / step)) + 1;
    const int rows = int(std::ceil((lk.south - north + margin) / step)) + 1;
    std::vector<double> bed(size_t(rows) * cols, std::numeric_limits<double>::quiet_NaN());
    std::vector<double> head(bed.size(), std::numeric_limits<double>::infinity());
    std::vector<double> crest = head;
    auto bed_at = [&](int k) {
        if (std::isnan(bed[k])) bed[k] = ground(west + (k % cols) * step, north + (k / cols) * step);
        return bed[k];
    };
    auto cell = [&](const auto& cp) {
        const auto col = std::clamp(int(std::lround((cp[0] - west) / step)), 0, cols - 1);
        const auto row = std::clamp(int(std::lround((cp[1] - north) / step)), 0, rows - 1);
        return row * cols + col;
    };
    int start = 0;
    double root_cost = std::numeric_limits<double>::infinity();
    for (const auto& cp : lk.core_pts) {
        const int k = cell(cp);
        const double cost = std::abs(bed_at(k) - lk.floor_m) + 0.006 * std::hypot(cp[0] - lk.cx, cp[1] - lk.cz);
        if (cost < root_cost) {
            start = k;
            root_cost = cost;
        }
    }
    using Entry = std::pair<double, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
    const double reach = kStorageShelf + kShelfBlend;
    const int radius = int(std::ceil(reach / step));
    std::vector<float> shore_distance_sq(bed.size(), float(reach * reach));
    for (const auto& cp : lk.core_pts) {
        const int k = cell(cp);
        for (int r = std::max(0, k / cols - radius); r <= std::min(rows - 1, k / cols + radius); ++r) {
            const double dz = north + r * step - cp[1];
            for (int c = std::max(0, k % cols - radius); c <= std::min(cols - 1, k % cols + radius); ++c) {
                const double dx = west + c * step - cp[0];
                auto& d2 = shore_distance_sq[size_t(r) * cols + c];
                d2 = std::min(d2, float(dx * dx + dz * dz));
            }
        }
    }
    queue.push({head[start] = crest[start] = bed_at(start), start});
    while (!queue.empty()) {
        const auto [h, k] = queue.top();
        queue.pop();
        if (h != head[k]) continue;
        if (h > lk.level_curve_m.back() + 0.65) break;
        auto visit = [&](int j) {
            // 母地形低过盆底且只能越高脊到达的是下游排泄谷，不属于蓄水容积。
            if (head[j] <= h) return;
            const double y = bed_at(j);
            if (y < lk.floor_m - 2.0 && h > lk.floor_m + 1.0) return;
            const double slope = h + 0.5 * step * kOutletEnergySlope >= lk.spill_m && y < lk.spill_m
                ? spill_slope(std::sqrt(shore_distance_sq[j]),
                              std::hypot(west + (j % cols) * step - lk.outlet_x,
                                         north + (j / cols) * step - lk.outlet_z)) : 0.0;
            const bool beyond_shelf = shore_distance_sq[j] >= kStorageShelf * kStorageShelf;
            const double next = lake_access_head(lk, h, y, step, slope, beyond_shelf);
            if (next < head[j]) {
                crest[j] = std::max(crest[k], y);
                queue.push({head[j] = next, j});
            }
        };
        const int c = k % cols, r = k / cols;
        if (c > 0) visit(k - 1);
        if (c + 1 < cols) visit(k + 1);
        if (r > 0) visit(k - cols);
        if (r + 1 < rows) visit(k + cols);
    }
    lk.core_access_m.clear();
    for (const auto& cp : lk.core_pts) lk.core_access_m.push_back({head[cell(cp)], crest[cell(cp)]});
    const double dry = lk.level_curve_m.back() + 2.0;
    auto& access = lk.access;
    access.west = west;
    access.north = north;
    access.step = step;
    access.rows = rows;
    access.cols = cols;
    access.head.resize(head.size());
    for (size_t i = 0; i < head.size(); ++i) access.head[i] = float(std::min(head[i], dry));
}

double sample_lake_access(const ContinuousLake& lk, double x, double z) {
    const auto& a = lk.access;
    const double u = (x - a.west) / a.step, v = (z - a.north) / a.step;
    if (u < 0.0 || u >= a.cols - 1 || v < 0.0 || v >= a.rows - 1) return lk.level_curve_m.back() + 2.0;
    const int c = int(u), r = int(v);
    const size_t k = size_t(r) * a.cols + c;
    const double f = u - c, g = v - r;
    const double north = a.head[k] + f * (a.head[k + 1] - a.head[k]);
    const double south = a.head[k + a.cols] + f * (a.head[k + a.cols + 1] - a.head[k + a.cols]);
    return north + g * (south - north);
}

static double smoothstep(double t) {
    t = std::clamp(t, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

double lake_surface_stage(double stage, double ground, double head, double crest, double spill) {
    if (crest > std::max(stage, ground)) return stage - 2.0 * (crest - ground);
    if (head <= stage && (crest < spill || head <= stage - 0.006)) return stage;

    // 穿过已淹没的溢口后仍是连通水流。过槛水头趋零时，流水连续退回实床；
    // 此处的坡降属于泄流，蓄水湖面仍保持等势。
    const double drop = smoothstep((head - stage) / 0.025);
    const double leaving_pool = smoothstep((head - stage + 0.006) / 0.006);
    const double dry_fraction = 1.0 - smoothstep((stage - crest) / 0.06);
    const double flowing_depth = stage - ground - std::max(0.0, stage - ground + 0.03) * drop;
    return ground + flowing_depth - std::max(0.0, flowing_depth) * leaving_pool * dry_fraction;
}

}  // namespace lake_storage

double IslandBody3D::lake_path_ridge(const ContinuousLake& lk, const SpatialBucket& bucket,
                                    double x, double z, double* terrain_crest) const {
    using Core = std::pair<double, size_t>;
    const Core none{std::numeric_limits<double>::infinity(), 0};
    std::array<Core, 4> nearest{none, none, none, none};
    auto consider = [&](size_t i) {
        const auto& cp = lk.core_pts[i];
        const double dx = cp[0] - x, dz = cp[1] - z;
        const Core candidate{dx * dx + dz * dz, i};
        if (candidate >= nearest.back()) return;
        nearest.back() = candidate;
        for (size_t j = nearest.size() - 1; j > 0 && nearest[j] < nearest[j - 1]; --j) {
            std::swap(nearest[j], nearest[j - 1]);
        }
    };
    const uint64_t code = uint64_t(lk.id) << 32;
    auto it = std::lower_bound(bucket.lake_cores.begin(), bucket.lake_cores.end(), code);
    for (; it != bucket.lake_cores.end() && (*it >> 32) == uint64_t(lk.id); ++it) consider(uint32_t(*it));
    const size_t ranked = std::min(nearest.size(), lk.core_pts.size());
    // 第四个近邻只用距离识别第三名交替，不走第四条实床采样路径。
    if (ranked > 0 && nearest[ranked - 1].first > CHUNK_SIZE_M * CHUNK_SIZE_M) {
        nearest.fill(none);
        for (size_t i = 0; i < lk.core_pts.size(); ++i) consider(i);
    }
    const size_t count = std::min<size_t>(3, ranked);
    double lowest = none.first;
    if (terrain_crest) *terrain_crest = none.first;
    for (size_t i = 0; i < count; ++i) {
        const auto& cp = lk.core_pts[nearest[i].second];
        const double dx = cp[0] - x, dz = cp[1] - z;
        const int steps = std::clamp(int(std::ceil(std::sqrt(nearest[i].first) / 18.0)), 4, 24);
        auto [ridge, crest] = lk.core_access_m[nearest[i].second];
        const double step = std::sqrt(nearest[i].first) / steps;
        for (int j = steps; j >= 0; --j) {
            const double f = double(j) / steps;
            const double qx = x + f * dx, qz = z + f * dz;
            const double bed = sample_surface_impl(qx, qz, false).ground_y;
            const double slope = ridge + 0.5 * step * lake_storage::kOutletEnergySlope >= lk.spill_m && bed < lk.spill_m
                ? lake_storage::spill_slope((steps - j) * step, std::hypot(qx - lk.outlet_x, qz - lk.outlet_z))
                : 0.0;
            ridge = lake_storage::lake_access_head(lk, ridge, bed, step, slope,
                                                  (steps - j) * step >= lake_storage::kStorageShelf);
            crest = std::max(crest, bed);
            if (!terrain_crest && ridge >= lowest) break;
        }
        if (terrain_crest) *terrain_crest = std::min(*terrain_crest, crest);
        lowest = std::min(lowest, ridge);
    }
    if (ranked > count) {
        const double gap = std::sqrt(nearest[count].first) - std::sqrt(nearest[count - 1].first);
        const double confidence = lake_storage::smoothstep(gap / (0.5 * lk.access.step));
        if (confidence < 1.0) {
            // 等距线两侧共用盆底连通场，避免换掉第三条射线时凭空失水。
            const double field = lake_storage::sample_lake_access(lk, x, z);
            const double dry = lk.level_curve_m.back() + 2.0;
            lowest = field + confidence * (std::min(lowest, dry) - field);
            if (terrain_crest) {
                *terrain_crest = field + confidence * (std::min(*terrain_crest, dry) - field);
            }
        }
    }
    return lowest;
}

}  // namespace skyisle::island
