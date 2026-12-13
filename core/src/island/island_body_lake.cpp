#include "island_body_river.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>
#include <utility>

namespace skyisle::island {

double bounded_lake_grid_step(double width, double height, double minimum_step) {
    const auto fits = [&](double step) {
        return (std::ceil(width / step) + 1.0) * (std::ceil(height / step) + 1.0) <= ContinuousLake::max_grid_cells;
    };
    if (fits(minimum_step)) return minimum_step;
    double lower = minimum_step, upper = std::max(width, height);
    for (int i = 0; i < 48; ++i) {
        const double middle = 0.5 * (lower + upper);
        if (fits(middle)) upper = middle;
        else lower = middle;
    }
    return upper;
}

namespace lake_storage {

// 湖泊连通场只刻画静水蓄积范围。越槛后的水面交给出流河段解算。
bool outside_lake_basin(const ContinuousLake& lk, double x, double z) {
    const auto& basin = lk.basin;
    if (basin.exterior.empty()) return true;
    const double u = (x - basin.west) / basin.step;
    const double v = (z - basin.north) / basin.step;
    if (u < 0.0 || v < 0.0 || u > basin.cols - 1 || v > basin.rows - 1) return true;
    const size_t k = size_t(std::lround(v)) * basin.cols + size_t(std::lround(u));
    return basin.exterior[k] != 0;
}

double lake_access_head(const ContinuousLake& lk, double head, double crest, double bed,
                        bool exterior) {
    // 只有越过控制鞍部再跌入排泄谷才失去静水水头。掩码本身不是堤坝。
    if (head > crest + 1e-9 || (exterior && crest >= lk.spill_m - 1.e-4 && bed < crest - .03))
        return lk.natural_flood_ceiling_m() + 2.;
    return std::max(head, bed);
}

// 16 m 的汇水标签代表成槽前的分水岭。按成槽后的河轴、漫滩及坡肩接回母床的
// 实际范围，登记每个可达场结点的过槛里程。弯道取最近断面，槛前引线也参加竞争。
static std::vector<double> outlet_distance(const ContinuousLake& lk, const ContinuousReach* river,
                                           double west, double north, double step, int cols, int rows) {
    if (!river) return {};
    std::vector<double> distance(size_t(rows) * cols, 0.);
    std::vector<double> nearest(distance.size(), std::numeric_limits<double>::infinity());
    // 越槛交接包括收缩与两侧展开，至少保留两个最小收缩段。
    const double run=std::clamp(2.*lk.outlet_width_m,30.,40.);
    const auto& st = river->stations;
    for (int i = 0; i + 1 < int(st.size()); ++i) {
        const auto& a = st[i];
        const auto& b = st[i+1];
        const double pad = .5 * std::max(a.w_fp_m, b.w_fp_m) + 10. + 2.*step;
        const int c0 = std::max(0, int(std::ceil((std::min(a.x,b.x)-pad-west)/step)));
        const int c1 = std::min(cols-1, int(std::floor((std::max(a.x,b.x)+pad-west)/step)));
        const int r0 = std::max(0, int(std::ceil((std::min(a.z,b.z)-pad-north)/step)));
        const int r1 = std::min(rows-1, int(std::floor((std::max(a.z,b.z)+pad-north)/step)));
        const double dx = b.x-a.x, dz = b.z-a.z;
        const double length2 = std::max(1.e-9, dx*dx+dz*dz);
        for (int r=r0; r<=r1; ++r) for (int c=c0; c<=c1; ++c) {
            const double x=west+c*step-a.x, z=north+r*step-a.z;
            const double t=std::clamp((x*dx+z*dz)/length2,0.,1.);
            const double u=x-t*dx, v=z-t*dz, d2=u*u+v*v;
            const size_t k=size_t(r)*cols+c;
            if (d2 >= nearest[k] || d2 > pad*pad) continue;
            nearest[k]=d2;
            const double along=std::clamp(a.s_m + t*(b.s_m-a.s_m) - lk.outlet_crest_s_m,0.,run);
            const double plain=.5*(a.w_fp_m+t*(b.w_fp_m-a.w_fp_m));
            const double across=std::max(0., std::sqrt(d2)-plain-10.);
            distance[k]=std::max(0.,along-across);
        }
    }
    // 控制水头在弯道的等距线上也必须连续。由下泄谷向外解八邻点距离，
    // 使冲积滩跨出河谷时逐渐恢复静水，并在穿过真分水脊后服从实床。
    const double diagonal = step*std::sqrt(2.);
    for (int sign : {1,-1}) {
        for (int r=0;r<rows;++r) for (int c=0;c<cols;++c) {
            const int k = sign>0 ? r*cols+c : (rows-1-r)*cols+cols-1-c;
            auto& d=distance[k];
            if (c) d=std::max(d,distance[k-sign]-step);
            if (!r) continue;
            const int j=k-sign*cols;
            d=std::max(d,distance[j]-step);
            if (c) d=std::max(d,distance[j-sign]-diagonal);
            if (c+1<cols) d=std::max(d,distance[j+sign]-diagonal);
        }
    }
    return distance;
}

void rebuild_lake_access(ContinuousLake& lk, double fine_step, const std::function<double(double, double)>& ground, bool continuous, const ContinuousReach* outlet) {
    constexpr double margin = 96.0;
    const double width = lk.east - lk.west + 2.0 * margin;
    const double height = lk.south - lk.north + 2.0 * margin;
    const double step = bounded_lake_grid_step(width, height, std::max(4.0, std::max(width, height) / 420.0));
    const double west = lk.west - margin, north = lk.north - margin;
    const int cols = int(std::ceil(width / step)) + 1;
    const int rows = int(std::ceil(height / step)) + 1;
    const int edge_steps = int(std::ceil(step / fine_step));
    std::vector<double> bed(size_t(rows) * cols, std::numeric_limits<double>::quiet_NaN());
    std::vector<double> head(bed.size(), std::numeric_limits<double>::infinity());
    std::vector<double> crest = head;
    const auto valley = outlet_distance(lk,outlet,west,north,step,cols,rows);
    const double run = std::clamp(2.*lk.outlet_width_m, 15., 40.);
    const double grade = (lk.level_curve_m.back()-lk.spill_m) / run;
    const double valley_grade = (lk.level_curve_m.back()-lk.spill_m) / std::max(30.,run);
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
    // 距湖心较近的浅台有时高于首个蓄水档，不能用它的高程给整个盆底设门槛。
    // 在首档已淹没的盆内核心中按最终实床选最低点，避免低水位库容不可逆。
    if (!lk.basin.exterior.empty() && bed_at(start) >= lk.level_curve_m[1]) {
        for (const auto& cp : lk.core_pts) {
            const int k = cell(cp);
            if (bed_at(k) < std::min(bed_at(start), lk.level_curve_m[1]) &&
                !outside_lake_basin(lk, west + (k % cols) * step, north + (k / cols) * step)) start = k;
        }
    }
    if (!lk.basin.exterior.empty()) {
        // 溶蚀后的最低点可能已离开宏观地形低点。以蓄水核心的实床为起点，
        // 不把下泄谷误计为死库容。
        for (const auto& cp : lk.core_pts) {
            const int k = cell(cp);
            if (bed_at(k) < bed_at(start) && !outside_lake_basin(lk, cp[0], cp[1])) start = k;
        }
    }
    using Entry = std::pair<double, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
    queue.push({head[start] = crest[start] = bed_at(start), start});
    while (!queue.empty()) {
        const auto [h, k] = queue.top();
        queue.pop();
        if (h != head[k]) continue;
        if (h > lk.natural_flood_ceiling_m()) break;
        auto visit = [&](int j) {
            // 母地形低过盆底且只能越高脊到达的是下游排泄谷，不属于蓄水容积。
            if (head[j] <= h) return;
            const double y = bed_at(j);
            if (y < lk.floor_m - 2.0 && h > lk.floor_m + 1.0) return;
            const double x = west + (k % cols) * step, z = north + (k / cols) * step;
            const double dx = ((j % cols) - (k % cols)) * step, dz = ((j / cols) - (k / cols)) * step;
            double next = h, next_crest = crest[k];
            for (int i = 1; i <= edge_steps; ++i) {
                const double f = double(i) / edge_steps;
                const double sx = x + dx * f, sz = z + dz * f;
                const double height = i == edge_steps ? y : ground(sx, sz);
                const double along = valley.empty() ? 0. : valley[k]+f*(valley[j]-valley[k]);
                const bool exterior = outside_lake_basin(lk, sx, sz);
                // 下泄槽切穿天然鞍顶后，堰控制水头仍取成槽前校准值。只在实际向盆外
                // 下切的传播边恢复控制值，局部射线只读实床，不把外侧标签当作堤岸。
                const double control = exterior && height < next_crest - .03
                    ? std::max(lk.spill_m, next_crest) : next_crest;
                if (continuous) {
                    // 升坡只需越过实床。向外坡排泄后，势能转成动能，递推
                    // 通过实床鞍顶所需的上游水头。外域标号本身没有高度。
                    // 坡降损失之外，越槛水在无槽外坡作薄层漫流，其能坡取
                    // 槛上可用水头在收缩段上的平均比降。沿路径累计，不能跨越邻谷。
                    const double drop = exterior ? std::max(0., control-height) : 0.;
                    next = std::max(next, height);
                    if (exterior) next = std::max(next + grade*step/edge_steps, control + drop);
                    // 横向绕到下游的路径也必须经过鞍顶并付出相应的沿程比降。
                    if (along>0.) {
                        const double fall = valley_grade*along;
                        next = std::max(next, std::min(lk.spill_m, height) + fall);
                    }
                } else {
                    next = lake_access_head(lk, next, control, height, exterior);
                }
                next_crest = std::max(next_crest, height);
                if (next >= head[j]) return;
            }
            if (next < head[j]) {
                crest[j] = next_crest;
                queue.push({head[j] = next, j});
            }
        };
        const int c = k % cols, r = k / cols;
        if (c > 0) visit(k - 1);
        if (c + 1 < cols) visit(k + 1);
        if (r > 0) visit(k - cols);
        if (r + 1 < rows) visit(k + cols);
    }
    // 粗格边缘的分水线有半格定位不确定度。跨越分水线的高水支撑
    // 只承接过槛余头，不能以整格静水同时计入相邻湖的库容。
    if (continuous && !lk.basin.exterior.empty()) {
        const double d = .5 * lk.basin.step;
        for (size_t i = 0; i < head.size(); ++i) {
            if (head[i] < lk.spill_m || head[i] > lk.natural_flood_ceiling_m()) continue;
            const double x = west + (i % cols) * step, z = north + (i / cols) * step;
            if (outside_lake_basin(lk,x-d,z-d) || outside_lake_basin(lk,x+d,z-d) ||
                outside_lake_basin(lk,x-d,z+d) || outside_lake_basin(lk,x+d,z+d))
                crest[i] = std::min(crest[i], lk.spill_m);
        }
    }
    // 用最终岩土床与连通门槛在同一支撑面积上重积分各档库容。
    // 无盆地掩码的局部试件保留调用者给定的曲线。
    if (!lk.basin.exterior.empty() && lk.level_curve_m[7] == lk.spill_m) {
        lk.floor_m = head[start];
        for (int j = 0; j < 7; ++j)
            lk.level_curve_m[j] = lk.floor_m + (lk.spill_m - lk.floor_m) * (j / 7.);
        std::array<double, 9> area{}, volume{};
        for (size_t i = 0; i < head.size(); ++i) {
            if (head[i] > lk.level_curve_m.back() || head[i] > crest[i] + 1.e-9) continue;
            for (size_t j = 1; j < area.size(); ++j) {
                const double h = lk.level_curve_m[j];
                if (head[i] > h || bed[i] >= h) continue;
                area[j] += step * step;
                volume[j] += step * step * (h - bed[i]);
            }
        }
        if (volume[7] > 0.) {
            lk.area_curve_m2 = area;
            lk.vol_curve_m3 = volume;
            lk.max_area_m2 = area[7];
            lk.max_volume_m3 = std::max(100., volume[7]);
        }
    }
    lk.core_access_m.clear();
    const double dry = lk.natural_flood_ceiling_m() + 2.0;
    // 宏观骨架在最终岩土床上可能被分水脊隔开，沿用连通场的有限干值，禁止从孤点播水。
    for (const auto& cp : lk.core_pts) {
        const int k = cell(cp);
        lk.core_access_m.push_back({std::min(head[k], dry), std::min(crest[k], dry)});
    }
    auto& access = lk.access;
    access.west = west;
    access.north = north;
    access.step = step;
    access.rows = rows;
    access.cols = cols;
    access.head.resize(head.size());
    access.spill_loss.resize(head.size());
    for (size_t i = 0; i < head.size(); ++i) {
        access.head[i] = float(std::min(head[i], dry));
        access.spill_loss[i] = std::isfinite(head[i]) ? float(std::max(0.0, head[i] - crest[i])) : 0.0f;
        // 洪水触及分水鞍带时，外坡与跨分水岭的格元只传递超过溢口的动水余头。
        // 用格元支撑的四角辨认跨脊单元，避免相邻两张原点不同的盆地格重复蓄积。
        if (!continuous && !lk.basin.exterior.empty() && head[i] > lk.spill_m && head[i] <= lk.natural_flood_ceiling_m()) {
            const double x = west + (i % cols) * step, z = north + (i / cols) * step;
            const double d = .5 * lk.basin.step;
            if (outside_lake_basin(lk,x-d,z-d) || outside_lake_basin(lk,x+d,z-d) ||
                outside_lake_basin(lk,x-d,z+d) || outside_lake_basin(lk,x+d,z+d))
                access.spill_loss[i] = float(head[i] - lk.spill_m);
        }
    }
}

static double sample_field(const ContinuousLake& lk, const std::vector<float>& field, double x, double z, double outside) {
    const auto& a = lk.access;
    const double u = (x - a.west) / a.step, v = (z - a.north) / a.step;
    if (u < 0.0 || u >= a.cols - 1 || v < 0.0 || v >= a.rows - 1) return outside;
    const int c = int(u), r = int(v);
    const size_t k = size_t(r) * a.cols + c;
    const double f = u - c, g = v - r;
    const double north = field[k] + f * (field[k + 1] - field[k]);
    const double south = field[k + a.cols] + f * (field[k + a.cols + 1] - field[k + a.cols]);
    return north + g * (south - north);
}

double sample_lake_access(const ContinuousLake& lk, double x, double z) {
    return sample_field(lk, lk.access.head, x, z, lk.natural_flood_ceiling_m() + 2.0);
}

double sample_lake_spill_loss(const ContinuousLake& lk, double x, double z) {
    return sample_field(lk, lk.access.spill_loss, x, z, 0.0);
}

static double smoothstep(double t) {
    t = std::clamp(t, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

double lake_surface_stage(double stage, double ground, double head, double crest) {
    if (crest > std::max(stage, ground)) return stage - 2.0 * (crest - ground);
    if (head <= crest + 1e-9) return stage;
    // 越槛后的剩余水深以当地实床起算。水头耗尽时连续回到干床。
    return ground + std::min(stage - ground, stage - head);
}

}  // namespace lake_storage

namespace {
void refine_lake_outlet(const LakeFloorGrid& grid, const std::vector<LakeDrainage>& drainage,
                       const std::vector<double>& coarse_heads,
                       const std::function<double(double, double)>& ground,
                       const std::function<bool(double, double)>& accepts_escape,
                       const std::array<double, 2>& center, double& escape, std::array<double, 2>& saddle) {
    const double step = grid.step() / std::ceil(grid.step() / 4.0);
    constexpr int side = 49;
    const double west = grid.west + step * (std::round((center[0] - grid.west) / step) - side / 2);
    const double north = grid.north + step * (std::round((center[1] - grid.north) / step) - side / 2);
    constexpr int count = side * side;
    std::array<double, count> bed, heads;
    std::array<int, count> path_crest;
    std::array<LakeDrainage, count> sides;
    heads.fill(std::numeric_limits<double>::infinity());
    using Entry = std::pair<double, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
    for (int i = 0; i < count; ++i) {
        const double x = west + (i % side) * step, z = north + (i / side) * step;
        const int c = int(std::lround((x - grid.west) / grid.step()));
        const int r = int(std::lround((z - grid.north) / grid.step()));
        sides[i] = LakeDrainage::ocean;
        if (r < 0 || r >= grid.rows || c < 0 || c >= grid.cols) continue;
        const int k = r * grid.cols + c;
        sides[i] = drainage[k];
        if (sides[i] == LakeDrainage::ocean) continue;
        bed[i] = ground(x, z);
        const auto p = grid.point(k);
        // 从已验证与盆底连通的粗格点进入局部细网，保持原有上游路径约束。
        if (sides[i] == LakeDrainage::exterior || std::abs(p[0] - x) > 1e-6 || std::abs(p[1] - z) > 1e-6 ||
            coarse_heads[k] > bed[i] + 1e-6 || coarse_heads[k] >= escape - 0.08) continue;
        heads[i] = std::max(coarse_heads[k], bed[i]);
        path_crest[i] = i;
        queue.push({heads[i], i});
    }
    while (!queue.empty()) {
        const auto [head, i] = queue.top();
        queue.pop();
        if (head != heads[i]) continue;
        if (head >= escape) break;
        const int r = i / side, c = i % side;
        for (int dr = -1; dr <= 1; ++dr) for (int dc = -1; dc <= 1; ++dc) {
            if (dr == 0 && dc == 0) continue;
            const int nr = r + dr, nc = c + dc;
            if (nr < 0 || nr >= side || nc < 0 || nc >= side) continue;
            const int j = nr * side + nc;
            if (sides[j] == LakeDrainage::ocean || heads[j] <= head) continue;
            const double next = std::max(head, bed[j]);
            if (sides[j] == LakeDrainage::exterior && bed[j] < head - 0.03) {
                if (accepts_escape && !accepts_escape(west + nc * step, north + nr * step)) continue;
                const int crest = path_crest[i];
                escape = head;
                saddle = {west + (crest % side) * step, north + (crest / side) * step};
                continue;
            }
            if (next >= heads[j]) continue;
            heads[j] = next;
            path_crest[j] = bed[j] >= head ? j : path_crest[i];
            queue.push({next, j});
        }
    }
}
}  // namespace

std::vector<int> calibrate_lake_floor(ContinuousLake& lake, LakeFloorGrid& grid,
                                     const std::vector<LakeDrainage>& drainage,
                                     const std::function<double(double, double)>& ground,
                                     const std::function<bool(double, double)>& accepts_escape) {
    using Entry = std::pair<double, int>;
    const double infinity = std::numeric_limits<double>::infinity();
    std::vector<double> heads(grid.ground.size(), infinity);
    std::vector<std::array<double, 2>> saddles(grid.ground.size());
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queues;
    int root = -1;
    for (int i = 0; i < int(drainage.size()); ++i) {
        if (drainage[i] == LakeDrainage::depression && (root < 0 || grid.ground[i] < grid.ground[root])) root = i;
    }
    if (root < 0) return {};
    heads[root] = grid.ground[root];
    saddles[root] = grid.point(root);
    queues.push({heads[root], root});
    double escape = infinity;
    std::array<double, 2> escape_saddle{lake.outlet_x, lake.outlet_z};
    std::vector<int> connected;
    while (!queues.empty()) {
        const auto [head, k] = queues.top();
        queues.pop();
        if (head != heads[k]) continue;
        if (head > std::min(lake.spill_m, escape) + 2.25) break;
        connected.push_back(k);
        const auto point = grid.point(k);
        auto visit = [&](int next) {
            if (drainage[next] == LakeDrainage::ocean || heads[next] <= head) return;
            const double bed = grid.ground[next];
            const auto other = grid.point(next);
            double edge_head = head;
            auto saddle = saddles[k];
            // 16 m 的栅格边也可能跨过鞍脊，按 4 m 间距采样连续底床。
            for (double f : {0.25, 0.50, 0.75, 1.0}) {
                const std::array<double, 2> p{point[0] + f * (other[0] - point[0]), point[1] + f * (other[1] - point[1])};
                const double y = f == 1.0 ? bed : ground(p[0], p[1]);
                if (y > edge_head) { edge_head = y; saddle = p; }
            }
            if (drainage[next] == LakeDrainage::exterior && bed < edge_head - 0.03) {
                if (accepts_escape && !accepts_escape(other[0], other[1])) return;
                if (edge_head < escape || (edge_head == escape &&
                    std::hypot(saddle[0] - lake.outlet_x, saddle[1] - lake.outlet_z) <
                    std::hypot(escape_saddle[0] - lake.outlet_x, escape_saddle[1] - lake.outlet_z))) {
                    escape = edge_head;
                    escape_saddle = saddle;
                }
                return;
            }
            if (edge_head >= heads[next]) return;
            heads[next] = edge_head;
            saddles[next] = saddle;
            queues.push({edge_head, next});
        };
        const int r = k / grid.cols, c = k % grid.cols;
        for (int dr = -1; dr <= 1; ++dr) {
            for (int dc = -1; dc <= 1; ++dc) {
                if (dr == 0 && dc == 0) continue;
                const int nr = r + dr, nc = c + dc;
                if (nr >= 0 && nr < grid.rows && nc >= 0 && nc < grid.cols) visit(nr * grid.cols + nc);
            }
        }
    }
    const bool has_coarse_escape = std::isfinite(escape) && escape <= lake.spill_m + 0.02;
    if (!has_coarse_escape) {
        escape = lake.spill_m + 0.02;
        escape_saddle = {lake.outlet_x, lake.outlet_z};
    }
    const double coarse_escape = escape;
    const auto coarse_saddle = escape_saddle;
    refine_lake_outlet(grid, drainage, heads, ground, accepts_escape, coarse_saddle, escape, escape_saddle);
    if (has_coarse_escape || escape < coarse_escape) {
        lake.spill_m = std::min(escape, lake.spill_m);
        lake.outlet_x = escape_saddle[0];
        lake.outlet_z = escape_saddle[1];
    }
    connected.erase(std::remove_if(connected.begin(), connected.end(), [&](int k) {
        return drainage[k] == LakeDrainage::exterior || heads[k] > lake.spill_m + 2.25;
    }), connected.end());
    if (!connected.empty()) {
        const auto deepest = std::min_element(connected.begin(), connected.end(), [&](int a, int b) {
            return grid.ground[a] < grid.ground[b];
        });
        lake.floor_m = grid.ground[*deepest];
    }
    grid.flood_crest = std::move(heads);
    return connected;
}

// 粗分水线只负责找出口。以校准过的低水核心为源，在同一连续床面上重走最小鞍高路径。
// 计入洪水位以上的岸坡余量，包围盒随可达域扩展，不把外侧六角单元直接当成排泄谷。
void trace_lake_basin(ContinuousLake& lake, const LakeFloorGrid& grid, const std::vector<int>& frontier,
                      const std::vector<LakeDrainage>& drainage, const std::function<double(double, double)>& ground) {
    using Entry = std::pair<double, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
    std::vector<double> cost(grid.ground.size(), std::numeric_limits<double>::infinity());
    const double ceiling = lake.natural_flood_ceiling_m() + 1.5;
    // 与盆心竞争的排水种子只放在低于溢口的开边界。由低到高逆坡扩张，
    // 两路先相遇的山脊即分水线，避免河床刻槽或高水绕行把远端排泄谷当作湖湾。
    std::vector<uint8_t> drain(cost.size(), 0);
    for (int k = 0; k < int(cost.size()); ++k) {
        const int r = k / grid.cols, c = k % grid.cols;
        if (r && r + 1 < grid.rows && c && c + 1 < grid.cols && drainage[k] != LakeDrainage::ocean &&
            drainage[k] != LakeDrainage::neighbor) continue;
        if (grid.ground[k] >= lake.spill_m) continue;
        drain[k] = 1;
        queue.push({cost[k] = grid.ground[k], k});
    }
    for (int k : frontier) {
        if (grid.flood_crest[k] < lake.spill_m && drainage[k] == LakeDrainage::depression) {
            drain[k] = 0;
            queue.push({cost[k] = grid.flood_crest[k], k});
        }
    }
    lake.basin = {grid.west, grid.north, grid.rows, grid.cols, {}, grid.step()};
    lake.basin.exterior.assign(cost.size(), 1);
    while (!queue.empty()) {
        const auto [level, k] = queue.top();
        queue.pop();
        if (level != cost[k]) continue;
        const auto p = grid.point(k);
        if (!drain[k]) {
            lake.basin.exterior[k] = 0;
            lake.west = std::min(lake.west, p[0]);
            lake.east = std::max(lake.east, p[0]);
            lake.north = std::min(lake.north, p[1]);
            lake.south = std::max(lake.south, p[1]);
        }
        for (int dr = -1; dr <= 1; ++dr) for (int dc = -1; dc <= 1; ++dc) {
            const int r = k / grid.cols + dr, c = k % grid.cols + dc;
            if (r < 0 || c < 0 || r >= grid.rows || c >= grid.cols) continue;
            const int j = r * grid.cols + c;
            const double bed = grid.ground[j];
            if (cost[j] <= level || drainage[j] == LakeDrainage::ocean || bed > ceiling) continue;
            const int steps = int(std::ceil(std::hypot(dc, dr) * grid.step() / 4.));
            double high = std::max(level, bed);
            for (int s = 1; s < steps && high <= ceiling; ++s) {
                const double d = grid.step() * s / steps;
                high = std::max(high, ground(p[0] + dc * d, p[1] + dr * d));
            }
            if (high > ceiling || high >= cost[j]) continue;
            drain[j] = drain[k];
            queue.push({cost[j] = high, j});
        }
    }
}

double IslandBody3D::lake_path_ridge(const ContinuousLake& lk, const SpatialBucket& bucket,
                                    double x, double z, double* terrain_crest, double endpoint_bed,
                                    double water_stage, bool prefer_nearest) const {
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
        const double distance = std::sqrt(nearest[i].first);
        const int coarse_steps = std::clamp(int(std::ceil(distance / 18.0)), 4, 24);
        const bool has_cut = std::isfinite(endpoint_bed);
        // 保留终点开口的旧采样范围，开口上游仍密集检查天然实床。
        const double unsurveyed_cut = has_cut ? std::min(distance, 1.2) : 0.0;
        const double checked_length = distance - unsurveyed_cut;
        const double max_step = std::clamp(spacing_m * 0.25, 1.0, has_cut ? 2.5 : 12.0);
        const int steps = terrain_crest || has_cut ? std::max(1, int(std::ceil(checked_length / max_step))) : coarse_steps;
        auto [ridge, crest] = lk.core_access_m[nearest[i].second];
        const double step = checked_length / steps;
        for (int j = 0; j <= steps + int(has_cut); ++j) {
            const bool cut_tip = has_cut && j > steps;
            const double along = cut_tip ? distance : double(j) * step;
            const double f = distance > 0.0 ? 1.0 - along / distance : 0.0;
            const double qx = x + f * dx, qz = z + f * dz;
            const double bed = cut_tip ? endpoint_bed : sample_surface_impl(qx, qz, SurfaceDetail::bed).ground_y;
            const bool exterior = lake_storage::outside_lake_basin(lk, qx, qz);
            ridge = lake_storage::lake_access_head(lk, ridge, crest, bed, exterior);
            crest = std::max(crest, bed);
            if (!terrain_crest && ridge >= lowest) break;
        }
        const bool storage = terrain_crest && ridge <= crest + 1e-9 && ridge <= water_stage;
        const bool best_storage = terrain_crest && lowest <= *terrain_crest + 1e-9 && lowest <= water_stage;
        if ((storage && !best_storage) || (storage == best_storage && ridge < lowest)) {
            lowest = ridge;
            if (terrain_crest) *terrain_crest = crest;
        }
        if (prefer_nearest && i == 0 && ridge <= crest + 1e-9 && ridge <= water_stage) return lowest;
    }
    if (terrain_crest && !std::isfinite(endpoint_bed) &&
        (lowest > water_stage || lowest > *terrain_crest + 1e-9)) {
        // 湖臂可绕过凸岸。已验证的格图路径接一段局部实床射线，补足直射线看不到的弯岸。
        const auto& a = lk.access;
        const double u = (x - a.west) / a.step, v = (z - a.north) / a.step;
        if (u >= 0.0 && v >= 0.0 && u < a.cols - 1 && v < a.rows - 1) {
            for (int r = int(v); r <= int(v) + 1; ++r) for (int c = int(u); c <= int(u) + 1; ++c) {
                const size_t k = size_t(r) * a.cols + c;
                double ridge = a.head[k];
                if (ridge > water_stage) continue;
                double crest = ridge - a.spill_loss[k];
                const double from_x = a.west + c * a.step, from_z = a.north + r * a.step;
                const double distance = std::hypot(x - from_x, z - from_z);
                const int steps = std::max(1, int(std::ceil(distance / std::clamp(spacing_m * .25, 1.0, 4.0))));
                for (int j = 1; j <= steps; ++j) {
                    const double f = double(j) / steps;
                    const double sx = from_x + (x - from_x) * f, sz = from_z + (z - from_z) * f;
                    const double bed = sample_surface_impl(sx, sz, SurfaceDetail::bed).ground_y;
                    const bool exterior = lake_storage::outside_lake_basin(lk, sx, sz);
                    ridge = lake_storage::lake_access_head(lk, ridge, crest, bed, exterior);
                    crest = std::max(crest, bed);
                    if (ridge > water_stage) break;
                }
                if (ridge <= water_stage) {
                    if (ridge <= crest + 1e-9) {
                        *terrain_crest = crest;
                        return ridge;
                    }
                    if (ridge < lowest) {
                        lowest = ridge;
                        *terrain_crest = crest;
                    }
                }
            }
        }
    }
    if (ranked > count && !terrain_crest) {
        const double gap = std::sqrt(nearest[count].first) - std::sqrt(nearest[count - 1].first);
        const double confidence = lake_storage::smoothstep(gap / (0.5 * lk.access.step));
        if (confidence < 1.0) {
            // 等距线两侧共用盆底连通场，避免换掉第三条射线时凭空失水。
            const double field = lake_storage::sample_lake_access(lk, x, z);
            const double dry = lk.natural_flood_ceiling_m() + 2.0;
            lowest = field + confidence * (std::min(lowest, dry) - field);
        }
    }
    return lowest;
}

// 以原断面的单位宽流量估计展宽后的冲刷深度。低水岸线控制展宽位置，
// 水下纵剖由槽床及同盆母床的交点决定，不能在高水岸线截掉河槽。
void settle_lake_inlet(ContinuousReach& reach, double shore, const ContinuousLake& lake, int outlet_station,
                       const std::function<double(double,double)>& ground) {
    auto& st = reach.stations;
    const int begin = std::max(0, outlet_station + 1);
    if (begin >= int(st.size())) return;
    int j = int(st.size()) - 1;
    while (j > begin && st[j-1].z_orig <= shore) --j;
    const auto& mouth = st[j];
    const double crossing = j == begin || mouth.z_orig >= shore ? mouth.s_m :
        mouth.s_m - (mouth.s_m - st[j-1].s_m) * (shore - mouth.z_orig) / (st[j-1].z_orig - mouth.z_orig);
    const double width = std::max(0.1, mouth.w_bf_m);
    const double slope = std::max(kValleySlope, mouth.slope);
    // 在缓谷中允许更长的展宽段。扩散到两侧的距离还受当地漫滩及谷壁约束。
    const double length = std::clamp(mouth.d_bf_m / slope, 6. * width, 9. * width);
    // 陡河段的纵坡会压缩上游平岸漫滩，不能用它代替河口实际横坡。
    // 沿两侧法线找到首个超过造床水深的谷壁，限制可扩散范围。
    auto aperture = [&](const RiverStation& p, double full) {
        double available = full;
        for (double side : {-1.,1.}) {
            const double step = std::min(1., .125*width);
            for (double n=.5*width+step; n<.5*available+step; n+=step) {
                const double y = ground(p.x-side*n*p.tz, p.z+side*n*p.tx);
                if (y > p.z_orig + p.d_bf_m) {
                    available = std::min(available, 2.*(n-step));
                    break;
                }
            }
        }
        return available;
    };
    const double flare = aperture(mouth, std::clamp(mouth.w_fp_m, 2.*width, 3.5*width)) / width;
    const double depth = std::min(std::max(0., shore - lake.floor_m),
        std::min(mouth.d_max_m, 2. * mouth.d_bf_m) / std::pow(flare, .6));
    const double grade = std::min(slope, depth / length);
    double previous = std::numeric_limits<double>::infinity();
    for (int i = begin; i < int(st.size()); ++i) {
        auto& p = st[i];
        const double upstream = crossing - p.s_m;
        const double open = lake_storage::smoothstep(1. - upstream / length);
        // 沿程光顺接到三角洲前缘，进入更深的天然盆底后不再切削。
        const double floor = std::max(lake.floor_m, shore - depth + grade * std::clamp(upstream, 0., length));
        const double raw = std::min(p.z_orig, p.z_thalweg);
        // 只有三角洲展宽段才有淤积，不能用湖底高程抹平上游数公里的深泓。
        if (open == 0.) continue;
        const double profile = raw + open * (floor - raw);
        // 两面相交处在一个浅滩厚度内取光滑下包络，水下槽切线随天然湖底收束。
        const double band = std::max(.001, depth * .25);
        const double overlap = std::max(0., band - std::abs(profile - p.z_orig));
        const double target = std::min(p.z_orig, std::max(lake.floor_m,
            std::min(p.z_orig, profile) - open * overlap * overlap / (4. * band)));
        const double bed = open > 0. ? std::min(previous, target) : target;
        previous = bed;
        p.z_rock_bed += bed - p.z_thalweg;
        p.z_thalweg = bed;
        const double cut = std::max(0., p.z_orig - bed);
        if (open > 0.) {
            p.w_bf_m += open * std::max(0., aperture(p,width*flare)-p.w_bf_m);
            p.w_fp_m = std::max(p.w_bf_m,p.w_fp_m);
        }
        p.d_max_m = std::min(p.d_max_m, cut);
        p.d_bf_m = std::min(p.d_bf_m, .5 * p.d_max_m);
        p.asymmetry *= 1. - open;
        if (open > .5) p.hard_left = p.hard_right = false;
        p.q_bf_m3s = bankfull_capacity(p);
    }
}

bool restrict_dam_projection(const IslandBody3D& body, const WaterMomentState& water,
                             int rid, int sid, double x, double z, double& t) {
    const auto& stations = body.reaches[rid].stations;
    const auto& a = stations[sid];
    const auto& b = stations[sid + 1];
    const auto axis = river_curve(a, b, t);
    const double tx = axis.dx, tz = axis.dz;
    const double asym = (a.asymmetry + t * (b.asymmetry - a.asymmetry)) *
        0.28 * (a.w_bf_m + t * (b.w_bf_m - a.w_bf_m)) / std::max(1e-6, std::hypot(tx, tz));
    const double thal_x = axis.x - tz * asym;
    const double thal_z = axis.z + tx * asym;
    for (int side : {sid, sid + 1}) {
        const int dam = water.reach_dam_influence[rid][side];
        if (dam < 0) continue;
        const auto& control = water.dam_controls[dam];
        if (!control.blocks_downstream) continue;
        const auto& gate = body.reaches[control.reach_id].stations[control.station_id];
        const double end = (x - gate.x) * gate.tx + (z - gate.z) * gate.tz;
        if (end <= 0.0) continue;
        const bool leaving_gate = rid == control.reach_id && sid == control.station_id && side == sid;
        // 紧接坝后的段从下游一侧取水位。其余断面只检查射线是否穿过有限宽度的坝轴。
        const double start = leaving_gate ? 0.0 : (thal_x - gate.x) * gate.tx + (thal_z - gate.z) * gate.tz;
        if (start > 1e-7) continue;
        const double f = std::clamp(-start / (end - start), 0.0, 1.0);
        const double cross_x = leaving_gate ? gate.x : thal_x + f * (x - thal_x);
        const double cross_z = leaving_gate ? gate.z : thal_z + f * (z - thal_z);
        const double lateral = (cross_z - gate.z) * gate.tx - (cross_x - gate.x) * gate.tz;
        const double half_width = 0.5 * gate.w_fp_m + water.reach_overbank_extra_m[control.reach_id][control.station_id];
        if (std::abs(lateral) > half_width) continue;
        if (!leaving_gate) return false;
        t = 1.0;
    }
    return true;
}

}  // namespace skyisle::island
