// 洼地湖塘的年均水量平衡（见 lakes.hpp）
#include "skyisle/island/lakes.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "skyisle/flow.hpp"

namespace skyisle::island {

namespace {

LakeSet find_lakes(const GridD& height, const Mask& land, double tolerance,
                   std::vector<int32_t>& lab) {
    const size_t N = height.size();
    const int W = height.W;
    const GridD hf = priority_fill(height, land, 0.0);

    // 洼地：填平面高过地面的格，同一填平面的 8 连通片
    lab.assign(N, -1);
    LakeSet out;
    std::vector<size_t> stack;
    for (size_t k = 0; k < N; ++k) {
        if (!land.v[k] || lab[k] >= 0 || !(hf.v[k] - height.v[k] > tolerance)) continue;
        LakeRec L;
        L.id = static_cast<int>(out.lakes.size());
        L.spill_z = hf.v[k];
        lab[k] = L.id;
        stack.assign(1, k);
        while (!stack.empty()) {
            const size_t q = stack.back();
            stack.pop_back();
            L.cells.push_back(static_cast<int32_t>(q));
            const int i = static_cast<int>(q / W), j = static_cast<int>(q % W);
            for (const auto& d : N8) {
                const int a = i + d[0], b = j + d[1];
                if (!land.in(a, b)) continue;
                const size_t p = static_cast<size_t>(a) * W + b;
                if (!land.v[p] || lab[p] >= 0 || !(hf.v[p] - height.v[p] > tolerance) || hf.v[p] != L.spill_z) continue;
                lab[p] = L.id;
                stack.push_back(p);
            }
        }
        std::sort(L.cells.begin(), L.cells.end());
        out.lakes.push_back(std::move(L));
    }
    return out;
}

void balance_lake(LakeRec& L, const GridD& height, const GridD& runoff,
                  const GridD& rain, const GridD& pet, double cell_m2, std::vector<size_t>& cells) {
    cells.assign(L.cells.begin(), L.cells.end());
    std::stable_sort(cells.begin(), cells.end(), [&](size_t a, size_t b) { return height.v[a] < height.v[b]; });
    const size_t n = cells.size();
    // 面积在相邻两格的高程之间线性内插：第 j 格（0 起）在 [z_j, z_{j+1}] 里由干到湿，z_n = 溢口
    std::vector<double> z(n + 1);
    for (size_t j = 0; j < n; ++j) z[j] = height.v[cells[j]];
    z[n] = L.spill_z;
    L.bottom_z = z[0];
    double r_d = 0.0;
    for (size_t q : cells) r_d += std::max(0.0, runoff.v[q]) / 1000.0 * cell_m2;
    L.area_full_m2 = static_cast<double>(n) * cell_m2;
    // 库容 = 面积对水位的积分：每格在内插段里湿一半的段长，过了段就整格
    for (size_t j = 0; j < n; ++j) L.volume_full_m3 += (z[n] - z[j + 1]) * cell_m2 + 0.5 * (z[j + 1] - z[j]) * cell_m2;
    const double base = L.q_catch + L.q_up + r_d;
    double cum = base, wet_r = 0.0, wet_p = 0.0, wet_e = 0.0;
    size_t j_end = n;
    double phi_end = 0.0;
    if (!(base > 0.0)) {
        L.status = LAKE_DRY;
        L.level_z = L.bottom_z;
        j_end = 0;
    } else {
        L.status = LAKE_FULL;
        for (size_t j = 0; j < n; ++j) {
            const size_t q = cells[j];
            const double P = std::max(0.0, rain.v[q]) / 1000.0 * cell_m2, E = std::max(0.0, pet.v[q]) / 1000.0 * cell_m2,
                         R = std::max(0.0, runoff.v[q]) / 1000.0 * cell_m2;
            const double d = P - E - R;
            if (cum + d <= 0.0) {
                const double phi = std::clamp(cum / -d, 0.0, 1.0);
                L.status = LAKE_CLOSED;
                L.level_z = z[j] + phi * (z[j + 1] - z[j]);
                wet_r += phi * R;
                wet_p += phi * P;
                wet_e += phi * E;
                cum += phi * d;
                j_end = j;
                phi_end = phi;
                break;
            }
            cum += d;
            wet_r += R;
            wet_p += P;
            wet_e += E;
        }
        if (L.status == LAKE_FULL) {
            L.level_z = L.spill_z;
            L.q_out = cum;
        }
    }
    // 年均水位下的面积与库容（同一条内插的面积曲线积分到水位）
    double area = 0.0, vol = 0.0;
    for (size_t j = 0; j < j_end; ++j) {
        vol += (L.level_z - z[j + 1]) * cell_m2 + 0.5 * (z[j + 1] - z[j]) * cell_m2;
        area += cell_m2;
    }
    if (j_end < n && phi_end > 0.0) {
        vol += 0.5 * phi_end * phi_end * (z[j_end + 1] - z[j_end]) * cell_m2;
        area += phi_end * cell_m2;
    }
    L.area_m2 = area;
    L.volume_m3 = vol;
    L.q_shore = r_d - wet_r;
    L.p_lake = wet_p;
    L.e_lake = wet_e;
}

}  // namespace

LakeSet lake_balance(const Group& g) {
    if (g.annual_lakes) return *g.annual_lakes;
    const int H = g.H, W = g.W;
    const size_t N = static_cast<size_t>(H) * W;
    if (g.rain.size() != N || g.runoff.size() != N || g.pet.size() != N || g.recv_i.size() != N || g.recv_j.size() != N)
        throw std::runtime_error("lake_balance: needs hydro fields (rain, runoff, pet, recv)");
    const double res_m = g.res_km * 1000.0, cell_m2 = res_m * res_m, cell_km2 = g.res_km * g.res_km;
    Mask land(H, W, 0);
    for (size_t k = 0; k < N; ++k) land.v[k] = g.island_id.v[k] >= 0 ? 1 : 0;
    std::vector<int32_t> lab;
    LakeSet out = find_lakes(g.height, land, 0.0, lab);
    for (LakeRec& lake : out.lakes) lake.island = g.island_id.v[lake.cells.front()];
    const int n_lakes = static_cast<int>(out.lakes.size());
    if (!n_lakes) return out;

    auto recv = [&](size_t q) -> int64_t {
        const int ri = g.recv_i.v[q];
        if (ri < 0) return -1;
        const size_t r = static_cast<size_t>(ri) * W + g.recv_j.v[q];
        return land.v[r] ? static_cast<int64_t>(r) : -1;
    };
    // 每格顺路由第一个碰到的洼地（洼地格是它自己的）；−1 = 一路出岛没碰到
    std::vector<int32_t> sink(N, -2);
    std::vector<size_t> path;
    for (size_t k = 0; k < N; ++k) {
        if (!land.v[k] || sink[k] != -2) continue;
        path.clear();
        size_t cur = k;
        int32_t s = -1;
        for (;;) {
            if (sink[cur] != -2) { s = sink[cur]; break; }
            if (lab[cur] >= 0) { s = lab[cur]; sink[cur] = s; break; }
            path.push_back(cur);
            if (path.size() > N) throw std::runtime_error("lake_balance: routing loop");
            const int64_t r = recv(cur);
            if (r < 0) break;
            cur = static_cast<size_t>(r);
        }
        for (size_t q : path) sink[q] = s;
    }
    // 直接汇进来的径流与集水面积
    std::vector<double> q_catch(n_lakes, 0.0), catch_cells(n_lakes, 0.0);
    for (size_t k = 0; k < N; ++k) {
        if (!land.v[k] || sink[k] < 0) continue;
        catch_cells[sink[k]] += 1.0;
        if (lab[k] < 0) q_catch[sink[k]] += std::max(0.0, g.runoff.v[k]) / 1000.0 * cell_m2;
    }
    // 溢出的水去哪个洼地：从洼地里汇水最大的格（路由树上最靠下游的）顺路由走出去，碰到的第一个别的洼地
    std::vector<int> down(n_lakes, -1);
    for (LakeRec& L : out.lakes) {
        size_t start = static_cast<size_t>(L.cells.front());
        for (int32_t q : L.cells)
            if (g.acc_km2.size() == N && g.acc_km2.v[q] > g.acc_km2.v[start]) start = static_cast<size_t>(q);
        int64_t cur = static_cast<int64_t>(start);
        size_t steps = 0;
        while (cur >= 0 && lab[cur] == L.id && ++steps <= N) cur = recv(static_cast<size_t>(cur));
        int d = -1;
        while (cur >= 0 && ++steps <= N) {
            if (lab[cur] >= 0 && lab[cur] != L.id) { d = lab[cur]; break; }
            if (sink[cur] >= 0 && sink[cur] != L.id) { d = sink[cur]; break; }
            cur = recv(static_cast<size_t>(cur));
        }
        down[L.id] = d;
    }
    // 上游先算（Kahn，同入度按编号）；成环的按编号断开
    std::vector<int> indeg(n_lakes, 0), order;
    for (int a = 0; a < n_lakes; ++a)
        if (down[a] >= 0) indeg[down[a]]++;
    std::vector<uint8_t> done(n_lakes, 0);
    for (;;) {
        bool progressed = false;
        for (int a = 0; a < n_lakes; ++a) {
            if (done[a] || indeg[a] != 0) continue;
            done[a] = 1;
            order.push_back(a);
            if (down[a] >= 0) indeg[down[a]]--;
            progressed = true;
        }
        if (static_cast<int>(order.size()) == n_lakes) break;
        if (!progressed) {
            for (int a = 0; a < n_lakes; ++a)
                if (!done[a]) {
                    const int d = down[a];
                    down[a] = -1;
                    if (d >= 0) indeg[d]--;
                    out.cycles_cut++;
                    break;
                }
        }
    }

    std::vector<double> q_up(n_lakes, 0.0);
    std::vector<size_t> cells;
    for (int id : order) {
        LakeRec& L = out.lakes[id];
        L.down = down[id];
        for (int32_t q : L.cells)
            if ((g.river.size() == N && g.river.v[q]) || (g.stream.size() == N && g.stream.v[q]) || (g.width_m.size() == N && g.width_m.v[q] > 0.0))
                L.channel_cells++;
        L.catchment_km2 = catch_cells[id] * cell_km2;
        L.q_catch = q_catch[id];
        L.q_up = q_up[id];
        balance_lake(L, g.height, g.runoff, g.rain, g.pet, cell_m2, cells);
        if (L.down >= 0) q_up[L.down] += L.q_out;
    }
    return out;
}

std::vector<int64_t> karst_routes(const std::vector<int64_t>& recv,
                                  const std::vector<int32_t>& downstream,
                                  const std::vector<uint8_t>& sinks) {
    std::vector<int64_t> underground(recv.size(), -1);
    for (int32_t k : downstream) {
        if (!sinks[k]) continue;
        const int64_t r = recv[k];
        underground[k] = r < 0 ? -2 : (sinks[r] ? underground[r] : r);
    }
    return underground;
}

AnnualWater route_annual_water(const GridD& height, const Mask& land, const GridD& runoff,
                              const GridD& rain, const GridD& pet, double cell_m2, double tolerance_m,
                              const std::vector<int64_t>& recv, const std::vector<int64_t>& underground,
                              const std::vector<int32_t>& downstream) {
    AnnualWater water;
    const size_t n = height.size();
    auto& lab = water.basin_at;
    LakeSet candidates = find_lakes(height, land, tolerance_m, lab);
    auto& lakes = water.basins.lakes;
    for (LakeRec& basin : candidates.lakes) {
        // The current annual karst model drains basins with an internal sink.
        const bool drains = std::any_of(basin.cells.begin(), basin.cells.end(),
                                       [&](int32_t k) { return underground[k] != -1; });
        const int id = drains ? -1 : static_cast<int>(lakes.size());
        for (int32_t k : basin.cells) lab[k] = id;
        if (!drains) {
            basin.id = id;
            lakes.push_back(std::move(basin));
        }
    }
    water.outlet.assign(lakes.size(), -1);
    std::vector<int32_t> next_basin(n, -1);
    for (int32_t k : downstream) {
        const int64_t r = underground[k] == -1 ? recv[k] : underground[k];
        const int id = lab[k];
        next_basin[k] = id >= 0 ? id : (r >= 0 ? next_basin[r] : -1);
        if (id >= 0 && water.outlet[id] < 0) {
            // All basin cells precede this control in upstream order.
            water.outlet[id] = k;
            lakes[id].down = r >= 0 ? next_basin[r] : -1;
        }
    }
    water.flow.assign(n, 0.0);
    water.sunk.assign(n, 0.0);
    std::vector<double> from_lakes(n, 0.0), catch_cells(n, 0.0);
    std::vector<size_t> cells;
    double input = 0.0, output = 0.0;
    for (auto it = downstream.rbegin(); it != downstream.rend(); ++it) {
        const int32_t k = *it;
        const double local = std::max(0.0, runoff.v[k]) * (cell_m2 / 1000.0);
        input += local;
        double q = water.flow[k] + local;
        double upstream = from_lakes[k], area = catch_cells[k] + 1;
        water.flow[k] = q;
        const int id = lab[k];
        if (id >= 0) {
            LakeRec& basin = lakes[id];
            basin.q_catch += water.flow[k] - local - upstream;
            basin.q_up += upstream;
            basin.catchment_km2 += area * (cell_m2 / 1e6);
            if (water.outlet[id] != k) continue;
            balance_lake(basin, height, runoff, rain, pet, cell_m2, cells);
            input += basin.p_lake;
            const double basin_runoff = basin.q_catch + basin.q_up + basin.q_shore;
            double full_land_runoff = basin.q_catch + basin.q_up;
            for (int32_t p : basin.cells) full_land_runoff += std::max(0.0, runoff.v[p]) * (cell_m2 / 1000.0);
            output += basin.e_lake + (full_land_runoff - basin_runoff);
            water.runoff_adjustment_m3_yr += basin.p_lake - basin.e_lake - (full_land_runoff - basin_runoff);
            water.flow[k] = q = upstream = basin.q_out;
            area = 0;
        }
        const int64_t r = underground[k] == -1 ? recv[k] : underground[k];
        if (underground[k] != -1) {
            water.sunk[k] = q;
            water.flow[k] = 0.0;
        }
        if (r >= 0) {
            water.flow[r] += q;
            from_lakes[r] += upstream;
            catch_cells[r] += area;
        } else {
            output += q;
        }
    }
    water.residual_m3_yr = input - output;
    if (!std::isfinite(water.residual_m3_yr) || std::fabs(water.residual_m3_yr) > 1e-8 * std::max(1.0, input))
        throw std::runtime_error("surface: routed annual water budget does not close");
    return water;
}

}  // namespace skyisle::island
