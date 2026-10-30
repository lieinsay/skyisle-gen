// 洼地湖塘的年均水量平衡（见 lakes.hpp）
#include "skyisle/island/lakes.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "skyisle/flow.hpp"

namespace skyisle::island {

LakeSet lake_balance(const Group& g) {
    const int H = g.H, W = g.W;
    const size_t N = static_cast<size_t>(H) * W;
    if (g.rain.size() != N || g.runoff.size() != N || g.pet.size() != N || g.recv_i.size() != N || g.recv_j.size() != N)
        throw std::runtime_error("lake_balance: needs hydro fields (rain, runoff, pet, recv)");
    const double res_m = g.res_km * 1000.0, cell_m2 = res_m * res_m, cell_km2 = g.res_km * g.res_km;
    Mask land(H, W, 0);
    for (size_t k = 0; k < N; ++k) land.v[k] = g.island_id.v[k] >= 0 ? 1 : 0;
    const GridD hf = priority_fill(g.height, land, 0.0);

    // 洼地：填平面高过地面的格，同一填平面的 8 连通片
    std::vector<int32_t> lab(N, -1);
    LakeSet out;
    std::vector<size_t> stack;
    for (size_t k = 0; k < N; ++k) {
        if (!land.v[k] || lab[k] >= 0 || !(hf.v[k] > g.height.v[k])) continue;
        LakeRec L;
        L.id = static_cast<int>(out.lakes.size());
        L.island = g.island_id.v[k];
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
                if (!land.v[p] || lab[p] >= 0 || !(hf.v[p] > g.height.v[p]) || hf.v[p] != L.spill_z) continue;
                lab[p] = L.id;
                stack.push_back(p);
            }
        }
        std::sort(L.cells.begin(), L.cells.end());
        out.lakes.push_back(std::move(L));
    }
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
        cells.assign(L.cells.begin(), L.cells.end());
        std::stable_sort(cells.begin(), cells.end(), [&](size_t a, size_t b) { return g.height.v[a] < g.height.v[b]; });
        const size_t n = cells.size();
        // 面积在相邻两格的高程之间线性内插：第 j 格（0 起）在 [z_j, z_{j+1}] 里由干到湿，z_n = 溢口
        std::vector<double> z(n + 1);
        for (size_t j = 0; j < n; ++j) z[j] = g.height.v[cells[j]];
        z[n] = L.spill_z;
        L.bottom_z = z[0];
        double r_d = 0.0;
        for (size_t q : cells) r_d += std::max(0.0, g.runoff.v[q]) / 1000.0 * cell_m2;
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
                const double P = std::max(0.0, g.rain.v[q]) / 1000.0 * cell_m2, E = std::max(0.0, g.pet.v[q]) / 1000.0 * cell_m2,
                             R = std::max(0.0, g.runoff.v[q]) / 1000.0 * cell_m2;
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
        if (L.down >= 0) q_up[L.down] += L.q_out;
    }
    return out;
}

}  // namespace skyisle::island
