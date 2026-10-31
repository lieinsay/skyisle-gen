// 5.3 水系、地表与可耕地（hydro.py 的 build_hydro 同式）。
#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>

#include "skyisle/flow.hpp"
#include "skyisle/island/build.hpp"
#include "skyisle/island/climate.hpp"
#include "skyisle/island/farmland.hpp"
#include "skyisle/island/groundwater.hpp"
#include "skyisle/island/lakes.hpp"
#include "skyisle/island/landforms.hpp"
#include "skyisle/island/river.hpp"
#include "skyisle/island/surface.hpp"

namespace skyisle::island {

namespace {

enum { LC_VOID, LC_CLIFF, LC_ROCK, LC_ALPINE, LC_FOREST, LC_SHRUB, LC_GRASS, LC_ARABLE, LC_TERRACE, LC_WET, LC_RIVER, LC_LAKE };

double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// 一座岛的水系结果（切片坐标），合并时按岛号次序写回群栅格
struct IslandHydro {
    bool present = false;
    int r0 = 0, c0 = 0, h = 0, w = 0;
    Mask mk;
    GridD h_final, hf, hr, Akm, cut, width, depth, pit, Q, Racc;
    Grid<uint8_t> river, stream, lake, fp;
    GridD loose, slide;       // 近期地表过程窗口之后的松散层厚、其中崩塌堆积的厚度（窗口没开时空）
    Grid<uint8_t> karst;      // 岩溶（窗口开着且 surface.karst）：1 落水（干）/ 2 泉口 / 3 岩溶洼地
    GridD kout;               // 岩溶：走到岛缘还在石灰岩里、从这一格下面的崖壁出泉离岛的年径流（mm·km²，同 Racc；地表是干的）
    SurfaceLedger surf;
    std::vector<int64_t> recv;
    int n_lakes = 0;
    int64_t lake_cells = 0;
    double max_acc = 0, river_thr = NaN;
    Channels ch;
    ReachGeometry reach;
    Basins basins;
    bool cap_ran = false;
    int captures = 0;
};

// 谷收拢（P4，L15；hydro.py 的 capture_rivers 同式）：先按现在的地形走一遍水、按出口分盆地；汇流最大的 n 个出口是大谷，
// 其余小沟沿干流从河口往上游找，头一个 reach 以内有大谷河道格比它低得多的格就是袭夺点，从它到那格切一道直沟（只压低地面）。
// h：局部切片（掩膜外 NaN），就地改；noise = 弯曲噪声 + 朝岸缘微倾（路由面用）。返回袭夺了几条
int capture_rivers(GridD& h, const Mask& mk, const GridD& noise, double res_m, double cell_km2, double reach_km, const Config& c) {
    const int Hh = h.H, Ww = h.W;
    const size_t N = h.size();
    const double eps = c.get("hydro.fill_eps_m");
    const GridD hf = priority_fill(h, mk, eps);
    GridD rin(Hh, Ww, NaN);
    for (size_t k = 0; k < N; ++k)
        if (mk.v[k]) rin.v[k] = hf.v[k] + noise.v[k];
    const GridD hr = priority_fill(rin, mk, eps);
    const FlowDir fd = d8(hr, mk, res_m);
    const std::vector<int64_t> recv = recv_flat(fd, Ww);
    GridD A = accumulate(mk, fd);
    for (double& v : A.v) v = v * cell_km2;
    std::vector<int64_t> lab(N, -1);
    for (int32_t k : downstream_first(recv, mk)) lab[k] = recv[k] < 0 ? k : lab[recv[k]];
    int64_t cnt = 0;
    std::vector<int32_t> outs;
    for (size_t k = 0; k < N; ++k)
        if (mk.v[k]) {
            ++cnt;
            if (recv[k] < 0) outs.push_back(static_cast<int32_t>(k));
        }
    const double total = static_cast<double>(cnt) * cell_km2;
    // 独立试算：由地形与相邻流域大小决定袭夺，不预先指定大谷名额或面积配额。
    const bool topographic = c.get("hydro.capture_topographic_v1", 0.0) > 0.0;
    std::stable_sort(outs.begin(), outs.end(), [&](int32_t a, int32_t b) { return A.v[a] > A.v[b]; });
    const int n_v = static_cast<int>(clip(std::nearbyint(total / c.get("hydro.capture_km2_per_valley")), c.get("hydro.capture_min_n"), c.get("hydro.capture_max_n")));
    std::vector<uint8_t> is_win(N, 0);
    std::vector<double> budget(N, 0.0);
    bool any = false;
    const double win_min = c.get("hydro.capture_win_min_km2"), max_frac = c.get("hydro.capture_max_frac");
    for (int q = 0; q < n_v && q < static_cast<int>(outs.size()); ++q) {
        const int32_t o = outs[q];
        if (A.v[o] >= win_min) {
            is_win[o] = 1;
            budget[o] = max_frac * total - A.v[o];
            any = true;
        }
    }
    if (!any && !topographic) return 0;
    const double chan = c.get("hydro.capture_chan_km2");
    std::vector<uint8_t> okw(N, 0);
    for (size_t k = 0; k < N; ++k) okw[k] = (mk.v[k] && lab[k] >= 0 && (topographic || is_win[lab[k]]) && A.v[k] >= chan) ? 1 : 0;
    std::vector<std::vector<int32_t>> donors(N);
    for (size_t k = 0; k < N; ++k)
        if (mk.v[k] && recv[k] >= 0) donors[recv[k]].push_back(static_cast<int32_t>(k));
    const double a_head = c.get("hydro.capture_head_km2"), s_min = c.get("hydro.capture_s_min"), margin = c.get("hydro.capture_margin_m");
    const double loser_min = c.get("hydro.capture_loser_min_km2");
    const int Rc = static_cast<int>(std::floor(reach_km * 1000.0 / res_m));
    const int64_t R2 = static_cast<int64_t>(Rc) * Rc;
    int n_cap = 0;
    struct Cand {
        int64_t d2;
        double hr;
        int32_t q;
    };
    std::vector<Cand> cand;
    for (int32_t o : outs) {
        if ((!topographic && is_win[o]) || A.v[o] < loser_min) continue;
        std::vector<int32_t> path{o};
        int32_t k = o;
        while (!donors[k].empty()) {
            int32_t best = donors[k][0];
            for (size_t d = 1; d < donors[k].size(); ++d)
                if (A.v[donors[k][d]] > A.v[best]) best = donors[k][d];
            if (A.v[best] < a_head) break;
            path.push_back(best);
            k = best;
        }
        const int L = static_cast<int>(path.size()) - 1;
        if (L < 1) continue;
        bool done = false;
        for (int t = 1; t <= L && !done; ++t) {
            if (static_cast<double>(t) / L < s_min) continue;
            const int32_t b = path[t];
            const int bi = b / Ww, bj = b % Ww;
            const double z1 = hr.v[b] - 2.0 * (hr.v[b] - hr.v[path[t - 1]]) - 1.0;
            cand.clear();
            for (int i = std::max(0, bi - Rc); i < std::min(Hh, bi + Rc + 1); ++i)
                for (int j = std::max(0, bj - Rc); j < std::min(Ww, bj + Rc + 1); ++j) {
                    const int32_t q = i * Ww + j;
                    const int64_t d2 = static_cast<int64_t>(i - bi) * (i - bi) + static_cast<int64_t>(j - bj) * (j - bj);
                    if (okw[q] && d2 <= R2 && hr.v[q] <= z1 - margin &&
                        (!topographic || (lab[q] != o && A.v[lab[q]] > A.v[o]))) cand.push_back({d2, hr.v[q], q});
                }
            if (cand.empty()) continue;
            std::sort(cand.begin(), cand.end(), [](const Cand& x, const Cand& y) {
                if (x.d2 != y.d2) return x.d2 < y.d2;
                if (x.hr != y.hr) return x.hr < y.hr;
                return x.q < y.q;
            });
            for (const Cand& cd : cand) {
                const int32_t w = cd.q;
                const int64_t ow = lab[w];
                if (!topographic && budget[ow] < A.v[b]) continue;
                const int wi = w / Ww, wj = w % Ww;
                const int n = std::max(std::abs(wi - bi), std::abs(wj - bj));
                std::vector<int32_t> cells;
                bool ok = true;
                for (int s = 1; s < n; ++s) {
                    const int ci = bi + static_cast<int>(std::nearbyint(static_cast<double>(s * (wi - bi)) / n));
                    const int cj = bj + static_cast<int>(std::nearbyint(static_cast<double>(s * (wj - bj)) / n));
                    const int32_t cc = ci * Ww + cj;
                    if (!mk.v[cc]) {
                        ok = false;
                        break;
                    }
                    cells.push_back(cc);
                }
                if (!ok) continue;
                const double zw = hr.v[w];
                for (int s = 1; s <= static_cast<int>(cells.size()); ++s) {
                    const int32_t cc = cells[s - 1];
                    const double z = z1 + (zw - z1) * (s - 1) / std::max(1, n - 1);
                    const double zz = z - noise.v[cc];
                    if (zz < h.v[cc]) h.v[cc] = zz;
                }
                if (!topographic) budget[ow] -= A.v[b];
                ++n_cap;
                done = true;
                break;
            }
        }
    }
    return n_cap;
}

}  // namespace

void build_hydro(Group& g, const PlanetView& pv, const Config& c, int threads) {
    const double t0 = now_s();
    const NodeInputs& inp = g.inp;
    const double res_km = g.res_km, res_m = res_km * 1000.0, cell_km2 = res_km * res_km;
    const int H = g.H, W = g.W;
    const size_t N = static_cast<size_t>(H) * W;
    Mask land(H, W, 0);
    for (size_t k = 0; k < N; ++k) land.v[k] = g.island_id.v[k] >= 0 ? 1 : 0;
    g.P_mm = inp.precip_mm_ref * clip(inp.precip, 0.0, 1.0);   // 与行星层同一条换算（A3）
    const double P_mm = g.P_mm;
    g.wind_u = grid_interp(pv.wind_u, pv.wind_grid, inp.lat, inp.lon);
    g.wind_v = grid_interp(pv.wind_v, pv.wind_grid, inp.lat, inp.lon);
    const double year_s = pv.year_s;
    g.year_s = year_s;

    // 汇流路由面：填平面 + 弯曲噪声 + 朝岸缘的微倾（只定流向）
    const double ox = g.origin_x, oy = g.origin_y;
    std::vector<double> Xk(W), Yk(H);
    for (int j = 0; j < W; ++j) Xk[j] = ox + (j + 0.5) * res_km;
    for (int i = 0; i < H; ++i) Yk[i] = oy - (i + 0.5) * res_km;
    GridD meander(H, W, 0.0), tilt(H, W, 0.0);
    {
        Rng rm = entity_rng(inp.seed, ISLAND_STREAM, "island:" + std::to_string(inp.node) + ":meander");
        FractalNoise fn(rm, Xk[0], Yk[H - 1], Xk[W - 1], Yk[0], c.get("hydro.meander_km"), 3, 0.5);
        const double mm = c.get("hydro.meander_m");
        for (int i = 0; i < H; ++i)
            for (int j = 0; j < W; ++j) meander(i, j) = fn.sample(Xk[j], Yk[i]) * mm;
        Mask notland(H, W, 0);
        for (size_t k = 0; k < N; ++k) notland.v[k] = land.v[k] ? 0 : 1;
        const double tkm = c.get("hydro.edge_tilt_km"), tmk = c.get("hydro.edge_tilt_m_per_km");
        const GridI eb = distance_bands(notland, static_cast<int>(std::ceil(tkm / res_km)));
        for (size_t k = 0; k < N; ++k) tilt.v[k] = tmk * std::min(static_cast<double>(eb.v[k]) * res_km, tkm);
    }
    // 局地雨（P4，L11 的生成器那半；hydro.py 的 local_rain 同式）：本岛的起伏（高出本岛岸缘多少，用户 09-29 定：整座岛浮得高不逼气流抬升，
    // 只让它冷、不让它湿）× 山脉尺度的迎风坡，再按陆地均值归一——群的雨总量是行星层给的，山只把它重新分；关掉（两个系数都 0）时 rain ≡ P_mm，河宽按旧式
    const double oro = c.get("hydro.oro_rise_per_km", 0.0), wwgain = c.get("hydro.windward_gain", 0.0);
    const bool local_rain = oro != 0.0 || wwgain != 0.0;
    g.rain = GridD(H, W, 0.0);
    GridD Gw;   // 山脉尺度的迎风坡（m/km），用于局地降雨
    {
        for (size_t k = 0; k < N; ++k)
            if (land.v[k]) g.rain.v[k] = P_mm;
        if (local_rain) {
            const int f = std::max(1, static_cast<int>(std::nearbyint(c.get("hydro.windward_smooth_km") / res_km)));
            // 迎风坡也按本岛的起伏（高出本岛岸缘多少）量：浮得高的岛不算山。虚空按最近的陆地填（3 块以内，取那座岛的起伏；再远按 0 = 岸缘）：
            // 浮在空中的岛下面有风绕过去，岸崖不算迎风的「山」
            GridD nd;
            Grid<int64_t> ns;
            nearest_propagate(land, 3 * f, 1.0, nullptr, nd, ns);
            auto rel = [&](size_t q) { return g.height.v[q] - g.islands[g.island_id.v[q]].rim_j; };
            GridD hfill(H, W);
            for (size_t k = 0; k < N; ++k) hfill.v[k] = land.v[k] ? rel(k) : (ns.v[k] >= 0 ? rel(static_cast<size_t>(ns.v[k])) : 0.0);
            const GridD hc = block_mean(hfill, f);
            const int Hc = hc.H, Wc = hc.W;
            const double sp = py_hypot(g.wind_u, g.wind_v);
            GridD Gc(Hc, Wc, 0.0);
            const double step = f * res_km;
            for (int i = 0; i < Hc; ++i)
                for (int j = 0; j < Wc; ++j) {
                    const int jp = std::min(j + 1, Wc - 1), jm = std::max(j - 1, 0), ip = std::min(i + 1, Hc - 1), im = std::max(i - 1, 0);
                    const double gx = (hc(i, jp) - hc(i, jm)) / (std::max(jp - jm, 1) * step);   // 向东升高为正（m/km）
                    const double gy = (hc(im, j) - hc(ip, j)) / (std::max(ip - im, 1) * step);   // 向北升高为正（行向下 = 南）
                    Gc(i, j) = sp < 1e-6 ? 0.0 : (gx * g.wind_u + gy * g.wind_v) / sp;          // 顺风方向地势升高 = 迎风坡
                }
            const GridD G = upsample_bilinear(Gc, f, H, W);
            Gw = G;
            const double hi = c.get("hydro.oro_rise_max_km"), gref = c.get("hydro.windward_ref_m_per_km");
            std::vector<double> rl;
            for (size_t k = 0; k < N; ++k)
                if (land.v[k]) {
                    const double rim = g.islands[g.island_id.v[k]].rim_j;   // 本岛岸缘（island.json 的 rim_m）
                    const double r = (1.0 + oro * clip((g.height.v[k] - rim) / 1000.0, 0.0, hi)) * (1.0 + wwgain * clip(G.v[k] / gref, -1.0, 1.0));
                    g.rain.v[k] = r;
                    rl.push_back(r);
                }
            const double rmean = np_mean(rl);
            for (size_t k = 0; k < N; ++k)
                if (land.v[k]) g.rain.v[k] = P_mm * g.rain.v[k] / rmean;
        }
    }
    // Budyko 径流（PLAN-NATURE A5，spec 13 第九节第 6 条：冷的、湿的地方同样的雨出更多河水，热的、干的出得少）：
    // 径流系数 = (1 + φ^w)^(1/w) − φ（傅抱璞式），φ = 潜在蒸散 / 局地雨；潜在蒸散按 Thornthwaite——各季的气温在本格高度
    // （台面的季温 − 直减率 × (高度 − 台面)，零点以下取零点处），昼长按季中的赤纬。旧的全群一个 runoff_coef 0.45 作废
    {
        const SeasonThermal th = season_thermal(inp, pv);
        const int ns = static_cast<int>(th.t_ref.size());
        const double bw = c.get("hydro.budyko_w"), mps = static_cast<double>(th.months_per_season);
        g.runoff = GridD(H, W, 0.0);
        g.pet = GridD(H, W, 0.0);
        double rs = 0.0, ps = 0.0;
        std::vector<double> T(ns);
        for (size_t k = 0; k < N; ++k) {
            if (!land.v[k]) continue;
            const double dz = (std::max(g.height.v[k], 0.0) - inp.height_m) / 1000.0;
            double I = 0.0;   // 热指数（按月：一季 months_per_season 个月）
            for (int s = 0; s < ns; ++s) {
                T[s] = th.t_ref[s] - inp.lapse_c_per_km * dz;
                if (T[s] > 0) I += mps * std::pow(T[s] / 5.0, 1.514);
            }
            double pet = 0.0;
            if (I > 0) {
                const double a = ((6.75e-7 * I - 7.71e-5) * I + 1.792e-2) * I + 0.49239;
                for (int s = 0; s < ns; ++s) {
                    if (T[s] <= 0) continue;
                    const double m = T[s] < 26.5 ? 16.0 * std::pow(10.0 * T[s] / I, a) : -415.85 + 32.24 * T[s] - 0.43 * T[s] * T[s];   // 30 日、12 小时的月
                    pet += m * (th.day_hr[s] / 12.0) * (th.days_per_season / 30.0);
                }
            }
            g.pet.v[k] = pet;
            const double P = g.rain.v[k];
            double r = 0.0;
            if (P > 0) {
                const double phi = pet / P;
                r = clip(std::pow(1.0 + std::pow(phi, bw), 1.0 / bw) - phi, 0.0, 1.0);
            }
            g.runoff.v[k] = P * r;
            rs += g.runoff.v[k];
            ps += P;
        }
        g.runoff_ratio = ps > 0 ? rs / ps : 0.0;
    }

    const double runoff = g.runoff_ratio;
    const double rq = 16.0;   // 径流加权汇流的量子（1/16 mm）：权重取整后求和与次序无关
    const int n_isl = static_cast<int>(g.islands.size());
    // 各岛的外框
    std::vector<int> rlo(n_isl, H), rhi(n_isl, -1), clo(n_isl, W), chi(n_isl, -1);
    for (int i = 0; i < H; ++i)
        for (int j = 0; j < W; ++j) {
            const int k = g.island_id(i, j);
            if (k < 0) continue;
            rlo[k] = std::min(rlo[k], i);
            rhi[k] = std::max(rhi[k], i);
            clo[k] = std::min(clo[k], j);
            chi[k] = std::max(chi[k], j);
        }
    const double eps = c.get("hydro.fill_eps_m"), lake_depth = c.get("hydro.lake_min_depth_m"), lake_km2 = c.get("hydro.lake_min_km2");
    const double pit_keep = c.get("hydro.pit_keep_m"), stream_min = c.get("hydro.stream_min_km2");
    std::vector<IslandHydro> res(n_isl);
    const LithTable lt = lith_table(c);
    // 近期地表过程窗口（Zhouzhu 复核稿 8.4 第 1 步）：开着时不收谷、不配额湖、不抬洼——地面先按窗口演化，湖是窗口之后真实的洼地
    const bool surf_on = c.get("surface.enabled", 0.0) != 0.0;
    parallel_for(n_isl, threads, [&](int k) {
        if (rhi[k] < 0) return;
        IslandHydro& R = res[k];
        R.present = true;
        R.r0 = rlo[k];
        R.c0 = clo[k];
        R.h = rhi[k] + 1 - rlo[k];
        R.w = chi[k] + 1 - clo[k];
        const int h = R.h, w = R.w;
        const size_t n = static_cast<size_t>(h) * w;
        R.mk = Mask(h, w, 0);
        GridD hh(h, w, NaN);
        for (int i = 0; i < h; ++i)
            for (int j = 0; j < w; ++j)
                if (g.island_id(i + R.r0, j + R.c0) == k) {
                    R.mk(i, j) = 1;
                    hh(i, j) = g.height(i + R.r0, j + R.c0);
                }
        const Mask& mk = R.mk;
        // 谷收拢（P4）：山在中间的岛（多核岛有自己的干流，不收），新岛 × capture_young
        {
            const IslandRec& Ji = g.islands[k];
            const double reach = c.get("hydro.capture_reach_km", 0.0) * (Ji.kind == YOUNG ? c.get("hydro.capture_young", 0.0) : 1.0);
            int64_t mcount = 0;
            for (uint8_t x : mk.v) mcount += x;
            if (!surf_on && reach > 0.0 && Ji.cores.empty() && static_cast<double>(mcount) * cell_km2 >= c.get("hydro.capture_min_island_km2")) {
                GridD nz(h, w, 0.0);
                for (int i = 0; i < h; ++i)
                    for (int j = 0; j < w; ++j)
                        if (mk(i, j)) nz(i, j) = meander(i + R.r0, j + R.c0) + tilt(i + R.r0, j + R.c0);
                R.captures = capture_rivers(hh, mk, nz, res_m, cell_km2, reach, c);
                if (c.get("hydro.capture_topographic_v1", 0.0) > 0.0) {
                    const int passes = std::max(1, std::min(4, static_cast<int>(c.get("hydro.capture_topographic_passes", 1.0))));
                    for (int pass = 1; pass < passes; ++pass) {
                        const int changed = capture_rivers(hh, mk, nz, res_m, cell_km2, reach, c);
                        R.captures += changed;
                        if (!changed) break;
                    }
                }
                R.cap_ran = true;
            }
        }
        if (surf_on) {
            auto slice = [&](const GridD& src) {
                GridD out(h, w, NaN);
                if (src.v.empty()) return out;
                for (int i = 0; i < h; ++i)
                    for (int j = 0; j < w; ++j) out(i, j) = src(i + R.r0, j + R.c0);
                return out;
            };
            const GridD ro = slice(g.runoff), ra = slice(g.rain), pe = slice(g.pet), l0 = slice(g.loose0);
            const GridD tp = slice(g.strat_top), sk = slice(g.skel_top);
            SurfaceIn si;
            si.h = &hh;
            si.mk = &mk;
            si.runoff_mm = &ro;
            si.rain_mm = &ra;
            si.pet_mm = &pe;
            si.loose0 = g.loose0.v.empty() ? nullptr : &l0;
            si.top = g.strat_top.v.empty() ? nullptr : &tp;
            si.skel = g.strat_top.v.empty() ? nullptr : &sk;
            si.rec = &g.islands[k].strat;
            si.res_m = res_m;
            si.rim = g.islands[k].rim;
            Rng rs = part_rng(g.inp, "surface:" + std::to_string(k));
            SurfaceOut so = surface_window(rs, si, c);
            for (size_t q = 0; q < n; ++q)
                if (mk.v[q]) hh.v[q] = so.h.v[q];
            R.loose = std::move(so.loose);
            R.slide = std::move(so.slide);
            R.surf = so.led;
        }
        R.hf = priority_fill(hh, mk, eps);
        // 湖：填平深 ≥ lake_min_depth 且面积 ≥ lake_min_km2 的洼地里最大的几个；其余洼地抬到填平面以下 pit_keep
        Mask pond(h, w, 0);
        bool any_pond = false;
        for (size_t q = 0; q < n; ++q) {
            const double depth = mk.v[q] ? R.hf.v[q] - hh.v[q] : 0.0;
            pond.v[q] = depth >= lake_depth ? 1 : 0;
            any_pond = any_pond || pond.v[q];
        }
        R.lake = Grid<uint8_t>(h, w, 0);
        if (surf_on) {
            // 窗口开着时湖要等年均流量算出来再判（见下面「湖：低于出口河槽床面」）
        } else if (any_pond) {
            GridI lab;
            const int nl = label_components(pond, 4, lab);
            if (nl) {
                std::vector<int64_t> cnt(nl + 1, 0);
                for (int32_t x : lab.v) cnt[x]++;
                std::vector<int> ids(nl);
                for (int q = 0; q < nl; ++q) ids[q] = q;
                std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return cnt[a + 1] > cnt[b + 1]; });
                std::vector<int> big;
                for (int q : ids)
                    if (cnt[q + 1] * cell_km2 >= lake_km2) big.push_back(q + 1);
                const size_t cap = static_cast<size_t>(c.get(k == 0 ? "hydro.lake_max_per_island" : "hydro.lake_max_per_islet"));
                if (big.size() > cap) big.resize(cap);
                std::vector<uint8_t> isbig(nl + 1, 0);
                for (int b : big) isbig[b] = 1;
                for (size_t q = 0; q < n; ++q) R.lake.v[q] = isbig[lab.v[q]];
                R.n_lakes = static_cast<int>(big.size());
            }
        }
        for (size_t q = 0; q < n; ++q)
            if (!surf_on && mk.v[q] && !R.lake.v[q] && R.hf.v[q] - hh.v[q] > pit_keep) hh.v[q] = R.hf.v[q] - pit_keep;
        // 洼（抬过之后还剩的、不是湖的）：湿地的「排不走」（P4，L14）
        R.pit = GridD(h, w, 0.0);
        for (size_t q = 0; q < n; ++q)
            if (mk.v[q] && !R.lake.v[q]) R.pit.v[q] = std::max(R.hf.v[q] - hh.v[q], 0.0);
        GridD rin(h, w, NaN);
        for (int i = 0; i < h; ++i)
            for (int j = 0; j < w; ++j)
                if (mk(i, j)) rin(i, j) = R.hf(i, j) + meander(i + R.r0, j + R.c0) + tilt(i + R.r0, j + R.c0);
        R.hr = priority_fill(rin, mk, eps);
        const FlowDir fd = d8(R.hr, mk, res_m);
        R.recv = recv_flat(fd, w);
        const GridD A = accumulate(mk, fd);
        R.Akm = GridD(h, w, 0.0);
        double amax = -INF;
        for (size_t q = 0; q < n; ++q) {
            R.Akm.v[q] = A.v[q] * cell_km2;
            if (mk.v[q]) amax = std::max(amax, R.Akm.v[q]);
        }
        R.max_acc = amax;
        // 年均流量按上游各格的径流深（Budyko，A5；取整到 1/rq mm 的权重求和，次序无关）；关掉局地雨时按全群的径流系数
        R.Racc = GridD(h, w, 0.0);
        if (local_rain) {
            GridD wt(h, w, 0.0);
            for (int i = 0; i < h; ++i)
                for (int j = 0; j < w; ++j)
                    if (mk(i, j)) wt(i, j) = std::nearbyint(g.runoff(i + R.r0, j + R.c0) * rq);
            const GridD Aw = accumulate(mk, fd, &wt);
            R.Q = GridD(h, w, 0.0);
            for (size_t q = 0; q < n; ++q)
                if (mk.v[q]) {
                    R.Racc.v[q] = Aw.v[q] * (cell_km2 / rq);
                    R.Q.v[q] = R.Racc.v[q] * 1000.0 / year_s;
                }
        } else {
            for (size_t q = 0; q < n; ++q)
                if (mk.v[q]) R.Racc.v[q] = R.Akm.v[q] * P_mm * runoff;
        }
        // 岩溶（窗口开着且 surface.karst）：露出石灰岩的格地表水全部漏下、在顺流向下游第一处非石灰岩出泉（同 surface.cpp）。
        // 汇流面积与流量都改成地表的：落水格是 0（干谷，不算河也不算溪涧），泉口加上漏下来的；走到岛缘还在石灰岩里的从崖壁离岛
        R.karst = Grid<uint8_t>(h, w, 0);
        R.kout = GridD(h, w, 0.0);
        const bool karst_on = surf_on && c.get("surface.karst", 0.0) != 0.0 && !g.strat_top.v.empty();
        std::vector<uint8_t> kst(n, 0);
        if (karst_on) {
            for (int i = 0; i < h; ++i)
                for (int j = 0; j < w; ++j) {
                    const size_t q = static_cast<size_t>(i) * w + j;
                    kst[q] = mk.v[q] && lith_at(hh.v[q], g.strat_top(i + R.r0, j + R.c0), g.skel_top(i + R.r0, j + R.c0), g.islands[k].strat) == LI_LIME;
                }
            const std::vector<int32_t> dorder = downstream_first(R.recv, mk);
            std::vector<int64_t> spr(n, -1);
            for (int32_t q : dorder) {
                if (!kst[q]) continue;
                const int64_t r = R.recv[q];
                spr[q] = r < 0 ? -1 : (kst[r] ? spr[r] : r);
            }
            std::vector<double> a(n, 0.0), wq(n, 0.0);
            for (size_t q = 0; q < n; ++q)
                if (mk.v[q]) {
                    a[q] = 1.0;
                    wq[q] = local_rain ? std::nearbyint(g.runoff(static_cast<int>(q / w) + R.r0, static_cast<int>(q % w) + R.c0) * rq) : 1.0;
                }
            for (auto it = dorder.rbegin(); it != dorder.rend(); ++it) {
                const int32_t q = *it;
                const int64_t to = kst[q] ? spr[q] : R.recv[q];
                if (kst[q]) R.karst.v[q] = 1;
                if (to >= 0) {
                    a[to] += a[q];
                    wq[to] += wq[q];
                    if (kst[q] && !kst[to]) R.karst.v[to] = 2;
                } else if (kst[q]) {
                    R.kout.v[q] = local_rain ? wq[q] * (cell_km2 / rq) : a[q] * cell_km2 * P_mm * runoff;
                }
                if (kst[q]) a[q] = wq[q] = 0.0;
            }
            amax = -INF;
            for (size_t q = 0; q < n; ++q) {
                if (!mk.v[q]) continue;
                R.Akm.v[q] = a[q] * cell_km2;
                amax = std::max(amax, R.Akm.v[q]);
                R.Racc.v[q] = local_rain ? wq[q] * (cell_km2 / rq) : R.Akm.v[q] * P_mm * runoff;
                if (local_rain) R.Q.v[q] = R.Racc.v[q] * 1000.0 / year_s;
            }
            R.max_acc = amax;
        }
        if (surf_on) {
            // 湖：窗口之后的洼地里，只有低于出口河槽床面的部分常年积水——出水口会被流出的水切出河槽，水位最低落到槽底；
            // 槽深按切河道同一套流量—水深关系（平岸，见 carve_channels）取出口的年均流量。比它浅的是季节漫水的滩，算「排不走」交给湿地。
            // 洼地本身按无落差填平量深（lake_tol_m 只挡浮点误差）
            const GridD hf0 = priority_fill(hh, mk, 0.0);
            const double tol = c.get("surface.lake_tol_m");
            const double dc = c.get("hydro.depth_c"), df = c.get("hydro.depth_f");
            const double ch_d = np_pow(c.get("hydro.bf_ratio_channel", 5.0), c.get("hydro.at_station_depth_f", 0.40));
            Mask dm(h, w, 0);
            for (size_t q = 0; q < n; ++q) dm.v[q] = (mk.v[q] && hf0.v[q] - hh.v[q] > tol) ? 1 : 0;
            GridI dlab;
            const int nd = label_components(dm, 8, dlab);
            std::vector<double> qout(static_cast<size_t>(nd) + 1, 0.0);
            for (size_t q = 0; q < n; ++q) {
                const int l = dlab.v[q];
                if (l <= 0) continue;
                const int64_t r = R.recv[q];
                if (r >= 0 && dlab.v[r] == l) continue;   // 还在本片里
                const double f = local_rain ? R.Q.v[q] : R.Racc.v[q] * 1000.0 / year_s;
                qout[l] = std::max(qout[l], f);
            }
            // 片里有石灰岩的是岩溶洼地：水从落水洞漏走、不积（年均；洪峰漏不完积成季节湖属季节水情），不算湖、也不算「排不走」
            // 片外沿上有石灰岩的，水面碰到它就从那里漏：水位最高到沿上最低的那格石灰岩（边缘型坡立谷，落水洞在谷底与灰岩墙的接触处）
            std::vector<uint8_t> dk(static_cast<size_t>(nd) + 1, 0);
            std::vector<double> krim(static_cast<size_t>(nd) + 1, INF);
            for (size_t q = 0; q < n; ++q) {
                const int l = dlab.v[q];
                if (l <= 0) continue;
                if (kst[q]) dk[l] = 1;
                const int i = static_cast<int>(q / w), j = static_cast<int>(q % w);
                for (const auto& o : N8) {
                    const int a = i + o[0], b = j + o[1];
                    if (a < 0 || b < 0 || a >= h || b >= w) continue;
                    const size_t r = static_cast<size_t>(a) * w + b;
                    if (mk.v[r] && kst[r] && dlab.v[r] != l) krim[l] = std::min(krim[l], hh.v[r]);
                }
            }
            Mask lm(h, w, 0);
            for (size_t q = 0; q < n; ++q) {
                const int l = dlab.v[q];
                if (l > 0 && !dk[l]) lm.v[q] = hf0.v[q] - hh.v[q] > dc * np_pow(qout[l], df) * ch_d && hh.v[q] < krim[l] - tol ? 1 : 0;
            }
            GridI lab;
            R.n_lakes = label_components(lm, 8, lab);
            for (size_t q = 0; q < n; ++q) {
                const bool kdep = dlab.v[q] > 0 && dk[dlab.v[q]];
                R.lake.v[q] = lm.v[q];
                R.pit.v[q] = (mk.v[q] && !lm.v[q] && !kdep) ? std::max(R.hf.v[q] - hh.v[q], 0.0) : 0.0;
                if (kdep && R.karst.v[q] != 2) R.karst.v[q] = 3;
            }
        }
        // 湖面：高程抬到填平面（窗口开着时湖底留着真实的高程，水位另由水账给）
        for (size_t q = 0; q < n; ++q) {
            if (R.lake.v[q]) {
                if (!surf_on) hh.v[q] = R.hf.v[q];
                R.lake_cells++;
            }
        }
        R.river = Grid<uint8_t>(h, w, 0);
        R.stream = Grid<uint8_t>(h, w, 0);
        // 行星层 has_river 是粗略潜力提示；各岛的河流按本地径流独立判定。
        // 年均流量门槛是规模代理，并不能证明枯水期常流；日水情另行计算。
        const double qmin = c.get("hydro.river_min_q_m3s");
        R.river_thr = qmin * year_s / std::max(1e-9, P_mm / 1000.0 * runoff) / 1e6;
        for (size_t q = 0; q < n; ++q) {
            if (!mk.v[q] || R.lake.v[q]) continue;
            const double flow = local_rain ? R.Q.v[q] : R.Racc.v[q] * 1000.0 / year_s;
            const bool per = flow >= qmin && R.Akm.v[q] >= stream_min;
            // 级别只用于描述与着色，宽深始终直接读取连续流量。
            R.river.v[q] = per ? (flow >= c.get("hydro.river_large_q_m3s", 4.8) ? 3 :
                (flow >= c.get("hydro.river_medium_q_m3s", 1.2) ? 2 : 1)) : 0;
            R.stream.v[q] = R.Akm.v[q] >= stream_min && !per;
        }
        if (k == 0) {
            // 集水盆地（原始数；排序与取前几个在前端）
            double total = 0;
            int64_t cells = 0;
            for (size_t q = 0; q < n; ++q) cells += mk.v[q];
            total = static_cast<double>(cells) * cell_km2;
            const double thr = std::max(c.get("hydro.basin_mouth_km2"), c.get("hydro.basin_mouth_frac") * total);
            R.basins.present = true;
            R.basins.total_km2 = total;
            R.basins.thr_km2 = thr;
            for (size_t q = 0; q < n; ++q)
                if (mk.v[q] && R.Akm.v[q] >= thr && R.recv[q] < 0)
                    R.basins.mouths.push_back({static_cast<double>(q / w + R.r0), static_cast<double>(q % w + R.c0), R.Akm.v[q]});
        }
        // 河道成形（B2：谷壁坡按河床那格露出的岩性的坍塌角；C2：谷底宽的岩性系数也按它，岛龄系数按本岛）
        const IslandRec& J = g.islands[k];
        GridD wall, flith;
        Grid<uint8_t> source_lith(h,w,3);
        if (!g.strat_top.v.empty()) {
            wall = GridD(h, w, 0.0);
            flith = GridD(h, w, 1.0);
            const std::vector<double> vl = c.list("hydro.valley_lith", {1.0, 1.6, 0.6, 1.3, 0.5});
            for (int i = 0; i < h; ++i)
                for (int j = 0; j < w; ++j)
                    if (mk(i, j)) {
                        const uint8_t li = lith_at(hh(i, j), g.strat_top(i + R.r0, j + R.c0), g.skel_top(i + R.r0, j + R.c0), J.strat);
                        source_lith(i,j)=li;
                        wall(i, j) = lt.talus_deg[li];
                        if (li >= 1 && li - 1 < static_cast<int>(vl.size())) flith(i, j) = vl[li - 1];
                    }
        }
        R.ch = carve_channels(hh, R.hr, mk, R.lake, R.recv, R.Akm, R.river, R.stream, P_mm, runoff, J.rim_j, J.keel_j, res_m, year_s, c, k == 0,
                              local_rain ? &R.Q : nullptr, wall.v.empty() ? nullptr : &wall, flith.v.empty() ? nullptr : &flith, J.age_j);
        if (c.get("hydro.reach_geometry_v1",0)>0) {
            GridD flow(h,w,0);
            for (size_t q=0;q<n;++q) flow.v[q]=R.Racc.v[q]*1000/year_s;
            R.reach=reach_geometry(hh,mk,R.lake,R.recv,flow,source_lith,R.ch,res_m,year_s,c);
            R.ch=carve_channels(hh,R.hr,mk,R.lake,R.recv,R.Akm,R.river,R.stream,P_mm,runoff,J.rim_j,J.keel_j,res_m,year_s,c,k==0,
                &flow,wall.v.empty()?nullptr:&wall,flith.v.empty()?nullptr:&flith,J.age_j,&R.reach);
        }
        R.cut = GridD(h, w, 0.0);
        R.h_final = GridD(h, w, NaN);
        for (size_t q = 0; q < n; ++q) {
            if (!mk.v[q]) continue;
            const double d = hh.v[q] - R.ch.h_new.v[q];
            R.cut.v[q] = std::isnan(d) ? 0.0 : d;
            R.h_final.v[q] = R.ch.h_new.v[q];
            R.river.v[q] = R.ch.lvl.v[q];
            if (R.ch.lvl.v[q] > 0) R.stream.v[q] = 0;
        }
    });

    // 写回群栅格
    g.filled = GridD(H, W, NaN);
    g.acc_km2 = GridD(H, W, 0.0);
    g.runoff_acc = GridD(H, W, 0.0);
    g.lake = Grid<uint8_t>(H, W, 0);
    g.river = Grid<uint8_t>(H, W, 0);
    g.stream = Grid<uint8_t>(H, W, 0);
    g.width_m = GridD(H, W, 0.0);
    g.depth_m = GridD(H, W, 0.0);
    g.bed_m = GridD(H, W, NaN);
    g.floor_w = GridD(H, W, 0.0);
    g.confine = Grid<uint8_t>(H, W, 0);
    g.chan_slope = GridD(H, W, NaN);
    g.loose = surf_on ? GridD(H, W, NaN) : GridD();
    g.slide_dep = surf_on ? GridD(H, W, 0.0) : GridD();
    g.karst = surf_on && c.get("surface.karst", 0.0) != 0.0 ? Grid<uint8_t>(H, W, 0) : Grid<uint8_t>();
    g.karst_out = g.karst.v.empty() ? GridD() : GridD(H, W, 0.0);
    if (c.get("hydro.reach_geometry_v1",0)>0) {
        g.sed_source=GridD(H,W,0);g.sed_flux=GridD(H,W,0);
        g.sed_deposit=GridD(H,W,0);g.sed_grain=GridD(H,W,0);
    }
    g.floodplain = Grid<uint8_t>(H, W, 0);
    g.cut_m = GridD(H, W, 0.0);
    g.recv_i = GridI(H, W, -1);
    g.recv_j = GridI(H, W, -1);
    g.route_h = GridD(H, W, NaN);
    GridD pit(H, W, 0.0);
    g.lines.clear();
    g.rivers.clear();
    g.n_falls = 0;
    g.max_cut = 0.0;
    g.river_thr = NaN;
    for (int k = 0; k < n_isl; ++k) {
        IslandHydro& R = res[k];
        if (!R.present) continue;
        for (int i = 0; i < R.h; ++i)
            for (int j = 0; j < R.w; ++j) {
                if (!R.mk(i, j)) continue;
                const int gi = i + R.r0, gj = j + R.c0;
                const size_t q = static_cast<size_t>(i) * R.w + j;
                const int64_t r = R.recv[q];
                if (r >= 0) {
                    g.recv_i(gi, gj) = static_cast<int32_t>(r / R.w + R.r0);
                    g.recv_j(gi, gj) = static_cast<int32_t>(r % R.w + R.c0);
                }
                g.route_h(gi, gj) = R.hr.v[q];
                pit(gi, gj) = R.pit.v[q];
                g.filled(gi, gj) = R.hf.v[q];
                g.acc_km2(gi, gj) = R.Akm.v[q];
                g.runoff_acc(gi, gj) = R.Racc.v[q];
                if (R.lake.v[q]) g.lake(gi, gj) = 1;
                g.cut_m(gi, gj) = R.cut.v[q];
                g.height(gi, gj) = R.h_final.v[q];
                if (!R.loose.v.empty()) g.loose(gi, gj) = std::max(0.0, R.loose.v[q] - R.cut.v[q]);   // 河槽切掉的先切松散层
                if (!R.slide.v.empty()) g.slide_dep(gi, gj) = std::min(R.slide.v[q], g.loose(gi, gj));
                if (!g.karst.v.empty() && !R.karst.v.empty()) g.karst(gi, gj) = R.karst.v[q];
                if (!g.karst_out.v.empty() && !R.kout.v.empty()) g.karst_out(gi, gj) = R.kout.v[q];
                g.river(gi, gj) = R.river.v[q];
                g.stream(gi, gj) = R.stream.v[q];
                g.width_m(gi, gj) = R.ch.width.v[q];
                g.depth_m(gi, gj) = R.ch.depth.v[q];
                if (!R.reach.source.v.empty()) {
                    g.sed_source(gi,gj)=R.reach.source.v[q];g.sed_flux(gi,gj)=R.reach.flux.v[q];
                    g.sed_deposit(gi,gj)=R.reach.deposit.v[q];g.sed_grain(gi,gj)=R.reach.grain.v[q];
                }
                if (!R.ch.bed.v.empty()) {
                    g.bed_m(gi, gj) = R.ch.bed.v[q];
                    g.floor_w(gi, gj) = R.ch.floor_w.v[q];
                    g.confine(gi, gj) = R.ch.confine.v[q];
                    g.chan_slope(gi, gj) = R.ch.slope.v[q];
                }
                if (R.ch.floodplain.v[q]) g.floodplain(gi, gj) = 1;
            }
        g.n_falls += R.ch.n_stream_falls + static_cast<int>(R.ch.rivers.size());
        if (R.ch.has_cut) g.max_cut = std::max(g.max_cut, R.ch.max_cut_m);
        for (const auto& L : R.ch.lines) {
            RiverLine rl;
            rl.island = k;
            for (const LinePt& p : L) rl.pts.push_back({p.r + R.r0, p.c + R.c0, p.w, p.lvl, p.acc});
            g.lines.push_back(std::move(rl));
        }
        if (k == 0) {
            g.rivers = R.ch.rivers;
            for (RiverRec& rv : g.rivers) {
                rv.mouth_r += R.r0;
                rv.mouth_c += R.c0;
            }
            g.basins = R.basins;
            g.river_thr = R.river_thr;
        }
        IslandRec& J = g.islands[k];
        J.hydro = true;
        J.n_lakes = R.n_lakes;
        J.lake_cells = R.lake_cells;
        J.max_flowacc = R.max_acc;
        J.has_perennial = false;
        J.has_stream = false;
        J.cap_ran = R.cap_ran;
        J.captures = R.captures;
        J.surf = R.surf;
        for (size_t q = 0; q < R.mk.size(); ++q)
            if (R.mk.v[q]) {
                J.has_perennial = J.has_perennial || R.river.v[q] > 0;
                J.has_stream = J.has_stream || R.stream.v[q] > 0;
            }
    }
    // 湖的水账（窗口开着时）：低于出口河槽床面只说明出口切不低它，来水够不够蓄住还要看年水账（lake_balance：水位从空涨到净来水为零处，
    // 湖面蒸发按同格潜在蒸散）。满溢的照旧；闭流的湖面只到年均水位，水位以上是干的湖滩（干区的盐沼）；没有来水的整片是干洼。
    // 闭流的平衡水面不到半格（栅格化按过半算）的不记成湖格：干谷里蒸发与来水相抵只剩一小片，100 m 的格表示不了
    if (surf_on && g.pet.size() == N) {
        const LakeSet ls = lake_balance(g);
        const double half_cell = 0.5 * cell_km2 * 1e6;
        for (const LakeRec& L : ls.lakes) {
            if (L.status == LAKE_FULL) continue;
            const bool sub = L.status == LAKE_DRY || L.area_m2 < half_cell;
            for (int32_t q : L.cells)
                if (sub || g.height.v[q] >= L.level_z) g.lake.v[q] = 0;
        }
        GridI lab;
        const int nl = label_components(g.lake, 8, lab);
        std::vector<int> owner(nl + 1, -1);
        for (int k = 0; k < n_isl; ++k) {
            g.islands[k].n_lakes = 0;
            g.islands[k].lake_cells = 0;
        }
        for (size_t q = 0; q < N; ++q) {
            const int l = lab.v[q], k = g.island_id.v[q];
            if (l <= 0 || k < 0) continue;
            g.islands[k].lake_cells++;
            if (owner[l] < 0) {
                owner[l] = k;
                g.islands[k].n_lakes++;
            }
        }
    }
    for (size_t k = 0; k < N; ++k)
        if (g.lake.v[k]) {
            g.river.v[k] = 0;
            g.stream.v[k] = 0;
        }
    // 台面校正：河道下切 / 河谷压低了主岛的一圈格子，主岛整体抬回（平移不改坡度、河床单调与湖面）
    {
        std::vector<double> hm;
        for (size_t k = 0; k < N; ++k)
            if (g.island_id.v[k] == 0) hm.push_back(g.height.v[k]);
        g.dz = inp.height_m - np_median(hm);
        const bool st = !g.strat_top.v.empty();
        for (size_t k = 0; k < N; ++k)
            if (g.island_id.v[k] == 0) {
                g.height.v[k] += g.dz;
                g.filled.v[k] += g.dz;
                if (!std::isnan(g.bed_m.v[k])) g.bed_m.v[k] += g.dz;
                if (st) {
                    g.strat_top.v[k] += g.dz;
                    g.skel_top.v[k] += g.dz;
                }
            }
    }
    // B2：按最终高程出露出的岩性（下切后的河床也算）
    compute_lith(g);
    const bool has_lith = !g.strat_top.v.empty();
    // C5：含水层（按岩性的基流比例、补给、顺流向累计、崖壁泉线）
    aquifer(g, c);

    // ---------- 地表分类 ----------
    GridD hl(H, W, NaN);
    for (size_t k = 0; k < N; ++k)
        if (land.v[k]) hl.v[k] = g.height.v[k];
    g.slope = slope_deg(hl, land, res_m);
    const GridD& slope = g.slope;
    const double T_sea = inp.temp_sea, lapse = inp.lapse_c_per_km;
    std::vector<double> T(N), expo(N, 0.0), soil(N), wet(N), near_water(N);
    const double sp = py_hypot(g.wind_u, g.wind_v);
    const double wux = sp < 1e-6 ? 0.0 : -g.wind_u / sp, wuy = sp < 1e-6 ? 0.0 : -g.wind_v / sp;
    std::vector<double> age_arr(N, 0.0);
    for (size_t k = 0; k < N; ++k)
        if (g.island_id.v[k] >= 0) age_arr[k] = g.islands[g.island_id.v[k]].age_j;
    const double szero = c.get("landcover.soil_slope_zero_deg"), wgain = c.get("landcover.aspect_wet_gain");
    const double serp_soil = c.get("landcover.serp_soil_mult", 1.0), serp_bare = c.get("landcover.serp_bare_slope_deg", 90.0);
    const int near_cells = c.geti("landcover.water_near_cells");
    Mask water(H, W, 0);
    for (size_t k = 0; k < N; ++k) water.v[k] = (g.river.v[k] > 0 || g.lake.v[k]) ? 1 : 0;
    const GridI dw = distance_bands(water, near_cells);
    // C1：河道不按整格记——河宽 ≥ river_water_min_cells 格的河道格在栅格上记成水（地表 = 河，不开田），其余河道格的地表是岸上的
    g.river_water = Grid<uint8_t>(H, W, 0);
    {
        const double wmin = c.get("hydro.river_water_min_cells", 1.0) * res_m;
        for (size_t k = 0; k < N; ++k) g.river_water.v[k] = (g.river.v[k] > 0 && g.width_m.v[k] >= wmin) ? 1 : 0;
    }
    for (int i = 0; i < H; ++i)
        for (int j = 0; j < W; ++j) {
            const size_t k = static_cast<size_t>(i) * W + j;
            T[k] = T_sea - lapse * (land.v[k] ? g.height.v[k] : 0.0) / 1000.0;
            if (sp >= 1e-6) {
                auto nb = [&](int di, int dj) {
                    const double self = hl.v[k];
                    const int a = i - di, b = j - dj;
                    if (a < 0 || b < 0 || a >= H || b >= W) return self;
                    const double v = hl(a, b);
                    return std::isnan(v) ? self : v;
                };
                const double gx = (nb(0, -1) - nb(0, 1)) / (2 * res_m);
                const double gy = (nb(-1, 0) - nb(1, 0)) / (2 * res_m);
                const double gn = np_hypot(gx, gy);
                const double dx = gn > 1e-9 ? gx / std::max(gn, 1e-9) : 0.0;
                const double dy = gn > 1e-9 ? gy / std::max(gn, 1e-9) : 0.0;
                const double ex = clip(dx * wux + dy * wuy, -1.0, 1.0);
                expo[k] = ex * clip(slope.v[k] / 15.0, 0.0, 1.0);
            }
            soil[k] = clip(0.35 + 0.5 * age_arr[k], 0, 1) * clip(1.0 - slope.v[k] / szero, 0.0, 1.0) *
                      (0.7 + 0.3 * clip(std::log1p(g.acc_km2.v[k]) / 4.0, 0, 1));
            if (has_lith && g.lith.v[k] == LI_SERP) soil[k] *= serp_soil;   // 蛇纹岩土贫有毒（B3 秃山）
            wet[k] = clip(g.rain.v[k] / 1500.0, 0.2, 2.0) * (1.0 + wgain * expo[k]);   // 湿度只由局地雨决定（关掉局地雨时 = P_mm）
            near_water[k] = std::sqrt(clip(1.0 - dw.v[k] / (near_cells + 1.0), 0.0, 1.0));
        }
    const double alpine = c.get("landcover.alpine_temp_c"), rock_t = c.get("landcover.rock_temp_c"), rock_s = c.get("landcover.rock_slope_deg");
    const double f_tmin = c.get("landcover.forest_temp_min_c"), f_wet = c.get("landcover.forest_wet_min"), f_soil = c.get("landcover.forest_soil_min");
    const double s_wet = c.get("landcover.shrub_wet_min");
    // 湿地（P4，L14）：坡缓、离崖缘远、汇来的水排不走（台面上的洼、平地），再乘局地雨——不拿年降水一刀切。
    // 指数 = 汇流（方窗内最大，平地上的水摊开）/ 格宽 × (雨 / wet_ref_mm)^wet_rain_exp × 离崖缘的斜坡 / tan(周围最陡的坡) × (1 + 洼的加成)，
    // ≥ wet_index_min 且周围最陡的坡（wet_flat_cells 格方窗）< wet_slope_max_deg 为湿地：成片的平地，不是一条条沟底
    const double w_smax = c.get("landcover.wet_slope_max_deg"), w_sfloor = c.get("landcover.wet_slope_floor_deg");
    const double w_e0 = c.get("landcover.wet_edge_near_km"), w_e1 = c.get("landcover.wet_edge_far_km"), w_ref = c.get("landcover.wet_ref_mm");
    const double w_pg = c.get("landcover.wet_pit_gain"), w_pref = c.get("landcover.wet_pit_ref_m"), w_imin = c.get("landcover.wet_index_min");
    const double w_rexp = c.get("landcover.wet_rain_exp");
    std::vector<double> wet_idx(N, 0.0);
    GridD snb, slo;
    window_extrema(slope, c.geti("landcover.wet_flat_cells"), land, snb, slo);
    {
        Mask notland(H, W, 0);
        for (size_t k = 0; k < N; ++k) notland.v[k] = land.v[k] ? 0 : 1;
        const GridI eb = distance_bands(notland, static_cast<int>(std::ceil(w_e1 / res_km)));
        GridD ahi, alo;
        window_extrema(g.acc_km2, c.geti("landcover.wet_spread_cells"), land, ahi, alo);
        for (size_t k = 0; k < N; ++k) {
            if (!land.v[k]) continue;
            const double edge = clip((static_cast<double>(eb.v[k]) * res_km - w_e0) / (w_e1 - w_e0), 0.0, 1.0);
            const double tanb = std::tan(std::max(snb.v[k], w_sfloor) * (PI / 180.0));
            wet_idx[k] = ahi.v[k] * 1e6 / res_m * np_pow(g.rain.v[k] / w_ref, w_rexp) * edge / tanb * (1.0 + w_pg * clip(pit.v[k] / w_pref, 0.0, 1.0));
        }
    }
    g.landcover = Grid<uint8_t>(H, W, LC_VOID);
    std::vector<uint8_t> wetland(N, 0);
    for (size_t k = 0; k < N; ++k) {
        if (!land.v[k]) continue;
        uint8_t cv = LC_GRASS;
        if (T[k] < alpine) cv = LC_ALPINE;
        if (T[k] < rock_t) cv = LC_ROCK;
        if (slope.v[k] >= rock_s) cv = LC_ROCK;
        const bool warm = T[k] >= f_tmin && slope.v[k] < rock_s;
        const bool forest = warm && wet[k] >= f_wet && soil[k] >= f_soil;
        const bool shrub = T[k] >= alpine && slope.v[k] < rock_s && !forest && wet[k] >= s_wet && soil[k] >= 0.5 * f_soil;
        if (shrub) cv = LC_SHRUB;
        if (forest) cv = LC_FOREST;
        // 蛇纹岩秃山（B3）：草木长不好——不成林、不成灌丛，陡处裸露
        if (has_lith && g.lith.v[k] == LI_SERP) {
            if (cv == LC_FOREST || cv == LC_SHRUB) cv = LC_GRASS;
            if (slope.v[k] >= serp_bare) cv = LC_ROCK;
        }
        wetland[k] = (snb.v[k] < w_smax && wet_idx[k] >= w_imin) ? 1 : 0;
        if (wetland[k]) cv = LC_WET;
        if (g.cliff.v[k]) cv = LC_CLIFF;
        g.landcover.v[k] = cv;
    }
    // ---------- 可耕地：适宜度分位 ----------
    std::vector<double> suit(N, -1.0);
    {
        Rng ra = entity_rng(inp.seed, ISLAND_STREAM, "island:" + std::to_string(inp.node) + ":arable");
        FractalNoise fn(ra, Xk[0], Yk[H - 1], Xk[W - 1], Yk[0], c.get("landcover.arable_patch_km"), 3, 0.5);
        const double pamp = c.get("landcover.arable_patch_amp"), smax = c.get("landcover.arable_slope_max_deg"), tmin = c.get("landcover.arable_temp_min_c");
        for (int i = 0; i < H; ++i)
            for (int j = 0; j < W; ++j) {
                const size_t k = static_cast<size_t>(i) * W + j;
                const double patch = 1.0 + pamp * fn.sample(Xk[j], Yk[i]);
                const double s = patch * (0.02 + np_pow(clip(1.0 - slope.v[k] / smax, 0.0, 1.0), 1.5) * (0.1 + 0.9 * clip((T[k] - tmin) / 8.0, 0.0, 1.0)) *
                                                     (0.4 + 0.6 * soil[k]) * (0.8 + 0.2 * near_water[k]) * clip(wet[k] / 0.6, 0.2, 1.2));
                if (land.v[k] && !g.cliff.v[k] && !g.lake.v[k] && !g.river_water.v[k] && !wetland[k]) suit[k] = s;
            }
    }
    int64_t n_land = 0;
    for (uint8_t x : land.v) n_land += x;
    const int64_t n_arable = static_cast<int64_t>(std::nearbyint(inp.arable_frac * static_cast<double>(n_land)));
    g.arable = Grid<uint8_t>(H, W, 0);
    if (n_arable > 0) {
        std::vector<int32_t> idx(N);
        for (size_t k = 0; k < N; ++k) idx[k] = static_cast<int32_t>(k);
        const size_t take = std::min<size_t>(static_cast<size_t>(n_arable), N);
        auto cmp = [&](int32_t a, int32_t b) { return suit[a] > suit[b] || (suit[a] == suit[b] && a < b); };
        std::nth_element(idx.begin(), idx.begin() + (take - 1), idx.end(), cmp);
        const double terr = c.get("landcover.terrace_slope_deg");
        // nth_element 之后前 take 个就是降序的前 take 名（集合相同，次序无关）
        for (size_t q = 0; q < take; ++q) {
            const int32_t k = idx[q];
            if (suit[k] > 0) g.arable.v[k] = slope.v[k] >= terr ? 2 : 1;
        }
    }
    // P5：上面按行星层额度取的是「上等地」（资源层照旧避开它）；宜垦另记，已垦在聚落层定（farmland.cpp）
    cultivable_land(g, c, suit, T, soil, wet, near_water);
    for (size_t k = 0; k < N; ++k) {
        if (g.arable.v[k] == 1) g.landcover.v[k] = LC_ARABLE;
        if (g.arable.v[k] == 2) g.landcover.v[k] = LC_TERRACE;
        if (g.river_water.v[k]) g.landcover.v[k] = LC_RIVER;
        if (g.lake.v[k]) g.landcover.v[k] = LC_LAKE;
    }
    // 出图 / 下游用的最终形：河宽 / 水深只留陆地，漫滩去掉河湖，下切量不为负
    for (size_t k = 0; k < N; ++k) {
        if (!land.v[k]) {
            g.width_m.v[k] = 0;
            g.depth_m.v[k] = 0;
            g.cut_m.v[k] = 0;
        } else {
            g.cut_m.v[k] = std::max(g.cut_m.v[k], 0.0);
        }
        g.floodplain.v[k] = (g.floodplain.v[k] && land.v[k] && g.river.v[k] == 0 && g.stream.v[k] == 0 && !g.lake.v[k]) ? 1 : 0;
    }
    g.has_hydro = true;
    g.sec_hydro = now_s() - t0;
}

}  // namespace skyisle::island
