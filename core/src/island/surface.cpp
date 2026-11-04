// 近期地表过程窗口（surface.hpp 的说明；参数与出处 docs/PLAN-SURFACE.md，Zhouzhu 复核稿 8.4）。
#include "skyisle/island/surface.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "skyisle/flow.hpp"
#include "skyisle/island/lakes.hpp"

namespace skyisle::island {

namespace {

using LithArr = std::array<double, LI_COUNT>;

// [island.surface] 的各岩性列表按 石灰岩 / 泥灰岩 / 辉长岩 / 蛇纹岩 / 浮石 给（同 [island.strat]）
LithArr lith_list(const Config& c, const char* key) {
    LithArr a{};
    const std::vector<double>& v = c.list(key);
    for (size_t i = 0; i < v.size() && i + 1 < LI_COUNT; ++i) a[i + 1] = v[i];
    return a;
}

struct Par {
    double window = 0, dt = 0;
    double m = 0.5;                      // E = K (Q / r̄)^m S：K 按本岛平均径流 r̄ 下的面积式给（1/年），岛内只随径流的相对差变
    LithArr kr{}, ff{}, cdf{};           // 基岩可蚀性（= k_ref × (σ_ref / σ_T)²，Sklar & Dietrich 2001）、冲泻质比例、风化的化学亏损
    double ks = 0, hstar = 1, dep_g = 1, phi = 0.3, te = 0.05;   // 沉积 D = G·r̄·Qs/Q；细颗粒入湖截留率 1 − te/√τ（Vörösmarty 2003 的 Brune 近似）
    double p0 = 0, h0 = 0.5;             // 土层生成：基岩降低 P0·exp(−H/h0)
    double dc = 0, sc = 1.25, hc = 0.5, smax = 0.9;   // 蠕移：D·(1 − exp(−H/hc))·S / (1 − (S/Sc)²)，S/Sc 封顶 smax
    double lime_c = 0, lime_res = 0, rho_rock = 2700;  // 石灰岩：径流里溶解的碳酸盐（kg/m³）、不溶残余
    double lake_tol = 1e-3, route_eps = 1e-6;
    // 崩塌（HyLands）：内聚力（kPa）、内摩擦角（度）、复发时间（年，0 = 不算）、单次滑体面积上限（m²，数值保护）、
    // 滑程 log10(H/L) = a − b·log10(V)（Scheidegger 1973）、坝的 DBI 不稳定阈与溃口深 / 坝高
    double slide_c = 15, slide_phi = 38, t_ls = 0, slide_max_m2 = 2e6, sch_a = 0.624, sch_b = 0.157, dbi_unstable = 3.08, breach_frac = 0.5;
    int iters = 4;
    double gs_tol_m = 1e-3;
    // 岩溶：露出石灰岩的格地表水按年均全部漏下（落水洞吞吐量远大于年均流量），沿地表流向在下游第一处非石灰岩出泉；
    // 落水处的床沙按 karst_pass 进溶洞、到泉口出来，其余沉在落水处；细颗粒随水走
    bool karst = false;
    double karst_pass = 0.5;
};

Par read_par(const Config& c) {
    Par p;
    p.window = c.get("surface.window_yr");
    p.dt = c.get("surface.dt_yr");
    p.m = c.get("surface.spl_m");
    const double kref = c.get("surface.k_ref"), sref = c.get("surface.tensile_ref_mpa");
    const LithArr ts = lith_list(c, "surface.tensile_mpa");
    for (int li = 1; li < LI_COUNT; ++li) p.kr[li] = ts[li] > 0.0 ? kref * (sref / ts[li]) * (sref / ts[li]) : 0.0;
    p.kr[LI_PUMICE] = 0.0;   // 浮石骨架的物性属 X2，窗口里不动它
    p.ff = lith_list(c, "surface.fines");
    p.cdf = lith_list(c, "surface.weather_cdf");
    p.ks = c.get("surface.k_sed_ratio") * kref;
    p.hstar = c.get("surface.h_star_m");
    p.dep_g = c.get("surface.deposit_g");
    p.te = c.get("surface.trap_coef");
    p.phi = c.get("surface.porosity");
    p.p0 = c.get("surface.soil_p0_m_yr");
    p.h0 = c.get("surface.soil_h0_m");
    p.dc = c.get("surface.creep_d_m2_yr");
    p.sc = c.get("surface.creep_sc");
    p.hc = c.get("surface.creep_h_m");
    p.smax = c.get("surface.creep_smax");
    p.lime_c = c.get("surface.lime_c_kg_m3");
    p.lime_res = c.get("surface.lime_residue");
    p.rho_rock = c.get("surface.rho_rock");
    p.lake_tol = c.get("surface.lake_tol_m");
    p.route_eps = c.get("surface.route_eps_m");
    p.slide_c = c.get("surface.slide_cohesion_kpa");
    p.slide_phi = c.get("surface.slide_friction_deg");
    p.t_ls = c.get("surface.slide_return_yr");
    p.slide_max_m2 = c.get("surface.slide_max_km2") * 1e6;
    p.sch_a = c.get("surface.runout_a");
    p.sch_b = c.get("surface.runout_b");
    p.dbi_unstable = c.get("surface.dbi_unstable");
    p.breach_frac = c.get("surface.breach_frac");
    p.iters = c.geti("surface.gs_iters");
    p.gs_tol_m = c.get("surface.gs_tol_m");
    p.karst = c.get("surface.karst", 0.0) != 0.0;
    p.karst_pass = c.get("surface.karst_bed_pass", 0.5);
    return p;
}

}  // namespace

SurfaceOut surface_window(Rng& rng, const SurfaceIn& in, const Config& c) {
    const GridD& h0 = *in.h;
    const Mask& mk = *in.mk;
    const int H = h0.H, W = h0.W;
    const size_t N = h0.size();
    const double res = in.res_m, Ac = res * res;
    const Par P = read_par(c);
    const double ip = 1.0 / (1.0 - P.phi);
    const bool strat = in.rec && in.rec->on && in.top && in.skel && !in.top->v.empty();
    SurfaceOut out;
    if(c.get("watershed.enabled",0.0)!=0) out.fluvial_cut=GridD(H,W,0.0);
    SurfaceLedger& L = out.led;
    L.on = true;
    L.window_yr = P.window;

    // 状态：基岩面 R、松散层厚 S（体积厚）；掩膜外 NaN / 0
    GridD R(H, W, NaN), S(H, W, 0.0);
    std::vector<double> rw(N, 0.0);
    for (size_t k = 0; k < N; ++k) {
        if (!mk.v[k]) continue;
        S.v[k] = in.loose0 && !in.loose0->v.empty() ? std::max(0.0, in.loose0->v[k]) : 0.0;
        R.v[k] = h0.v[k] - S.v[k];
        rw[k] = std::max(0.0, in.runoff_mm->v[k]) / 1000.0;   // m/年

    }
    // 本岛平均径流深 r̄（m/年）：可蚀性按它标、沉降速度 V = G·r̄
    double rsum = 0.0;
    int64_t rcnt = 0;
    for (size_t k = 0; k < N; ++k)
        if (mk.v[k]) {
            rsum += rw[k];
            ++rcnt;
        }
    const double rbar = std::max(1e-6, rcnt ? rsum / static_cast<double>(rcnt) : 0.0);
    const double vs = P.dep_g * rbar;
    auto lith = [&](size_t k) -> uint8_t {
        return strat ? lith_at(R.v[k], in.top->v[k], in.skel->v[k], *in.rec) : static_cast<uint8_t>(LI_GABBRO);
    };

    if (!(P.window > 0.0) || !(P.dt > 0.0) || !std::isfinite(P.window) || !std::isfinite(P.dt)
        || P.window / P.dt >= std::numeric_limits<int>::max())
        throw std::invalid_argument("surface: invalid window or step duration");
    const int steps = std::max(1, static_cast<int>(std::ceil(P.window / P.dt - 1e-9)));
    const double nominal_dt = P.window / steps;
    // A rejected trial can halve its interval eight times. Integer ticks keep the
    // requested window exact, including when the last interval was subdivided.
    constexpr int ticks_per_step = 256;
    int ticks_left = ticks_per_step, trial_ticks = ticks_per_step;
    if (P.iters < 2 || !std::isfinite(P.gs_tol_m) || P.gs_tol_m <= 0.0)
        throw std::invalid_argument("surface: need at least two iterations and a positive finite tolerance");

    GridD z(H, W, NaN);
    std::vector<int64_t> recv(N), rpos(N);
    std::vector<double> dist(N), Q(N), zn(N), Rn(N), Sn(N), qin(N), qin_prev(N, 0.0), qo(N), zprev(N);
    std::vector<int32_t> dbeg(N + 1), dpos(N), dlist;   // 落水格的送沙格（按格号分段）
    std::vector<uint8_t> lake(N), kst(N, 0);
    std::vector<int64_t> spr(N, -1), dst(N, -1);
    std::vector<double> fx(N), fy(N), outv(N);
    std::vector<int32_t> mark(N, 0);   // 崩塌找滑体时的访问标记（按崩塌序号）
    int32_t nfail = 0;
    GridD slide_dep(H, W, 0.0);        // 崩塌堆积的厚度（m，扣掉溃口冲走的）
    for (size_t k = 0; k < N; ++k) z.v[k] = mk.v[k] ? R.v[k] + S.v[k] : NaN;
    // 崩塌的几何（步内与初值修正共用；z 随削随改）：坡脚 k 的最高邻格 hn、坡高 Hs、Culmann 临界坡高 Hc；
    // 滑面过坡脚、倾角 (β + φ)/2，从 hn 起往上坡把高出滑面的格削到滑面（先削松散层再削基岩）
    const double phi_r = P.slide_phi * (PI / 180.0), tphi = std::tan(phi_r);
    const double c4 = 4.0 * P.slide_c * 1000.0 / (P.rho_rock * 9.81);
    auto highest = [&](size_t k, size_t& hn, double& d) {
        const int i = static_cast<int>(k / W), j = static_cast<int>(k % W);
        double best = -INF;
        for (const auto& o : N8) {
            const int a = i + o[0], b = j + o[1];
            if (a < 0 || b < 0 || a >= H || b >= W) continue;
            const size_t q = static_cast<size_t>(a) * W + b;
            if (mk.v[q] && z.v[q] > best) {
                best = z.v[q];
                hn = q;
                d = res * ((o[0] && o[1]) ? SQRT2 : 1.0);
            }
        }
        return best;
    };
    // 坡脚 k 的崩塌指标 Hs / Hc（坡角不过 φ 的为 0）
    auto culmann = [&](size_t k, size_t& hn, double& d) {
        const double hs = highest(k, hn, d) - z.v[k];
        if (hs <= 0.0 || hs / d <= tphi) return 0.0;
        const double beta = std::atan(hs / d);
        return hs / (c4 * std::sin(beta) * std::cos(phi_r) / (1.0 - std::cos(beta - phi_r)));
    };
    struct Body {
        size_t n = 0;
        double vb = 0, vsol = 0, vrock = 0, ztop = -INF;
    };
    auto cut_body = [&](size_t k, size_t hn, double d0) {
        Body b;
        const double beta = std::atan((z.v[hn] - z.v[k]) / d0), tt = std::tan(0.5 * (beta + phi_r));
        const double ki = static_cast<double>(k / W), kj = static_cast<double>(k % W);
        auto dtoe = [&](size_t q) { return res * std::hypot(static_cast<double>(q / W) - ki, static_cast<double>(q % W) - kj); };
        const int32_t fid = ++nfail;
        std::vector<size_t> body, st(1, hn);
        mark[hn] = fid;
        while (!st.empty() && static_cast<double>(body.size()) * Ac < P.slide_max_m2) {
            const size_t q = st.back();
            st.pop_back();
            if (z.v[q] <= z.v[k] + tt * dtoe(q)) continue;
            body.push_back(q);
            const int i = static_cast<int>(q / W), j = static_cast<int>(q % W);
            for (const auto& o : N8) {
                const int a = i + o[0], c2 = j + o[1];
                if (a < 0 || c2 < 0 || a >= H || c2 >= W) continue;
                const size_t p = static_cast<size_t>(a) * W + c2;
                if (mk.v[p] && mark[p] != fid && z.v[p] >= z.v[q]) {
                    mark[p] = fid;
                    st.push_back(p);
                }
            }
        }
        for (size_t q : body) {
            const double cut = z.v[q] - (z.v[k] + tt * dtoe(q));
            const double ls = std::min(cut, S.v[q]), lr = cut - ls;
            b.ztop = std::max(b.ztop, z.v[q]);
            S.v[q] -= ls;
            R.v[q] -= lr;
            z.v[q] = R.v[q] + S.v[q];
            b.vb += (ls + lr * ip) * Ac;
            b.vsol += (ls / ip + lr) * Ac;
            b.vrock += lr * Ac;
        }
        b.n = body.size();
        return b;
    };
    // 窗口初值的第二条修正：旧链把侵蚀后的地面整体拉伸到目标起伏，留下地球岩体撑不住的陡坡（Hs ≥ Hc，Culmann 必崩）。
    // 这些按长期剥蚀视为早已崩掉、运走——削到滑面、不堆积，量另记（不进窗口的守恒式）；Hs < Hc 的留给窗口按概率崩
    if (P.t_ls > 0.0) {
        for (int pass = 0; pass < 200; ++pass) {
            int nf = 0;
            for (size_t k = 0; k < N; ++k) {
                if (!mk.v[k]) continue;
                size_t hn = k;
                double d = res;
                if (culmann(k, hn, d) < 1.0) continue;
                const Body b = cut_body(k, hn, d);
                L.init_cut += b.vsol;
                L.init_cut_cells += static_cast<int64_t>(b.n);
                nf += b.n > 0;
            }
            if (!nf) break;
        }
    }
    for (size_t k = 0; k < N; ++k)
        if (mk.v[k]) L.store0 += S.v[k] * Ac / ip;
    for (int step = 0; step < steps;) {
        const double dt = nominal_dt * trial_ticks / ticks_per_step;
        for (size_t k = 0; k < N; ++k) z.v[k] = mk.v[k] ? R.v[k] + S.v[k] : NaN;
        // 流向：优先泛洪的填平面只给连通（极小坡降过洼地），不写回地面
        const GridD hf = priority_fill(z, mk, P.route_eps);
        const FlowDir fd = d8(hf, mk, res);
        for (int i = 0; i < H; ++i)
            for (int j = 0; j < W; ++j) {
                const size_t k = static_cast<size_t>(i) * W + j;
                const int ri = fd.ri[k], rj = fd.rj[k];
                recv[k] = ri >= 0 ? static_cast<int64_t>(ri) * W + rj : ((mk.v[k] && fd.to_void[k]) ? -2 : -1);
                rpos[k] = recv[k] >= 0 ? recv[k] : -1;
                dist[k] = res * ((ri >= 0 && ri != i && rj != j) ? SQRT2 : 1.0);
            }
        const std::vector<int32_t> order = downstream_first(rpos, mk);   // 先下游后上游
        for (size_t k = 0; k < N; ++k) kst[k] = P.karst && mk.v[k] && lith(k) == LI_LIME;
        const auto spr = karst_routes(recv, order, kst);
        const auto water = route_annual_water(z, mk, *in.runoff_mm, *in.rain_mm, *in.pet_mm,
                                              Ac, P.lake_tol, recv, spr, order);
        Q = water.flow;
        const auto& lab = water.basin_at;
        const auto& basins = water.basins.lakes;
        const size_t nl = basins.size();
        std::vector<double> cap(nl, 0.0), trap(nl, 0.0);
        std::vector<std::vector<int32_t>> cells(nl);
        for (size_t k = 0; k < N; ++k) {
            const int id = lab[k];
            lake[k] = id >= 0 && z.v[k] < basins[id].level_z;
            dst[k] = kst[k] ? spr[k] : recv[k];
            if (!lake[k]) continue;
            const LakeRec& basin = basins[id];
            dst[k] = basin.status == LAKE_FULL ? recv[water.outlet[id]] : -1;
            cap[id] += (basin.level_z - z.v[k]) * Ac;
            cells[id].push_back(static_cast<int32_t>(k));
        }
        // Incoming bed load is collected once per wet cell; there is no
        // downstream export from a closed lake during this interval.
        std::fill(dbeg.begin(), dbeg.end(), 0);
        auto feeds_sink = [&](size_t k) { return mk.v[k] && dst[k] >= 0 && kst[dst[k]]; };
        for (size_t k = 0; k < N; ++k)
            if (feeds_sink(k)) ++dbeg[dst[k] + 1];
        for (size_t k = 0; k < N; ++k) dbeg[k + 1] += dbeg[k];
        dlist.resize(dbeg[N]);
        std::copy(dbeg.begin(), dbeg.end() - 1, dpos.begin());
        for (size_t k = 0; k < N; ++k)
            if (feeds_sink(k)) dlist[dpos[dst[k]]++] = static_cast<int32_t>(k);

        // 河流侵蚀—沉积（SPACE 类）：下游先隐式解高程（上游来沙用上一遍的），上游先按实际变化重算来沙
        // 收敛看高程：两遍之间没有一格变得比 gs_tol_m 多就停（按来沙总量加权的相对变化会被干流主导，支沟没收敛就停了）
        // 一格的隐式更新：下游的侵蚀基准 zr、上游来沙 qi → 新的基岩 rk 与松散层 sk
        auto cell = [&](size_t k, double zr, double qi, double& rk, double& sk) {
            const uint8_t li = lith(k);
            const double Qk = std::max(Q[k], 1e-9);
            const double qe = np_pow(Qk / rbar, P.m) / dist[k];
            const double al = std::exp(-S.v[k] / P.hstar);
            const double ar = P.kr[li] * qe * al, as = P.ks * qe * (1.0 - al);
            const double cc = vs / Qk, G = cc * Ac, fr = 1.0 - P.ff[li];
            const double coef = 1.0 + dt * ar + dt * ip * (as - (as + fr * ar) * G / (1.0 + G));
            const double zk = z.v[k];
            const double s = ((zk - zr) + dt * cc * qi * ip / (1.0 + G)) / std::max(coef, 1e-3);
            rk = R.v[k];
            if (s <= 0.0) {
                sk = S.v[k] + dt * cc * qi / (1.0 + G) * ip;   // 不冲，只沉
            } else {
                const double o = (qi + Ac * (as + fr * ar) * s) / (1.0 + G);
                rk = R.v[k] - dt * ar * s;
                sk = S.v[k] + dt * (cc * o - as * s) * ip;
                if (sk < 0.0) {
                    // 本步覆盖因子由步初厚度给定。在 S_new=0 处解基岩，
                    // 与有覆盖解连续；裸岩速率从下一步开始生效。
                    if (R.v[k] > zr) {
                        rk = R.v[k] - dt * ar * (R.v[k] - zr) / (1.0 + dt * ar);
                        sk = 0.0;
                    } else {
                        rk = R.v[k];
                        sk = clip(zr - R.v[k], 0.0, S.v[k]);
                    }
                }
            }
        };
        double dzmax = 0.0;
        std::copy(z.v.begin(), z.v.end(), zprev.begin());
        for (int it = 0; it < P.iters; ++it) {
            for (int32_t k : order) {
                const int64_t r = recv[k];
                if (lake[k] || r == -1) {
                    zn[k] = z.v[k];
                    Rn[k] = R.v[k];
                    Sn[k] = S.v[k];
                    continue;
                }
                if (kst[k]) {   // 岩溶落水格：没有地表流、不冲；来沙按 1 − karst_pass 沉在这里，其余进溶洞；
                                // 沉的最多把这格填到送沙格（冲完之后）最低的那格那么高，再多的随洪水漫过落水口、顺干谷或溶洞到泉口——
                                // 按这一步开始时的高度封顶不够：送沙格同一步里还在被冲低，落水格就高过它、把它围成坑（落水格不冲，坑一步步加深）。
                                // 沉得越高、送沙格的坡越缓、送来的越少、自己冲得越浅：与送沙格一起解（两个条件都单调，二分；按上一遍的来沙一遍遍地算会来回拉锯）
                    Rn[k] = R.v[k];
                    const double a = dt * (1.0 - P.karst_pass) / Ac * ip;
                    auto ok = [&](double x) {   // 这格垫高 x：沉下的够不够 x、送沙格冲完之后是不是都不低于这格
                        double sum = 0.0, dmin = INF;
                        for (int32_t q = dbeg[k]; q < dbeg[k + 1]; ++q) {
                            const size_t d = static_cast<size_t>(dlist[q]);
                            if (lake[d]) {
                                sum += qo[d];
                                dmin = std::min(dmin, basins[lab[d]].level_z);
                                continue;
                            }
                            double rd, sd;
                            cell(d, R.v[k] + (S.v[k] + x), qin_prev[d], rd, sd);
                            sum += std::max(0.0, qin_prev[d] + Ac * ((S.v[d] - sd) / ip + (1.0 - P.ff[lith(d)]) * (R.v[d] - rd)) / dt);
                            dmin = std::min(dmin, rd + sd);
                        }
                        return x <= a * sum && R.v[k] + (S.v[k] + x) <= dmin;
                    };
                    double lo = 0.0, hi = 0.0;
                    if (dbeg[k + 1] > dbeg[k]) {
                        hi = 1.0;
                        while (ok(hi) && hi < 1e4) hi *= 2.0;   // 先找一个不成立的上界（沉积有限，几步就到）
                        if (ok(hi)) lo = hi;
                        else
                            for (int b = 0; b < 40; ++b) {
                                const double x = 0.5 * (lo + hi);
                                (ok(x) ? lo : hi) = x;
                            }
                    }
                    Sn[k] = S.v[k] + lo;   // x = 0 也不成立（送沙格本来就低于它）时 lo 停在 0：不沉
                    zn[k] = Rn[k] + Sn[k];
                    continue;
                }
                // 下游是洼地时，侵蚀基准是水面（按溢口）；出岛的按岸缘
                const double zr = r == -2 ? in.rim : (lake[r] ? basins[lab[r]].level_z : zn[r]);
                double rk, sk;
                cell(k, zr, qin_prev[k], rk, sk);
                Rn[k] = rk;
                Sn[k] = sk;
                zn[k] = rk + sk;
            }
            std::fill(qin.begin(), qin.end(), 0.0);
            std::fill(trap.begin(), trap.end(), 0.0);
            for (auto it = order.rbegin(); it != order.rend(); ++it) {
                const int32_t k = *it;
                double o;
                if (lake[k]) {
                    const int l = lab[k];
                    const double room = std::max(0.0, cap[l] / ip - trap[l]);
                    const double t = basins[l].status == LAKE_CLOSED ? qin[k] * dt
                                                                     : std::min(qin[k] * dt, room);
                    trap[l] += t;
                    o = qin[k] - t / dt;
                } else if (recv[k] == -1) {
                    Sn[k] = S.v[k] + qin[k] * dt / Ac * ip;   // 无去处（不该有）：全沉在本格
                    zn[k] = Rn[k] + Sn[k];
                    o = 0.0;
                } else {
                    o = qin[k] + Ac * ((S.v[k] - Sn[k]) / ip + (1.0 - P.ff[lith(k)]) * (R.v[k] - Rn[k])) / dt;
                    if (o < 0.0) {
                        Sn[k] += o * dt / Ac * ip;   // 来沙不够这么沉：少沉
                        zn[k] = Rn[k] + Sn[k];
                        o = 0.0;
                    }
                }
                qo[k] = o;
                if (dst[k] >= 0) qin[dst[k]] += o;   // 岩溶落水格的出沙走溶洞到泉口
            }
            dzmax = 0.0;
            for (size_t k = 0; k < N; ++k)
                if (mk.v[k]) {
                    const double dz = std::fabs(zn[k] - zprev[k]);
                    dzmax = std::max(dzmax, std::isfinite(dz) ? dz : INF);
                }
            std::copy(zn.begin(), zn.end(), zprev.begin());
            std::swap(qin, qin_prev);   // 下一遍（与下一步的头一遍）用这一遍的来沙
            ++L.gs_passes;
            if (it > 0 && dzmax < P.gs_tol_m) break;   // 头一遍的变化是这一步的高程变化，不是迭代差
        }
        if (!(dzmax < P.gs_tol_m)) {
            if (trial_ticks == 1)
                throw std::runtime_error("surface: sediment solve failed at minimum step (years="
                                         + std::to_string(dt) + ", residual m=" + std::to_string(dzmax) + ")");
            ++L.gs_retries;
            trial_ticks /= 2;
            std::fill(qin_prev.begin(), qin_prev.end(), 0.0);
            std::fill(qo.begin(), qo.end(), 0.0);
            continue;
        }
        ++L.steps;
        L.min_dt_yr = L.steps == 1 ? dt : std::min(L.min_dt_yr, dt);
        L.max_gs_dz_m = std::max(L.max_gs_dz_m, dzmax);
        // 冲泻质（细颗粒）不与床面交换，随水走：进洼地按截留率 1 − te/√τ 沉下（τ = 满库水量 / 年来水，闭流的全沉），余量出岛
        std::fill(qin.begin(), qin.end(), 0.0);
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            const int32_t k = *it;
            double f = qin[k];
            if (!lake[k] && recv[k] != -1) f += P.ff[lith(k)] * (R.v[k] - Rn[k]) * Ac / dt;
            if (lake[k] && f > 0.0) {
                const int l = lab[k];
                const LakeRec& basin = basins[l];
                const double inflow = basin.q_catch + basin.q_up + basin.q_shore + basin.p_lake;
                const double tau = inflow > 0.0 ? basin.volume_m3 / inflow : INF;
                const double te = std::max(0.0, 1.0 - P.te / std::sqrt(tau));
                const double room = std::max(0.0, cap[l] / ip - trap[l]);
                const double t = basin.status == LAKE_CLOSED ? f * dt : std::min(f * te * dt, room);
                trap[l] += t;
                f -= t / dt;
            }
            if (dst[k] >= 0) qin[dst[k]] += f;
            else if (dst[k] == -2) L.fines_out += f * dt;
            else if (!lake[k]) Sn[k] += f * dt / Ac * ip;   // 无去处（不该有）：全沉在本格
        }
        for (size_t k = 0; k < N; ++k) {
            if (!mk.v[k]) continue;
            if (!lake[k]) {
                L.rock_fluvial += (R.v[k] - Rn[k]) * Ac;
                if(!out.fluvial_cut.v.empty()) out.fluvial_cut.v[k]+=R.v[k]-Rn[k];
            }
            if (dst[k] == -2) L.bed_out += qo[k] * dt;
            R.v[k] = Rn[k];
            S.v[k] = Sn[k];
        }
        // 入洼地的床沙：在本片里从低处往上淤平（不过各格的填平面）
        for (size_t l = 0; l < nl; ++l) {
            if (trap[l] <= 0.0) continue;
            L.lake_trap += trap[l];
            std::vector<int32_t>& cs = cells[l];
            std::sort(cs.begin(), cs.end(), [&](int32_t a, int32_t b) {
                const double za = R.v[a] + S.v[a], zb = R.v[b] + S.v[b];
                return za != zb ? za < zb : a < b;
            });
            double V = trap[l] * ip, lev = R.v[cs[0]] + S.v[cs[0]];
            size_t n = 0;
            while (V > 0.0) {
                while (n < cs.size() && R.v[cs[n]] + S.v[cs[n]] <= lev) ++n;
                const double nxt = n < cs.size() ? R.v[cs[n]] + S.v[cs[n]] : INF;
                const double room = (nxt - lev) * static_cast<double>(n) * Ac;
                if (V <= room) {
                    lev += V / (static_cast<double>(n) * Ac);
                    V = 0.0;
                } else {
                    V -= room;
                    lev = nxt;
                }
                if (n == cs.size() && V > 0.0) {   // 截留按库容封顶，不该溢出；溢出的平摊
                    lev += V / (static_cast<double>(n) * Ac);
                    V = 0.0;
                }
            }
            for (int32_t q : cs) {
                const double zq = R.v[q] + S.v[q];
                if (zq < lev) S.v[q] += lev - zq;
            }
        }
        if (step == steps - 1 && trial_ticks == ticks_left) {
            L.closed_basins = 0;
            for (const LakeRec& basin : basins) L.closed_basins += basin.status == LAKE_CLOSED;
            // 岩溶（最后一步）：落水格数、漏下的水（本格产流 + 上游来水，m³/年）、其中从崖壁出泉离岛的、出泉处个数
            std::vector<uint8_t> isspr(N, 0);
            for (size_t k = 0; k < N; ++k) {
                if (!kst[k]) continue;
                ++L.karst_cells;
                L.karst_sunk += water.sunk[k];   // 上游岩溶格的地表水已在那里漏掉，不重复
                if (spr[k] == -2) L.karst_cliff += water.sunk[k];
                else if (spr[k] >= 0) isspr[static_cast<size_t>(spr[k])] = 1;
            }
            for (uint8_t x : isspr) L.karst_springs += x;
        }

        // 风化成土（洼地淹着的格不算）：石灰岩按溶蚀（径流 × 溶解碳酸盐浓度），只留不溶残余；其余按土层生成函数，化学亏损随水出岛
        for (size_t k = 0; k < N; ++k) {
            if (!mk.v[k] || lake[k]) continue;
            const uint8_t li = lith(k);
            if (li == LI_PUMICE) {
                ++L.pumice_cells;
                continue;
            }
            double dr;
            if (li == LI_LIME) {
                dr = P.lime_c / P.rho_rock * rw[k] * dt;
                S.v[k] += P.lime_res * dr * ip;
                L.dissolved += (1.0 - P.lime_res) * dr * Ac;
            } else {
                if (S.v[k] / P.h0 > 40.0) continue;   // 土厚到 h0 的 40 倍，生成速率 < 1e-17 P0
                const double kap = (1.0 - P.cdf[li]) * ip;
                const double sn = P.h0 * std::log(std::exp(S.v[k] / P.h0) + kap * P.p0 * dt / P.h0);
                dr = (sn - S.v[k]) / kap;
                S.v[k] = sn;
                L.dissolved += P.cdf[li] * dr * Ac;
            }
            R.v[k] -= dr;
            L.rock_weather += dr * Ac;
        }
        // 坡面蠕移：四邻的面通量（显式），源格的松散层不够就按比例缩
        for (size_t k = 0; k < N; ++k) {
            z.v[k] = mk.v[k] ? R.v[k] + S.v[k] : NaN;
            fx[k] = fy[k] = outv[k] = 0.0;
        }
        auto link = [&](size_t a, size_t b, double& f) {
            const double dz = z.v[a] - z.v[b];
            const size_t src = dz > 0.0 ? a : b;
            const double sl = std::fabs(dz) / res;
            if (sl <= 0.0 || S.v[src] <= 0.0) return;
            const double rr = std::min(sl / P.sc, P.smax);
            const double v = P.dc * (1.0 - std::exp(-S.v[src] / P.hc)) * sl / (1.0 - rr * rr) * res * dt;
            f = dz > 0.0 ? v : -v;
            outv[src] += v;
        };
        for (int i = 0; i < H; ++i)
            for (int j = 0; j < W; ++j) {
                const size_t k = static_cast<size_t>(i) * W + j;
                if (!mk.v[k]) continue;
                if (j + 1 < W && mk.v[k + 1]) link(k, k + 1, fx[k]);
                if (i + 1 < H && mk.v[k + W]) link(k, k + W, fy[k]);
            }
        // 各源格的缩放按蠕移前的库存定（outv 改存缩放系数）
        for (size_t k = 0; k < N; ++k) outv[k] = outv[k] > S.v[k] * Ac ? S.v[k] * Ac / outv[k] : 1.0;
        auto move = [&](size_t a, size_t b, double f) {
            const size_t src = f > 0.0 ? a : b, dst = f > 0.0 ? b : a;
            const double d = std::fabs(f) * outv[src] / Ac;
            S.v[src] -= d;
            S.v[dst] += d;
        };
        for (int i = 0; i < H; ++i)
            for (int j = 0; j < W; ++j) {
                const size_t k = static_cast<size_t>(i) * W + j;
                if (!mk.v[k]) continue;
                if (fx[k] != 0.0) move(k, k + 1, fx[k]);
                if (fy[k] != 0.0) move(k, k + W, fy[k]);
            }
        for (size_t k = 0; k < N; ++k)
            if (mk.v[k] && S.v[k] < 0.0) S.v[k] = 0.0;

        // 岩体崩塌（HyLands，Campforts et al. 2020）：每格当坡脚，坡高 Hs = 最高邻格 − 本格；坡角 β > φ 时按 Culmann 临界坡高 Hc
        // 每步发生的概率 min(1, Hs/Hc · dt/t_LS)；滑面过坡脚、倾角 (β + φ)/2，往上坡把高出滑面的格削到滑面。
        // 滑程按 Scheidegger 1973 的 H/L（体积越大越远）沿流向走到能量线落地，堆在落点周围（面积同滑源）、从低处往上堆平；
        // 堵了河的按 DBI（Ermini & Casagli 2003）判：> dbi_unstable 的立即溃口（坝高 × breach_frac，冲下的料堆到坝下游），其余留着由河流慢慢切
        if (P.t_ls > 0.0) {
            for (size_t k = 0; k < N; ++k) z.v[k] = mk.v[k] ? R.v[k] + S.v[k] : NaN;
            std::vector<int32_t> toes;
            for (size_t k = 0; k < N; ++k) {
                if (!mk.v[k] || lake[k]) continue;
                size_t hn = k;
                double d = res;
                const double p = culmann(k, hn, d);
                if (p > 0.0 && rng.random() < std::min(1.0, p * dt / P.t_ls)) toes.push_back(static_cast<int32_t>(k));
            }
            for (int32_t k : toes) {
                size_t hn = static_cast<size_t>(k);
                double d0 = res;
                if (highest(static_cast<size_t>(k), hn, d0) - z.v[k] <= tphi * d0) continue;   // 先发生的崩塌已经把这里削缓
                const Body bd = cut_body(static_cast<size_t>(k), hn, d0);
                if (!bd.n) continue;
                const double vb = bd.vb, vsol = bd.vsol, ztop = bd.ztop;
                L.rock_slide += bd.vrock;
                ++L.slides;
                // 滑程：能量线 H/L = 10^(a − b·log10 V) 从滑源顶沿流向落地
                const double hl = std::pow(10.0, P.sch_a - P.sch_b * std::log10(std::max(vsol, 1.0)));
                size_t at = static_cast<size_t>(k);
                double run = d0;
                bool off = false;
                for (int step_n = 0; step_n < 400; ++step_n) {
                    const int64_t r = recv[at];
                    if (r == -2) {
                        off = true;
                        break;
                    }
                    if (r < 0 || lake[at]) break;
                    const double dn = dist[at];
                    if (ztop - z.v[r] < hl * (run + dn)) break;
                    run += dn;
                    at = static_cast<size_t>(r);
                }
                if (off) {   // 滑出岛缘：出岛
                    L.bed_out += vsol;
                    continue;
                }
                // 堆积：落点周围、半径 = 滑源等面积圆的格里从低处往上堆平
                const double rf = std::max(res, std::sqrt(static_cast<double>(bd.n) * Ac / PI));
                const int rc = static_cast<int>(std::ceil(rf / res));
                const int ai = static_cast<int>(at / W), aj = static_cast<int>(at % W);
                std::vector<size_t> fp;
                for (int a = ai - rc; a <= ai + rc; ++a)
                    for (int b = aj - rc; b <= aj + rc; ++b) {
                        if (a < 0 || b < 0 || a >= H || b >= W) continue;
                        const size_t q = static_cast<size_t>(a) * W + b;
                        if (mk.v[q] && res * std::hypot(a - ai, b - aj) <= rf + 1e-9) fp.push_back(q);
                    }
                std::sort(fp.begin(), fp.end(), [&](size_t a, size_t b) { return z.v[a] != z.v[b] ? z.v[a] < z.v[b] : a < b; });
                const double zmin = z.v[fp[0]];
                double V = vb, lev = zmin;
                size_t n = 0;
                while (V > 0.0) {
                    while (n < fp.size() && z.v[fp[n]] <= lev) ++n;
                    const double nxt = n < fp.size() ? z.v[fp[n]] : INF;
                    const double room = (nxt - lev) * static_cast<double>(n) * Ac;
                    if (V <= room) {
                        lev += V / (static_cast<double>(n) * Ac);
                        V = 0.0;
                    } else {
                        V -= room;
                        lev = nxt;
                    }
                }
                std::vector<double> zold(fp.size());
                for (size_t t = 0; t < fp.size(); ++t) {
                    const size_t q = fp[t];
                    zold[t] = z.v[q];
                    if (z.v[q] < lev) {
                        slide_dep.v[q] += lev - z.v[q];
                        S.v[q] += lev - z.v[q];
                        z.v[q] = lev;
                    }
                }
                // 堵河：落点在河道上（上游有水汇进来）且堆面高过上游那一格 → 坝。DBI = log10(A_b[km²] · H_d[m] / V_d[10⁶ m³])
                size_t up = at;
                double qup = -1.0;
                for (const auto& o : N8) {
                    const int a = ai + o[0], b = aj + o[1];
                    if (a < 0 || b < 0 || a >= H || b >= W) continue;
                    const size_t q = static_cast<size_t>(a) * W + b;
                    if (mk.v[q] && recv[q] == static_cast<int64_t>(at) && Q[q] > qup) {
                        qup = Q[q];
                        up = q;
                    }
                }
                const double hd = lev - zmin;
                if (up == at || hd <= P.lake_tol || lev <= z.v[up]) continue;
                ++L.dams;
                const double ab_km2 = Q[at] / rbar / 1e6;
                const double dbi = std::log10(std::max(1e-12, ab_km2 * hd / (vb / 1e6)));
                if (dbi <= P.dbi_unstable) continue;
                // 溃口：沿流向穿过堆积区的那一串格降到 堆面 − breach_frac·坝高（不低于原地面），冲下的料堆到出了堆积区的第一格
                ++L.dams_breached;
                const double cut_to = lev - P.breach_frac * hd;
                double moved = 0.0;
                size_t q = up;
                for (int step_n = 0; step_n < 400; ++step_n) {
                    const auto it = std::find(fp.begin(), fp.end(), q);
                    if (it == fp.end()) {
                        if (q != up) break;
                    } else {
                        const double base = std::max(zold[it - fp.begin()], cut_to);
                        if (z.v[q] > base) {
                            const double dz = std::min(z.v[q] - base, S.v[q]);
                            S.v[q] -= dz;
                            slide_dep.v[q] -= std::min(dz, slide_dep.v[q]);
                            z.v[q] -= dz;
                            moved += dz * Ac;
                        }
                    }
                    const int64_t r = recv[q];
                    if (r < 0) break;
                    q = static_cast<size_t>(r);
                }
                if (recv[q] == -2 || !mk.v[q]) L.bed_out += moved / ip;
                else {
                    S.v[q] += moved / Ac;
                    z.v[q] = R.v[q] + S.v[q];
                }
            }
        }
        ticks_left -= trial_ticks;
        if (ticks_left == 0) {
            ++step;
            ticks_left = ticks_per_step;
            trial_ticks = ticks_per_step;
        } else {
            trial_ticks = std::min(trial_ticks, ticks_left);
        }
    }

    out.h = GridD(H, W, NaN);
    out.loose = GridD(H, W, 0.0);
    out.slide = std::move(slide_dep);
    out.bed_flux = GridD(H, W, 0.0);
    for (size_t k = 0; k < N; ++k)
        if (mk.v[k]) {
            out.h.v[k] = R.v[k] + S.v[k];
            out.bed_flux.v[k] = qo[k];
            out.loose.v[k] = S.v[k];
            out.slide.v[k] = std::min(out.slide.v[k], S.v[k]);   // 堆下之后被河冲走的不算（崩积在上层，先冲它）
            L.store1 += S.v[k] * Ac / ip;
        }
    return out;
}

}  // namespace skyisle::island
