// 河道中心线的亚格表示：见 rivercurve.hpp。
#include "skyisle/island/rivercurve.hpp"

#include <algorithm>
#include <cmath>

namespace skyisle::island {

namespace {

constexpr double SUB_PER_CELL = 4.0;   // 原折线每格细分约 4 段（步长 ≈ 1/4 格）
constexpr int MAX_ROUNDS = 64;         // 约束迭代：每轮把越界的顶点钉到约束圆上，直到没有新越界的
constexpr double PIN = 1e8;            // 钉住的顶点的权（相对数据项的 1）
constexpr double BEND_TOL_M = 0.25;    // 导出的弯点：抽稀到折线离平滑曲线不超过这么远（远小于河宽；直的地方只剩每格的点）

struct Vert {
    double x = 0, z = 0;      // 解
    double ox = 0, oz = 0;    // 在原折线上的位置（数据项的目标）
    double nx = 0, nz = 0;    // 原折线在这里的左法向（拐角取前后两段方向的平分）
    double fl = 0, fr = 0;    // 左、右谷底宽（m）
    double cx = 0, cz = 0, r = 0;   // 约束圆：横向只许在 [−min(右, 半格), min(左, 半格)] 之内，圆心在这一段的中点
    bool fixed = false;
    int anchor = -1;          // rnet 的点下标；弯点 −1
};

// 五对角对称正定方程（d0 主对角、d1[i] = A(i, i+1)、d2[i] = A(i, i+2)）的带状 Cholesky，两列右端项一起解
void solve_penta(const std::vector<double>& d0, const std::vector<double>& d1, const std::vector<double>& d2,
                 std::vector<double>& bx, std::vector<double>& bz) {
    const size_t n = d0.size();
    std::vector<double> l0(n), l1(n, 0.0), l2(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        if (i >= 2) l2[i] = d2[i - 2] / l0[i - 2];
        if (i >= 1) l1[i] = (d1[i - 1] - l2[i] * l1[i - 1]) / l0[i - 1];
        l0[i] = std::sqrt(d0[i] - l1[i] * l1[i] - l2[i] * l2[i]);
    }
    for (std::vector<double>* b : {&bx, &bz}) {
        std::vector<double>& y = *b;
        for (size_t i = 0; i < n; ++i) {
            double s = y[i];
            if (i >= 1) s -= l1[i] * y[i - 1];
            if (i >= 2) s -= l2[i] * y[i - 2];
            y[i] = s / l0[i];
        }
        for (size_t i = n; i-- > 0;) {
            double s = y[i];
            if (i + 1 < n) s -= l1[i + 1] * y[i + 1];
            if (i + 2 < n) s -= l2[i + 2] * y[i + 2];
            y[i] = s / l0[i];
        }
    }
}

// λ·Σ|二阶差分|² + Σ wᵢ|xᵢ − tᵢ|²（自由点 w = 1、t = 原位；钉住的 w = PIN、t = 钉的位置），越界的钉到约束圆上再解
void smooth(std::vector<Vert>& v, double lambda) {
    const size_t n = v.size();
    std::vector<uint8_t> pinned(n, 0);
    std::vector<double> px(n), pz(n);
    for (size_t i = 0; i < n; ++i) {
        px[i] = v[i].ox;
        pz[i] = v[i].oz;
        if (v[i].fixed || v[i].r <= 0.0) {
            pinned[i] = 1;
            px[i] = v[i].x;
            pz[i] = v[i].z;
        }
    }
    if (n < 3) return;
    for (int round = 0; round < MAX_ROUNDS; ++round) {
        std::vector<double> d0(n, 0.0), d1(n, 0.0), d2(n, 0.0), bx(n), bz(n);
        for (size_t i = 1; i + 1 < n; ++i) {
            d0[i - 1] += lambda;
            d0[i] += 4.0 * lambda;
            d0[i + 1] += lambda;
            d1[i - 1] -= 2.0 * lambda;
            d1[i] -= 2.0 * lambda;
            d2[i - 1] += lambda;
        }
        for (size_t i = 0; i < n; ++i) {
            const double w = pinned[i] ? PIN : 1.0;
            d0[i] += w;
            bx[i] = w * px[i];
            bz[i] = w * pz[i];
        }
        solve_penta(d0, d1, d2, bx, bz);
        bool more = false;
        for (size_t i = 0; i < n; ++i) {
            if (pinned[i]) continue;
            const double dx = bx[i] - v[i].cx, dz = bz[i] - v[i].cz, d = std::hypot(dx, dz);
            if (d > v[i].r) {
                pinned[i] = 1;
                px[i] = v[i].cx + dx * (v[i].r / d);
                pz[i] = v[i].cz + dz * (v[i].r / d);
                more = true;
            }
        }
        for (size_t i = 0; i < n; ++i) {
            v[i].x = bx[i];
            v[i].z = bz[i];
        }
        if (!more) break;
    }
    // 收尾：硬约束按圆严格成立，定点回到原位
    for (Vert& p : v) {
        if (p.fixed) {
            p.x = p.ox;
            p.z = p.oz;
            continue;
        }
        const double dx = p.x - p.cx, dz = p.z - p.cz, d = std::hypot(dx, dz);
        if (d > p.r) {
            p.x = p.cx + (p.r > 0.0 ? dx * (p.r / d) : 0.0);
            p.z = p.cz + (p.r > 0.0 ? dz * (p.r / d) : 0.0);
        }
    }
}

// 原折线的左法向（拐角取前后两段单位方向的平分）与约束圆：横向只许往左走到 min(左谷底宽, 半格)、往右走到 min(右谷底宽, 半格)
void constrain(std::vector<Vert>& v, double half) {
    const size_t n = v.size();
    for (size_t i = 0; i < n; ++i) {
        double tx = 0, tz = 0;
        for (const size_t j : {i, i + 1}) {
            if (j == 0 || j >= n) continue;
            const double dx = v[j].ox - v[j - 1].ox, dz = v[j].oz - v[j - 1].oz, d = std::hypot(dx, dz);
            if (d > 0.0) {
                tx += dx / d;
                tz += dz / d;
            }
        }
        const double tl = std::hypot(tx, tz);
        Vert& p = v[i];
        if (tl > 0.0) {
            p.nx = tz / tl;
            p.nz = -tx / tl;
        }
        const double lo = -std::min(std::max(0.0, p.fr), half), hi = std::min(std::max(0.0, p.fl), half);
        p.cx = p.ox + p.nx * 0.5 * (lo + hi);
        p.cz = p.oz + p.nz * 0.5 * (lo + hi);
        p.r = 0.5 * (hi - lo);
    }
}

// Douglas–Peucker：v[lo] 与 v[hi] 之间留哪些顶点，折线离原顶点序列才不超过 tol（两端不动）
void simplify(const std::vector<Vert>& v, size_t lo, size_t hi, double tol, std::vector<uint8_t>& keep) {
    if (hi <= lo + 1) return;
    const double ax = v[lo].x, az = v[lo].z, dx = v[hi].x - ax, dz = v[hi].z - az, len2 = dx * dx + dz * dz;
    double worst = -1.0;
    size_t at = lo;
    for (size_t i = lo + 1; i < hi; ++i) {
        const double t = len2 > 0.0 ? std::clamp(((v[i].x - ax) * dx + (v[i].z - az) * dz) / len2, 0.0, 1.0) : 0.0;
        const double d = std::hypot(v[i].x - (ax + t * dx), v[i].z - (az + t * dz));
        if (d > worst) {
            worst = d;
            at = i;
        }
    }
    if (worst <= tol) return;
    keep[at] = 1;
    simplify(v, lo, at, tol, keep);
    simplify(v, at, hi, tol, keep);
}

}  // namespace

RiverCurves river_curves(const Group& g) {
    const RiverNet& R = g.rnet;
    const size_t M = R.cell.size();
    const int W = g.W;
    const double res = g.res_km * 1000.0, step = res / SUB_PER_CELL;
    // 平滑尺度 ℓ = 一格：λ = (ℓ / 步长)⁴（Whittaker 平滑的截止波长 ≈ 2πℓ）
    const double lambda = std::pow(res / step, 4.0);
    RiverCurves out;
    out.row.assign(M, 0.0);
    out.col.assign(M, 0.0);
    out.fp_l.assign(M, 0.f);
    out.fp_r.assign(M, 0.f);
    out.bend_start.assign(M + 1, 0);
    std::vector<double> cx(M), cz(M);   // 平滑后的位置（m，x = 列向、z = 行向）
    for (size_t s = 0; s < R.segs.size(); ++s) {
        const RiverNet::Seg& sg = R.segs[s];
        std::vector<Vert> v;
        auto centre = [&](size_t k, double& x, double& z) {
            const int32_t cell = R.cell[k];
            x = (cell % W + 0.5) * res;
            z = (cell / W + 0.5) * res;
        };
        // 末点之后：有下游段的通到汇入点（干流平滑后的那一点，段号小的先算过）
        const bool joins = sg.down >= 0 && sg.join >= 0;
        double ex = 0, ez = 0;
        if (joins) {
            const size_t kp = static_cast<size_t>(R.segs[sg.down].start + sg.join);
            ex = cx[kp];
            ez = cz[kp];
        }
        for (int t = 0; t < sg.n; ++t) {
            const size_t k = static_cast<size_t>(sg.start + t);
            Vert a;
            centre(k, a.ox, a.oz);
            a.x = a.ox;
            a.z = a.oz;
            a.fl = R.fp_l[k];
            a.fr = R.fp_r[k];
            a.anchor = static_cast<int>(k);
            a.fixed = t == 0 || (t == sg.n - 1 && !joins);   // 源头；出口（崖边 / 湖 / 没入地里）
            v.push_back(a);
            const bool last = t == sg.n - 1;
            if (last && !joins) break;
            double bx = ex, bz = ez, bl = 0.0, br = 0.0;   // 通到汇入点的那一步谷底宽收到 0（汇入点定死）
            if (!last) {
                centre(k + 1, bx, bz);
                bl = R.fp_l[k + 1];
                br = R.fp_r[k + 1];
            }
            const int m = std::max(1, static_cast<int>(std::ceil(std::hypot(bx - a.ox, bz - a.oz) / step - 1e-9)));
            for (int q = 1; q < m; ++q) {
                const double f = static_cast<double>(q) / m;
                Vert b;
                b.ox = b.x = a.ox + (bx - a.ox) * f;
                b.oz = b.z = a.oz + (bz - a.oz) * f;
                b.fl = a.fl + (bl - a.fl) * f;
                b.fr = a.fr + (br - a.fr) * f;
                v.push_back(b);
            }
        }
        if (joins) {
            Vert e;
            e.ox = e.x = ex;
            e.oz = e.z = ez;
            e.fixed = true;
            v.push_back(e);
        }
        constrain(v, 0.5 * res);
        smooth(v, lambda);
        // 弯点抽稀：锚点与汇入点都留，相邻两个之间按 BEND_TOL_M 留够的顶点
        std::vector<uint8_t> keep(v.size(), 0);
        for (size_t i = 0; i < v.size(); ++i) keep[i] = v[i].anchor >= 0 || v[i].fixed;
        for (size_t i = 1, prev = 0; i < v.size(); ++i)
            if (keep[i]) {
                simplify(v, prev, i, BEND_TOL_M, keep);
                prev = i;
            }
        // 写回：锚点的位置与折算后的谷底宽，锚点之后的弯点
        for (size_t i = 0; i < v.size(); ++i) {
            const Vert& p = v[i];
            if (p.anchor < 0) continue;
            const size_t k = static_cast<size_t>(p.anchor);
            cx[k] = p.x;
            cz[k] = p.z;
            out.col[k] = p.x / res;
            out.row[k] = p.z / res;
            // 左法向（顺流看左手，x 东 z 南：顺流 (tx, tz) 的左边是 (tz, −tx)）；横移 δ 量在这条法向上
            const Vert& lo = v[i > 0 ? i - 1 : i];
            const Vert& hi = v[i + 1 < v.size() ? i + 1 : i];
            const double tx = hi.x - lo.x, tz = hi.z - lo.z, tl = std::hypot(tx, tz);
            const double delta = tl > 0.0 ? ((p.x - p.ox) * tz - (p.z - p.oz) * tx) / tl : 0.0;
            out.fp_l[k] = static_cast<float>(std::max(0.0, R.fp_l[k] - delta));
            out.fp_r[k] = static_cast<float>(std::max(0.0, R.fp_r[k] + delta));
            out.bend_start[k] = static_cast<int32_t>(out.bend_row.size());
            for (size_t j = i + 1; j < v.size() && v[j].anchor < 0 && !(joins && j + 1 == v.size()); ++j) {
                if (!keep[j]) continue;
                out.bend_row.push_back(v[j].z / res);
                out.bend_col.push_back(v[j].x / res);
            }
        }
    }
    out.bend_start[M] = static_cast<int32_t>(out.bend_row.size());
    return out;
}

}  // namespace skyisle::island
