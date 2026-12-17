#include "skyisle/island/island_body_3d.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <utility>

#include "skyisle/island/build.hpp"
#include "skyisle/island/body_group.hpp"
#include "skyisle/island/generate.hpp"
#include "skyisle/rng.hpp"
#include "archive_crc.hpp"
#include "natural_water.hpp"
#include "island_body_river.hpp"
#include "island_body_banks.hpp"
#include "island_body_cliffs.hpp"
#include "island_body_network.hpp"
#include "skyisle/island/island_body_survey.hpp"

namespace skyisle::island {

namespace lake_storage {
void rebuild_lake_access(ContinuousLake& lake, double fine_step, const std::function<double(double, double)>& ground, bool continuous, const ContinuousReach* outlet);
}  // namespace lake_storage


const char* subsurface_mat_name(uint8_t mat) {
    switch (mat) {
        case SUB_AIR: return "air";
        case SUB_ALLUVIUM: return "alluvium_gravel";
        case SUB_REGOLITH: return "regolith_soil";
        case SUB_TALUS: return "talus_scree";
        case SUB_LIMESTONE: return "marine_limestone";
        case SUB_MARL: return "marl_aquiclude";
        case SUB_GABBRO: return "gabbro_bedrock";
        case SUB_SERPENTINITE: return "serpentinite";
        case SUB_ORE_VEIN: return "fault_ore_vein";
        case SUB_PUMICE: return "pumice_skeleton";
        case SUB_CAVE_AIR: return "cave_void";
        case SUB_CAVE_WATER: return "underground_river";
        default: return "unknown";
    }
}

double subsurface_mat_ksat_m_day(uint8_t mat) {
    switch (mat) {
        case SUB_MARL: return 0.006;         // 低渗泥灰岩隔水夹层（天然蓄水防渗底板）
        case SUB_GABBRO: return 0.012;       // 致密坚硬辉长岩基底
        case SUB_SERPENTINITE: return 0.020; // 深部变质蛇纹岩
        case SUB_ORE_VEIN: return 0.035;     // 热液充填金属矿脉
        case SUB_REGOLITH: return 0.220;     // 风化坡积残积黏壤土（大雨超渗可积浅雨洼）
        case SUB_LIMESTONE: return 1.850;    // 海相裂隙岩溶石灰岩（强入渗，人工蓄水需防渗衬砌）
        case SUB_ALLUVIUM: return 3.200;     // 河湖冲积砂砾粉砂层
        case SUB_PUMICE: return 7.500;       // 空岛多孔浮石骨架底壳（高渗漏水）
        case SUB_TALUS: return 24.000;       // 崖脚粗角砾倒石堆（极强透水，不留积水）
        default: return 0.0;
    }
}

namespace {

constexpr double kPi = 3.14159265358979323846;
using namespace natural_water;

double now_seconds() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

inline double smoothstep5(double t) {
    t = std::clamp(t, 0.0, 1.0);
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

inline double smoothstep3(double t) {
    t = std::clamp(t, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// 均匀三次 B 样条基函数与一阶导数：全局 C2 连续且权重非负保凸（绝不产生过冲假洼坑）
inline void bspline_weights(double t, double w[4], double dw[4]) {
    const double t2 = t * t, t3 = t2 * t;
    const double omt = 1.0 - t, omt2 = omt * omt, omt3 = omt2 * omt;
    w[0] = omt3 / 6.0;
    w[1] = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0;
    w[2] = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0;
    w[3] = t3 / 6.0;

    dw[0] = -0.5 * omt2;
    dw[1] = 1.5 * t2 - 2.0 * t;
    dw[2] = -1.5 * t2 + t + 0.5;
    dw[3] = 0.5 * t2;
}

struct SplinePatch {
    size_t row_offsets[4];
    int columns[4];
    double wx[4], dwx[4], wz[4], dwz[4], ddx[4], ddz[4];

    SplinePatch(int nrows, int ncols, double u, double v) {
        const double uc = std::clamp(u, 1.0, std::max(1.0, double(ncols - 3) - 1e-7));
        const double vc = std::clamp(v, 1.0, std::max(1.0, double(nrows - 3) - 1e-7));
        const int c = int(uc), r = int(vc);
        for (int i = 0; i < 4; ++i) {
            row_offsets[i] = size_t(std::clamp(r - 1 + i, 0, nrows - 1)) * ncols;
            columns[i] = std::clamp(c - 1 + i, 0, ncols - 1);
        }
        bspline_weights(uc - c, wx, dwx);
        bspline_weights(vc - r, wz, dwz);
        auto second=[](double t,double *out) {
            out[0]=1.-t;out[1]=3.*t-2.;out[2]=1.-3.*t;out[3]=t;
        };
        second(uc-c,ddx);second(vc-r,ddz);
    }

    // 坡度掩膜本身也随坐标变化，须使用母曲面的二阶导数。
    std::array<double,3> hessian(const std::vector<float>& g,double step) const {
        double xx=0.,xz=0.,zz=0.;
        for (int i=0;i<4;++i) for (int j=0;j<4;++j) {
            const double h=g[row_offsets[i]+columns[j]];
            xx+=h*wz[i]*ddx[j];xz+=h*dwz[i]*dwx[j];zz+=h*dwz[i]*wx[j];
        }
        return {xx/(step*step),xz/(step*step),zz/(step*step)};
    }

    double eval(const std::vector<float>& grid, double spacing_m, double* dx = nullptr, double* dz = nullptr) const {
        double val = 0.0, gx = 0.0, gz = 0.0;
        for (int i = 0; i < 4; ++i) {
            const float* row = grid.data() + row_offsets[i];
            double row_val = 0.0, row_dx = 0.0;
            for (int j = 0; j < 4; ++j) {
                const double f = double(row[columns[j]]);
                row_val += wx[j] * f;
                if (dx) row_dx += dwx[j] * f;
            }
            val += wz[i] * row_val;
            if (dx) gx += wz[i] * row_dx;
            if (dz) gz += dwz[i] * row_val;
        }
        if (dx) *dx = gx / spacing_m;
        if (dz) *dz = gz / spacing_m;
        return val;
    }
};

double eval_bspline(const std::vector<float>& grid, int rows, int cols, double u, double v,
                    double spacing_m, double* dx_out = nullptr, double* dz_out = nullptr) {
    return SplinePatch(rows, cols, u, v).eval(grid, spacing_m, dx_out, dz_out);
}

// 非正交连续构造微地貌（避开 0°/45°/90° 网格轴，围绕板块主轴展开的光滑谐波束）
struct StructuralHarmonics {
    static constexpr int N_MODES = 8;
    std::array<double, N_MODES> kx{}, kz{}, phase{}, amp{};
    std::array<bool, N_MODES> ridge_mode{};

    static StructuralHarmonics make(uint64_t seed, int64_t node_id, int island_id, double plate_axis_rad) {
        StructuralHarmonics h;
        Rng rng = entity_rng(seed, ISLAND_STREAM,
                             "island:" + std::to_string(node_id) + ":body3d:" + std::to_string(island_id));
        const double wavelengths[N_MODES] = {320.0, 215.0, 148.0, 102.0, 72.0, 51.0, 36.0, 25.0};
        const double base_amps[N_MODES] = {1.15, 0.78, 0.52, 0.34, 0.22, 0.14, 0.09, 0.05};
        // 黄金角偏移确保任何分量都不与东西/南北/45° 轴对齐
        for (int m = 0; m < N_MODES; ++m) {
            double theta = plate_axis_rad + (m * 2.399963229728653) + rng.uniform(-0.22, 0.22);
            // 若偶然接近 45° 的整数倍，微旋避开
            const double mod45 = std::fmod(std::abs(theta), 0.25 * kPi);
            if (mod45 < 0.09) theta += 0.11;
            else if (mod45 > 0.25 * kPi - 0.09) theta -= 0.11;
            const double k = 2.0 * kPi / wavelengths[m];
            h.kx[m] = k * std::cos(theta);
            h.kz[m] = k * std::sin(theta);
            h.phase[m] = rng.uniform(0.0, 2.0 * kPi);
            h.amp[m] = base_amps[m] * rng.uniform(0.85, 1.15);
            h.ridge_mode[m] = (m < 4);
        }
        return h;
    }

    double eval(double x, double z, double hard_weight, double* dx = nullptr, double* dz = nullptr, double* dw = nullptr, bool blend_ridge = false) const {
        if (dw) *dw=0.;
        if (hard_weight <= 1e-4) {
            if (dx) *dx = 0.0;
            if (dz) *dz = 0.0;
            return 0.0;
        }
        double sum = 0.0, gx = 0.0, gz = 0.0;
        for (int m = 0; m < N_MODES; ++m) {
            const double arg = kx[m] * x + kz[m] * z + phase[m];
            const double s = std::sin(arg), c = std::cos(arg);
            const double a = amp[m] * hard_weight;
            if (ridge_mode[m] && hard_weight > (blend_ridge ? .10 : .20)) {
                // 棱角折脊：仅在硬岩陡坡出露处形成有棱有角的岩梁与节理折面，平缓河谷严格为零
                const double eps2 = 0.03 + 0.22 * (1.0 - hard_weight);
                const double r = std::sqrt(c * c + eps2);
                const double val = (1.0 - r) * a * 1.45;
                const double dr_darg = (c * s) / r;
                // 软坡到岩梁两种谐波在出露带相接，避免裸岩权重跨过阈值产生实床台阶。
                const double t = blend_ridge ? std::min(1., (hard_weight-.10)/.20) : 1.;
                const double w = t*t*(3.-2.*t), derivative = 30.*t*(1.-t);
                sum += a*s + w*(val-a*s);
                if (dw) *dw += amp[m]*(s + w*(1.45*(1.-r+hard_weight*.11/r)-s)) + derivative*(val-a*s);
                const double slope = a * (c + w*(1.45*dr_darg-c));
                gx += slope * kx[m];
                gz += slope * kz[m];
            } else {
                sum += a * s;
                if (dw) *dw+=amp[m]*s;
                gx += a * c * kx[m];
                gz += a * c * kz[m];
            }
        }
        if (dx) *dx = gx;
        if (dz) *dz = gz;
        return sum;
    }
};

// 向岛外虚空扩散外推有效陆地值，消除岸边样条边界跳变
void extrapolate_outside_mask(std::vector<float>& field, const std::vector<uint8_t>& mask, int rows, int cols, int passes = 6) {
    std::vector<uint8_t> valid = mask;
    std::vector<float> next = field;
    std::vector<uint8_t> next_valid = valid;
    for (int it = 0; it < passes; ++it) {
        next = field;
        next_valid = valid;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const size_t k = size_t(r) * cols + c;
                if (valid[k]) continue;
                double sum = 0.0, wsum = 0.0;
                for (int dr = -1; dr <= 1; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        if (dr == 0 && dc == 0) continue;
                        const int nr = r + dr, nc = c + dc;
                        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;
                        const size_t nk = size_t(nr) * cols + nc;
                        if (!valid[nk]) continue;
                        const double w = (dr == 0 || dc == 0) ? 1.0 : 0.70710678;
                        sum += w * field[nk];
                        wsum += w;
                    }
                }
                if (wsum > 0.0) {
                    next[k] = float(sum / wsum);
                    next_valid[k] = 1;
                }
            }
        }
        field.swap(next);
        valid.swap(next_valid);
    }
    // 仍未覆盖的远角填最近有效均值
    double fallback = 0.0;
    size_t cnt = 0;
    for (size_t k = 0; k < field.size(); ++k) {
        if (valid[k]) {
            fallback += field[k];
            ++cnt;
        }
    }
    if (cnt > 0) fallback /= double(cnt);
    for (size_t k = 0; k < field.size(); ++k) {
        if (!valid[k]) field[k] = float(fallback);
    }
}

// 同岛掩膜内的温和去阶梯滤波（消除 100 m 方格采样残留，不改变宏观山谷与高程量级）
void smooth_control_field(std::vector<float>& field, const std::vector<uint8_t>& mask, int rows, int cols, int passes) {
    std::vector<float> tmp = field;
    for (int it = 0; it < passes; ++it) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const size_t k = size_t(r) * cols + c;
                if (!mask[k]) continue;
                double sum = 4.0 * field[k], wsum = 4.0;
                for (int dr = -1; dr <= 1; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        if (dr == 0 && dc == 0) continue;
                        const int nr = r + dr, nc = c + dc;
                        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;
                        const size_t nk = size_t(nr) * cols + nc;
                        if (!mask[nk]) continue;
                        const double w = (dr == 0 || dc == 0) ? 1.0 : 0.5;
                        sum += w * field[nk];
                        wsum += w;
                    }
                }
                tmp[k] = float(sum / wsum);
            }
        }
        field.swap(tmp);
    }
}

// 空岛倒锥浮山底面公式（与游戏 WorldTerrain::island_body 及 VerticalDatum::ISLAND_BOTTOM_MIN_Y = -4000m 严格同口径）
double compute_island_bottom(double rim_m, double cliff_m, double max_shore_m, double coast_dist_m,
                             double x, double z, const StructuralHarmonics& harm,
                             double uncut_y, double bed_y) {
    const double wall_m = std::max(cliff_m, 28.0);
    const double r_max = std::max(250.0, max_shore_m);
    double keel_m = 25.0 * std::sqrt(r_max);
    constexpr double kBottomMinY = -4000.0;
    if (rim_m - wall_m - 1.07 * keel_m < kBottomMinY) {
        keel_m = std::max(80.0, (rim_m - wall_m - kBottomMinY) / 1.07);
    }
    const double inside_frac = std::clamp(coast_dist_m / r_max, 0.0, 1.0);
    const double rib = 0.045 * keel_m * std::sin(0.0017 * x - 0.0013 * z + harm.phase[0]) * inside_frac;
    // 用一段壁厚圆滑拼接局部缘高与龙骨。浅槽由预留岩层承担，避免把窄槽倒印到底壳。
    // 二次圆角始终位于两个上界之下，进入龙骨后修正严格为零。
    const auto lower = [wall_m](double a, double b) {
        const double t = std::max(0., wall_m - std::abs(a - b));
        return std::min(a, b) - .25 * t * t / wall_m;
    };
    const double local = lower(uncut_y - .5 * wall_m, bed_y) - wall_m;
    const double keel = rim_m - wall_m - keel_m * std::sqrt(inside_frac) + rib;
    return std::max(kBottomMinY, lower(local, keel));
}

// 连续岩层层界平滑溶蚀份额（消除单根离散柱踩到石灰岩/泥灰岩边界时的阶跃梳齿）
double smooth_limestone_fraction(double h, double top, double skel, const StratRec& s, double transition_m) {
    if (!s.on || h <= skel) return 0.0;
    const double d = (top - h) / std::max(1e-6, s.scale);
    if (d < 0.0) return 0.0;
    if (d < s.t_cap) return 1.0;
    if (d >= s.t_sed) return 0.0;
    const double period = s.bed_lime + s.bed_marl;
    if (!(period > 1e-3)) return 0.5;
    double phase = std::fmod(d - s.t_cap + s.bed_phase, period);
    if (phase < 0.0) phase += period;
    const double tr = std::clamp(transition_m, 1.5, 0.35 * std::min(s.bed_lime, s.bed_marl));
    // 在 0 和 bed_lime 两个层界处做光滑斜坡过渡
    const double enter = smoothstep3((phase + tr) / (2.0 * tr));
    const double leave = 1.0 - smoothstep3((phase - s.bed_lime + tr) / (2.0 * tr));
    const double wrap = smoothstep3((phase - period + tr) / (2.0 * tr));
    return std::clamp(std::min(enter, leave) + wrap, 0.0, 1.0);
}

// 硬岩单斜层阶陡崖（在裸露山体斜坡上让硬海相石灰岩/辉长岩立出 38°~58° 有棱有角的单斜陡崖与岩台，缓坡河谷严格为 0）
double structural_bedding_step(double h0, double top, double skel, const StratRec& s, double bare_rock_weight,double *dd=nullptr) {
    if (dd) *dd=0.;
    if (!s.on || bare_rock_weight <= 0. || h0 <= skel + 10.0) return 0.0;
    const double d = (top - h0) / std::max(1e-6, s.scale);
    if (d < 0.0) return 0.0;
    const auto derivative=[&](double phase,double period,double amplitude,double second,double third) {
        if (dd) *dd=bare_rock_weight*amplitude*2.*kPi/period*
            (std::cos(2.*kPi*phase)-2.*second*std::cos(4.*kPi*phase)+3.*third*std::cos(6.*kPi*phase));
    };
    if (d >= s.t_sed) {
        const double u_gab = std::fmod(d - s.t_sed, 34.0) / 34.0;
        const double saw = std::sin(2.0 * kPi * u_gab) - 0.48 * std::sin(4.0 * kPi * u_gab) + 0.22 * std::sin(6.0 * kPi * u_gab);
        derivative(u_gab,34.,6.8,.48,.22);
        return bare_rock_weight * 6.8 * saw;
    }
    if (d < s.t_cap) {
        const double u_cap = std::fmod(d, 28.0) / 28.0;
        const double saw = std::sin(2.0 * kPi * u_cap) - 0.45 * std::sin(4.0 * kPi * u_cap) + 0.20 * std::sin(6.0 * kPi * u_cap);
        derivative(u_cap,28.,6.2,.45,.20);
        return bare_rock_weight * 6.2 * saw;
    }
    const double period = s.bed_lime + s.bed_marl;
    if (!(period > 8.0)) return 0.0;
    double phase = std::fmod(d - s.t_cap + s.bed_phase, period);
    if (phase < 0.0) phase += period;
    const double u = phase / period;
    const double step_wave = std::sin(2.0 * kPi * u) - 0.48 * std::sin(4.0 * kPi * u) + 0.22 * std::sin(6.0 * kPi * u);
    derivative(u,period,std::clamp(.14*period,4.5,9.8),.48,.22);
    return bare_rock_weight * std::clamp(0.14 * period, 4.5, 9.8) * step_wave;
}

// 点到线段 [A, B] 的精确投影：返回参数 t ∈ [0,1] 及有符号法向偏移 n
inline void project_to_segment(double px, double pz, double ax, double az, double bx, double bz,
                               double& t_out, double& n_out, double& dist2_out) {
    const double vx = bx - ax, vz = bz - az;
    const double len2 = vx * vx + vz * vz;
    double t = len2 > 1e-12 ? ((px - ax) * vx + (pz - az) * vz) / len2 : 0.0;
    t = std::clamp(t, 0.0, 1.0);
    const double qx = ax + t * vx, qz = az + t * vz;
    const double dx = px - qx, dz = pz - qz;
    dist2_out = dx * dx + dz * dz;
    // 线段端盖仍按到端点的径向距离计，左岸为正。
    n_out = std::copysign(std::sqrt(dist2_out), -vz * dx + vx * dz);
    t_out = t;
}

// 用实际弦长参数的自然三次样条解相邻站共用的导数。方程逐行消元，x、z 共用同一矩阵。
void spline_tangents(std::vector<RiverStation>& st) {
    const size_t n = st.size();
    if (n < 2) return;
    std::vector<double> upper(n);
    for (size_t i = 0; i < n; ++i) {
        const auto& a = st[i ? i - 1 : 0];
        auto& p = st[i];
        const auto& b = st[std::min(i + 1, n - 1)];
        const double left = std::max(1.e-6, p.s_m - a.s_m);
        const double right = std::max(1.e-6, b.s_m - p.s_m);
        const double l = i == 0 ? 0.0 : i + 1 == n ? 1.0 : right / (left + right);
        const double u = 1.0 - l;
        const double inv = 1.0 / (2.0 - (i ? l * upper[i - 1] : 0.0));
        upper[i] = u * inv;
        p.tx = (3.0 * (l * (p.x - a.x) / left + u * (b.x - p.x) / right) - l * a.tx) * inv;
        p.tz = (3.0 * (l * (p.z - a.z) / left + u * (b.z - p.z) / right) - l * a.tz) * inv;
    }
    for (size_t i = n - 1; i > 0; --i) {
        st[i - 1].tx -= upper[i - 1] * st[i].tx;
        st[i - 1].tz -= upper[i - 1] * st[i].tz;
    }
}

// 局部转角不能超过弧长 / 最小半径。投影只动超限弯，保留端点、出口鞍点和汇流位置。
// 同时均衡相邻弦长，避免锐角被压成相距数厘米的两个站。
void relax_river_bends(std::vector<RiverStation>& points, int crest, double tolerance = .65) {
    const int n = int(points.size());
    for (int pass = 0; pass < 256; ++pass) {
        bool changed = false;
        for (int i = 1; i + 1 < n; ++i) {
            auto& a = points[i - 1];
            auto& p = points[i];
            auto& b = points[i + 1];
            const double ax = p.x - a.x, az = p.z - a.z, bx = b.x - p.x, bz = b.z - p.z;
            const double la = std::max(1.e-5, std::hypot(ax, az)), lb = std::max(1.e-5, std::hypot(bx, bz));
            const double radius = 2.2 * std::max({a.w_bf_m, p.w_bf_m, b.w_bf_m});
            const double angle = std::abs(std::atan2(ax*bz - az*bx, ax*bx + az*bz));
            // 给弦间的曲率峰值及厘米量化留出余量。
            const double limit = std::min(1.0, tolerance * (la + lb) / (2.0 * radius));
            const bool bunched = std::max(la, lb) > 1.4 * std::min(la, lb);
            if (!bunched && angle <= limit + 1.e-5) continue;
            changed = true;
            const double k = bunched ? 0.5 : std::min(0.5, 1.0 - 0.9 * limit / angle);
            const double dx = 0.5 * k * (bx - ax);
            const double dz = 0.5 * k * (bz - az);
            if (i == crest) {
                // 溢口钉在实床鞍点上。将约束反力散到两侧引线，避免把折角推到紧邻站。
                const int span = std::max(4, int(std::ceil(4.0 * radius / (la + lb))));
                const int left = std::min(i, span), right = std::min(n - i - 1, span);
                for (int j = -left; j <= right; ++j) {
                    if (!j) continue;
                    const double w = 1.0 - smoothstep5(std::abs(j) / double(j < 0 ? left : right));
                    points[i+j].x -= w * dx;
                    points[i+j].z -= w * dz;
                }
            } else {
                p.x += dx; p.z += dz;
            }
        }
        if (!changed) break;
    }
    // 固定鞍顶与首尾点在短引线上同时施力时，不能把邻站推回鞍顶。
    // 退化间隔由两侧弦内插重新分配，再由实际样条约束复核。
    for (int i = 1; i + 1 < n; ++i) {
        if (i == crest) continue;
        const auto& a = points[i - 1];
        const auto& b = points[i + 1];
        auto& p = points[i];
        if (std::min(std::hypot(p.x-a.x,p.z-a.z), std::hypot(b.x-p.x,b.z-p.z)) < 1.) {
            p.x = .5*(a.x+b.x);
            p.z = .5*(a.z+b.z);
        }
    }
    points.front().s_m = 0.;
    for (size_t i = 1; i < points.size(); ++i) {
        const auto& a = points[i - 1];
        auto& b = points[i];
        b.s_m = a.s_m + std::hypot(b.x - a.x, b.z - a.z);
    }
    spline_tangents(points);
}

// 三点外接圆会低估相邻反弯处的样条曲率。按最终宽度与 v1 实际坐标精度检查弧内，
// 只放松超限处，保留两端口、汇站索引和出湖鞍点。
void constrain_spline_radius(std::vector<RiverStation>& st, int crest) {
    auto axis = st;
    std::vector<double> excess(st.size());
    for (int pass = 0; pass < 128; ++pass) {
        for (size_t i = 0; i < st.size(); ++i) {
            auto& p = axis[i];
            p.x = std::round(st[i].x * 100.) / 100.;
            p.z = std::round(st[i].z * 100.) / 100.;
            p.w_bf_m = std::round(st[i].w_bf_m * 100.) / 100.;
            if (i) p.s_m = axis[i-1].s_m + std::hypot(p.x-axis[i-1].x, p.z-axis[i-1].z);
        }
        spline_tangents(axis);
        std::fill(excess.begin(), excess.end(), 0.);
        for (size_t i = 1; i < axis.size(); ++i) {
            const auto& a = axis[i-1];
            const auto& b = axis[i];
            for (int k = 0; k <= 16; ++k) {
                const double t = k / 16.;
                const double width = a.w_bf_m + t * (b.w_bf_m - a.w_bf_m);
                const double demand = 2.2 * width * std::abs(river_curve(a, b, t).curvature());
                const size_t j = k < 8 ? i-1 : i;
                excess[j] = std::max(excess[j], demand - 1.);
            }
        }
        bool changed = false;
        for (size_t i = 1; i + 1 < st.size(); ++i) {
            if (excess[i] <= 0.) continue;
            const auto& a = axis[i-1];
            const auto& p = axis[i];
            const auto& b = axis[i+1];
            const double t = (p.s_m - a.s_m) / std::max(1.e-6, b.s_m - a.s_m);
            const double x = a.x + t * (b.x - a.x) - p.x;
            const double z = a.z + t * (b.z - a.z) - p.z;
            const double f = std::min(.5, excess[i] / (1. + excess[i]) + .01 / std::max(.01, std::hypot(x,z)));
            if (int(i) == crest) {
                if (i > 1) { st[i-1].x -= f*x; st[i-1].z -= f*z; }
                if (i+2 < st.size()) { st[i+1].x -= f*x; st[i+1].z -= f*z; }
            } else {
                st[i].x += f*x; st[i].z += f*z;
            }
            changed = true;
        }
        if (!changed) break;
    }
    for (size_t i = 1; i < st.size(); ++i)
        st[i].s_m = st[i-1].s_m + std::hypot(st[i].x-st[i-1].x, st[i].z-st[i-1].z);
    spline_tangents(st);
}

double bankfull_width(double q_bf, double confinement) {
    return std::max(2., 4.9 * std::sqrt(q_bf) * confinement);
}

int receiving_bay(const IslandBody3D& body, const ContinuousReach& reach) {
    if (reach.into_lake >= 0) return reach.into_lake;
    if (reach.down_reach < 0 || reach.down_station < 0) return -1;
    const auto& dst = body.reaches[reach.down_reach];
    return dst.into_lake >= 0 && dst.stations[reach.down_station].z_orig <= body.lakes[dst.into_lake].level_curve_m.back()
        ? dst.into_lake : -1;
}

size_t lake_crest_station(const ContinuousReach& reach, const ContinuousLake& lake) {
    size_t crest = 0;
    double nearest = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < reach.stations.size(); ++i) {
        const auto& st = reach.stations[i];
        const double dx = st.x - lake.outlet_x, dz = st.z - lake.outlet_z;
        const double d2 = dx * dx + dz * dz;
        if (d2 < nearest) { nearest = d2; crest = i; }
    }
    return crest;
}

void propagate_lake_mean_flow(IslandBody3D& body, const std::vector<double>& lake_flow_delta,
                              const std::vector<double>& lake_area_delta) {
    std::vector<int> corrected_by(body.lakes.size(), -1);
    for (size_t source = 0; source < body.lakes.size(); ++source) {
        double dq = lake_flow_delta[source], da = lake_area_delta[source];
        for (int lid = int(source); lid >= 0 && (dq != 0.0 || da != 0.0) && corrected_by[lid] != int(source);) {
            auto& lake = body.lakes[lid];
            corrected_by[lid] = int(source);
            dq = std::max(-lake.mean_inflow_m3s, dq);
            da = std::max(-lake.total_area_km2, da);
            lake.mean_inflow_m3s += dq;
            lake.total_area_km2 += da;
            lid = -1;
            for (int rid = lake.out_reach, sid = 0; rid >= 0;) {
                auto& reach = body.reaches[rid];
                for (size_t i = size_t(std::max(0, sid)); i < reach.stations.size(); ++i) {
                    reach.stations[i].q_mean_m3s = std::max(0.01, reach.stations[i].q_mean_m3s + dq);
                    reach.stations[i].area_km2 = std::max(0.0, reach.stations[i].area_km2 + da);
                }
                lid = reach.into_lake;
                sid = reach.down_station;
                rid = reach.down_reach;
            }
        }
    }
}

// 对三次平滑坡度积分，坡脚与坡顶的一、二阶导数均为零。中段为等坡，
// 松土没有分段幂函数的硬折肩，基岩凹岸允许更集中的坡面。
double bank_ramp(double width, double mean_depth) {
    // 坡脚和坡顶在一个水深的尺度内转平；窄侧仍留出连续的中段。
    return std::clamp(mean_depth / std::max(0.01, width), 0.01, 0.20);
}

// 偏心深泓两侧可用岸宽不同。按平滑断面中段的最大坡度约束松土，基岩凹岸可更陡。
void limit_alluvial_depth(RiverStation& st) {
    const double half = 0.5 * st.w_bf_m, offset = 0.56 * half * st.asymmetry;
    const auto stable_depth = [&](double width) {
        return width * (1.0 - bank_ramp(width, st.d_bf_m)) * std::tan(34.0 * kPi / 180.0);
    };
    if (!st.hard_left) st.d_max_m = std::min(st.d_max_m, stable_depth(half - offset));
    if (!st.hard_right) st.d_max_m = std::min(st.d_max_m, stable_depth(half + offset));
}

double bank_shape(double u, double ramp) {
    const auto foot = [ramp](double t) {
        const double v = t / ramp;
        return ramp * v * v * v * (1.0 - 0.5 * v) / (1.0 - ramp);
    };
    if (u < ramp) return foot(u);
    if (u > 1.0 - ramp) return 1.0 - foot(1.0 - u);
    return (u - 0.5 * ramp) / (1.0 - ramp);
}

double bankfull_mean_depth(double width, double slope, double q) {
    // 有限宽断面的湿周修正。给定造床流量和坡降，在冲积河宽深比范围内求平均深度。
    double lo = width / 15., hi = width / 4.5;
    for (int i = 0; i < 16; ++i) {
        const double depth = 0.5 * (lo + hi);
        if (channel_conveyance(width, depth, slope) * std::sqrt(slope) < q) lo = depth;
        else hi = depth;
    }
    return 0.5 * (lo + hi);
}

// 断面与归档同源，坡降和平岸输水能力均可从 v1 既有几何字段重建。
void recover_channel_hydraulics(ContinuousReach& r) {
    auto& st = r.stations;
    spline_tangents(st);
    for (size_t i = 0; i < st.size(); ++i) {
        const auto& a = st[i > 0 ? i - 1 : i];
        const auto& b = st[std::min(i + 1, st.size() - 1)];
        auto& p = st[i];
        const double ds = std::max(1.0, b.s_m - a.s_m);
        p.slope = std::clamp(((a.z_thalweg + a.d_max_m) - (b.z_thalweg + b.d_max_m)) / ds, kValleySlope, 0.11);
        p.d_bf_m = std::min(p.d_bf_m, p.d_max_m);
        p.q_bf_m3s = r.is_ephemeral ? p.q_mean_m3s * kFrequentFlood : bankfull_capacity(p);
        p.curvature = i + 1 < st.size() ? river_curve(p, b, 0.).curvature() : 0.;
    }
}

// 河口两岸放开后，将平直槽坡向两侧扩散到半个岸宽，受现有谷地范围限制。
// 沿横断面对折线坡作移动平均，得到与内坡、未冲刷滩面相切的二次曲线。
// 以三次过渡扣除原断面圆角的水平退距，保持内侧的高程与切线不变。
double mouth_shoulder_cut(const RiverStation& st, double n, double side, double outer,
                          double ground_gradient) {
    const double span = std::min(.5 * side, outer);
    if (span <= 0. || std::abs(n) >= span) return 0.;
    const double ramp = bank_ramp(side, st.d_bf_m);
    const double offset = .5 * side * ramp;
    const double slope = st.d_max_m / (side * (1. - ramp));
    if (3. * offset >= span) return 0.;
    const double t = n / span;
    const double shoulder = slope * (.25 * span * (1. - t) * (1. - t) - offset * smoothstep3(.5 * (1. - t)));
    // 在岸肩两侧重新分配冲刷量。奇函数在等坡母床上的积分为零，端点处值与导数均为零。
    // 上限由外侧冲刷深度非负且单调收束给出，保留受陡谷壁控制的岸坡。
    const double bound = .25 * slope * (1. - 3. * offset / span);
    const double roll = 1. - std::abs(t);
    const double change = std::clamp(ground_gradient, -bound, bound) * n * roll * roll;
    const double original = n < 0. ? st.d_max_m * (1. - bank_shape(1. + n / side, ramp)) : 0.;
    // 谷壁离圆角过近时，在一个退距内平滑退回普通断面。
    const double room = smoothstep3((span - 3. * offset) / offset);
    return room * (shoulder + change - original);
}

void evaluate_channel_cross_profile(const RiverStation& st, double n_m,
                                    double hard_left, double hard_right, double endcap_side,
                                    double& bed_y_out, double& rock_bed_y_out,
                                    double& weight_out, double& alluvium_add_out, uint8_t& zone_out,
                                    double* chan_valley_w_out = nullptr) {
    const double half_w = 0.5 * st.w_bf_m;
    const double outer_blend = 0.5 * st.w_fp_m + 10.0;
    const double abs_n = std::abs(n_m);
    if (abs_n >= outer_blend) {
        weight_out = 0.0;
        bed_y_out = st.z_orig;
        rock_bed_y_out = st.z_orig;
        alluvium_add_out = 0.0;
        zone_out = 0;
        if (chan_valley_w_out) *chan_valley_w_out = 0.0;
        return;
    }

    // 漫滩基准高程 = 平岸水面（深泓底 + 最大平岸槽深）
    const double bankfull_y = st.z_thalweg + st.d_max_m;
    // 弯道偏心：asymmetry > 0 表示深泓偏向左岸（n > 0），< 0 偏向右岸（n < 0）
    const double asymmetry = st.asymmetry * endcap_side;
    const double n_thal = asymmetry * 0.56 * half_w;
    const double side_blend = 0.5 + 0.5 * endcap_side * (2.0 * smoothstep5(0.5 + n_m / (0.7 * half_w)) - 1.0);
    const double hard = hard_right + side_blend * (hard_left - hard_right);

    if (abs_n <= half_w) {
        const double side_width = half_w + (n_m < n_thal ? n_thal : -n_thal);
        const double u = std::clamp(std::abs(n_m - n_thal) / std::max(0.01, side_width), 0.0, 1.0);
        const double point_bar = (1.0 - hard) * smoothstep5(-n_m * asymmetry / 0.18);
        const double ramp = bank_ramp(side_width, st.d_bf_m);
        const double shape = bank_shape(u, ramp);
        bed_y_out = st.z_thalweg + st.d_max_m * shape;
        const double cover = std::max(0.0, st.z_thalweg - st.z_rock_bed);
        const double deposit = cover + (0.42 - cover) * shape +
                               0.38 * point_bar * st.d_bf_m * shape * (1.0 - shape);
        // 凹岸侵蚀后只保留薄覆盖，槽底与凸岸保留沉积。原生岩面低于冲刷面的地方不抬高岩面。
        const double outer = n_m > n_thal ? hard_left : hard_right;
        const double sed_thick = deposit + outer * smoothstep5(u / ramp) * (0.05 - deposit);
        rock_bed_y_out = bed_y_out - sed_thick;
        weight_out = 1.0;
        alluvium_add_out = sed_thick;
        zone_out = 1;
        if (chan_valley_w_out) *chan_valley_w_out = 2.0 - shape;
    } else {
        const double offset = abs_n - half_w;
        const double f = offset / (outer_blend - half_w);
        const double bank_grade = 0.09 + 0.29 * hard;
        const double ramp = std::max(1.0, half_w);
        const double u = std::min(1.0, offset / ramp);
        // 对平滑坡度积分，缓坡末端不会因相乘产生坡度过冲。
        bed_y_out = bankfull_y + bank_grade * (ramp * u*u*u * (1.0 - 0.5*u) + std::max(0.0, offset - ramp));
        weight_out = 1.0 - smoothstep5(f);
        alluvium_add_out = (0.42 - 0.37 * hard) * weight_out;
        rock_bed_y_out = bed_y_out - alluvium_add_out;
        zone_out = abs_n < 0.5 * st.w_fp_m ? 2 : 0;
        if (chan_valley_w_out) {
            *chan_valley_w_out = 1.0 - smoothstep5(offset / std::max(2.0, 0.35 * half_w));
        }
    }
}

// 轻量无损字节流编解码：二维 Lorenzo 二阶预测 + ZigZag Varint（压缩率高且微秒级解码）
void write_varint(std::vector<uint8_t>& out, uint64_t v) {
    while (v >= 0x80u) {
        out.push_back(uint8_t((v & 0x7Fu) | 0x80u));
        v >>= 7;
    }
    out.push_back(uint8_t(v));
}

uint64_t read_varint(const uint8_t* data, size_t size, size_t& pos) {
    uint64_t v = 0;
    int shift = 0;
    while (pos < size && shift < 64) {
        const uint8_t b = data[pos++];
        if (shift == 63 && b > 1) throw std::invalid_argument("ZIB1: varint overflow");
        v |= uint64_t(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) return v;
        shift += 7;
    }
    throw std::invalid_argument("ZIB1: truncated varint stream");
}

void encode_field_lorenzo(std::vector<uint8_t>& buf, const std::vector<float>& field, int rows, int cols, double scale) {
    std::vector<int64_t> q(field.size());
    for (size_t i = 0; i < field.size(); ++i) q[i] = std::llround(double(field[i]) * scale);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const size_t k = size_t(r) * cols + c;
            int64_t pred = 0;
            if (r > 0 && c > 0) pred = q[k - 1] + q[k - cols] - q[k - cols - 1];
            else if (c > 0) pred = q[k - 1];
            else if (r > 0) pred = q[k - cols];
            const int64_t diff = q[k] - pred;
            const uint64_t zz = (uint64_t(diff) << 1) ^ uint64_t(diff >> 63);
            write_varint(buf, zz);
        }
    }
}

std::vector<float> decode_field_lorenzo(const uint8_t* data, size_t size, size_t& pos, int rows, int cols, double scale) {
    const size_t total = size_t(rows) * size_t(cols);
    std::vector<int64_t> previous(cols);
    std::vector<float> out(total);
    const double inv = 1.0 / scale;
    constexpr int64_t limit = 1'000'000'000'000LL;
    for (int r = 0; r < rows; ++r) {
        int64_t left = 0, above_left = 0;
        for (int c = 0; c < cols; ++c) {
            const uint64_t zz = read_varint(data, size, pos);
            const int64_t diff = int64_t((zz >> 1) ^ (~(zz & 1ull) + 1ull));
            if (diff < -limit || diff > limit) throw std::invalid_argument("ZIB1 定点差分越界");
            const int64_t above = previous[c];
            const int64_t value = above + left - above_left + diff;
            if (value < -limit || value > limit) throw std::invalid_argument("ZIB1 定点样本越界");
            previous[c] = left = value;
            above_left = above;
            out[size_t(r) * cols + c] = float(double(value) * inv);
        }
    }
    return out;
}

constexpr size_t zib_payload_limit = 256u * 1024u * 1024u;
constexpr size_t lzss_window = 1u << 16;
constexpr size_t lzss_min_match = 4;

// v2 groups consecutive literals and extends the match length so constant
// Lorenzo residuals can share a single reference across many grid rows.
std::vector<uint8_t> lzss_pack_blocks(const std::vector<uint8_t>& src) {
    if (src.size() > zib_payload_limit) throw std::invalid_argument("ZIB1: payload exceeds size limit");
    std::vector<uint8_t> out;
    out.reserve(src.size() / 2 + 16);
    for (int b = 0; b < 4; ++b) out.push_back(uint8_t(src.size() >> (b * 8)));
    if (src.empty()) return out;

    constexpr size_t HASH_BITS = 18;
    std::vector<int32_t> head(1u << HASH_BITS, -1);
    std::vector<int32_t> prev(lzss_window, -1);
    auto hash3 = [&](size_t i) -> uint32_t {
        const uint32_t word = src[i] | (uint32_t(src[i + 1]) << 8) | (uint32_t(src[i + 2]) << 16);
        return word * 2654435761u >> (32 - HASH_BITS);
    };
    auto find_match = [&](size_t i) {
        size_t best_len = 0, best_off = 0;
        int32_t cand = head[hash3(i)];
        const size_t max_len = std::min<size_t>(1u << 20, src.size() - i);
        for (int chain = 0; cand >= 0 && i - size_t(cand) < lzss_window && chain < 128; ++chain) {
            const size_t start = size_t(cand);
            size_t len = 0;
            while (len < max_len && src[start + len] == src[i + len]) ++len;
            if (len >= lzss_min_match && len > best_len) {
                best_len = len;
                best_off = i - start;
                if (len == max_len) break;
            }
            cand = prev[start % lzss_window];
        }
        return std::pair{best_len, best_off};
    };
    auto extend_length = [&](size_t length) {
        while (length >= 0xff) {
            out.push_back(0xff);
            length -= 0xff;
        }
        out.push_back(uint8_t(length));
    };
    size_t literal_start = 0;
    auto write_block = [&](size_t i, size_t length, size_t offset) {
        const size_t literals = i - literal_start;
        const size_t match = length ? length - lzss_min_match : 0;
        out.push_back(uint8_t((std::min<size_t>(15, literals) << 4) | std::min<size_t>(15, match)));
        if (literals >= 15) extend_length(literals - 15);
        out.insert(out.end(), src.begin() + literal_start, src.begin() + i);
        if (!length) return;
        out.push_back(uint8_t(offset));
        out.push_back(uint8_t(offset >> 8));
        if (match >= 15) extend_length(match - 15);
    };

    size_t i = 0;
    while (i + lzss_min_match <= src.size()) {
        auto [length, offset] = find_match(i);
        if (length && length < 64 && i + lzss_min_match < src.size() &&
            find_match(i + 1).first > length + 1) length = 0;
        const size_t end = i + std::max<size_t>(1, length);
        if (length) {
            write_block(i, length, offset);
            literal_start = end;
        }
        for (; i < end && i + 3 <= src.size(); ++i) {
            const uint32_t h = hash3(i);
            prev[i % lzss_window] = head[h];
            head[h] = int32_t(i);
        }
        i = end;
    }
    if (literal_start < src.size()) write_block(src.size(), 0, 0);
    return out;
}

std::vector<uint8_t> lzss_decompress(const uint8_t* data, size_t size, bool block_format) {
    if (size < 4) throw std::invalid_argument("ZIB1: compressed payload too short");
    uint32_t raw_len = 0;
    for (int b = 0; b < 4; ++b) raw_len |= uint32_t(data[b]) << (b * 8);
    const size_t max_ratio = block_format ? 256 : 9;
    if (raw_len > zib_payload_limit || (raw_len + max_ratio - 1) / max_ratio > size - 4)
        throw std::invalid_argument("ZIB1: uncompressed size exceeds limit");
    std::vector<uint8_t> out(raw_len);
    size_t pos = 4;
    size_t written = 0;
    auto copy_match = [&](size_t off, size_t len) {
        if (!off || off > written || len > raw_len - written)
            throw std::invalid_argument("ZIB1: invalid LZSS back-reference");
        uint8_t* dst = out.data() + written;
        size_t copied = std::min(off, len);
        std::memcpy(dst, dst - off, copied);
        while (copied < len) {
            const size_t count = std::min(copied, len - copied);
            std::memcpy(dst + copied, dst, count);
            copied += count;
        }
        written += len;
    };
    auto extended_length = [&](size_t length) {
        if (length != 15) return length;
        uint8_t next;
        do {
            if (pos == size) throw std::invalid_argument("ZIB1: truncated LZSS length");
            next = data[pos++];
            length += next;
            if (length > raw_len - written) throw std::invalid_argument("ZIB1: LZSS length exceeds payload");
        } while (next == 0xff);
        return length;
    };
    if (block_format) {
        while (written < raw_len) {
            if (pos == size) throw std::invalid_argument("ZIB1: truncated LZSS block");
            const uint8_t block = data[pos++];
            const size_t literals = extended_length(block >> 4);
            if (literals > size - pos || literals > raw_len - written)
                throw std::invalid_argument("ZIB1: invalid LZSS literal count");
            if (literals) std::memcpy(out.data() + written, data + pos, literals);
            written += literals;
            pos += literals;
            if (written == raw_len) {
                if (block & 15u) throw std::invalid_argument("ZIB1: invalid terminal LZSS block");
                break;
            }
            if (size - pos < 2) throw std::invalid_argument("ZIB1: truncated LZSS offset");
            const size_t off = data[pos] | (size_t(data[pos + 1]) << 8);
            pos += 2;
            copy_match(off, extended_length(block & 15u) + lzss_min_match);
        }
    } else while (written < raw_len && pos < size) {
        const uint8_t flags = data[pos++];
        for (int bit = 0; bit < 8 && written < raw_len; ++bit) {
            if (flags & (1u << bit)) {
                if (pos + 2 > size) throw std::invalid_argument("ZIB1: corrupt LZSS match token");
                const uint16_t token = uint16_t(data[pos]) | (uint16_t(data[pos + 1]) << 8);
                pos += 2;
                const size_t off = (token >> 4) + 1;
                const size_t len = (token & 0x0Fu) + 3;
                copy_match(off, len);
            } else {
                if (pos >= size) throw std::invalid_argument("ZIB1: corrupt LZSS literal");
                out[written++] = data[pos++];
            }
        }
    }
    if (written != raw_len) throw std::invalid_argument("ZIB1: decompressed byte count mismatch");
    if (pos != size) throw std::invalid_argument("ZIB1: trailing compressed bytes");
    return out;
}

template <class T>
void pod_write(std::vector<uint8_t>& buf, const T& v) {
    static_assert(std::is_trivially_copyable_v<T>);
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + sizeof(T));
}

template <class T>
T pod_read(const uint8_t* data, size_t size, size_t& pos) {
    static_assert(std::is_trivially_copyable_v<T>);
    if (pos + sizeof(T) > size) throw std::invalid_argument("ZIB1: unexpected end of binary buffer");
    T v{};
    std::memcpy(&v, data + pos, sizeof(T));
    pos += sizeof(T);
    return v;
}

}  // namespace

#include "island_body_pages.inc"

IslandBody3D IslandBody3D::build_from_planet(const NodeInputs& inp, const PlanetView& pv, const Config& cfg,
                                             int target_island, int threads) {
    const double res_m = cfg.get("res_m", 100.0);
    const int nth = std::max(1, threads);
    // 先取与正式岛群完全相同的认证布局与原生岸线
    Group native_group = build_terrain(inp, pv, cfg, res_m, nth);
    finalize_islands(native_group);

    Group structural, survey;
    survey_body_group(native_group, pv, cfg, nth, structural, survey);
    return build_from_structural_group(structural, survey, cfg, target_island);
}

void survey_body_group(const Group& native_group, const PlanetView& pv, const Config& cfg,
                       int nth, Group& structural, Group& survey) {
    const auto& inp = native_group.inp;
    const double res_m = cfg.get("res_m", 100.0);
    Config structural_cfg = cfg;
    structural_cfg.num["surface.enabled"] = 1.0;
    structural_cfg.num["watershed.enabled"] = 1.0;
    structural_cfg.num["hydro.capture_topographic_v1"] = 0.0;
    structural_cfg.num["hydro.reach_geometry_v1"] = 0.0;
    // 跳过旧 D8 栅格单接收边刻谷，在锁定原生岸线的前提下取纯净原始构造山体与褶皱地层
    structural_cfg.num["terrain.carve_rounds_main"] = 0.0;
    structural_cfg.num["terrain.carve_rounds_small"] = 0.0;

    GridD regional_shift;
    const bool growing_fold = cfg.get("watershed.fold_growth_years", 0.0) > 0.0;
    structural = build_terrain(inp, pv, structural_cfg, res_m, nth, false, nullptr,
                                     growing_fold ? &regional_shift : nullptr, &native_group);
    finalize_islands(structural);

    Config hydro_cfg = structural_cfg;
    hydro_cfg.num["surface.enabled"] = 0.0;
    hydro_cfg.num["watershed.enabled"] = 0.0;
    survey = structural;
    build_hydro(survey, pv, hydro_cfg, nth);
}

IslandBody3D IslandBody3D::build_from_structural_group(const Group& g, const Group& survey,
                                                       const Config& cfg, int target_island) {
    const double t_start = now_seconds();
    if (target_island < 0 || target_island >= int(g.islands.size())) {
        throw std::invalid_argument("IslandBody3D: target island id out of range");
    }
    if (g.H != survey.H || g.W != survey.W || g.height.size() != g.island_id.size()) {
        throw std::invalid_argument("IslandBody3D: mismatched structural and hydro survey rasters");
    }

    int r_min = g.H, r_max = -1, c_min = g.W, c_max = -1;
    for (int r = 0; r < g.H; ++r) {
        for (int c = 0; c < g.W; ++c) {
            if (g.island_id(r, c) == target_island) {
                r_min = std::min(r_min, r);
                r_max = std::max(r_max, r);
                c_min = std::min(c_min, c);
                c_max = std::max(c_max, c);
            }
        }
    }
    if (r_max < r_min) throw std::invalid_argument("IslandBody3D: target island has no land cells");

    constexpr int kPad = 4;
    const int r0 = std::max(0, r_min - kPad);
    const int r1 = std::min(g.H - 1, r_max + kPad);
    const int c0 = std::max(0, c_min - kPad);
    const int c1 = std::min(g.W - 1, c_max + kPad);

    IslandBody3D body;
    body.subsurface_network = cfg.get("surface.subsurface_network", 0.) > 0.;
    body.solution_bed = body.subsurface_network;
    body.alluvial_banks = body.subsurface_network || cfg.get("surface.alluvial_banks", 0.) > 0.;
    body.seed = g.inp.seed;
    body.node_id = g.inp.node;
    body.island_id = target_island;
    body.rows = r1 - r0 + 1;
    body.cols = c1 - c0 + 1;
    body.spacing_m = g.res_km * 1000.0;
    body.x0_m = g.x0 * 1000.0 + (double(c0) + 0.5) * body.spacing_m;
    body.z0_m = -g.y0 * 1000.0 + (double(r0) + 0.5) * body.spacing_m;

    const auto& irec = g.islands[target_island];
    body.rim_m = irec.rim;
    body.peak_m = irec.peak;
    body.cliff_m = std::max(20.0, irec.rim - irec.keel);
    body.plate_axis_rad = g.axis;
    body.island_age = irec.age;
    body.strat = irec.strat;
    body.ref_height_m = g.inp.height_m;
    body.lapse_c_km = g.inp.lapse_c_per_km;

    const size_t n_ctrl = size_t(body.rows) * size_t(body.cols);
    body.ctrl_coast_m.assign(n_ctrl, -250.0f);
    body.ctrl_rock_m.assign(n_ctrl, 0.0f);
    body.ctrl_soil_m.assign(n_ctrl, 0.0f);
    body.ctrl_alluvium_m.assign(n_ctrl, 0.0f);
    body.ctrl_strat_top_m.assign(n_ctrl, 0.0f);
    body.ctrl_skel_top_m.assign(n_ctrl, 0.0f);
    body.ctrl_wt_m.assign(n_ctrl, 0.0f);
    body.ctrl_runoff_mm.assign(n_ctrl, 0.0f);

    std::vector<uint8_t> land_mask(n_ctrl, 0);
    double max_shore = 250.0;
    double rain_sum = 0.0, runoff_sum = 0.0;
    size_t land_cnt = 0;

    for (int lr = 0; lr < body.rows; ++lr) {
        const int gr = r0 + lr;
        for (int lc = 0; lc < body.cols; ++lc) {
            const int gc = c0 + lc;
            const size_t lk = size_t(lr) * body.cols + lc;
            const size_t gk = size_t(gr) * g.W + gc;
            const bool is_this = (g.island_id.v[gk] == target_island);
            if (g.coast_dist.size() == g.height.size()) {
                // 对异岛陆地视为负岸距，确保多岛邻近处不混入异岛岸线
                const double cd = g.coast_dist.v[gk];
                body.ctrl_coast_m[lk] = float(is_this ? std::max(5.0, cd) : -std::max(15.0, std::abs(cd)));
                if (is_this) max_shore = std::max(max_shore, cd);
            } else {
                body.ctrl_coast_m[lk] = is_this ? 80.0f : -80.0f;
            }
            if (!is_this) continue;
            land_mask[lk] = 1;
            const double h_raw = g.height.v[gk];
            const double loose0 = (g.loose0.size() == g.height.size() && std::isfinite(g.loose0.v[gk])) ? std::max(0.0, g.loose0.v[gk]) : 0.35;
            body.ctrl_rock_m[lk] = float(h_raw - loose0);
            body.ctrl_soil_m[lk] = float(loose0);
            body.ctrl_strat_top_m[lk] = float(g.strat_top.size() == g.height.size() ? g.strat_top.v[gk] : h_raw + 120.0);
            body.ctrl_skel_top_m[lk] = float(g.skel_top.size() == g.height.size() ? g.skel_top.v[gk] : body.rim_m - 120.0);
            const double ro = (survey.runoff.size() == g.height.size() && std::isfinite(survey.runoff.v[gk])) ? std::max(10.0, survey.runoff.v[gk]) : 450.0;
            const double rn = (survey.rain.size() == g.height.size() && std::isfinite(survey.rain.v[gk])) ? std::max(20.0, survey.rain.v[gk]) : 1100.0;
            body.ctrl_runoff_mm[lk] = float(ro);
            runoff_sum += ro;
            rain_sum += rn;
            ++land_cnt;
        }
    }
    body.max_shore_m = max_shore;
    if (land_cnt > 0) {
        body.mean_runoff_mm = runoff_sum / double(land_cnt);
        body.mean_rain_mm = rain_sum / double(land_cnt);
    }

    // 1. 去 100 m 方格阶梯滤波并向虚空平滑外推，构建纯净 C2 原始构造连续场
    smooth_control_field(body.ctrl_rock_m, land_mask, body.rows, body.cols, 2);
    smooth_control_field(body.ctrl_strat_top_m, land_mask, body.rows, body.cols, 2);
    smooth_control_field(body.ctrl_skel_top_m, land_mask, body.rows, body.cols, 2);
    extrapolate_outside_mask(body.ctrl_rock_m, land_mask, body.rows, body.cols, 6);
    extrapolate_outside_mask(body.ctrl_soil_m, land_mask, body.rows, body.cols, 6);
    extrapolate_outside_mask(body.ctrl_strat_top_m, land_mask, body.rows, body.cols, 6);
    extrapolate_outside_mask(body.ctrl_skel_top_m, land_mask, body.rows, body.cols, 6);
    extrapolate_outside_mask(body.ctrl_runoff_mm, land_mask, body.rows, body.cols, 6);

    // 2. 连续风化成土与层界平滑岩溶降蚀（彻底杜绝单柱阶跃梳齿）
    const double window_yr = cfg.get("surface.window_yr", 200000.0);
    const double soil_p0 = cfg.get("surface.soil_p0_m_yr", 6e-5);
    const double soil_h0 = cfg.get("surface.soil_h0_m", 0.55);
    const double lime_rate_k = cfg.get("surface.lime_c_kg_m3", 0.18) / std::max(1000.0, cfg.get("surface.rho_rock", 2650.0));
    const double lime_res = cfg.get("surface.lime_residue", 0.08);
    const double porosity = cfg.get("surface.porosity", 0.30);
    const double solid_frac = std::clamp(1.0 - porosity, 0.4, 0.9);

    const std::vector<float> orig_rock_ctrl = body.ctrl_rock_m;
    std::vector<double> slope_ctrl(n_ctrl, 0.0), conv_ctrl(n_ctrl, 0.0), eroded_flux(n_ctrl, 0.0);

    for (int lr = 0; lr < body.rows; ++lr) {
        for (int lc = 0; lc < body.cols; ++lc) {
            const size_t lk = size_t(lr) * body.cols + lc;
            if (!land_mask[lk]) continue;
            double gx = 0.0, gz = 0.0;
            const double r_val = eval_bspline(orig_rock_ctrl, body.rows, body.cols, double(lc), double(lr), body.spacing_m, &gx, &gz);
            const double slope = std::hypot(gx, gz);
            slope_ctrl[lk] = slope;

            // 计算 300m 邻域宏观地形凸度（>0 为凸起山脊/高肩，<0 为山麓凹坡与低平汇积盆地）
            double ring_sum = 0.0;
            int ring_cnt = 0;
            constexpr int kOff3[8][2] = {{3, 0}, {-3, 0}, {0, 3}, {0, -3}, {2, 2}, {2, -2}, {-2, 2}, {-2, -2}};
            for (const auto& d : kOff3) {
                const int rr = std::clamp(lr + d[0], 0, body.rows - 1);
                const int cc = std::clamp(lc + d[1], 0, body.cols - 1);
                const size_t nk = size_t(rr) * body.cols + cc;
                if (land_mask[nk]) {
                    ring_sum += double(orig_rock_ctrl[nk]);
                    ++ring_cnt;
                }
            }
            const double conv_m = ring_cnt > 0 ? (r_val - ring_sum / double(ring_cnt)) : 0.0;
            conv_ctrl[lk] = conv_m;

            const double top_s = body.ctrl_strat_top_m[lk];
            const double skel_s = body.ctrl_skel_top_m[lk];
            const double ro_m = double(body.ctrl_runoff_mm[lk]) * 0.001;

            // 岩层倾斜跨度决定平滑接触过渡厚度，防止单列硬跳变
            const double trans_m = std::max(4.5, slope * body.spacing_m * 0.65);
            const double f_lime = smooth_limestone_fraction(r_val, top_s, skel_s, body.strat, trans_m);

            // 石灰岩化学溶蚀 + 硅酸盐风化成土连续混合积分
            const double diss_depth = std::min(14.0, f_lime * ro_m * lime_rate_k * window_yr * 0.55);
            const double sil_rate = (1.0 - f_lime) * soil_p0;
            const double a_sil = 0.85 / (solid_frac * soil_h0);
            const double sil_depth = sil_rate > 0.0 ? std::log1p(a_sil * sil_rate * window_yr) / a_sil : 0.0;

            double new_rock = std::max(skel_s, r_val - diss_depth - sil_depth);
            double raw_soil = double(body.ctrl_soil_m[lk]) + (diss_depth * lime_res + sil_depth * 0.85) / solid_frac;

            // 坡面重力稳定 + 凸起山脊薄土雨水剥蚀（剥离下来的土量进入 eroded_flux 向山麓与低平盆地搬运沉积，不再凭空消失！）
            const uint8_t li = lith_at(new_rock, top_s, skel_s, body.strat);
            const double crit_tan = (li == LI_GABBRO || li == LI_LIME) ? 0.33 : 0.40;
            const double slope_keep = 1.0 - smoothstep3((slope - 0.42 * crit_tan) / (0.42 * crit_tan));
            const double ridge_strip = (conv_m > 2.2) ? std::exp(-(conv_m - 2.2) / 5.2) : 1.0;
            const double kept_soil = std::clamp(raw_soil * slope_keep * ridge_strip, 0.0, 4.2);
            eroded_flux[lk] = std::max(0.0, raw_soil - kept_soil);

            body.ctrl_rock_m[lk] = float(new_rock);
            body.ctrl_soil_m[lk] = float(kept_soil);
        }
    }

    // 质量守恒坡积搬运与岩溶平坝/低平盆地细土汇聚：高山陡坡剥离的风化土顺坡向下搬运，在缓坡山麓与 <6° 平缓盆地自然薄层铺展（不堆出人工土坝）
    {
        std::vector<size_t> order_hi;
        order_hi.reserve(land_cnt);
        for (size_t lk = 0; lk < n_ctrl; ++lk) {
            if (land_mask[lk]) order_hi.push_back(lk);
        }
        std::sort(order_hi.begin(), order_hi.end(), [&](size_t a, size_t b) {
            return body.ctrl_rock_m[a] > body.ctrl_rock_m[b];
        });
        constexpr int kD8[8][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}, {-1, -1}, {-1, 1}, {1, -1}, {1, 1}};
        for (size_t lk : order_hi) {
            const int lr = int(lk / size_t(body.cols)), lc = int(lk % size_t(body.cols));
            const double slp = slope_ctrl[lk];
            const double conv = conv_ctrl[lk];
            // 缓坡与凹陷盆地截留沉积比例（坡度 < 8° 开始平缓落淤，限厚 <=0.95m 防止在河口堆出假土槛）
            const double trap = (1.0 - smoothstep3(slp / 0.145)) * (1.0 - 0.65 * smoothstep3((conv - 1.2) / 3.5));
            const double dep = std::min(0.95, eroded_flux[lk] * 0.42 * trap);
            const double remain_flux = std::max(0.0, eroded_flux[lk] - dep) * 0.82;

            // 平缓非凸盆地（如岩溶溶蚀坝子与河间平原）20 万年坡面细粒洗入成土保底，彻底消除低平腹地无土裸露假山脊
            const double cd = std::max(0.0, double(body.ctrl_coast_m[lk]));
            const double flat_basin_w = (1.0 - smoothstep3(slp / 0.105)) *
                                        (1.0 - smoothstep3((conv - 1.2) / 2.6)) *
                                        smoothstep3(cd / 90.0);
            const double basin_floor_soil = flat_basin_w * (0.68 + 0.36 * smoothstep3((0.8 - conv) / 4.5));

            body.ctrl_soil_m[lk] = float(std::clamp(std::max(double(body.ctrl_soil_m[lk]) + dep, basin_floor_soil), 0.0, 4.2));

            if (remain_flux > 1e-4) {
                double wsum = 0.0;
                double ws[8]{};
                size_t nks[8]{};
                int nd = 0;
                const double h0 = body.ctrl_rock_m[lk];
                for (const auto& d : kD8) {
                    const int nr = lr + d[0], nc = lc + d[1];
                    if (nr < 0 || nr >= body.rows || nc < 0 || nc >= body.cols) continue;
                    const size_t nk = size_t(nr) * body.cols + nc;
                    if (!land_mask[nk] || body.ctrl_rock_m[nk] >= h0) continue;
                    const double dist = (d[0] != 0 && d[1] != 0) ? 1.41421356 : 1.0;
                    const double w = (h0 - double(body.ctrl_rock_m[nk])) / dist;
                    ws[nd] = w;
                    nks[nd] = nk;
                    wsum += w;
                    ++nd;
                }
                if (wsum > 0.0) {
                    for (int i = 0; i < nd; ++i) eroded_flux[nks[i]] += remain_flux * (ws[i] / wsum);
                }
            }
        }
    }
    smooth_control_field(body.ctrl_rock_m, land_mask, body.rows, body.cols, 1);
    smooth_control_field(body.ctrl_soil_m, land_mask, body.rows, body.cols, 2);
    extrapolate_outside_mask(body.ctrl_rock_m, land_mask, body.rows, body.cols, 4);
    extrapolate_outside_mask(body.ctrl_soil_m, land_mask, body.rows, body.cols, 4);

    // 3. 在非规则偏轴扰动 Gabriel 图上执行「多期流功率竞争成谷与侧坡坍缩收拢 → 泥沙淤平细碎微坑 & 湖盆溢口下切 → 物理曲率延迟侧向迁移曲流」
    //    彻底废除 50 m 规则六角晶格锁轴、彻底杜绝平坡并排平行河、彻底删除人工 sin 贴波！
    auto det_hash2 = [](int64_t a, int64_t b, uint64_t salt) -> uint64_t {
        uint64_t h = salt ^ (uint64_t(a) * 0x9E3779B97F4A7C15ull) ^ (uint64_t(b) * 0xBF58476D1CE4E5B9ull);
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 27;
        h *= 0x94D049BB133111EBull;
        h ^= h >> 31;
        return h;
    };
    auto det_unit = [](uint64_t h) -> double {
        return double(h >> 11) * (1.0 / 9007199254740992.0);
    };

    const double base_step = 54.0;
    const double base_row_h = base_step * 0.8660254037844386;
    const double west_m = body.x0_m;
    const double east_m = body.x0_m + (body.cols - 1) * body.spacing_m;
    const double north_m = body.z0_m;
    const double south_m = body.z0_m + (body.rows - 1) * body.spacing_m;
    const int hcols = std::max(4, int(std::floor((east_m - west_m) / base_step)));
    const int hrows = std::max(4, int(std::floor((south_m - north_m) / base_row_h)));
    const size_t htotal = size_t(hrows) * size_t(hcols);
    const double hex_cell_area_m2 = base_step * base_row_h;

    const auto harm = StructuralHarmonics::make(body.seed, body.node_id, body.island_id, body.plate_axis_rad);

    // 二维非正交中尺度构造断裂/向斜挠曲场与岩土抗冲异质场（纯二维地质场，绝非沿河一维正弦波）
    struct MesoTectonicField {
        std::array<double, 5> kx{}, kz{}, ph{}, amp{};
        std::array<double, 4> ekx{}, ekz{}, eph{};
        static MesoTectonicField make(uint64_t seed, int64_t node_id, int island_id, double axis_rad) {
            MesoTectonicField f;
            Rng r = entity_rng(seed, ISLAND_STREAM,
                               "island:" + std::to_string(node_id) + ":meso:" + std::to_string(island_id));
            const double wl[5] = {1380.0, 860.0, 510.0, 295.0, 175.0};
            const double am[5] = {4.20, 3.10, 2.25, 1.55, 1.05};
            for (int i = 0; i < 5; ++i) {
                const double th = axis_rad + i * 2.3999632297 + r.uniform(-0.32, 0.32);
                const double k = 2.0 * kPi / wl[i];
                f.kx[i] = k * std::cos(th);
                f.kz[i] = k * std::sin(th);
                f.ph[i] = r.uniform(0.0, 2.0 * kPi);
                f.amp[i] = am[i] * r.uniform(0.85, 1.15);
            }
            const double ewl[4] = {580.0, 340.0, 195.0, 118.0};
            for (int i = 0; i < 4; ++i) {
                const double th = axis_rad + 0.63 + i * 1.919862 + r.uniform(-0.35, 0.35);
                const double k = 2.0 * kPi / ewl[i];
                f.ekx[i] = k * std::cos(th);
                f.ekz[i] = k * std::sin(th);
                f.eph[i] = r.uniform(0.0, 2.0 * kPi);
            }
            return f;
        }
        double trough_offset(double x, double z, double coast_fade) const {
            double s = 0.0;
            for (int i = 0; i < 5; ++i) s += amp[i] * std::sin(kx[i] * x + kz[i] * z + ph[i]);
            return s * coast_fade;
        }
        double erodibility_mult(double x, double z) const {
            double s = 0.0;
            const double w[4] = {0.32, 0.30, 0.24, 0.14};
            for (int i = 0; i < 4; ++i) s += w[i] * std::sin(ekx[i] * x + ekz[i] * z + eph[i]);
            return std::clamp(1.0 + 0.48 * s, 0.52, 1.58);
        }
        void erodibility_grad(double x, double z, double& gx, double& gz) const {
            gx = 0.0; gz = 0.0;
            const double w[4] = {0.42, 0.28, 0.18, 0.12};
            for (int i = 0; i < 4; ++i) {
                const double c = 0.42 * w[i] * std::cos(ekx[i] * x + ekz[i] * z + eph[i]);
                gx += c * ekx[i];
                gz += c * ekz[i];
            }
        }
    };
    const auto meso = MesoTectonicField::make(body.seed, body.node_id, body.island_id, body.plate_axis_rad);

    const uint64_t bank_seed = det_hash2(body.node_id, body.island_id, body.seed);
    auto bank_erodibility = [&](double x, double z, double width) {
        auto noise = [&](double size, uint64_t salt) {
            const double u = x / size, v = z / size;
            const auto c = int64_t(std::floor(u)), r = int64_t(std::floor(v));
            const double tx = smoothstep5(u - c), tz = smoothstep5(v - r);
            const double a = det_unit(det_hash2(c, r, salt)) * (1.0 - tx) + det_unit(det_hash2(c + 1, r, salt)) * tx;
            const double b = det_unit(det_hash2(c, r + 1, salt)) * (1.0 - tx) + det_unit(det_hash2(c + 1, r + 1, salt)) * tx;
            return 2.0 * (a * (1.0 - tz) + b * tz) - 1.0;
        };
        const double bar_scale = std::clamp(5.4 * width, 35.0, 90.0);
        return meso.erodibility_mult(x, z) + 0.67 * noise(bar_scale, bank_seed) +
               0.28 * noise(240.0, bank_seed ^ 0x9E3779B97F4A7C15ull);
    };

    // 与 sample_surface 基线完全一致的连续构造地面采样函数（仅 >= 19° 陡裸岩带硬棱微构造，中缓坡连片圆顺零麻点！）
    auto terrain_y = [&](double x, double z, const auto& rock, const auto& soil) -> double {
        const double u = (x - body.x0_m) / body.spacing_m;
        const double v = (z - body.z0_m) / body.spacing_m;
        const double cd = eval_bspline(body.ctrl_coast_m, body.rows, body.cols, u, v, body.spacing_m);
        double rgx = 0.0, rgz = 0.0;
        const double rk = eval_bspline(rock, body.rows, body.cols, u, v, body.spacing_m, &rgx, &rgz);
        const double sl = std::max(0.0, eval_bspline(soil, body.rows, body.cols, u, v, body.spacing_m));
        const double top_s = eval_bspline(body.ctrl_strat_top_m, body.rows, body.cols, u, v, body.spacing_m);
        const double skel_s = eval_bspline(body.ctrl_skel_top_m, body.rows, body.cols, u, v, body.spacing_m);
        const double cf = smoothstep3(std::max(0.0, cd) / 140.0);
        const double steep_w = smoothstep3((std::hypot(rgx, rgz) - 0.22) / 0.14);
        const double bw = std::exp(-sl / 0.18) * steep_w * cf;
        return rk + sl + harm.eval(x, z, bw, nullptr, nullptr, nullptr, body.solution_bed) + structural_bedding_step(rk, top_s, skel_s,
            body.strat, body.solution_bed || bw > .03 ? bw : 0.);
    };

    const auto eval_macro_ground = [&](double x, double z) {
        return terrain_y(x, z, body.ctrl_rock_m, body.ctrl_soil_m);
    };

    std::vector<double> hx(htotal), hz(htotal), hh(htotal, -1e9), hh_init(htotal, -1e9), hrunoff(htotal, 0.0);
    std::vector<uint8_t> hland(htotal, 0), hbound(htotal, 0), hlith(htotal, LI_LIME);

    // 各向同性蓝噪随机抖动采样点（彻底打破 0°/60°/90° 任何晶格直线轴向！）
    for (int r = 0; r < hrows; ++r) {
        for (int c = 0; c < hcols; ++c) {
            const size_t k = size_t(r) * hcols + c;
            const double jx = (det_unit(det_hash2(c, r, body.seed ^ 0x51A7E1ull)) - 0.5) * 0.72 * base_step;
            const double jz = (det_unit(det_hash2(r, c, body.seed ^ 0x9C3B2Dull)) - 0.5) * 0.72 * base_row_h;
            const double x = std::clamp(west_m + (double(c) + 0.5 * (r & 1)) * base_step + jx, west_m + 2.0, east_m - 2.0);
            const double z = std::clamp(north_m + double(r) * base_row_h + jz, north_m + 2.0, south_m - 2.0);
            hx[k] = x;
            hz[k] = z;
            const double u = (x - body.x0_m) / body.spacing_m;
            const double v = (z - body.z0_m) / body.spacing_m;
            const double cd = eval_bspline(body.ctrl_coast_m, body.rows, body.cols, u, v, body.spacing_m);
            if (cd <= 0.0) continue;
            hland[k] = 1;
            const double cf = smoothstep3(std::max(0.0, cd) / 180.0);
            const double base_y = eval_macro_ground(x, z);
            hh_init[k] = base_y;
            hh[k] = base_y + meso.trough_offset(x, z, cf);
            hrunoff[k] = std::max(0.01, eval_bspline(body.ctrl_runoff_mm, body.rows, body.cols, u, v, body.spacing_m) * 0.001);
            const double top_s = eval_bspline(body.ctrl_strat_top_m, body.rows, body.cols, u, v, body.spacing_m);
            const double skel_s = eval_bspline(body.ctrl_skel_top_m, body.rows, body.cols, u, v, body.spacing_m);
            hlith[k] = lith_at(base_y - 2.0, top_s, skel_s, body.strat);
        }
    }

    // 构建 O(N) 非规则 ε-Gabriel 平面连通邻接图（任意 360° 边向、包含最小生成树与全部最陡流路）
    std::vector<int32_t> g_off(htotal + 1, 0);
    std::vector<int32_t> g_nbr;
    std::vector<float> g_dist;
    g_nbr.reserve(htotal * 7);
    g_dist.reserve(htotal * 7);
    const double max_edge_r = 1.92 * base_step;
    const double max_edge_r2 = max_edge_r * max_edge_r;

    for (int r = 0; r < hrows; ++r) {
        for (int c = 0; c < hcols; ++c) {
            const int32_t u = r * hcols + c;
            g_off[u] = int32_t(g_nbr.size());
            if (!hland[u]) continue;

            bool near_void = (r <= 1 || r + 2 >= hrows || c <= 1 || c + 2 >= hcols);
            int cand_list[25];
            int n_cand = 0;
            for (int dr = -2; dr <= 2; ++dr) {
                const int nr = r + dr;
                if (nr < 0 || nr >= hrows) { near_void = true; continue; }
                for (int dc = -2; dc <= 2; ++dc) {
                    if (dr == 0 && dc == 0) continue;
                    const int nc = c + dc;
                    if (nc < 0 || nc >= hcols) { near_void = true; continue; }
                    const int32_t v = nr * hcols + nc;
                    if (!hland[v]) {
                        if (std::abs(dr) <= 1 && std::abs(dc) <= 1) near_void = true;
                        continue;
                    }
                    const double dx = hx[v] - hx[u], dz = hz[v] - hz[u];
                    if (dx * dx + dz * dz <= max_edge_r2) cand_list[n_cand++] = v;
                }
            }
            if (near_void) hbound[u] = 1;

            for (int ci = 0; ci < n_cand; ++ci) {
                const int32_t v = cand_list[ci];
                const double ux = hx[u], uz = hz[u], vx = hx[v], vz = hz[v];
                const double d2 = (vx - ux) * (vx - ux) + (vz - uz) * (vz - uz);
                bool blocked = false;
                for (int wi = 0; wi < n_cand; ++wi) {
                    if (wi == ci) continue;
                    const int32_t w = cand_list[wi];
                    const double dot_uv = (hx[w] - ux) * (hx[w] - vx) + (hz[w] - uz) * (hz[w] - vz);
                    if (dot_uv < -0.15 * d2) {
                        blocked = true;
                        break;
                    }
                }
                if (!blocked) {
                    g_nbr.push_back(v);
                    g_dist.push_back(float(std::max(1.0, std::sqrt(d2))));
                }
            }
        }
    }
    g_off[htotal] = int32_t(g_nbr.size());

    struct RawBasin {
        std::vector<int32_t> cells;
        double spill_y = 0.0, min_y = 1e9, vol_m3 = 0.0;
        int32_t spill_outlet = -1;
    };

    std::vector<double> hfill(htotal, -1e9), harea_m2(htotal, 0.0), hq_yr_m3(htotal, 0.0);
    std::vector<int32_t> flood_parent(htotal, -1), recv(htotal, -1), topo_order;
    std::vector<RawBasin> raw_basins;
    const double year_seconds = cfg.get("local.seconds_per_year", 336.0 * 86400.0);

    // 阶段 3.0：5 轮「非规则多向流功率下切 + 谷坡侧向松弛收拢」正向成谷演化（彻底把平缓高原平行坡水收拢进真实树枝状弯曲河谷！）
    {
        std::vector<uint8_t> closed(htotal, 0);
        using PQItem = std::pair<double, int32_t>;
        for (int ep = 0; ep < 5; ++ep) {
            hfill = hh;
            std::fill(closed.begin(), closed.end(), 0);
            std::fill(flood_parent.begin(), flood_parent.end(), -1);
            std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;
            for (size_t k = 0; k < htotal; ++k) {
                if (hbound[k]) {
                    closed[k] = 1;
                    pq.push({hh[k], int32_t(k)});
                }
            }
            topo_order.clear();
            topo_order.reserve(htotal);
            while (!pq.empty()) {
                const auto [elev, k] = pq.top();
                pq.pop();
                topo_order.push_back(k);
                for (int32_t e = g_off[k]; e < g_off[k + 1]; ++e) {
                    const int32_t j = g_nbr[e];
                    if (!hland[j] || closed[j]) continue;
                    closed[j] = 1;
                    flood_parent[j] = k;
                    hfill[j] = std::max(hh[j], elev + 1e-4);
                    pq.push({hfill[j], j});
                }
            }
            std::sort(topo_order.begin(), topo_order.end(), [&](int32_t a, int32_t b) {
                return hfill[a] != hfill[b] ? hfill[a] < hfill[b] : a < b;
            });
            std::fill(hq_yr_m3.begin(), hq_yr_m3.end(), 0.0);
            for (int32_t k : topo_order) hq_yr_m3[k] = hex_cell_area_m2 * hrunoff[k];

            const double slope_exp = (ep < 2) ? 2.2 : 5.2;
            for (auto it = topo_order.rbegin(); it != topo_order.rend(); ++it) {
                const int32_t k = *it;
                if (hbound[k]) continue;
                int32_t downs[8];
                double weights[8];
                int nd = 0;
                double wsum = 0.0;
                for (int32_t e = g_off[k]; e < g_off[k + 1] && nd < 8; ++e) {
                    const int32_t j = g_nbr[e];
                    if (hfill[j] < hfill[k]) {
                        const double s = (hfill[k] - hfill[j]) / double(g_dist[e]);
                        const double w = std::pow(std::max(1e-7, s), slope_exp);
                        downs[nd] = j;
                        weights[nd] = w;
                        wsum += w;
                        ++nd;
                    }
                }
                if (wsum > 0.0) {
                    for (int i = 0; i < nd; ++i) hq_yr_m3[downs[i]] += hq_yr_m3[k] * (weights[i] / wsum);
                } else if (flood_parent[k] >= 0) {
                    hq_yr_m3[flood_parent[k]] += hq_yr_m3[k];
                }
            }

            // 流功率侵蚀下切 Δz ∝ -K_lith * Q^0.48 * S^0.36（软泥灰岩/断裂带优先成谷，硬灰岩/辉长岩突成山嘴迫使河谷绕弯！）
            for (int32_t k : topo_order) {
                if (hbound[k]) continue;
                const double q_m3s = hq_yr_m3[k] / year_seconds;
                if (q_m3s < 0.028) continue;
                double max_s = 0.0012;
                for (int32_t e = g_off[k]; e < g_off[k + 1]; ++e) {
                    const int32_t j = g_nbr[e];
                    if (hfill[j] < hfill[k]) {
                        max_s = std::max(max_s, (hfill[k] - hfill[j]) / double(g_dist[e]));
                    }
                }
                double k_lith = 1.0;
                switch (hlith[k]) {
                    case LI_MARL: k_lith = 1.38; break;
                    case LI_SERP: k_lith = 1.08; break;
                    case LI_LIME: k_lith = 0.78; break;
                    case LI_GABBRO: k_lith = 0.60; break;
                    default: k_lith = 0.90; break;
                }
                k_lith *= meso.erodibility_mult(hx[k], hz[k]);
                const double inc = std::clamp(1.85 * k_lith * std::pow(q_m3s, 0.48) * std::pow(std::min(0.14, max_s), 0.36), 0.0, 5.6);
                hh[k] = std::max(body.rim_m + 0.5, hh[k] - 0.44 * inc);
            }

            // 谷坡侧向重力松弛（2 轮扩散使下切主谷两侧 150~300m 坡面向主谷倾斜，彻底袭夺相邻平行细流！）
            std::vector<double> h_next = hh;
            for (int pass = 0; pass < 2; ++pass) {
                for (int32_t k : topo_order) {
                    if (hbound[k]) continue;
                    double pull = 0.0;
                    int cnt = 0;
                    for (int32_t e = g_off[k]; e < g_off[k + 1]; ++e) {
                        const int32_t j = g_nbr[e];
                        const double allow = hh[j] + 0.030 * double(g_dist[e]);
                        if (hh[k] > allow) {
                            pull += (hh[k] - allow);
                            ++cnt;
                        }
                    }
                    if (cnt > 0) h_next[k] = hh[k] - 0.30 * (pull / double(cnt));
                }
                hh.swap(h_next);
            }
        }

        // 将正向演化形成的树枝状弯曲河谷与冲积谷底平滑写回 100 m B 样条控制场（使全岛山体等高线真正顺河谷弯曲收拢！）
        std::vector<double> ctrl_val_sum(n_ctrl, 0.0), ctrl_val_w(n_ctrl, 0.0);
        for (int32_t k : topo_order) {
            const double delta = hh[k] - hh_init[k];
            const double uf = (hx[k] - body.x0_m) / body.spacing_m;
            const double vf = (hz[k] - body.z0_m) / body.spacing_m;
            const int c_mid = int(std::lround(uf)), r_mid = int(std::lround(vf));
            for (int dr = -1; dr <= 1; ++dr) {
                const int r = r_mid + dr;
                if (r < 0 || r >= body.rows) continue;
                for (int dc = -1; dc <= 1; ++dc) {
                    const int c = c_mid + dc;
                    if (c < 0 || c >= body.cols) continue;
                    const double d2 = (double(c) - uf) * (double(c) - uf) + (double(r) - vf) * (double(r) - vf);
                    const double w = std::exp(-d2 * 1.15);
                    const size_t lk = size_t(r) * body.cols + c;
                    ctrl_val_sum[lk] += w * delta;
                    ctrl_val_w[lk] += w;
                }
            }
        }
        for (size_t lk = 0; lk < n_ctrl; ++lk) {
            if (!land_mask[lk] || ctrl_val_w[lk] <= 1e-6) continue;
            const double d_val = ctrl_val_sum[lk] / ctrl_val_w[lk];
            const double sk = double(body.ctrl_skel_top_m[lk]) + 2.5;
            if (d_val < -0.05) {
                const double cut = -d_val;
                // 仅在真正集中下切的河谷底槽记录冲积砂砾（避免缓坡几厘米重力松弛误标为全岛冲积层）
                const double alluv_dep = (cut > 0.95) ? std::clamp(0.24 * (cut - 0.95), 0.0, 1.35) : 0.0;
                body.ctrl_rock_m[lk] = float(std::max(sk, double(body.ctrl_rock_m[lk]) - cut - 0.5 * alluv_dep));
                body.ctrl_soil_m[lk] = float(std::clamp(double(body.ctrl_soil_m[lk]) + 0.5 * alluv_dep, 0.0, 4.5));
                if (alluv_dep > 0.0) body.ctrl_alluvium_m[lk] = std::max(body.ctrl_alluvium_m[lk], float(alluv_dep));
            } else if (d_val > 0.05) {
                body.ctrl_rock_m[lk] = float(double(body.ctrl_rock_m[lk]) + 0.65 * d_val);
            }
        }
        smooth_control_field(body.ctrl_rock_m, land_mask, body.rows, body.cols, 1);
        extrapolate_outside_mask(body.ctrl_rock_m, land_mask, body.rows, body.cols, 3);
        extrapolate_outside_mask(body.ctrl_soil_m, land_mask, body.rows, body.cols, 3);
        extrapolate_outside_mask(body.ctrl_alluvium_m, land_mask, body.rows, body.cols, 3);
    }

    auto run_priority_flood_and_basins = [&](double min_dep_m) {
        hfill = hh;
        std::fill(flood_parent.begin(), flood_parent.end(), -1);
        std::fill(recv.begin(), recv.end(), -1);
        std::vector<uint8_t> closed(htotal, 0);
        using PQItem = std::pair<double, int32_t>;
        std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;

        for (size_t k = 0; k < htotal; ++k) {
            if (hbound[k]) {
                closed[k] = 1;
                pq.push({hh[k], int32_t(k)});
            }
        }
        topo_order.clear();
        topo_order.reserve(htotal);
        while (!pq.empty()) {
            const auto [elev, k] = pq.top();
            pq.pop();
            topo_order.push_back(k);
            for (int32_t e = g_off[k]; e < g_off[k + 1]; ++e) {
                const int32_t j = g_nbr[e];
                if (!hland[j] || closed[j]) continue;
                closed[j] = 1;
                flood_parent[j] = k;
                hfill[j] = std::max(hh[j], elev + 1e-4);
                pq.push({hfill[j], j});
            }
        }
        for (int32_t k : topo_order) {
            if (hbound[k]) continue;
            double best_s = 0.0;
            int32_t best_j = flood_parent[k];
            for (int32_t e = g_off[k]; e < g_off[k + 1]; ++e) {
                const int32_t j = g_nbr[e];
                if (!hland[j]) continue;
                const double s = (hfill[k] - hfill[j]) / std::max(1.0, double(g_dist[e]));
                if (s > best_s) {
                    best_s = s;
                    best_j = j;
                }
            }
            recv[k] = best_j;
        }
        std::sort(topo_order.begin(), topo_order.end(), [&](int32_t a, int32_t b) {
            return hfill[a] != hfill[b] ? hfill[a] < hfill[b] : a < b;
        });
        std::fill(harea_m2.begin(), harea_m2.end(), 0.0);
        std::fill(hq_yr_m3.begin(), hq_yr_m3.end(), 0.0);
        for (int32_t k : topo_order) {
            harea_m2[k] = hex_cell_area_m2;
            hq_yr_m3[k] = hex_cell_area_m2 * hrunoff[k];
        }
        for (auto it = topo_order.rbegin(); it != topo_order.rend(); ++it) {
            const int32_t k = *it;
            if (recv[k] >= 0) {
                harea_m2[recv[k]] += harea_m2[k];
                hq_yr_m3[recv[k]] += hq_yr_m3[k];
            }
        }

        raw_basins.clear();
        std::vector<int32_t> dep_label(htotal, -1);
        for (int32_t k : topo_order) {
            if (dep_label[k] >= 0 || hfill[k] - hh[k] <= min_dep_m) continue;
            const int32_t bid = int32_t(raw_basins.size());
            RawBasin rb;
            rb.spill_y = hfill[k];
            std::vector<int32_t> stack = {k};
            dep_label[k] = bid;
            while (!stack.empty()) {
                const int32_t cur = stack.back();
                stack.pop_back();
                rb.cells.push_back(cur);
                rb.min_y = std::min(rb.min_y, hh[cur]);
                rb.vol_m3 += (hfill[cur] - hh[cur]) * hex_cell_area_m2;
                for (int32_t e = g_off[cur]; e < g_off[cur + 1]; ++e) {
                    const int32_t j = g_nbr[e];
                    if (!hland[j]) continue;
                    if (dep_label[j] < 0 && hfill[j] - hh[j] > min_dep_m && std::abs(hfill[j] - rb.spill_y) < 0.38) {
                        dep_label[j] = bid;
                        stack.push_back(j);
                    } else if (hfill[j] <= rb.spill_y + 0.06 && hh[j] <= rb.spill_y + 0.06) {
                        if (rb.spill_outlet < 0 || harea_m2[j] > harea_m2[rb.spill_outlet]) rb.spill_outlet = j;
                    }
                }
            }
            raw_basins.push_back(std::move(rb));
        }
        std::sort(raw_basins.begin(), raw_basins.end(), [](const RawBasin& a, const RawBasin& b) {
            return a.vol_m3 > b.vol_m3;
        });
    };

    // 阶段 3A：在成谷后的连续场筛查洼地 → 泥沙淤平细碎小坑，并对大湖盆溢流鞍部执行正向流功率切口下切
    for (size_t k = 0; k < htotal; ++k) {
        if (hland[k]) hh[k] = eval_macro_ground(hx[k], hz[k]);
    }
    run_priority_flood_and_basins(0.14);

    std::vector<float> ctrl_fill_add(n_ctrl, 0.0f);
    std::vector<float> ctrl_sill_carve(n_ctrl, 0.0f);

    auto stamp_ctrl_max = [&](std::vector<float>& grid, double wx, double wz, double val, int rad_cells) {
        if (val <= 0.0) return;
        const double uf = (wx - body.x0_m) / body.spacing_m;
        const double vf = (wz - body.z0_m) / body.spacing_m;
        const int c_mid = int(std::lround(uf)), r_mid = int(std::lround(vf));
        for (int dr = -rad_cells; dr <= rad_cells; ++dr) {
            for (int dc = -rad_cells; dc <= rad_cells; ++dc) {
                const int r = r_mid + dr, c = c_mid + dc;
                if (r < 0 || r >= body.rows || c < 0 || c >= body.cols) continue;
                const double dist = std::hypot(double(c) - uf, double(r) - vf);
                const double w = (rad_cells == 0) ? 1.0 : std::max(0.0, 1.0 - dist / (rad_cells + 0.65));
                const size_t lk = size_t(r) * body.cols + c;
                grid[lk] = std::max(grid[lk], float(val * w));
            }
        }
    };

    // 河网按成湖前含沙水流可能打通的排水路径编号。与真实清水切槛分开，
    // 避免仅因清水下切减弱而重排汇流关系、跨谷挪动历史测站。
    std::vector<float> route_cut(n_ctrl), sediment(n_ctrl);
    auto incise = [&](std::vector<float>& cut, int cur, double target_spill) {
        double march_m = 0.;
        for (int step = 0; step < 84 && cur >= 0; ++step) {
            const double desired_y = target_spill - .001 * march_m;
            if (step > 4 && hh[cur] < desired_y - 1.2) break;
            stamp_ctrl_max(cut, hx[cur], hz[cur], std::max(0., hh[cur] - desired_y) * 1.18, 2);
            const int next = recv[cur];
            if (next < 0 || next == cur) break;
            march_m += std::hypot(hx[next] - hx[cur], hz[next] - hz[cur]);
            cur = next;
        }
    };
    for (const auto& rb : raw_basins) {
        const double area_m2 = double(rb.cells.size()) * hex_cell_area_m2;
        const double depth_m = rb.spill_y - rb.min_y;
        const int32_t out_cell = rb.spill_outlet;
        const double q_in_m3s = out_cell >= 0 ? hq_yr_m3[out_cell] / year_seconds : 0.0;
        const bool large_basin = (area_m2 >= 22000.0 && depth_m >= 0.90 && q_in_m3s >= 0.025);

        if (!large_basin) {
            // 细碎构造浅坑在 20 万年坡面冲积泥沙供给下自然淤平（消除满地随机微坑）
            for (int32_t cidx : rb.cells) {
                const double fill_dh = std::min(8.5, std::max(0.0, hfill[cidx] - hh[cidx])) * 1.12;
                stamp_ctrl_max(ctrl_fill_add, hx[cidx], hz[cidx], fill_dh, 1);
            }
            continue;
        }

        // 沉沙后的清水切槛受抗蚀岩性和洼深双重约束。功率律给潜在下切，
        // tanh 将下切连续限制在硬岩 15%、软岩 25% 及有限的风化皮厚度内。
        const double cover = eval_bspline(body.ctrl_soil_m, body.rows, body.cols,
            (hx[out_cell] - body.x0_m) / body.spacing_m, (hz[out_cell] - body.z0_m) / body.spacing_m, body.spacing_m);
        const bool hard = hlith[out_cell] == LI_LIME || hlith[out_cell] == LI_GABBRO;
        const double resist = hard ? 1. - smoothstep3(cover / std::max(.1, .25 * depth_m)) : 0.;
        const double incision_limit = std::min((.25 - .10 * resist) * depth_m, 2. - resist);
        const double potential = (1.46 - .75 * resist) * std::pow(q_in_m3s, .40);
        const double sill_incision_m = incision_limit * std::tanh(potential / incision_limit);
        const double target_spill = rb.spill_y - sill_incision_m;

        // 只作路由势。清水期地表不使用输沙期的冲刷深度。
        const double transport = std::clamp(1.46 * std::pow(std::max(.03, q_in_m3s), .40), .22, .72 * depth_m);
        incise(route_cut, out_cell, rb.spill_y - transport);
        incise(ctrl_sill_carve, out_cell, target_spill);

        // 供沙按集水面积折算为面负荷。以径流通量代表搬运能力，
        // 土层供给和剩余洼深双重限幅，优先落在有汇流的入湖缓坡。
        const double load = hq_yr_m3[out_cell] / area_m2;
        const double deposit = std::min(.12 * depth_m, .45 * load / (load + 100.));
        for (int32_t k : rb.cells) {
            const double delta = std::sqrt(hq_yr_m3[k] / hq_yr_m3[out_cell]);
            const double depth = std::max(0., target_spill - hh[k]);
            const double amount = deposit * (.15 + .85 * std::min(1., delta) * (1. - depth / depth_m));
            stamp_ctrl_max(sediment, hx[k], hz[k], std::min(.2 * depth, amount), 1);
        }
    }

    auto shape_controls = [&](const std::vector<float>& cuts, bool depositing) {
        // 平滑沉积，未受沉积影响的湖底保留平滑前低点。
        const auto soil_before = body.ctrl_soil_m;
        for (size_t lk = 0; lk < n_ctrl; ++lk) {
            if (!land_mask[lk]) continue;
            if (depositing) ctrl_fill_add[lk] = std::max(ctrl_fill_add[lk], sediment[lk]);
            if (ctrl_fill_add[lk] > 0.0f) {
                body.ctrl_soil_m[lk] += ctrl_fill_add[lk];
                body.ctrl_alluvium_m[lk] = std::max(body.ctrl_alluvium_m[lk], ctrl_fill_add[lk]);
            }
        }
        smooth_control_field(body.ctrl_soil_m, land_mask, body.rows, body.cols, 1);
        smooth_control_field(body.ctrl_alluvium_m, land_mask, body.rows, body.cols, 1);

        for (size_t lk = 0; lk < n_ctrl; ++lk) {
            if (depositing && sediment[lk] > 0.)
                body.ctrl_soil_m[lk] = std::min(body.ctrl_soil_m[lk], soil_before[lk] + ctrl_fill_add[lk]);
            if (!land_mask[lk] || cuts[lk] <= 0.0f) continue;
            const double sk = body.ctrl_skel_top_m[lk] + 2.0;
            double remain = cuts[lk];
            const double soil_take = std::min(double(body.ctrl_soil_m[lk]), remain * 0.50);
            body.ctrl_soil_m[lk] = float(std::max(0.0, double(body.ctrl_soil_m[lk]) - soil_take));
            remain -= soil_take;
            body.ctrl_rock_m[lk] = float(std::max(sk, double(body.ctrl_rock_m[lk]) - remain));
        }
        // 再次执行陡坡重力休止角剥离，防止平滑核把邻格残积土重新抹回 >16° 的硬岩陡崖控制点
        for (int r = 0; r < body.rows; ++r) {
            for (int c = 0; c < body.cols; ++c) {
                const size_t lk = size_t(r) * body.cols + c;
                if (!land_mask[lk]) continue;
                const int c0 = std::max(0, c - 1), c1 = std::min(body.cols - 1, c + 1);
                const int r0 = std::max(0, r - 1), r1 = std::min(body.rows - 1, r + 1);
                const double rx = (body.ctrl_rock_m[size_t(r) * body.cols + c1] - body.ctrl_rock_m[size_t(r) * body.cols + c0]) /
                                  (std::max(1, c1 - c0) * body.spacing_m);
                const double rz = (body.ctrl_rock_m[size_t(r1) * body.cols + c] - body.ctrl_rock_m[size_t(r0) * body.cols + c]) /
                                  (std::max(1, r1 - r0) * body.spacing_m);
                const double r_slope = std::hypot(rx, rz);
                const double strip2 = 1.0 - smoothstep3((r_slope - 0.16) / 0.15);
                body.ctrl_soil_m[lk] = float(std::min(double(body.ctrl_soil_m[lk]), 4.2 * strip2));
            }
        }
        extrapolate_outside_mask(body.ctrl_rock_m, land_mask, body.rows, body.cols, 3);
        extrapolate_outside_mask(body.ctrl_soil_m, land_mask, body.rows, body.cols, 3);
        extrapolate_outside_mask(body.ctrl_alluvium_m, land_mask, body.rows, body.cols, 3);
    };
    auto pre_rock = body.ctrl_rock_m, pre_soil = body.ctrl_soil_m, pre_cover = body.ctrl_alluvium_m;
    shape_controls(route_cut, false);
    for (size_t k = 0; k < htotal; ++k) {
        if (hland[k]) hh[k] = eval_macro_ground(hx[k], hz[k]);
    }
    run_priority_flood_and_basins(0.12);
    body.ctrl_rock_m.swap(pre_rock);
    body.ctrl_soil_m.swap(pre_soil);
    body.ctrl_alluvium_m.swap(pre_cover);
    shape_controls(ctrl_sill_carve, true);
    const auto route_y = [&](double x, double z) { return terrain_y(x, z, pre_rock, pre_soil); };

    // 相邻湖是独立控制体，不能沿汇水指针把上游整座湖当成下游湖湾。
    std::vector<uint8_t> reservoir(htotal, 0);
    for (const auto& rb : raw_basins) {
        if (rb.cells.size() * hex_cell_area_m2 < 20000. || rb.spill_y - rb.min_y < .8 ||
            rb.spill_outlet < 0 || hq_yr_m3[rb.spill_outlet] < .022 * year_seconds) continue;
        for (int k : rb.cells) reservoir[k] = 1;
    }
    std::vector<int32_t> cell_lake_id(htotal, -1);
    std::vector<int32_t> lake_outlet_cells;
    std::vector<LakeFloorGrid> lake_grids;
    std::vector<double> route_stage;
    std::vector<std::vector<std::array<double, 2>>> route_cores;
    const auto seed_basin = [](ContinuousLake& lake, std::vector<int>& frontier, const LakeFloorGrid& grid) {
        std::sort(frontier.begin(), frontier.end(), [&](int a, int b) {
            return grid.ground[a] != grid.ground[b] ? grid.ground[a] < grid.ground[b] : a < b;
        });
        constexpr double core_spacing = 56.0;
        for (int k : frontier) {
            if (grid.ground[k] >= lake.spill_m - 0.08) break;
            const auto q = grid.point(k);
            const bool covered = std::any_of(lake.core_pts.begin(), lake.core_pts.end(), [&](const auto& cp) {
                const double dx = q[0] - cp[0], dz = q[1] - cp[1];
                return dx * dx + dz * dz < core_spacing * core_spacing;
            });
            if (!covered) lake.core_pts.push_back(q);
            if (lake.core_pts.size() == 2400) break;
        }
    };
    auto nearest_hex = [&](double x, double z) {
        const int r0 = int(std::lround((z - north_m) / base_row_h));
        int best = -1;
        double best_d2 = std::numeric_limits<double>::infinity();
        for (int r = std::max(0, r0 - 2); r <= std::min(hrows - 1, r0 + 2); ++r) {
            const int c0 = int(std::lround((x - west_m) / base_step - 0.5 * (r & 1)));
            for (int c = std::max(0, c0 - 2); c <= std::min(hcols - 1, c0 + 2); ++c) {
                const int k = r * hcols + c;
                if (!hland[k]) continue;
                const double dx = x - hx[k], dz = z - hz[k];
                const double d2 = dx * dx + dz * dz;
                if (d2 < best_d2) { best_d2 = d2; best = k; }
            }
        }
        return best;
    };
    for (const auto& rb : raw_basins) {
        const double area_m2 = double(rb.cells.size()) * hex_cell_area_m2;
        const double depth_m = rb.spill_y - rb.min_y;
        const int32_t out_cell = rb.spill_outlet;
        const double catch_km2 = out_cell >= 0 ? harea_m2[out_cell] * 1e-6 : area_m2 * 1e-6;
        const double q_in_m3s = out_cell >= 0 ? hq_yr_m3[out_cell] / year_seconds : 0.0;

        // 保留鞍部下切后仍具备足够规模与正水文平衡的真实非凸山间湖盆
        const bool survives = (area_m2 >= 20000.0 && depth_m >= 0.80 && q_in_m3s >= 0.022);
        if (!survives) continue;

        ContinuousLake lake;
        lake.id = int(body.lakes.size());
        const double lift = eval_macro_ground(hx[out_cell], hz[out_cell]) - hh[out_cell];
        lake.spill_m = std::floor((rb.spill_y + lift) * 100.0) / 100.0;
        lake.floor_m = rb.min_y;
        lake.west = 1e18; lake.east = -1e18; lake.north = 1e18; lake.south = -1e18;
        double sx = 0.0, sz = 0.0, wsum = 0.0;
        std::vector<int32_t> sorted_cells = rb.cells;
        std::sort(sorted_cells.begin(), sorted_cells.end(), [&](int32_t a, int32_t b) { return hh[a] < hh[b]; });

        for (int32_t cidx : rb.cells) {
            const double w = std::max(0.1, rb.spill_y - hh[cidx]);
            sx += w * hx[cidx];
            sz += w * hz[cidx];
            wsum += w;
            lake.west = std::min(lake.west, hx[cidx] - base_step);
            lake.east = std::max(lake.east, hx[cidx] + base_step);
            lake.north = std::min(lake.north, hz[cidx] - base_row_h);
            lake.south = std::max(lake.south, hz[cidx] + base_row_h);
        }
        lake.cx = wsum > 0.0 ? sx / wsum : hx[sorted_cells[0]];
        lake.cz = wsum > 0.0 ? sz / wsum : hz[sorted_cells[0]];
        lake.outlet_x = out_cell >= 0 ? hx[out_cell] : lake.east;
        lake.outlet_z = out_cell >= 0 ? hz[out_cell] : lake.cz;
        lake.total_area_km2 = catch_km2;
        lake.direct_area_km2 = std::max(area_m2 * 1e-6, 0.25 * catch_km2);
        lake.mean_inflow_m3s = q_in_m3s;
        lake.max_area_m2 = area_m2;

        const double grid_step = bounded_lake_grid_step(lake.east - lake.west + 720.0,
            lake.south - lake.north + 720.0, ContinuousLake::basin_step_m);
        LakeFloorGrid grid{lake.west - 360.0, lake.north - 360.0,
                           int(std::ceil((lake.east - lake.west + 720.0) / grid_step)) + 1,
                           int(std::ceil((lake.south - lake.north + 720.0) / grid_step)) + 1,
                           {}, grid_step};
        const int grid_size = grid.cols * grid.rows;
        grid.ground.resize(grid_size);
        std::vector<LakeDrainage> coarse_drainage(htotal, LakeDrainage::exterior);
        for (int k : rb.cells) coarse_drainage[k] = LakeDrainage::depression;
        for (int k : topo_order) {
            if (!reservoir[k] && coarse_drainage[k] == LakeDrainage::exterior && recv[k] >= 0 &&
                coarse_drainage[recv[k]] != LakeDrainage::exterior) coarse_drainage[k] = LakeDrainage::catchment;
        }
        std::vector<LakeDrainage> drainage(grid_size, LakeDrainage::ocean);
        for (int k = 0; k < grid_size; ++k) {
            const auto q = grid.point(k);
            grid.ground[k] = eval_macro_ground(q[0], q[1]);
            const double u = (q[0] - body.x0_m) / body.spacing_m;
            const double v = (q[1] - body.z0_m) / body.spacing_m;
            if (eval_bspline(body.ctrl_coast_m, body.rows, body.cols, u, v, body.spacing_m) <= 0.0) continue;
            const int source = nearest_hex(q[0], q[1]);
            if (source >= 0) drainage[k] = coarse_drainage[source];
        }
        std::array<int, 4> outlet_branch;
        int branch = out_cell;
        for (auto& cell : outlet_branch) {
            cell = branch;
            if (branch >= 0) branch = recv[branch];
        }
        const auto accepts_escape = [&](double x, double z) {
            if (out_cell < 0 || std::hypot(x - hx[out_cell], z - hz[out_cell]) > 2.5 * base_step) return false;
            // 细鞍部沿原始下泄支线搜索，避免在相邻流域找到几何上更低的鞍口。
            int k = nearest_hex(x, z);
            for (int i = 0; k >= 0 && i < 4; ++i, k = recv[k]) {
                if (std::find(outlet_branch.begin(), outlet_branch.end(), k) != outlet_branch.end()) return true;
            }
            return false;
        };
        // 同一宽谷里常有多个极近的鞍部。若旧排水路径仍在实测过水断面内，
        // 沿用已发育河床的出水方向，避免新旧肩部几厘米之差把河心横移整条河谷。
        auto source = lake;
        source.spill_m = std::floor(rb.spill_y * 100.) / 100.;
        auto paths = grid;
        for (int k = 0; k < grid_size; ++k) {
            const auto p = grid.point(k);
            paths.ground[k] = route_y(p[0], p[1]);
        }
        auto route_cells = calibrate_lake_floor(source, paths, drainage, route_y, accepts_escape);
        auto frontier = calibrate_lake_floor(lake, grid, drainage, eval_macro_ground, accepts_escape);
        const double pass_y = eval_macro_ground(source.outlet_x, source.outlet_z);
        if (std::abs(pass_y - lake.spill_m) < .4) {
            lake.outlet_x = source.outlet_x;
            lake.outlet_z = source.outlet_z;
            lake.spill_m = std::min(lake.spill_m, pass_y);
        }
        const double cell_area = grid_step * grid_step;
        lake.max_area_m2 = double(std::count_if(frontier.begin(), frontier.end(), [&](int k) {
            return grid.ground[k] < lake.spill_m && grid.flood_crest[k] <= lake.spill_m;
        })) * cell_area;
        if (frontier.empty() || lake.spill_m - lake.floor_m < 0.65 || lake.max_area_m2 < 20000.0) continue;
        lake.level_curve_m[kLakeSpillKnot] = lake.spill_m;
        lake.level_curve_m.back() = lake.spill_m + 1.5;
        for (int k : rb.cells) cell_lake_id[k] = lake.id;
        lake.west = lake.north = std::numeric_limits<double>::infinity();
        lake.east = lake.south = -std::numeric_limits<double>::infinity();
        for (const int k : frontier) {
            const auto q = grid.point(k);
            lake.west = std::min(lake.west, q[0]);
            lake.east = std::max(lake.east, q[0]);
            lake.north = std::min(lake.north, q[1]);
            lake.south = std::max(lake.south, q[1]);
        }
        for (int k = 0; k < grid_size; ++k) {
            if (drainage[k] != LakeDrainage::exterior) continue;
            const auto p = grid.point(k);
            const int other = nearest_hex(p[0], p[1]);
            if (other >= 0 && reservoir[other]) drainage[k] = LakeDrainage::neighbor;
        }
        trace_lake_basin(lake, grid, frontier, drainage, eval_macro_ground);
        // 沿鞍顶最小曲率方向的法线量横断面。候选方向中谷肩抬升最快者为横向。
        // 超出两倍造床宽的漫滩不视作全流速断面，按堰流的 h^(3/2) 折算有效宽。
        const double channel = bankfull_width(q_in_m3s * kBankfullMult, 1.);
        const auto bed = [&](double a, double n) {
            return eval_macro_ground(lake.outlet_x + n * std::cos(a), lake.outlet_z + n * std::sin(a));
        };
        double angle = 0., rise = -1.e30;
        for (int j = 0; j < 16; ++j) {
            const double a = j * kPi / 16.;
            const double y = bed(a, channel) + bed(a, -channel);
            if (y > rise) { rise = y; angle = a; }
        }
        double effective = 0.;
        for (double sign : {-1., 1.}) {
            for (double n = .25; n < channel; n += .5) {
                const double r = std::clamp(1. - (bed(angle, sign*n) - lake.spill_m) / .4, 0., 1.);
                if (r == 0.) break;
                effective += .5 * r * std::sqrt(r);
            }
        }
        lake.outlet_width_m = std::max(channel, effective);
        lake.west -= 96.0; lake.east += 96.0;
        lake.north -= 96.0; lake.south += 96.0;

        seed_basin(lake, frontier, grid);
        seed_basin(source, route_cells, paths);
        route_cores.push_back(source.core_pts.empty() ? lake.core_pts : std::move(source.core_pts));

        // 先积分盆底到溢口的八档，再加一档暴雨超高。第七档即满溢库容。
        for (size_t s = 0; s < lake.level_curve_m.size(); ++s) {
            const double lv = s < kLakeSpillKnot
                ? lake.floor_m + (lake.spill_m - lake.floor_m) * (double(s) / kLakeSpillKnot)
                : lake.spill_m + (s - kLakeSpillKnot) * 1.5;
            lake.level_curve_m[s] = lv;
            double a_s = 0.0, v_s = 0.0;
            for (int k : frontier) {
                const double bed_c = grid.ground[k];
                if (lv > bed_c && lv >= grid.flood_crest[k]) {
                    a_s += cell_area;
                    v_s += cell_area * (lv - bed_c);
                }
            }
            lake.area_curve_m2[s] = a_s;
            lake.vol_curve_m3[s] = v_s;
        }
        lake.max_volume_m3 = std::max(100.0, lake.vol_curve_m3[kLakeSpillKnot]);

        route_stage.push_back(source.spill_m);
        lake_outlet_cells.push_back(out_cell);
        lake_grids.push_back(std::move(grid));
        body.lakes.push_back(std::move(lake));
    }

    // 5. 提取常流河网骨架并执行「同谷近距并流归并 + 物理延迟曲率侧向迁移真曲流 + 复合内槽潭滩冲淤」
    //    提高常流起槽门槛（源头细沟平时干涸不留几厘米假水条，水量集中进真正的常流河；小岛自适应起流）
    const double island_area_m2 = double(topo_order.size()) * hex_cell_area_m2;
    double max_island_q_m3s = 1e-4;
    double max_catch_area_m2 = hex_cell_area_m2;
    for (int32_t k : topo_order) {
        max_island_q_m3s = std::max(max_island_q_m3s, hq_yr_m3[k] / year_seconds);
        max_catch_area_m2 = std::max(max_catch_area_m2, harea_m2[k]);
    }
    const double min_q_perennial = std::min(0.135, 0.25 * max_island_q_m3s);
    const double base_min_area_m2 = std::max(7.8e5, cfg.get("hydro.stream_min_km2", 0.65) * 1.2e6);
    const double min_stream_area_m2 = std::min(base_min_area_m2,
                                               std::max(4.0e4, std::min(0.008 * island_area_m2, 0.14 * max_catch_area_m2)));
    std::vector<uint8_t> is_chan(htotal, 0);
    for (int32_t k : topo_order) {
        const double q_here = hq_yr_m3[k] / year_seconds;
        if (harea_m2[k] >= min_stream_area_m2 && q_here >= min_q_perennial && cell_lake_id[k] < 0) is_chan[k] = 1;
    }

    std::vector<int32_t> outlet_lake_id(htotal, -1);
    std::vector<double> pool_shore_y(body.lakes.size());
    for (size_t lid = 0; lid < lake_outlet_cells.size(); ++lid) {
        const auto& lake = body.lakes[lid];
        const double dry_season_inflow = 0.35 * lake.mean_inflow_m3s;
        const double dry_season_loss = kLakeLossMDay * 336.0 / year_seconds;
        pool_shore_y[lid] = std::max(lake.level_curve_m[1], lake_balance_level(lake, dry_season_inflow, dry_season_loss));
        for (int32_t k = lake_outlet_cells[lid]; k >= 0; k = recv[k]) {
            if (cell_lake_id[k] >= 0 && cell_lake_id[k] != int(lid)) break;
            if (!is_chan[k]) continue;
            if (outlet_lake_id[k] < 0) outlet_lake_id[k] = int32_t(lid);
            pool_shore_y[lid] = lake.spill_m;
            break;
        }
    }

    // 找每个河道格的最大汇水上游主支（用于把河网分解为连续长河段）
    std::vector<int32_t> best_up(htotal, -1);
    std::vector<int32_t> in_deg(htotal, 0);
    for (int32_t k : topo_order) {
        if (!is_chan[k]) continue;
        const int32_t d = recv[k];
        if (d >= 0 && is_chan[d] && outlet_lake_id[d] < 0) {
            ++in_deg[d];
            if (best_up[d] < 0 || hq_yr_m3[k] > hq_yr_m3[best_up[d]]) best_up[d] = k;
        }
    }

    std::vector<uint8_t> visited(htotal, 0);
    std::vector<int32_t> cell_reach(htotal, -1), cell_station(htotal, -1);
    // 同谷走廊所有权表：已建大河两侧谷底走廊内的次级并行流线进入谷底即刻并入主河，物理根绝“三条河并排走”！
    std::vector<int32_t> valley_owner_reach(htotal, -1), valley_owner_station(htotal, -1);
    std::vector<double> valley_owner_dist2(htotal, std::numeric_limits<double>::infinity());
    std::vector<uint8_t> reach_flow_dirty;
    std::vector<double> lake_flow_delta(body.lakes.size()), lake_area_delta(body.lakes.size());

    std::vector<int32_t> outlets;
    for (int32_t k : topo_order) {
        if (!is_chan[k]) continue;
        const int32_t d = recv[k];
        if (d < 0 || !is_chan[d]) outlets.push_back(k);
    }
    std::sort(outlets.begin(), outlets.end(), [&](int32_t a, int32_t b) { return hq_yr_m3[a] > hq_yr_m3[b]; });

    auto downhill_join = [&](double x, double z, double y, const RiverStation& dst) {
        if (dst.z_orig > y - 0.15 || y > dst.z_orig + 7.5) return false;
        for (double f : {0.2, 0.4, 0.6, 0.8}) {
            if (eval_macro_ground(x + f * (dst.x - x), z + f * (dst.z - z)) > y + 0.30) return false;
        }
        return true;
    };

    auto transfer_mean_flow = [&](int rid, int sid, int lid, double q, double area) {
        while (rid >= 0) {
            auto& target = body.reaches[rid];
            size_t first = size_t(std::max(0, sid));
            if (target.from_lake >= 0) {
                const auto& lake = body.lakes[target.from_lake];
                const double control = target.stations[lake_crest_station(target, lake)].s_m + 2.0;
                // 坡面来水属于槛下区间，不能改写湖内引线和控制槛的湖泊来水基准。
                while (first < target.stations.size() && target.stations[first].s_m <= control) ++first;
            }
            for (size_t si = first; si < target.stations.size(); ++si) {
                target.stations[si].q_mean_m3s += q;
                target.stations[si].area_km2 += area;
            }
            reach_flow_dirty[rid] = 1;
            lid = target.into_lake;
            sid = target.down_station;
            rid = target.down_reach;
        }
        if (lid >= 0) {
            lake_flow_delta[lid] += q;
            lake_area_delta[lid] += area;
        }
    };

    auto drains_to_lake = [&](int rid, int lid) {
        while (body.reaches[rid].down_reach >= 0) rid = body.reaches[rid].down_reach;
        return body.reaches[rid].into_lake == lid;
    };

    // 粗格跟踪完成后，细样条河线仍可能在谷底相遇。把已建细站按固定空间块登记。
    constexpr double join_cell = 128.0;
    constexpr double valley_distance = 110.0;
    const int join_cols = int(std::ceil(body.cols * body.spacing_m / join_cell));
    const int join_rows = int(std::ceil(body.rows * body.spacing_m / join_cell));
    struct JoinStation { int reach, station; };
    std::vector<std::vector<JoinStation>> join_bins(size_t(join_cols) * join_rows);
    auto join_column = [&](double x) { return std::clamp(int(std::floor((x - body.x0_m) / join_cell)), 0, join_cols - 1); };
    auto join_row = [&](double z) { return std::clamp(int(std::floor((z - body.z0_m) / join_cell)), 0, join_rows - 1); };
    auto visit_joins = [&](double x, double z, double radius, auto&& visit) {
        for (int r = join_row(z - radius); r <= join_row(z + radius); ++r) {
            for (int c = join_column(x - radius); c <= join_column(x + radius); ++c) {
                for (const auto& candidate : join_bins[size_t(r) * join_cols + c]) visit(candidate);
            }
        }
    };

    auto register_valley_corridor = [&](int rid) {
        const auto& rc = body.reaches[rid];
        const size_t first = rc.from_lake >= 0 ? lake_crest_station(rc, body.lakes[rc.from_lake]) + 1 : 0;
        // 预路由保留原消落带漫滩在粗格上的汇水范围，实际河口槽宽不参与改道。
        double high_s = std::numeric_limits<double>::infinity();
        if (rc.into_lake >= 0) {
            const auto& lake = body.lakes[rc.into_lake];
            const double high = std::min(lake.level_curve_m.back(), lake.spill_m + .7);
            size_t i = rc.stations.size() - 1;
            while (i > first && rc.stations[i-1].z_orig <= high) --i;
            const auto& b = rc.stations[i];
            high_s = b.s_m;
            if (i > first && b.z_orig < high) {
                const auto& a = rc.stations[i-1];
                high_s -= (b.s_m - a.s_m) * (high - b.z_orig) / (a.z_orig - b.z_orig);
            }
        }
        const double spread = std::clamp(8. * rc.stations.back().w_bf_m, 80., 180.);
        for (size_t si = first + first % 2; si < rc.stations.size(); si += 2) {
            const auto& st = rc.stations[si];
            // 共用湖湾的末端可在消落带内汇合。水下漫滩不能向陆上扩张集水走廊。
            const bool bay = rc.into_lake >= 0 && st.z_orig <= body.lakes[rc.into_lake].level_curve_m.back();
            const double low = 1. - smoothstep3((high_s - st.s_m) / spread);
            const double footprint = st.w_fp_m * (1. + (1.2 + low) * low);
            const double cap_r = std::clamp(1.1 * footprint + 95.0, 105.0, 220.0);
            const double cap_r2 = cap_r * cap_r;
            const int r_lo = std::clamp(int(std::floor((st.z - cap_r - north_m) / base_row_h)), 0, hrows - 1);
            const int r_hi = std::clamp(int(std::ceil((st.z + cap_r - north_m) / base_row_h)), 0, hrows - 1);
            const int c_lo = std::clamp(int(std::floor((st.x - cap_r - west_m) / base_step)) - 1, 0, hcols - 1);
            const int c_hi = std::clamp(int(std::ceil((st.x + cap_r - west_m) / base_step)) + 1, 0, hcols - 1);
            for (int rr = r_lo; rr <= r_hi; ++rr) {
                for (int cc = c_lo; cc <= c_hi; ++cc) {
                    const size_t hk = size_t(rr) * hcols + cc;
                    if (!hland[hk]) continue;
                    const double d2 = (hx[hk] - st.x) * (hx[hk] - st.x) + (hz[hk] - st.z) * (hz[hk] - st.z);
                    if (bay && hh[hk] > body.lakes[rc.into_lake].level_curve_m.back() &&
                        d2 > valley_distance * valley_distance) continue;
                    if (d2 > cap_r2 || d2 >= valley_owner_dist2[hk] ||
                        !downhill_join(hx[hk], hz[hk], hh[hk], st)) continue;
                    valley_owner_reach[hk] = rid;
                    valley_owner_station[hk] = int32_t(si);
                    valley_owner_dist2[hk] = d2;
                }
            }
        }
    };

    auto recompute_station_hydraulics = [&](ContinuousReach& reach, const std::vector<double>* junction_ceil = nullptr) {
        const int eff_sta = int(reach.stations.size());
        if (eff_sta < 2) return;

        for (int i = 0; i < eff_sta; ++i) {
            const int i0 = std::max(0, i - 1), i1 = std::min(eff_sta - 1, i + 1);
            const double dx = reach.stations[i1].x - reach.stations[i0].x;
            const double dz = reach.stations[i1].z - reach.stations[i0].z;
            const double dl = std::max(1e-6, std::hypot(dx, dz));
            reach.stations[i].tx = dx / dl;
            reach.stations[i].tz = dz / dl;
            if (i > 0 && i + 1 < eff_sta) {
                const double ax = reach.stations[i].x - reach.stations[i - 1].x;
                const double az = reach.stations[i].z - reach.stations[i - 1].z;
                const double bx = reach.stations[i + 1].x - reach.stations[i].x;
                const double bz = reach.stations[i + 1].z - reach.stations[i].z;
                const double la = std::max(1e-3, std::hypot(ax, az));
                const double lb = std::max(1e-3, std::hypot(bx, bz));
                const double cross = (ax * bz - az * bx) / (la * lb);
                reach.stations[i].curvature = 2.0 * cross / (la + lb);
            } else {
                reach.stations[i].curvature = 0.0;
            }
        }

        const int outlet_station = reach.from_lake >= 0
            ? int(lake_crest_station(reach, body.lakes[reach.from_lake])) : -1;
        // 正向顺流单调下切均衡纵剖面：确保平岸水面线处处低于两侧真实谷底地面
        std::vector<double> valley_ceil(eff_sta);
        valley_ceil[0] = junction_ceil ? std::min(reach.stations[0].z_orig, (*junction_ceil)[0]) : reach.stations[0].z_orig;
        if (reach.from_lake >= 0) {
            valley_ceil[0] = std::min(valley_ceil[0], body.lakes[reach.from_lake].spill_m + 0.15);
        }
        for (int i = 1; i < eff_sta; ++i) {
            const double step_l = std::max(1.0, reach.stations[i].s_m - reach.stations[i - 1].s_m);
            valley_ceil[i] = std::min(reach.stations[i].z_orig, valley_ceil[i - 1] - 0.00028 * step_l);
            if (i == outlet_station) valley_ceil[i] = body.lakes[reach.from_lake].spill_m;
            if (junction_ceil) valley_ceil[i] = std::min(valley_ceil[i], (*junction_ceil)[i]);
        }

        std::vector<double> bankfull_profile(eff_sta);
        for (int i = 0; i < eff_sta; ++i) {
            const double q_m = reach.stations[i].q_mean_m3s;
            const double incise_below_valley = std::clamp(0.38 + 0.36 * std::pow(std::max(0.03, q_m), 0.30), 0.38, 2.05);
            bankfull_profile[i] = valley_ceil[i] - incise_below_valley;
        }
        for (int i = 1; i < eff_sta; ++i) {
            const double step_l = std::max(1.0, reach.stations[i].s_m - reach.stations[i - 1].s_m);
            if (i <= outlet_station) continue;
            bankfull_profile[i] = std::min(bankfull_profile[i], bankfull_profile[i - 1] - 0.00048 * step_l);
        }
        if (reach.down_reach >= 0 && reach.down_station >= 0) {
            const auto& join = body.reaches[reach.down_reach].stations[reach.down_station];
            const double target_end = join.z_thalweg + join.d_max_m;
            const double drop_end = std::max(0.0, bankfull_profile.back() - target_end);
            if (drop_end > 0.0) {
                const double blend_len = std::min(reach.length_m, 230.0);
                for (int i = 0; i < eff_sta; ++i) {
                    const double rem = reach.length_m - reach.stations[i].s_m;
                    if (rem < blend_len) {
                        bankfull_profile[i] -= drop_end * smoothstep3(1.0 - rem / std::max(1.0, blend_len));
                    }
                }
            }
        }
        for (int i = 1; i < eff_sta; ++i) {
            const double step_l = std::max(1.0, reach.stations[i].s_m - reach.stations[i - 1].s_m);
            if (i <= outlet_station) continue;
            bankfull_profile[i] = std::min(bankfull_profile[i], bankfull_profile[i - 1] - 0.00038 * step_l);
        }

        // 计算每站复合断面平岸宽深、真实弯道凹岸环流掏深、支流交汇冲刷潭与砾石交错边滩浅滩槛
        std::vector<double> raw_dmax(eff_sta, 0.75);
        for (int i = 0; i < eff_sta; ++i) {
            auto& st = reach.stations[i];
            const int i0 = std::max(0, i - 2), i1 = std::min(eff_sta - 1, i + 2);
            const double ds_span = std::max(1.0, reach.stations[i1].s_m - reach.stations[i0].s_m);
            st.slope = std::clamp((bankfull_profile[i0] - bankfull_profile[i1]) / ds_span, kValleySlope, 0.11);
            st.q_bf_m3s = st.q_mean_m3s * (reach.is_ephemeral ? kFrequentFlood : kBankfullMult);

            const double u = (st.x - body.x0_m) / body.spacing_m;
            const double v = (st.z - body.z0_m) / body.spacing_m;
            const double top_s = eval_bspline(body.ctrl_strat_top_m, body.rows, body.cols, u, v, body.spacing_m);
            const double skel_s = eval_bspline(body.ctrl_skel_top_m, body.rows, body.cols, u, v, body.spacing_m);
            st.lith = lith_at(bankfull_profile[i] - 1.5, top_s, skel_s, body.strat);

            const bool hard_rock = (st.lith == LI_LIME || st.lith == LI_GABBRO);
            const double conf_k = hard_rock ? 0.80 : 1.00;
            const double n_bf = channel_roughness(st.slope);
            if (reach.is_ephemeral) {
                // 上游暴雨临时山溪：浅宽自然草砾山沟，无常年冲刷深潭与托水槛，雨停即干
                st.w_bf_m = std::max(1.8, 1.88 * std::pow(st.q_bf_m3s, 0.42) * conf_k);
                st.w_fp_m = st.w_bf_m + std::min(9.0, 2.8 * std::pow(std::max(0.08, st.area_km2), 0.30) /
                                                        (1.0 + std::pow(st.slope / 0.024, 2.0)));
                st.d_bf_m = std::max(0.42, 0.76 * std::pow((n_bf * st.q_bf_m3s) / (0.38 * st.w_bf_m * std::sqrt(st.slope)), 0.60));
                raw_dmax[i] = std::clamp(st.d_bf_m * 1.12, 0.42, 1.30);
                const double bend_dim = std::abs(st.curvature) * st.w_bf_m;
                const double sign_k = (st.curvature >= 0.0) ? -1.0 : 1.0;
                st.asymmetry = sign_k * 0.25 * std::tanh(3.5 * bend_dim);
                st.hard_left = false;
                st.hard_right = false;
                const double tau = 1000.0 * 9.81 * st.d_bf_m * st.slope;
                st.d50_mm = std::clamp(tau / (0.047 * 1650.0 * 9.81) * 1000.0, 2.0, 140.0);
                continue;
            }
            // 常流宽度取造床流量的水力几何。只有岩层硬且坡降较大才按峡谷收窄。
            const double confinement = 1. - (1. - conf_k) * smoothstep5((st.slope - .02) / .06);
            st.w_bf_m = bankfull_width(st.q_bf_m3s, confinement);
            st.w_fp_m = st.w_bf_m + std::min(44.0, 9.0 * std::pow(std::max(0.15, st.area_km2), 0.34) * conf_k /
                                                    (1.0 + std::pow(st.slope / 0.016, 2.0)));

            st.d_bf_m = bankfull_mean_depth(st.w_bf_m, st.slope, st.q_bf_m3s);

            const double bend_dim = std::abs(st.curvature) * st.w_bf_m;
            const double bend_scour = std::tanh(4.2 * bend_dim);
            double conf_scour = 0.0;
            const int look_back = std::max(0, i - 6);
            if (st.q_mean_m3s > reach.stations[look_back].q_mean_m3s * 1.14) {
                const double jump_ratio = (st.q_mean_m3s - reach.stations[look_back].q_mean_m3s) / std::max(0.05, st.q_mean_m3s);
                conf_scour = std::clamp(1.42 * jump_ratio, 0.0, 0.68);
            }
            const double bar_relief = (1.0 - 0.65 * bend_scour) * 0.32 * (bank_erodibility(st.x, st.z, st.w_bf_m) - 1.0);
            const double hard_scour = hard_rock ? 0.32 : 0.10;
            // bank_shape(u) + bank_shape(1-u) == 1，直槽有效断面的均深为中心深度的一半。
            const double shape_mult = 2.0 + (0.86 + hard_scour) * bend_scour + conf_scour + bar_relief;
            raw_dmax[i] = st.d_bf_m * shape_mult;

            const double sign_k = (st.curvature >= 0.0) ? -1.0 : 1.0;
            st.asymmetry = sign_k * 0.46 * bend_scour;
            st.hard_left = hard_rock && st.asymmetry > 0.05;
            st.hard_right = hard_rock && st.asymmetry < -0.05;

            const double tau = 1000.0 * 9.81 * st.d_bf_m * st.slope;
            st.d50_mm = std::clamp(tau / (0.047 * 1650.0 * 9.81) * 1000.0, 2.0, 180.0);
        }

        std::vector<double> sm_dmax = raw_dmax;
        for (int pass = 0; pass < 3; ++pass) {
            for (int i = 1; i + 1 < eff_sta; ++i) {
                sm_dmax[i] = 0.24 * raw_dmax[i - 1] + 0.52 * raw_dmax[i] + 0.24 * raw_dmax[i + 1];
            }
            raw_dmax = sm_dmax;
        }
        for (int i = 0; i < eff_sta; ++i) {
            auto& st = reach.stations[i];
            st.d_max_m = raw_dmax[i];
            if (!reach.is_ephemeral) limit_alluvial_depth(st);
            st.z_thalweg = bankfull_profile[i] - st.d_max_m;
            const double u = (st.x - body.x0_m) / body.spacing_m;
            const double v = (st.z - body.z0_m) / body.spacing_m;
            const double skel_s = eval_bspline(body.ctrl_skel_top_m, body.rows, body.cols, u, v, body.spacing_m);
            const bool hard_rock = (st.lith == LI_LIME || st.lith == LI_GABBRO);
            const double bend_scour = std::tanh(4.2 * std::abs(st.curvature) * st.w_bf_m);
            const double bed_alluv = hard_rock ? (0.15 + 0.25 * (1.0 - bend_scour)) : (0.45 + 0.55 * (1.0 - bend_scour));
            st.z_rock_bed = std::max(skel_s, st.z_thalweg - bed_alluv);
        }

        const int bay_lake = receiving_bay(body, reach);
        if (bay_lake >= 0 && junction_ceil) {
            const auto& lake = body.lakes[bay_lake];
            settle_lake_inlet(reach, pool_shore_y[bay_lake], lake, outlet_station, eval_macro_ground);
        }

        if (outlet_station >= 0 && junction_ceil) {
            const auto& lake = body.lakes[reach.from_lake];
            const auto& crest = reach.stations[outlet_station];
            const double crest_s = crest.s_m;
            const double throat = std::max(1., lake.outlet_width_m);
            const double approach = std::clamp(2. * throat, 15., 30.);
            const double run = std::max(approach, 2. * crest.w_bf_m);
            const double start_y = std::min(lake.spill_m, reach.stations.front().z_orig);
            double bed_up = start_y;
            for (int i = 0; i < eff_sta; ++i) {
                auto& st = reach.stations[i];
                const double s = st.s_m - crest_s;
                if (s >= run) break;
                const double f = smoothstep3(s / run);
                const double funnel = smoothstep3(-s / approach);
                // 从湖内低点接到真实鞍部。门槛本身既不削低也不垫高，堰下按现有冲刷槽收束。
                const double head = lake.spill_m - start_y;
                const double ramp = smoothstep3(st.s_m / std::max(1.e-6, crest_s));
                const double guided = start_y + head * ramp;
                const double bed = i == outlet_station ? lake.spill_m : i < outlet_station ? std::min(st.z_orig, std::max(bed_up, guided)) :
                    std::min(st.z_orig, lake.spill_m + f * (st.z_thalweg - lake.spill_m));
                bed_up = bed;
                st.z_rock_bed += bed - st.z_thalweg;
                st.z_thalweg = bed;
                st.asymmetry *= f;
                const double width = st.w_bf_m;
                st.w_bf_m = f * width + (1.-f) * (throat + .25 * funnel * width);
                // 漫滩与内槽同在鞍部收束。若还沿用上游宽谷的漫滩，湖水会在槛外突然横向截断。
                st.w_fp_m = st.w_bf_m + (funnel+f) * std::max(0., st.w_fp_m-st.w_bf_m);
                st.d_max_m = std::min(st.d_max_m, std::max(0., st.z_orig - bed));
                st.d_bf_m = std::min(st.d_bf_m, .5 * st.d_max_m);
            }
        }
        double running_sill = reach.stations.back().z_thalweg;
        if (reach.down_reach >= 0 && reach.down_station >= 0) {
            running_sill = std::max(running_sill, body.reaches[reach.down_reach].stations[reach.down_station].z_sill);
        }
        for (int i = eff_sta - 1; i >= 0; --i) {
            const auto& st = reach.stations[i];
            if (reach.is_ephemeral) {
                reach.stations[i].z_sill = st.z_thalweg;
                continue;
            }
            running_sill = std::max(running_sill, st.z_thalweg);
            const double bend_scour_i = std::tanh(4.2 * std::abs(st.curvature) * st.w_bf_m);
            // 弯道冲深相对相邻浅滩蓄水，低水槛不能越过平岸线。
            const double step_pool_sill = st.z_thalweg + std::min(.70 * st.d_max_m,
                (.65 + .85 * bend_scour_i) * st.d_bf_m);
            const double max_in_channel_sill = st.z_thalweg + 0.88 * st.d_max_m;
            reach.stations[i].z_sill = std::min(max_in_channel_sill, std::max(running_sill, step_pool_sill));
        }
        if (outlet_station >= 0) reach.stations[outlet_station].z_sill = body.lakes[reach.from_lake].spill_m;
    };

    struct FineJoin { int donor, reach, receiver; };
    auto fine_join_on_receiver = [&](const ContinuousReach& reach, int receiver, int begin, int end,
                                     int first, int last, double protected_head) -> FineJoin {
        for (int i = begin; i <= end; ++i) {
            const auto& donor = reach.stations[i];
            if (donor.s_m < protected_head) continue;
            double nearest = std::numeric_limits<double>::infinity();
            int target = -1;
            visit_joins(donor.x, donor.z, 220.0, [&](JoinStation candidate) {
                if (candidate.reach != receiver || candidate.station < first || candidate.station > last) return;
                const auto& other = body.reaches[receiver].stations[candidate.station];
                if (reach.into_lake >= 0 && body.reaches[receiver].into_lake == reach.into_lake &&
                    other.z_orig <= body.lakes[reach.into_lake].level_curve_m.back()) return;
                const double dx = other.x - donor.x, dz = other.z - donor.z;
                const double d2 = dx * dx + dz * dz;
                if (d2 >= nearest || d2 > 220.0 * 220.0 ||
                    !downhill_join(donor.x, donor.z, donor.z_orig, other)) return;
                nearest = d2;
                target = candidate.station;
            });
            if (target >= 0) return {i, receiver, target};
        }
        return {-1, -1, -1};
    };

    const std::function<FineJoin(const ContinuousReach&)> find_fine_join = [&](const ContinuousReach& reach) {
        struct Overlap {
            int first = -1, last = -1;
            double receiver_first = 0.0, receiver_last = 0.0;
        };
        std::vector<Overlap> overlaps(body.reaches.size());
        int capture_station = -1, capture_reach = -1, capture_target = -1;
        const double protected_head = reach.from_lake >= 0 ? 3.0 * base_step : 0.0;
        for (int i = 6; i + 6 < int(reach.stations.size()) && capture_station < 0; ++i) {
            const auto& st = reach.stations[i];
            if (st.s_m < protected_head) continue;
            visit_joins(st.x, st.z, valley_distance, [&](JoinStation candidate) {
                const auto& dst = body.reaches[candidate.reach];
                if (dst.is_ephemeral || candidate.station < 6 || candidate.station + 6 >= int(dst.stations.size())) return;
                const auto& other = dst.stations[candidate.station];
                const double dx = other.x - st.x, dz = other.z - st.z;
                if (dx * dx + dz * dz >= valley_distance * valley_distance || std::abs(st.z_orig - other.z_orig) > 7.5) return;
                auto& overlap = overlaps[candidate.reach];
                if (overlap.last < i - 2 || overlap.first < 0) {
                    overlap.first = i;
                    overlap.receiver_first = overlap.receiver_last = other.s_m;
                }
                overlap.last = i;
                overlap.receiver_first = std::min(overlap.receiver_first, other.s_m);
                overlap.receiver_last = std::max(overlap.receiver_last, other.s_m);
            });
            for (size_t r = 0; r < overlaps.size(); ++r) {
                const auto overlap = overlaps[r];
                if (overlap.last != i || (st.s_m - reach.stations[overlap.first].s_m < 90.0 &&
                                         overlap.receiver_last - overlap.receiver_first < 130.0)) continue;
                if (reach.from_lake >= 0 && drains_to_lake(int(r), reach.from_lake)) continue;
                const auto& receiver = body.reaches[r].stations;
                const int begin = std::max(1, overlap.first - 8);
                const int end = capture_station >= 0 ? std::min(i, capture_station) : i;
                const int last_receiver = reach.down_reach == int(r) ? reach.down_station : int(receiver.size()) - 1;
                auto join = fine_join_on_receiver(reach, int(r), begin, end, 0, last_receiver, protected_head);
                if (join.donor < 0 && reach.down_reach == int(r)) {
                    // 粗格汇口可能落在同一条河的上一个弯道。以眼前同谷的河段为基准，
                    // 在同一受水河的顺流方向寻找更低的汇点，不把来水送回上游。
                    int last = reach.down_station;
                    const double search_end_s = std::max(receiver[last].s_m, overlap.receiver_last) + 320.0;
                    while (last + 1 < int(receiver.size()) && receiver[last + 1].s_m <= search_end_s) ++last;
                    join = fine_join_on_receiver(reach, int(r), begin, end, reach.down_station + 1, last, protected_head);
                }
                if (join.donor >= 0) {
                    capture_station = join.donor;
                    capture_reach = join.reach;
                    capture_target = join.receiver;
                }
            }
        }
        return FineJoin{capture_station, capture_reach, capture_target};
    };

    auto build_reach_chain = [&](int32_t mouth, int down_rid, int down_sid, int into_lake_id, bool main_stem_flag, bool ephemeral_flag = false) {
        std::vector<int32_t> chain;
        int32_t cur = mouth;
        while (cur >= 0 && is_chan[cur] && !visited[cur]) {
            visited[cur] = 1;
            chain.push_back(cur);
            cur = best_up[cur];
        }
        std::reverse(chain.begin(), chain.end()); // 上游源头 -> 下游出口

        const int detected_from_lake = chain.empty() ? -1 : outlet_lake_id[chain.front()];
        // 把已计进原受水线的水账移到提前汇合的位置。相同下游河段上的增减自动抵消。
        if (!body.reaches.empty() && chain.size() >= 2) {
            const size_t first = detected_from_lake >= 0 ? 3 : 0;
            for (size_t ci = first; ci < chain.size(); ++ci) {
                const int32_t cap_rid = valley_owner_reach[chain[ci]];
                const int32_t cap_sid = valley_owner_station[chain[ci]];
                if (cap_rid < 0 || (cap_rid == down_rid && cap_sid > down_sid)) continue;
                if (detected_from_lake >= 0 && drains_to_lake(cap_rid, detected_from_lake)) continue;

                const double q_add = hq_yr_m3[chain[ci]] / year_seconds;
                const double a_add = harea_m2[chain[ci]] * 1e-6;
                transfer_mean_flow(down_rid, down_sid, into_lake_id, -q_add, -a_add);
                transfer_mean_flow(cap_rid, cap_sid, -1, q_add, a_add);
                for (size_t k = ci; k < chain.size(); ++k) {
                    cell_reach[chain[k]] = cap_rid;
                    cell_station[chain[k]] = cap_sid;
                }
                down_rid = cap_rid;
                down_sid = cap_sid;
                into_lake_id = -1;
                chain.resize(ci + 1);
                break;
            }
        }

        if (!chain.empty() && down_rid >= 0 && down_sid >= 0) {
            auto& recipient = body.reaches[down_rid];
            auto& dst = recipient.stations;
            const int old_down_sid = down_sid;
            int first_accounted = old_down_sid;
            if (recipient.from_lake >= 0) {
                const int crest = int(lake_crest_station(recipient, body.lakes[recipient.from_lake]));
                down_sid = std::max(down_sid, std::min(crest + 1, int(dst.size()) - 1));
                first_accounted = std::max(first_accounted, crest + 1);
                while (first_accounted < int(dst.size()) && dst[first_accounted].s_m <= dst[crest].s_m + 2.0) ++first_accounted;
            }
            const double source_y = eval_macro_ground(hx[chain.back()], hz[chain.back()]);
            if (dst[down_sid].z_orig > source_y + 0.15) {
                for (int i = down_sid + 1; i < int(dst.size()) && dst[i].s_m - dst[down_sid].s_m <= 320.0; ++i) {
                    if (dst[i].z_orig <= source_y + 0.15 &&
                        eval_macro_ground(0.5 * (dst[i].x + hx[chain.back()]), 0.5 * (dst[i].z + hz[chain.back()])) <= source_y + 0.30) {
                        down_sid = i;
                        break;
                    }
                }
            }
            if (down_sid > old_down_sid) {
                const double q_branch = hq_yr_m3[chain.back()] / year_seconds;
                const double a_branch = harea_m2[chain.back()] * 1e-6;
                for (int i = first_accounted; i < down_sid; ++i) {
                    dst[i].q_mean_m3s = std::max(0.01, dst[i].q_mean_m3s - q_branch);
                    dst[i].area_km2 = std::max(0.01, dst[i].area_km2 - a_branch);
                }
                reach_flow_dirty[down_rid] = 1;
            }
        }
        const bool is_connector = (into_lake_id >= 0 || down_rid >= 0 || detected_from_lake >= 0);
        const bool is_major_coastal_trunk = (down_rid < 0 && into_lake_id < 0 && !chain.empty() &&
                                             chain.size() >= 3 && harea_m2[chain.back()] >= 1.8 * min_stream_area_m2);
        if (chain.empty() || (!is_connector && !is_major_coastal_trunk && chain.size() < 4) ||
            (down_rid >= 0 && chain.size() < 4 && into_lake_id < 0 && detected_from_lake < 0)) {
            if (down_rid >= 0 && down_sid >= 0) {
                for (int32_t cidx : chain) {
                    cell_reach[cidx] = down_rid;
                    cell_station[cidx] = down_sid;
                }
            }
            return -1;
        }

        ContinuousReach reach;
        reach.id = int(body.reaches.size());
        reach.is_main_stem = main_stem_flag;
        reach.is_ephemeral = ephemeral_flag;
        reach.down_reach = down_rid;
        reach.down_station = down_sid;
        reach.into_lake = into_lake_id;
        reach.from_lake = detected_from_lake;

        std::vector<double> px, pz, parea, pqm, porig;
        px.reserve(chain.size() + 2);
        pz.reserve(chain.size() + 2);
        size_t sill_point = 0;
        auto append = [&](double x, double z, double area, double q) {
            if (!px.empty() && std::hypot(x - px.back(), z - pz.back()) < 0.05) return;
            px.push_back(x);
            pz.push_back(z);
            parea.push_back(area);
            pqm.push_back(q);
            porig.push_back(eval_macro_ground(x, z));
        };
        // 引线每一步在向终点推进的同时寻找横向低地，所有引线共用连续床面。
        auto connect = [&](double x, double z, double area, double q) {
            const double span = std::hypot(x - px.back(), z - pz.back());
            const int steps = std::max(1, int(std::ceil(span / 14.0)));
            for (int i = steps; i > 1; --i) {
                const double dx = (x - px.back()) / i, dz = (z - pz.back()) / i;
                const double cx = px.back() + dx, cz = pz.back() + dz;
                const double dl = std::max(1e-6, std::hypot(dx, dz));
                const double nx = -dz / dl, nz = dx / dl;
                const double gy = eval_macro_ground(cx, cz);
                const double left = eval_macro_ground(cx + 4.0 * nx, cz + 4.0 * nz);
                const double right = eval_macro_ground(cx - 4.0 * nx, cz - 4.0 * nz);
                const double offset = std::clamp((right - left) * 1.2, -5.0, 5.0);
                const double adj_x = cx + offset * nx, adj_z = cz + offset * nz;
                if (eval_macro_ground(adj_x, adj_z) < gy) append(adj_x, adj_z, area, q);
                else append(cx, cz, area, q);
            }
            append(x, z, area, q);
        };
        if (reach.from_lake >= 0) {
            const auto& flk = body.lakes[reach.from_lake];
            const double area = harea_m2[chain.front()] * 1e-6;
            const double q = flk.mean_inflow_m3s;
            double best = std::numeric_limits<double>::infinity();
            std::array<double, 2> inlet{flk.outlet_x, flk.outlet_z};
            for (const auto& cp : route_cores[reach.from_lake]) {
                const double dx = cp[0] - flk.outlet_x, dz = cp[1] - flk.outlet_z;
                const double dl = std::hypot(dx, dz);
                if (dl < 1.0 || dl > 220.0) continue;
                for (double d = std::min(24.0, dl); d <= std::min(68.0, dl); d += 8.0) {
                    const double x = flk.outlet_x + d * dx / dl, z = flk.outlet_z + d * dz / dl;
                    if (d + 0.22 * dl < best && route_y(x, z) <= route_stage[reach.from_lake] - 0.6) {
                        best = d + 0.22 * dl;
                        inlet = {x, z};
                    }
                }
            }
            if (!std::isfinite(best)) {
                for (const auto& cp : route_cores[reach.from_lake]) {
                    const double d = std::hypot(cp[0] - flk.outlet_x, cp[1] - flk.outlet_z);
                    if (d < best) { best = d; inlet = cp; }
                }
            }
            // 过窄的岬角会让最近的粗格低点出现在下游侧。用下游首个
            // 有效谷向复核，优先选择在同一盆内且不使短引线折返的水下端点。
            const double width = flk.outlet_width_m;
            for (const auto cell : chain) {
                const double vx = hx[cell] - flk.outlet_x, vz = hz[cell] - flk.outlet_z;
                const double span = std::hypot(vx, vz);
                if (span < std::max(32., 2.*width)) continue;
                auto align = [&](double x, double z) {
                    const double dx = flk.outlet_x-x, dz = flk.outlet_z-z;
                    return (vx*dx+vz*dz) / (span*std::max(.01, std::hypot(dx, dz)));
                };
                if (align(inlet[0], inlet[1]) >= .3 &&
                    eval_macro_ground(inlet[0], inlet[1]) < flk.spill_m - .25) break;
                best = std::numeric_limits<double>::infinity();
                for (const auto& cp : flk.core_pts) {
                    const double dx = cp[0]-flk.outlet_x, dz = cp[1]-flk.outlet_z;
                    const double dl = std::hypot(dx,dz);
                    if (dl < 1. || dl > 240.) continue;
                    const double turn = std::acos(std::clamp(align(cp[0],cp[1]),-1.,1.));
                    const double lead = std::max(24., 2.4*width*turn);
                    for (double d = std::min(lead, dl); d <= std::min(120.,dl); d += 8.) {
                        const double x = flk.outlet_x+d*dx/dl, z = flk.outlet_z+d*dz/dl;
                        const double water = flk.spill_m - eval_macro_ground(x,z);
                        const double cost = d + 2.*width*turn + 4.*std::max(0.,lead-d)
                            + 4.*width*smoothstep3(1. - water/.45);
                        if (turn < 1.45 && water > .05 && cost < best) {
                            best = cost;
                            inlet = {x,z};
                        }
                    }
                }
                break;
            }
            append(inlet[0], inlet[1], area, q);
            connect(flk.outlet_x, flk.outlet_z, area, q);
            sill_point = px.size() - 1;
            const double local_q = hq_yr_m3[chain.front()] / year_seconds;
            const double sx = hx[chain.front()], sz = hz[chain.front()];
            const double span = std::hypot(sx - flk.outlet_x, sz - flk.outlet_z);
            const size_t lead = px.size();
            connect(sx, sz, area, local_q);
            for (size_t i = lead; i < px.size(); ++i) {
                const double f = std::clamp(std::hypot(px[i] - flk.outlet_x, pz[i] - flk.outlet_z) /
                                            std::max(1e-6, span), 0.0, 1.0);
                pqm[i] = q + f * (local_q - q);
            }
        }
        for (int32_t cidx : chain) append(hx[cidx], hz[cidx], harea_m2[cidx] * 1e-6, hq_yr_m3[cidx] / year_seconds);
        if (down_rid >= 0 && down_sid >= 0) {
            const auto& dst = body.reaches[down_rid].stations[down_sid];
            connect(dst.x, dst.z, parea.back(), pqm.back());
        } else if (into_lake_id >= 0) {
            const auto& grid = lake_grids[into_lake_id];
            const auto& lake = body.lakes[into_lake_id];
            const double shore = pool_shore_y[into_lake_id];
            const double area = parea.back(), q = pqm.back();
            const double x = px.back(), z = pz.back(), y = porig.back();
            // 栅格只用于确定同盆可达的低点。闭流湖的干滩沿陆上低地接入，不追踪格边。
            if (y > shore) {
                int nearest = -1;
                double best = std::numeric_limits<double>::infinity();
                for (size_t k = 0; k < grid.ground.size(); ++k) {
                    if (grid.flood_crest[k] > shore || lake.basin.exterior[k]) continue;
                    const auto [gx, gz] = grid.point(int(k));
                    const double d = std::hypot(x - gx, z - gz);
                    if (d >= best) continue;
                    double crest = y;
                    for (double f : {0.25, 0.50, 0.75})
                        crest = std::max(crest, eval_macro_ground(x + f * (gx - x), z + f * (gz - z)));
                    const double cost = d + 30.0 * (crest - y);
                    if (cost < best) { best = cost; nearest = int(k); }
                }
                if (nearest < 0) return -1;
                const auto target = grid.point(nearest);
                connect(target[0], target[1], area, q);
            }
            size_t first = px.size() - 1;
            while (first > sill_point && porig[first - 1] <= shore) --first;
            double ex = px[first], ez = pz[first];
            if (first > 0 && porig[first - 1] > shore) {
                double lo = 0., hi = 1.;
                for (int j = 0; j < 24; ++j) {
                    const double f = 0.5 * (lo + hi);
                    const double ux = px[first - 1] + f * (px[first] - px[first - 1]);
                    const double uz = pz[first - 1] + f * (pz[first] - pz[first - 1]);
                    if (eval_macro_ground(ux, uz) > shore) lo = f; else hi = f;
                }
                ex = px[first - 1] + hi * (px[first] - px[first - 1]);
                ez = pz[first - 1] + hi * (pz[first] - pz[first - 1]);
            }
            px.resize(first); pz.resize(first); porig.resize(first); parea.resize(first); pqm.resize(first);
            append(ex, ez, area, q);
            // 切向接入，盆内朝实床降坡方向走到三角洲前缘。若无更低点则停在局部湖底。
            RiverStation a, b;
            a.x = ex; a.z = ez;
            const size_t up = px.size() > 1 ? px.size() - 2 : 0;
            const double span = std::hypot(ex - px[up], ez - pz[up]);
            double best_y = eval_macro_ground(ex, ez);
            for (int j = 0; j < 32; ++j) {
                const double angle = 2.0 * kPi * j / 32.0;
                const double ux = std::cos(angle), uz = std::sin(angle);
                double prev = eval_macro_ground(ex, ez);
                for (double d = 2.; d <= 20.; d += 2.) {
                    const double floor = eval_macro_ground(ex + d * ux, ez + d * uz);
                    if (floor > prev || floor > shore) break;
                    prev = floor;
                    if (floor < best_y) {
                        best_y = floor;
                        b.x = ex + d * ux; b.z = ez + d * uz;
                        b.tx = ux; b.tz = uz; b.s_m = d;
                    }
                }
            }
            a.tx = span > 0.05 ? (ex - px[up]) / span : b.tx;
            a.tz = span > 0.05 ? (ez - pz[up]) / span : b.tz;
            if (a.tx*b.tx + a.tz*b.tz < 0.0) { a.tx = b.tx; a.tz = b.tz; }
            if (b.s_m > 0.) {
                for (int j = 1; j <= 4; ++j) {
                    const auto tip = river_curve(a, b, j * .25);
                    append(tip.x, tip.z, area, q);
                }
            }
        }

        if (px.size() < 2) return -1;
        {
            std::vector<double> sx = px, sz = pz;
            for (size_t i = 1; i + 1 < px.size(); ++i) {
                if (reach.from_lake >= 0 && i <= sill_point) continue;
                if (reach.into_lake >= 0 && porig[i] <= pool_shore_y[reach.into_lake] + 1.1) continue;
                sx[i] = 0.14 * px[i - 1] + 0.72 * px[i] + 0.14 * px[i + 1];
                sz[i] = 0.14 * pz[i - 1] + 0.72 * pz[i] + 0.14 * pz[i + 1];
            }
            px.swap(sx);
            pz.swap(sz);
        }

        // 重采样到 16 m 工作弧长节点，执行 Howard-Knutson (1984) 延迟螺旋环流驱动的物理侧向迁移曲流演化
        // （0 handcode、彻底无 sin(s) 人工贴波！弯道完全由真实谷线起伏 + 二维岩土抗冲异质性 + 谷壁地形约束自发生长）
        std::vector<double> raw_arc(px.size(), 0.0);
        for (size_t i = 1; i < px.size(); ++i) raw_arc[i] = raw_arc[i - 1] + std::hypot(px[i] - px[i - 1], pz[i] - pz[i - 1]);
        if (raw_arc.back() < (reach.into_lake >= 0 ? 1.0 : (is_connector || is_major_coastal_trunk) ? 28.0 : 95.0)) return -1;

        const int nw = std::max(5, int(std::ceil(raw_arc.back() / 16.0)) + 1);
        std::vector<double> wx(nw), wz(nw), warea(nw), wqm(nw), wz0(nw);
        size_t rseg = 0;
        for (int i = 0; i < nw; ++i) {
            const double s = std::min(raw_arc.back(), raw_arc.back() * double(i) / double(nw - 1));
            while (rseg + 2 < px.size() && raw_arc[rseg + 1] < s) ++rseg;
            const double f = std::clamp((s - raw_arc[rseg]) / std::max(1e-6, raw_arc[rseg + 1] - raw_arc[rseg]), 0.0, 1.0);
            wx[i] = px[rseg] + f * (px[rseg + 1] - px[rseg]);
            wz[i] = pz[rseg] + f * (pz[rseg + 1] - pz[rseg]);
            warea[i] = parea[rseg] + f * (parea[rseg + 1] - parea[rseg]);
            wqm[i] = std::max(0.02, pqm[rseg] + f * (pqm[rseg + 1] - pqm[rseg]));
            wz0[i] = route_y(wx[i], wz[i]);
        }

        if (reach.from_lake >= 0 && sill_point > 0) {
            const int sill_work = std::clamp(int(std::lround(raw_arc[sill_point] / raw_arc.back() * (nw - 1))), 1, nw - 2);
            wx[sill_work] = px[sill_point];
            wz[sill_work] = pz[sill_point];
            wz0[sill_work] = porig[sill_point];
        }
        const double inlet_shore = reach.into_lake >= 0 ? pool_shore_y[reach.into_lake] : -1e9;
        const std::vector<double> ref_x = wx, ref_z = wz;
        std::vector<double> ref_nx(nw, 0.0), ref_nz(nw, 1.0), left_lim(nw, 16.0), right_lim(nw, -16.0), west_w(nw, 4.0);
        for (int i = 0; i < nw; ++i) {
            const int i0 = std::max(0, i - 1), i1 = std::min(nw - 1, i + 1);
            const double dx = ref_x[i1] - ref_x[i0], dz = ref_z[i1] - ref_z[i0];
            const double dl = std::max(1e-6, std::hypot(dx, dz));
            ref_nx[i] = -dz / dl;
            ref_nz[i] = dx / dl;
            const double frequent = wqm[i] * kFrequentFlood;
            west_w[i] = reach.is_ephemeral ? std::max(1.8, 1.88 * std::pow(frequent, .42))
                                            : std::max(4.5, 4.2 * std::pow(frequent, .48));
            const double max_belt = std::clamp(5.8 * west_w[i], 23.0, 75.0);
            double l_free = 0.0, r_free = 0.0;
            for (double d = 5.0; d <= max_belt; d += 5.0) {
                const double yl = route_y(ref_x[i] + ref_nx[i] * d, ref_z[i] + ref_nz[i] * d);
                if (yl <= wz0[i] + std::max(2.4, 0.085 * d)) l_free = d; else break;
            }
            for (double d = 5.0; d <= max_belt; d += 5.0) {
                const double yr = route_y(ref_x[i] - ref_nx[i] * d, ref_z[i] - ref_nz[i] * d);
                if (yr <= wz0[i] + std::max(2.4, 0.085 * d)) r_free = d; else break;
            }
            const double flowing = smoothstep3((wz0[i] - inlet_shore - 1.1) / 1.1);
            left_lim[i] = flowing * l_free;
            right_lim[i] = -flowing * r_free;
        }

        // 先在连续谷地横向松弛，随后由两岸的岩土抗冲差驱动侧蚀。
        const auto movable = [&](int i) {
            if (wz0[i] <= inlet_shore + 1.1) return false;
            const double s = raw_arc.back() * i / (nw - 1);
            return reach.from_lake < 0 || s > std::hypot(px.front() - body.lakes[reach.from_lake].outlet_x,
                                                        pz.front() - body.lakes[reach.from_lake].outlet_z) + 22.0;
        };
        auto constrain = [&](int i, double& x, double& z) {
            const double off = (x - ref_x[i]) * ref_nx[i] + (z - ref_z[i]) * ref_nz[i];
            const double correction = std::clamp(off, right_lim[i], left_lim[i]) - off;
            x += correction * ref_nx[i];
            z += correction * ref_nz[i];
            const double along = (x - ref_x[i]) * ref_nz[i] - (z - ref_z[i]) * ref_nx[i];
            const double slip = std::clamp(along, -4.0, 4.0) - along;
            x += slip * ref_nz[i];
            z -= slip * ref_nx[i];
        };
        for (int pass = 0; pass < 4; ++pass) {
            for (int i = 1; i + 1 < nw; ++i) {
                if (!movable(i)) continue;
                const double nx = ref_nx[i], nz = ref_nz[i];
                const double left = route_y(wx[i] + 5.0 * nx, wz[i] + 5.0 * nz);
                const double right = route_y(wx[i] - 5.0 * nx, wz[i] - 5.0 * nz);
                const double offset = std::clamp((right - left) * 1.25, -3.5, 3.5);
                wx[i] += offset * nx;
                wz[i] += offset * nz;
                constrain(i, wx[i], wz[i]);
            }
        }

        std::vector<double> kap(nw, 0.0), lnx(nw, 0.0), lnz(nw, 0.0);
        for (int iter = 0; iter < 40; ++iter) {
            for (int i = 1; i + 1 < nw; ++i) {
                const double ax = wx[i] - wx[i - 1], az = wz[i] - wz[i - 1];
                const double bx = wx[i + 1] - wx[i], bz = wz[i + 1] - wz[i];
                const double la = std::max(0.5, std::hypot(ax, az));
                const double lb = std::max(0.5, std::hypot(bx, bz));
                const double tx = ax / la + bx / lb, tz = az / la + bz / lb;
                const double tl = std::max(1e-6, std::hypot(tx, tz));
                lnx[i] = -tz / tl;
                lnz[i] = tx / tl;
                kap[i] = 2.0 * ((ax * bz - az * bx) / (la * lb)) / (la + lb);
            }
            double omega = (nw > 2) ? kap[1] : 0.0;
            std::vector<double> nx_pos = wx, nz_pos = wz;
            for (int i = 1; i + 1 < nw; ++i) {
                const double ds = std::max(2.0, std::hypot(wx[i] - wx[i - 1], wz[i] - wz[i - 1]));
                const double l_lag = std::clamp(2.6 * west_w[i], 15.0, 62.0);
                const double alpha = ds / (ds + l_lag);
                omega = (1.0 - alpha) * omega + alpha * kap[i];
                if (!movable(i)) continue;
                const double eff_k = 1.48 * omega - 0.36 * kap[i];
                const double out_push = -eff_k / (1.0 + std::pow(2.9 * west_w[i] * std::abs(eff_k), 2.0));

                const int is0 = std::max(0, i - 3), is1 = std::min(nw - 1, i + 3);
                const double v_slope = std::abs(wz0[is0] - wz0[is1]) / std::max(30.0, double(is1 - is0) * 16.0);
                const double slope_free = 0.44 + 0.56 / (1.0 + std::pow(v_slope / 0.042, 2.0));
                const double end_taper = smoothstep3(std::min(double(i), double(nw - 1 - i)) / 3.5);
                const double probe_d = std::max(12.0, 1.8 * west_w[i]);
                const double e_l = bank_erodibility(wx[i] + lnx[i] * probe_d, wz[i] + lnz[i] * probe_d, west_w[i]);
                const double e_r = bank_erodibility(wx[i] - lnx[i] * probe_d, wz[i] - lnz[i] * probe_d, west_w[i]);
                const double erod = std::max(0.25, 0.5 * (e_l + e_r));
                const double spur_deflect = (e_l - e_r) * std::clamp(0.33 * west_w[i], 0.95, 3.2);
                const double step_m = ((15.5 * west_w[i] * erod) * out_push + spur_deflect) * slope_free * end_taper;

                double cand_x = wx[i] + lnx[i] * step_m;
                double cand_z = wz[i] + lnz[i] * step_m;
                constrain(i, cand_x, cand_z);
                nx_pos[i] = cand_x;
                nz_pos[i] = cand_z;
            }
            // 四阶双调和耗散 + 极轻量二阶张力（保留 90~380m 自然蜿蜒弯道，同时防止牛轭死弯折叠！）
            for (int i = 1; i + 1 < nw; ++i) {
                if (!movable(i)) continue;
                if (i >= 2 && i + 2 < nw) {
                    const double d4x = nx_pos[i - 2] - 4.0 * nx_pos[i - 1] + 6.0 * nx_pos[i] - 4.0 * nx_pos[i + 1] + nx_pos[i + 2];
                    const double d4z = nz_pos[i - 2] - 4.0 * nz_pos[i - 1] + 6.0 * nz_pos[i] - 4.0 * nz_pos[i + 1] + nz_pos[i + 2];
                    const double d2x = nx_pos[i - 1] - 2.0 * nx_pos[i] + nx_pos[i + 1];
                    const double d2z = nz_pos[i - 1] - 2.0 * nz_pos[i] + nz_pos[i + 1];
                    wx[i] = nx_pos[i] - 0.038 * d4x + 0.007 * d2x;
                    wz[i] = nz_pos[i] - 0.038 * d4z + 0.007 * d2z;
                } else {
                    wx[i] = 0.05 * nx_pos[i - 1] + 0.90 * nx_pos[i] + 0.05 * nx_pos[i + 1];
                    wz[i] = 0.05 * nz_pos[i - 1] + 0.90 * nz_pos[i] + 0.05 * nz_pos[i + 1];
                }
            }
            if ((iter & 3) == 3) {
                for (int i = 2; i + 2 < nw; ++i) {
                    for (int j = i + 4; j + 1 < nw; ++j) {
                        if (!movable(i) || !movable(j)) continue;
                        const double dx = wx[j] - wx[i], dz = wz[j] - wz[i];
                        // 沿程过近的相邻点不属于对向河弯，不可相互推离。
                        const double min_sep = 4.5 * std::max(west_w[i], west_w[j]);
                        if ((j - i) * raw_arc.back() / (nw - 1) <= min_sep) continue;
                        const double d = std::hypot(dx, dz);
                        if (d < min_sep && d > 1e-3) {
                            const double push = 0.48 * (min_sep - d) / d;
                            wx[i] -= dx * push; wz[i] -= dz * push;
                            wx[j] += dx * push; wz[j] += dz * push;
                            constrain(i, wx[i], wz[i]);
                            constrain(j, wx[j], wz[j]);
                        }
                    }
                }
            }
        }

        std::vector<RiverStation> axis(nw);
        int work_crest = -1;
        for (int i = 0; i < nw; ++i) {
            auto& p = axis[i];
            p.x = wx[i]; p.z = wz[i];
            p.w_bf_m = west_w[i];
            if (reach.from_lake >= 0 && p.x == px[sill_point] && p.z == pz[sill_point]) work_crest = i;
        }
        relax_river_bends(axis, work_crest);
        const double total_len = axis.back().s_m;
        if (total_len < (reach.into_lake >= 0 ? 1.0 : (is_connector || is_major_coastal_trunk) ? 24.0 : 75.0)) return -1;
        reach.length_m = total_len;

        const double ds = 8.0;
        const int n_sta = std::max(5, int(std::ceil(total_len / ds)) + 1);
        reach.stations.resize(n_sta);
        size_t seg = 0;
        for (int i = 0; i < n_sta; ++i) {
            const double s = std::min(total_len, total_len * double(i) / double(n_sta - 1));
            while (seg + 2 < axis.size() && axis[seg + 1].s_m < s) ++seg;
            const double span = std::max(1e-6, axis[seg + 1].s_m - axis[seg].s_m);
            const double f = std::clamp((s - axis[seg].s_m) / span, 0.0, 1.0);
            auto& st = reach.stations[i];
            const auto point = river_curve(axis[seg], axis[seg + 1], f);
            st.s_m = s;
            st.x = point.x; st.z = point.z;
            st.area_km2 = warea[seg] + f * (warea[seg + 1] - warea[seg]);
            st.q_mean_m3s = std::max(0.01, wqm[seg] + f * (wqm[seg + 1] - wqm[seg]));
            st.z_orig = eval_macro_ground(st.x, st.z);
        }

        if (reach.from_lake >= 0 && sill_point > 0) {
            const auto& source = body.lakes[reach.from_lake];
            auto nearest = std::min_element(reach.stations.begin() + 1, reach.stations.end() - 1, [&](const auto& a, const auto& b) {
                return std::hypot(a.x - source.outlet_x, a.z - source.outlet_z) <
                       std::hypot(b.x - source.outlet_x, b.z - source.outlet_z);
            });
            nearest->x = source.outlet_x;
            nearest->z = source.outlet_z;
            nearest->z_orig = eval_macro_ground(nearest->x, nearest->z);
        }
        // 保持生成时和 ZIB1 读取时使用同一实际弧长。
        for (int i = 1; i < n_sta; ++i) {
            auto& st = reach.stations[i];
            const auto& prev = reach.stations[i - 1];
            st.s_m = prev.s_m + std::hypot(st.x - prev.x, st.z - prev.z);
        }
        reach.length_m = reach.stations.back().s_m;
        recompute_station_hydraulics(reach);
        std::vector<RiverStation> discarded_tail;
        const auto [capture_station, capture_reach, capture_target] = find_fine_join(reach);
        if (capture_station >= 0) {
            const auto donor = reach.stations[capture_station];
            const auto& receiver = body.reaches[capture_reach].stations[capture_target];
            transfer_mean_flow(reach.down_reach, reach.down_station, reach.into_lake, -donor.q_mean_m3s, -donor.area_km2);
            transfer_mean_flow(capture_reach, capture_target, -1, donor.q_mean_m3s, donor.area_km2);
            reach.down_reach = capture_reach;
            reach.down_station = capture_target;
            reach.into_lake = -1;
            discarded_tail.assign(reach.stations.begin() + capture_station + 1, reach.stations.end());
            reach.stations.resize(size_t(capture_station) + 1);
            const double length = std::hypot(receiver.x - donor.x, receiver.z - donor.z);
            const int steps = std::max(1, int(std::ceil(length / 16.0)));
            for (int i = 1; i <= steps; ++i) {
                const double f = double(i) / steps;
                RiverStation st = donor;
                st.x += f * (receiver.x - donor.x);
                st.z += f * (receiver.z - donor.z);
                st.s_m += f * length;
                st.z_orig = eval_macro_ground(st.x, st.z);
                reach.stations.push_back(st);
            }
            reach.length_m = reach.stations.back().s_m;
            recompute_station_hydraulics(reach);
        }

        const int eff_sta = int(reach.stations.size());
        for (int32_t cell : chain) {
            int nearest = 0;
            double d2 = std::numeric_limits<double>::infinity();
            for (int i = 0; i < eff_sta; ++i) {
                const double dx = reach.stations[i].x - hx[cell], dz = reach.stations[i].z - hz[cell];
                if (dx * dx + dz * dz < d2) { d2 = dx * dx + dz * dz; nearest = i; }
            }
            const bool routed_earlier = std::any_of(discarded_tail.begin(), discarded_tail.end(), [&](const auto& st) {
                const double dx = st.x - hx[cell], dz = st.z - hz[cell];
                return dx * dx + dz * dz < d2;
            });
            cell_reach[cell] = routed_earlier ? capture_reach : reach.id;
            cell_station[cell] = routed_earlier ? capture_target : nearest;
        }
        const int first_join = reach.from_lake >= 0 ? int(lake_crest_station(reach, body.lakes[reach.from_lake])) + 1 : 0;
        for (int i = first_join; i < eff_sta; ++i) {
            const auto& st = reach.stations[i];
            join_bins[size_t(join_row(st.z)) * join_cols + join_column(st.x)].push_back({reach.id, i});
        }

        const int rid = reach.id;
        body.reaches.push_back(std::move(reach));
        reach_flow_dirty.push_back(0);
        register_valley_corridor(rid);
        return rid;
    };

    // 先建入海/入湖主干河段（汇水面积 >= 11 km² 的干流河段均标记为本岛主河干流 is_main_stem）
    int main_count = 0;
    for (int32_t mouth : outlets) {
        const int32_t d = recv[mouth];
        const int into_lk = (d >= 0 && cell_lake_id[d] >= 0) ? cell_lake_id[d] : -1;
        const bool is_main = (harea_m2[mouth] >= 11.0e6 && main_count < 8);
        const int rid = build_reach_chain(mouth, -1, -1, into_lk, is_main);
        if (rid >= 0 && is_main) ++main_count;
    }

    // 再按流量从大到小逐级追踪汇入已建干流的各级支流（同谷并行流线自动提前就近归并）
    std::vector<int32_t> trib_mouths;
    for (int32_t k : topo_order) {
        if (!is_chan[k] || visited[k]) continue;
        const int32_t d = recv[k];
        if (d >= 0 && visited[d] && cell_reach[d] >= 0) trib_mouths.push_back(k);
    }
    while (!trib_mouths.empty()) {
        std::sort(trib_mouths.begin(), trib_mouths.end(), [&](int32_t a, int32_t b) { return hq_yr_m3[a] > hq_yr_m3[b]; });
        std::vector<int32_t> current_batch = std::move(trib_mouths);
        trib_mouths.clear();
        for (int32_t m : current_batch) {
            if (visited[m]) continue;
            const int32_t d = recv[m];
            build_reach_chain(m, cell_reach[d], cell_station[d], -1, false);
        }
        for (int32_t k : topo_order) {
            if (!is_chan[k] || visited[k]) continue;
            const int32_t d = recv[k];
            if (d >= 0 && visited[d] && cell_reach[d] >= 0) trib_mouths.push_back(k);
        }
    }

    // 对吸纳了提前并入支流的主河干流刷新断面水力宽深与交汇冲刷潭
    for (size_t r = 0; r < body.reaches.size(); ++r) {
        if (r < reach_flow_dirty.size() && reach_flow_dirty[r]) {
            recompute_station_hydraulics(body.reaches[r]);
        }
    }

    // 5B. 提取上游暴雨临时山溪沟（集水 0.28~0.78 km²：平时下渗干涸不留细水线，仅在大雨/强融雪超渗时真实起流汇入常流河！）
    {
        const double storm_min_area_m2 = std::max(3.5e4, 0.36 * min_stream_area_m2);
        const double storm_min_q = 0.36 * min_q_perennial;
        for (int32_t k : topo_order) {
            if (is_chan[k] || visited[k] || cell_lake_id[k] >= 0 || valley_owner_reach[k] >= 0) continue;
            const double q_here = hq_yr_m3[k] / year_seconds;
            if (harea_m2[k] >= storm_min_area_m2 && q_here >= storm_min_q) is_chan[k] = 1;
        }
        for (int32_t k : topo_order) {
            if (!is_chan[k] || visited[k]) continue;
            const int32_t d = recv[k];
            if (d >= 0 && is_chan[d] && !visited[d]) {
                if (best_up[d] < 0 || hq_yr_m3[k] > hq_yr_m3[best_up[d]]) best_up[d] = k;
            }
        }
        std::vector<int32_t> storm_mouths;
        for (int32_t k : topo_order) {
            if (!is_chan[k] || visited[k]) continue;
            const int32_t d = recv[k];
            if (d >= 0 && visited[d] && cell_reach[d] >= 0 && !body.reaches[cell_reach[d]].is_ephemeral) {
                storm_mouths.push_back(k);
            }
        }
        std::sort(storm_mouths.begin(), storm_mouths.end(), [&](int32_t a, int32_t b) { return hq_yr_m3[a] > hq_yr_m3[b]; });
        int storm_built = 0;
        for (int32_t m : storm_mouths) {
            if (visited[m] || storm_built >= 38) continue;
            const int32_t d = recv[m];
            const int rid = build_reach_chain(m, cell_reach[d], cell_station[d], -1, false, true);
            if (rid >= 0) ++storm_built;
        }
    }

    std::vector<std::vector<double>> junction_ceil(body.reaches.size());
    for (const auto& r : body.reaches) {
        if (r.from_lake >= 0) body.lakes[r.from_lake].out_reach = r.id;
    }
    propagate_lake_mean_flow(body, lake_flow_delta, lake_area_delta);
    // 汇站迁移只可扣减本地加入量。曾把尚未加入的支流从湖口年均基流重复扣除，
    // 使几何断面缩成小溪，历日解却仍传递整座湖的真实出流。
    for (auto& r : body.reaches) {
        if (r.from_lake < 0) continue;
        const auto& source = body.lakes[r.from_lake];
        for (auto& st : r.stations) {
            st.q_mean_m3s = std::max(st.q_mean_m3s, source.mean_inflow_m3s);
            st.area_km2 = std::max(st.area_km2, source.total_area_km2);
        }
        recompute_station_hydraulics(r);
    }
    // 加入实际支流、喇叭口与汇口引线后复核曲率。受水河先建，支流端点跟随同一汇站。
    for (auto& r : body.reaches) {
        if (r.down_reach >= 0 && r.down_station >= 0) {
            const auto& dst = body.reaches[r.down_reach].stations[r.down_station];
            r.stations.back().x = dst.x;
            r.stations.back().z = dst.z;
        }
        const int crest = r.from_lake < 0 ? -1 : int(lake_crest_station(r, body.lakes[r.from_lake]));
        relax_river_bends(r.stations, crest, .92);
        if (r.into_lake >= 0) {
            // 原始接岸段只定位坡向。沿同盆下降方向延续到水下槽床与湖底相交。
            auto& st = r.stations;
            const auto& lake = body.lakes[r.into_lake];
            const double shore = pool_shore_y[r.into_lake];
            const double w = bankfull_width(st.back().q_mean_m3s * kBankfullMult, 1.);
            const double step = std::clamp(w * .5, 3., 8.);
            const double relief = std::min(shore - lake.floor_m, 2. * st.back().d_bf_m);
            const double start_s = st.back().s_m;
            while (st.back().s_m - start_s < 8. * w && st.back().z_orig > shore - relief) {
                const auto& p = st.back();
                const auto& a = st[st.size()-2];
                const double angle = std::atan2(p.z-a.z, p.x-a.x);
                RiverStation next = p;
                for (int k : {0, -1, 1, -2, 2}) {
                    const double dir = angle + k * step / (6. * w);
                    const double x = p.x + step * std::cos(dir), z = p.z + step * std::sin(dir);
                    const double y = eval_macro_ground(x, z);
                    if (y >= next.z_orig || y > shore || x < lake.west || x > lake.east ||
                        z < lake.north || z > lake.south) continue;
                    next.x = x; next.z = z; next.z_orig = y;
                    next.s_m = p.s_m + step;
                }
                if (next.s_m == p.s_m) break;
                st.push_back(next);
            }
        }
        junction_ceil[r.id].assign(r.stations.size(), std::numeric_limits<double>::infinity());
        // 延拓与漏斗改变了槽宽，按展开后的宽度复核弧内最小半径。
        if (r.into_lake >= 0 || r.from_lake >= 0 || receiving_bay(body, r) >= 0) {
            r.length_m = r.stations.back().s_m;
            recompute_station_hydraulics(r, &junction_ceil[r.id]);
            relax_river_bends(r.stations, crest, .92);
        }
        constrain_spline_radius(r.stations, crest);
        for (auto& st : r.stations) st.z_orig = eval_macro_ground(st.x, st.z);
        r.length_m = r.stations.back().s_m;
    }
    for (auto it = body.reaches.rbegin(); it != body.reaches.rend(); ++it) {
        const auto& r = *it;
        if (r.down_reach < 0 || r.down_station < 0) continue;
        const auto& dst = body.reaches[r.down_reach];
        const auto& join = dst.stations[r.down_station];
        double limit = join.z_orig;
        for (size_t i = 0; i + 1 < r.stations.size(); ++i) {
            const auto& st = r.stations[i];
            limit = std::min(limit, std::min(st.z_orig, junction_ceil[r.id][i]));
        }
        auto& ceil = junction_ceil[r.down_reach];
        ceil[r.down_station] = std::min(ceil[r.down_station], limit);
        for (int i = r.down_station - 1; i >= 0; --i) {
            const auto& st = dst.stations[i];
            const double d = join.s_m - st.s_m;
            if (d >= 140.0) break;
            ceil[i] = std::min(ceil[i], st.z_orig - std::max(0.0, st.z_orig - limit) *
                                                      (1.0 - smoothstep3(d / 140.0)));
        }
    }
    for (int r = 0; r < body.rows; ++r) {
        for (int c = 0; c < body.cols; ++c) {
            auto& gravel = body.ctrl_alluvium_m[size_t(r) * body.cols + c];
            if (gravel <= 0.0f) continue;
            double gx = 0.0, gz = 0.0;
            eval_bspline(body.ctrl_rock_m, body.rows, body.cols, c, r, body.spacing_m, &gx, &gz);
            gravel *= float(1.0 - smoothstep3((std::hypot(gx, gz) - 0.055) / 0.095));
        }
    }
    for (auto& r : body.reaches) {
        // 汇口顶托可能改变岸线位置与宽度。受水河完成后，支流跟随同一实站。
        if (r.down_reach >= 0 && r.down_station >= 0) {
            const auto& join = body.reaches[r.down_reach].stations[r.down_station];
            r.stations.back().x = join.x;
            r.stations.back().z = join.z;
        }
        recompute_station_hydraulics(r, &junction_ceil[r.id]);
        if (r.from_lake >= 0 || receiving_bay(body, r) >= 0 || r.down_reach >= 0) {
            const int crest = r.from_lake < 0 ? -1 : int(lake_crest_station(r, body.lakes[r.from_lake]));
            constrain_spline_radius(r.stations, crest);
            for (auto& st : r.stations) st.z_orig = eval_macro_ground(st.x, st.z);
            r.length_m = r.stations.back().s_m;
            recompute_station_hydraulics(r, &junction_ceil[r.id]);
        }
        if (r.down_reach < 0 || r.down_station < 0) continue;
        const auto& join = body.reaches[r.down_reach].stations[r.down_station];
        const auto end = r.stations.back();
        const double dz = join.z_thalweg - end.z_thalweg;
        const double dd = join.d_max_m - end.d_max_m;
        const double transition = std::min(r.length_m, std::max(45.0, 24.0 * std::abs(dz)));
        for (auto& st : r.stations) {
            const double w = smoothstep3(1.0 - (r.length_m - st.s_m) / transition);
            st.z_thalweg += w * dz;
            st.z_rock_bed += w * dz;
            st.d_max_m += w * dd;
            st.z_sill += w * (join.z_sill - end.z_sill);
            st.asymmetry *= 1.0 - w;
            // 合流处两条深泓接平。窄支流两岸进入主河过水断面后随之降低，
            // 不能在支流自身的宽度内强行维持主河的整个切深。
            if (!r.is_ephemeral && w > 0.) {
                st.hard_left = st.hard_left && st.asymmetry > 0.05;
                st.hard_right = st.hard_right && st.asymmetry < -0.05;
                limit_alluvial_depth(st);
                st.z_sill = std::min(st.z_sill, st.z_thalweg + 0.88 * st.d_max_m);
            }
        }
    }

    for (auto& r : body.reaches) recover_channel_hydraulics(r);

    // 计算 Strahler 河序
    for (int pass = 0; pass < 6; ++pass) {
        std::vector<std::vector<int>> child_orders(body.reaches.size());
        for (const auto& r : body.reaches) {
            if (r.down_reach >= 0) child_orders[r.down_reach].push_back(r.order);
        }
        for (size_t r = 0; r < body.reaches.size(); ++r) {
            if (child_orders[r].empty()) continue;
            int mx = 1, cnt = 0;
            for (int o : child_orders[r]) {
                if (o > mx) { mx = o; cnt = 1; }
                else if (o == mx) ++cnt;
            }
            body.reaches[r].order = std::max(body.reaches[r].order, cnt >= 2 ? mx + 1 : mx);
        }
    }

    // 6. 建立稳态连续潜水面 ctrl_wt_m（河湖水面钉定排泄水头，山脊按入渗补给抬升并受骨架底板托举）
    for (int lr = 0; lr < body.rows; ++lr) {
        for (int lc = 0; lc < body.cols; ++lc) {
            const size_t lk = size_t(lr) * body.cols + lc;
            const double g_y = body.ctrl_rock_m[lk] + body.ctrl_soil_m[lk];
            const double sk_y = body.ctrl_skel_top_m[lk];
            const double cd = std::max(0.0, double(body.ctrl_coast_m[lk]));
            // 离岸越远潜水面越高，但受地表与渗透埋深限制（河谷低处埋深 0~1m，山脊高处埋深 8~38m）
            const double mound = 0.008 * std::sqrt(cd * 100.0) * (double(body.ctrl_runoff_mm[lk]) / 500.0);
            const double depth_est = std::clamp(28.0 - mound, 0.8, 42.0);
            body.ctrl_wt_m[lk] = float(std::clamp(g_y - depth_est, sk_y + 2.5, g_y - 0.3));
        }
    }
    for (const auto& lk : body.lakes) {
        const int c_lo = std::clamp(int(std::floor((lk.west - body.x0_m) / body.spacing_m)), 0, body.cols - 1);
        const int c_hi = std::clamp(int(std::ceil((lk.east - body.x0_m) / body.spacing_m)), 0, body.cols - 1);
        const int r_lo = std::clamp(int(std::floor((lk.north - body.z0_m) / body.spacing_m)), 0, body.rows - 1);
        const int r_hi = std::clamp(int(std::ceil((lk.south - body.z0_m) / body.spacing_m)), 0, body.rows - 1);
        for (int r = r_lo; r <= r_hi; ++r) {
            for (int c = c_lo; c <= c_hi; ++c) {
                const size_t k = size_t(r) * body.cols + c;
                const double g_y = body.ctrl_rock_m[k] + body.ctrl_soil_m[k];
                body.ctrl_wt_m[k] = float(std::min(g_y, std::max(double(body.ctrl_wt_m[k]), lk.spill_m - 0.5)));
            }
        }
    }
    for (const auto& r : body.reaches) {
        for (const auto& st : r.stations) {
            const int lc = std::clamp(int(std::lround((st.x - body.x0_m) / body.spacing_m)), 0, body.cols - 1);
            const int lr = std::clamp(int(std::lround((st.z - body.z0_m) / body.spacing_m)), 0, body.rows - 1);
            const size_t k = size_t(lr) * body.cols + lc;
            body.ctrl_wt_m[k] = float(std::min(double(body.ctrl_wt_m[k]), st.z_thalweg + 0.65 * st.d_bf_m));
        }
    }
    smooth_control_field(body.ctrl_wt_m, land_mask, body.rows, body.cols, 4);
    extrapolate_outside_mask(body.ctrl_wt_m, land_mask, body.rows, body.cols, 4);

    // 7. 生成符合空岛三维地质层序的天然地下空间（岩溶溶洞与暗河 + 断层裂隙富矿脉 + 浮石核心巨洞）
    Rng ug_rng = entity_rng(body.seed, ISLAND_STREAM,
                            "island:" + std::to_string(body.node_id) + ":subsurface:" + std::to_string(body.island_id));

    if (body.subsurface_network) {
        // 先取得成槽后的实床和围岩柱。洞口塑形后在步骤 8 末重建受影响的连通场。
        body.rebuild_spatial_index();
        underground::build(body, ug_rng, west_m, east_m, north_m, south_m);
    } else {
    // 7a. 石灰岩层内的岩溶溶洞与地下暗河（连接石灰岩接触带上游支流/洼地与下游深切河谷返泉口，纯成因驱动，无硬编码特判坐标）
    for (size_t r_idx = 0; r_idx < body.reaches.size() && body.cavities.size() < 14; ++r_idx) {
        const auto& up_r = body.reaches[r_idx];
        if (up_r.stations.size() < 8 || up_r.is_main_stem) continue;
        const auto& mid_st = up_r.stations[up_r.stations.size() / 3];
        if (mid_st.lith != LI_LIME) continue;

        // 寻找 400~2100 m 内高程更低的主干谷壁或崖壁返泉点
        const RiverStation* spring_target = nullptr;
        for (const auto& mr : body.reaches) {
            if (!mr.is_main_stem && mr.order < 2) continue;
            for (size_t si = 0; si < mr.stations.size(); si += 3) {
                const auto& cand = mr.stations[si];
                const double dist = std::hypot(cand.x - mid_st.x, cand.z - mid_st.z);
                if (dist >= 380.0 && dist <= 2100.0 && mid_st.z_thalweg - cand.z_thalweg >= 22.0) {
                    if (!spring_target || cand.z_thalweg < spring_target->z_thalweg) spring_target = &cand;
                }
            }
        }
        if (!spring_target) continue;

        // 确保与已有溶洞间距充足
        bool too_close = false;
        for (const auto& c : body.cavities) {
            if (!c.nodes.empty() && std::hypot(c.nodes.front().x - mid_st.x, c.nodes.front().z - mid_st.z) < 600.0) {
                too_close = true;
                break;
            }
        }
        if (too_close) continue;

        SubsurfaceCavity karst;
        karst.id = int(body.cavities.size());
        karst.kind = 0; // 石灰岩溶洞与暗河
        karst.open_inlet = true;
        karst.open_outlet = true;
        karst.flow_mean_m3s = std::max(0.06, 0.35 * mid_st.q_mean_m3s);
        karst.strike_deg = std::atan2(spring_target->z - mid_st.z, spring_target->x - mid_st.x) * 180.0 / kPi;

        const int n_kn = 13;
        const double dx = spring_target->x - mid_st.x, dz = spring_target->z - mid_st.z;
        const double len = std::max(1.0, std::hypot(dx, dz));
        const double nx = -dz / len, nz = dx / len;
        const double phase_k = ug_rng.uniform(0.0, 2.0 * kPi);
        for (int k = 0; k < n_kn; ++k) {
            const double t = double(k) / double(n_kn - 1);
            const double sway = std::sin(kPi * t) * 45.0 * std::sin(2.5 * kPi * t + phase_k);
            SubsurfaceNode sn;
            sn.x = mid_st.x + t * dx + nx * sway;
            sn.z = mid_st.z + t * dz + nz * sway;
            const double u = (sn.x - body.x0_m) / body.spacing_m;
            const double v = (sn.z - body.z0_m) / body.spacing_m;
            const double rk_y = eval_bspline(body.ctrl_rock_m, body.rows, body.cols, u, v, body.spacing_m);
            const double sk_y = eval_bspline(body.ctrl_skel_top_m, body.rows, body.cols, u, v, body.spacing_m);
            // 入口陡降落水漏斗 → 中段顺层溶洞大厅与暗河 → 出口平缓返泉洞口
            const double drop_curve = (t < 0.16) ? (t / 0.16 * 0.55) : (0.55 + 0.45 * (t - 0.16) / 0.84);
            const double base_y = mid_st.z_thalweg - drop_curve * (mid_st.z_thalweg - (spring_target->z_thalweg + 0.8));
            const bool is_chamber = (k == 4 || k == 8);
            sn.rx_m = is_chamber ? ug_rng.uniform(11.0, 17.5) : ug_rng.uniform(3.8, 6.2);
            sn.ry_m = is_chamber ? ug_rng.uniform(6.5, 10.5) : ug_rng.uniform(2.8, 4.6);
            if (k > 0 && k + 1 < n_kn) {
                sn.y = std::clamp(base_y, sk_y + sn.ry_m + 8.0, rk_y - sn.ry_m - 5.5);
            } else {
                sn.y = base_y;
            }
            sn.water_depth_m = is_chamber ? 1.85 : 0.95;
            karst.nodes.push_back(sn);
        }
        body.cavities.push_back(std::move(karst));
    }

    // 7b. 辉长岩基底构造断层裂隙与立体富矿脉带（顺板块构造主轴斜插地底）
    const int n_veins = 5;
    for (int v_i = 0; v_i < n_veins; ++v_i) {
        const double fx = west_m + (0.22 + 0.14 * v_i) * (east_m - west_m) + ug_rng.uniform(-450.0, 450.0);
        const double fz = north_m + ug_rng.uniform(0.25, 0.75) * (south_m - north_m);
        const double u = (fx - body.x0_m) / body.spacing_m;
        const double v = (fz - body.z0_m) / body.spacing_m;
        if (eval_bspline(body.ctrl_coast_m, body.rows, body.cols, u, v, body.spacing_m) < 600.0) continue;

        SubsurfaceCavity vein;
        vein.id = int(body.cavities.size());
        vein.kind = 1; // 断层裂隙与富金属矿脉带
        const double strike = body.plate_axis_rad + ug_rng.uniform(-0.28, 0.28);
        vein.strike_deg = strike * 180.0 / kPi;
        vein.dip_deg = ug_rng.uniform(64.0, 76.0);
        const double half_len = ug_rng.uniform(450.0, 950.0);
        for (int k = 0; k < 7; ++k) {
            const double s = -half_len + 2.0 * half_len * (double(k) / 6.0);
            SubsurfaceNode sn;
            sn.x = fx + s * std::cos(strike);
            sn.z = fz + s * std::sin(strike);
            const double uu = (sn.x - body.x0_m) / body.spacing_m;
            const double vv = (sn.z - body.z0_m) / body.spacing_m;
            const double rk = eval_bspline(body.ctrl_rock_m, body.rows, body.cols, uu, vv, body.spacing_m);
            const double sk = eval_bspline(body.ctrl_skel_top_m, body.rows, body.cols, uu, vv, body.spacing_m);
            sn.y = 0.55 * sk + 0.45 * rk;
            sn.rx_m = ug_rng.uniform(4.5, 8.5);   // 矿脉半厚
            sn.ry_m = std::max(45.0, 0.35 * (rk - sk)); // 矿脉垂向延伸半高
            sn.water_depth_m = 0.0;
            vein.nodes.push_back(sn);
        }
        body.cavities.push_back(std::move(vein));
    }

    // 7c. 深部空岛浮石骨架巨型气泡空腔（严格在 skel_top 以下、bottom_y 以上）
    for (int p_i = 0; p_i < 8; ++p_i) {
        const double px = west_m + ug_rng.uniform(0.18, 0.82) * (east_m - west_m);
        const double pz = north_m + ug_rng.uniform(0.18, 0.82) * (south_m - north_m);
        const double u = (px - body.x0_m) / body.spacing_m;
        const double v = (pz - body.z0_m) / body.spacing_m;
        const double cd = eval_bspline(body.ctrl_coast_m, body.rows, body.cols, u, v, body.spacing_m);
        if (cd < 800.0) continue;
        const double sk = eval_bspline(body.ctrl_skel_top_m, body.rows, body.cols, u, v, body.spacing_m);
        const double top = eval_macro_ground(px, pz);
        const double bot = compute_island_bottom(body.rim_m, body.cliff_m, body.max_shore_m, cd, px, pz, harm, top, top);
        if (sk - bot < 140.0) continue;

        SubsurfaceCavity pvoid;
        pvoid.id = int(body.cavities.size());
        pvoid.kind = 2; // 浮石核心巨型空腔
        const int n_bubbles = 3;
        const double dir = ug_rng.uniform(0.0, 2.0 * kPi);
        for (int b = 0; b < n_bubbles; ++b) {
            SubsurfaceNode sn;
            sn.x = px + (b - 1) * 55.0 * std::cos(dir);
            sn.z = pz + (b - 1) * 55.0 * std::sin(dir);
            sn.rx_m = (b == 1) ? ug_rng.uniform(28.0, 44.0) : ug_rng.uniform(16.0, 24.0);
            sn.ry_m = (b == 1) ? ug_rng.uniform(16.0, 26.0) : ug_rng.uniform(10.0, 15.0);
            sn.y = bot + 0.52 * (sk - bot) + (b - 1) * 8.0;
            sn.water_depth_m = 0.0;
            pvoid.nodes.push_back(sn);
        }
        body.cavities.push_back(std::move(pvoid));
    }

    } // v1～v3 成形路径
    // 汇口和伏流站号已经确定。只补下游缺失的自由出流段，不重新分配集水量。
    for (auto& r : body.reaches) {
        auto& s = r.stations;
        if (!r.exits_island() || s.size() < 2) continue;
        const size_t last = s.size() - 1;
        const double width = s.back().w_bf_m;
        const double ds = std::clamp(s.back().s_m - s[last-1].s_m, 4., 8.);
        const double grade = std::clamp(s.back().slope, kValleySlope, .11);
        // 最后一宽范围内不允许潭尾逆坡收口。保留原岸肩高度和冲积层厚度。
        for (size_t j = 1; j <= last; ++j) {
            if (s[last].s_m - s[j].s_m > width || int(j) <= r.spring_station) continue;
            const double fall = kValleySlope * (s[j].s_m - s[j-1].s_m);
            auto& p = s[j];
            const double cut = std::max(0., p.z_thalweg - s[j-1].z_thalweg + fall);
            p.z_thalweg -= cut;
            p.d_max_m += cut;
            p.z_rock_bed = std::min(p.z_rock_bed - cut, s[j-1].z_rock_bed - fall);
            p.z_sill = p.z_thalweg;
        }
        spline_tangents(s);
        double angle = std::atan2(s.back().tz, s.back().tx);
        for (;;) {
            const auto& a = s.back();
            double gx, gz;
            const double cd = eval_bspline(body.ctrl_coast_m, body.rows, body.cols,
                (a.x-body.x0_m)/body.spacing_m, (a.z-body.z0_m)/body.spacing_m, body.spacing_m, &gx, &gz);
            // 端盖的半宽衰减和厘米量化余量全部留在崖外。
            if (cd <= -std::max(24., width) - .05) break;
            if (s.size() - last > size_t(body.rows + body.cols) * 2 || s.size() >= 65535)
                throw std::runtime_error("river outlet did not reach the coast");
            // 能沿现有切线出岛就不动；擦岸或背岸时按弯曲半径约束渐转向岸外。
            const double nx = std::cos(angle), nz = std::sin(angle);
            if (s.size() > last + 1 && gx*nx + gz*nz > -.65 * std::hypot(gx,gz)) {
                const double limit = ds / std::max(4.*width, 2.*ds);
                angle += std::clamp(std::atan2(gx*nz - gz*nx, -gx*nx - gz*nz), -limit, limit);
            }
            auto p = a;
            p.x += ds*std::cos(angle);
            p.z += ds*std::sin(angle);
            p.s_m += ds;
            p.z_orig = eval_macro_ground(p.x, p.z);
            p.z_thalweg -= ds*grade;
            p.z_rock_bed -= ds*grade;
            p.z_sill = p.z_thalweg;
            s.push_back(p);
        }
        r.length_m = s.back().s_m;
        recover_channel_hydraulics(r);
    }
    // 8. 全岛按实际细部岩阶坡度搜寻并提取裸露硬岩山崖与尖锐岩脊特征折线（供贴线网格对齐与硬边法线断开，立住山崖真棱角）
    struct CliffCand {
        double slope = 0.0, x = 0.0, z = 0.0, rk = 0.0, tx = 1.0, tz = 0.0;
    };
    std::vector<CliffCand> cliff_cands;
    for (int r = 2; r + 2 < hrows; ++r) {
        for (int c = 2; c + 2 < hcols; ++c) {
            const int32_t k = r * hcols + c;
            if (!hland[k] || is_chan[k] || cell_lake_id[k] >= 0 || valley_owner_reach[k] >= 0) continue;
            const double u = (hx[k] - body.x0_m) / body.spacing_m;
            const double v = (hz[k] - body.z0_m) / body.spacing_m;
            const double cd = eval_bspline(body.ctrl_coast_m, body.rows, body.cols, u, v, body.spacing_m);
            if (cd < 220.0) continue;
            const double sl = eval_bspline(body.ctrl_soil_m, body.rows, body.cols, u, v, body.spacing_m);
            if (sl >= 0.095) continue;
            constexpr double dh = 2.0;
            const double y_c = eval_macro_ground(hx[k], hz[k]);
            const double gx = (eval_macro_ground(hx[k] + dh, hz[k]) - eval_macro_ground(hx[k] - dh, hz[k])) / (2.0 * dh);
            const double gz = (eval_macro_ground(hx[k], hz[k] + dh) - eval_macro_ground(hx[k], hz[k] - dh)) / (2.0 * dh);
            const double slope = std::hypot(gx, gz);
            if (slope > 0.58) { // > 30.1° 纯裸露硬岩山崖面（已排除河谷走廊）
                const double len_g = std::max(1e-6, slope);
                cliff_cands.push_back({slope, hx[k], hz[k], y_c, -gz / len_g, gx / len_g});
            }
        }
    }
    std::sort(cliff_cands.begin(), cliff_cands.end(), [](const CliffCand& a, const CliffCand& b) {
        return a.slope > b.slope;
    });
    body.breaklines = trace_cliff_bands(cliff_cands,[&](double x,double z){return body.sample_surface(x,z);});

    body.rebuild_spatial_index();
    body.build_seconds = now_seconds() - t_start;
    return body;
}

void IslandBody3D::rebuild_spatial_index(bool keep_lake_cache) {
    const double total_w = std::max(CHUNK_SIZE_M, (cols - 1) * spacing_m);
    const double total_h = std::max(CHUNK_SIZE_M, (rows - 1) * spacing_m);
    bucket_cols = std::max(1, int(std::ceil(total_w / CHUNK_SIZE_M)) + 1);
    bucket_rows = std::max(1, int(std::ceil(total_h / CHUNK_SIZE_M)) + 1);
    buckets.assign(size_t(bucket_rows) * size_t(bucket_cols), SpatialBucket{});

    auto visit_box = [&](double x_lo, double z_lo, double x_hi, double z_hi, auto&& fn) {
        const int c0 = std::clamp(int(std::floor((x_lo - x0_m) / CHUNK_SIZE_M)), 0, bucket_cols - 1);
        const int c1 = std::clamp(int(std::floor((x_hi - x0_m) / CHUNK_SIZE_M)), 0, bucket_cols - 1);
        const int r0 = std::clamp(int(std::floor((z_lo - z0_m) / CHUNK_SIZE_M)), 0, bucket_rows - 1);
        const int r1 = std::clamp(int(std::floor((z_hi - z0_m) / CHUNK_SIZE_M)), 0, bucket_rows - 1);
        for (int r = r0; r <= r1; ++r) {
            for (int c = c0; c <= c1; ++c) {
                fn(buckets[size_t(r) * bucket_cols + c]);
            }
        }
    };

    for (size_t r = 0; r < reaches.size(); ++r) {
        const auto& st = reaches[r].stations;
        for (size_t i = 0; i + 1 < st.size(); ++i) {
            const double pad = std::max(st[i].w_fp_m, st[i + 1].w_fp_m) + 45.0;
            const int32_t code = int32_t((r << 16) | (i & 0xFFFFu));
            visit_box(std::min(st[i].x, st[i + 1].x) - pad, std::min(st[i].z, st[i + 1].z) - pad,
                      std::max(st[i].x, st[i + 1].x) + pad, std::max(st[i].z, st[i + 1].z) + pad,
                      [&](SpatialBucket& b) { b.reach_segs.push_back(code); });
        }
    }
    for (size_t l = 0; l < lakes.size(); ++l) {
        const auto& lk = lakes[l];
        visit_box(lk.west - 96.0, lk.north - 96.0, lk.east + 96.0, lk.south + 96.0,
                  [&](SpatialBucket& b) { b.lake_ids.push_back(int32_t(l)); });
        constexpr double reach = CHUNK_SIZE_M;
        for (size_t i = 0; i < lk.core_pts.size(); ++i) {
            const auto& cp = lk.core_pts[i];
            const uint64_t code = (uint64_t(l) << 32) | i;
            visit_box(cp[0] - reach, cp[1] - reach, cp[0] + reach, cp[1] + reach,
                      [&](SpatialBucket& b) { b.lake_cores.push_back(code); });
        }
    }
    for (size_t c = 0; c < cavities.size(); ++c) {
        const auto& cv = cavities[c];
        if (cv.nodes.empty()) continue;
        double xlo = 1e18, xhi = -1e18, zlo = 1e18, zhi = -1e18;
        cv.each_path([&](const auto& path) {
          for (const auto& nd : path) {
            const double r = nd.rx_m + 20.0 + (cv.kind == 1 ? nd.ry_m : 0.);
            xlo = std::min(xlo, nd.x - r); xhi = std::max(xhi, nd.x + r);
            zlo = std::min(zlo, nd.z - r); zhi = std::max(zhi, nd.z + r);
          }
        });
        visit_box(xlo, zlo, xhi, zhi, [&](SpatialBucket& b) { b.cavity_ids.push_back(int32_t(c)); });
    }
    for (size_t bi = 0; bi < breaklines.size(); ++bi) {
        const auto& pts = breaklines[bi].pts;
        for (size_t j = 0; j + 1 < pts.size(); ++j) {
            const int32_t code = int32_t((bi << 16) | (j & 0xFFFFu));
            visit_box(std::min(pts[j][0], pts[j + 1][0]) - 25.0, std::min(pts[j][2], pts[j + 1][2]) - 25.0,
                      std::max(pts[j][0], pts[j + 1][0]) + 25.0, std::max(pts[j][2], pts[j + 1][2]) + 25.0,
                      [&](SpatialBucket& b) { b.break_segs.push_back(code); });
        }
    }
    for (auto& lk : lakes) {
        if (lk.out_reach >= 0 && size_t(lk.out_reach) < reaches.size()) {
            const auto& outlet = reaches[lk.out_reach];
            if (!outlet.stations.empty()) lk.outlet_crest_s_m = outlet.stations[lake_crest_station(outlet, lk)].s_m;
        }
    }

    // 游戏按索引已有的拓扑寻湖，不为网页岸线扫描全岛实床。
    if (pages) return;
    // 用完成河槽和洞口塑形后的实床重建连通场。空间桶已登记这些局部地貌。
    const auto bed_y = [&](double x, double z) {
        return sample_surface_impl(x, z, SurfaceDetail::bed).ground_y;
    };
    for (auto& lk : lakes) {
        if (lk.core_pts.empty()) lk.core_pts.push_back({lk.cx, lk.cz});
        if (!keep_lake_cache || lk.access.head.empty()) {
            lake_storage::rebuild_lake_access(lk, std::clamp(spacing_m * .25, 1.0, 4.0), bed_y, solution_bed,
                solution_bed && size_t(lk.out_reach) < reaches.size() ? &reaches[lk.out_reach] : nullptr);
        }
        lk.shore_loops.clear();
        const double x_lo = lk.west - 32.0, x_hi = lk.east + 32.0;
        const double z_lo = lk.north - 32.0, z_hi = lk.south + 32.0;
        const double span = std::max(40.0, std::max(x_hi - x_lo, z_hi - z_lo));
        // 每条岸环至少保留约百格的主轴分辨率，小湖再限制到 6 m。
        const double gs = std::clamp(span / 112., 4., lk.max_area_m2 < 1.e6 ? 6. : 12.);
        const int gcols = std::max(4, int(std::ceil((x_hi - x_lo) / gs)) + 1);
        const int grows = std::max(4, int(std::ceil((z_hi - z_lo) / gs)) + 1);
        std::vector<double> fval(size_t(grows) * gcols, 1.0);
        for (int r = 0; r < grows; ++r) {
            for (int c = 0; c < gcols; ++c) {
                const double x = x_lo + c * gs, z = z_lo + r * gs;
                const double height = bed_y(x, z) - lk.spill_m;
                const double loss = lake_storage::sample_lake_spill_loss(lk, x, z);
                fval[size_t(r) * gcols + c] = loss > 0.0 ? std::max(height, loss) : height;
            }
        }
        // 从 core_pts 连通漫水标记真实湖盆内部，排除鞍部以外相邻低谷
        std::vector<uint8_t> conn(size_t(grows) * gcols, 0);
        std::vector<int32_t> q;
        for (const auto& cp : lk.core_pts) {
            const int cc = std::clamp(int(std::lround((cp[0] - x_lo) / gs)), 0, gcols - 1);
            const int cr = std::clamp(int(std::lround((cp[1] - z_lo) / gs)), 0, grows - 1);
            const int32_t idx = cr * gcols + cc;
            if (!conn[idx]) { conn[idx] = 1; q.push_back(idx); }
        }
        size_t qh = 0;
        while (qh < q.size()) {
            const int32_t cur = q[qh++];
            const int r = cur / gcols, c = cur % gcols;
            const int dr[4] = {-1, 1, 0, 0}, dc[4] = {0, 0, -1, 1};
            for (int d = 0; d < 4; ++d) {
                const int nr = r + dr[d], nc = c + dc[d];
                if (nr < 0 || nr >= grows || nc < 0 || nc >= gcols) continue;
                const int32_t ni = nr * gcols + nc;
                if (!conn[ni] && fval[ni] <= 0.25) { conn[ni] = 1; q.push_back(ni); }
            }
        }
        for (size_t i = 0; i < fval.size(); ++i) {
            if (fval[i] < 0.0 && !conn[i]) fval[i] = std::max(0.35, -fval[i]);
        }

        // Marching-Squares 抽取零等高折线段并串接成环
        struct Seg2 { std::array<double, 2> a, b; bool used = false; };
        std::vector<Seg2> segs;
        auto interp_pt = [&](double x1, double z1, double v1, double x2, double z2, double v2) -> std::array<double, 2> {
            const double denom = v2 - v1;
            const double t = std::abs(denom) > 1e-9 ? std::clamp(-v1 / denom, 0.02, 0.98) : 0.5;
            return {x1 + t * (x2 - x1), z1 + t * (z2 - z1)};
        };
        for (int r = 0; r + 1 < grows; ++r) {
            for (int c = 0; c + 1 < gcols; ++c) {
                const double v00 = fval[size_t(r) * gcols + c];
                const double v10 = fval[size_t(r) * gcols + c + 1];
                const double v11 = fval[size_t(r + 1) * gcols + c + 1];
                const double v01 = fval[size_t(r + 1) * gcols + c];
                const int mask = (v00 < 0.0 ? 1 : 0) | (v10 < 0.0 ? 2 : 0) | (v11 < 0.0 ? 4 : 0) | (v01 < 0.0 ? 8 : 0);
                if (mask == 0 || mask == 15) continue;
                const double x0 = x_lo + c * gs, x1 = x0 + gs;
                const double z0 = z_lo + r * gs, z1 = z0 + gs;
                std::array<double, 2> e[4];
                if ((v00 < 0.0) != (v10 < 0.0)) e[0] = interp_pt(x0, z0, v00, x1, z0, v10);
                if ((v10 < 0.0) != (v11 < 0.0)) e[1] = interp_pt(x1, z0, v10, x1, z1, v11);
                if ((v01 < 0.0) != (v11 < 0.0)) e[2] = interp_pt(x0, z1, v01, x1, z1, v11);
                if ((v00 < 0.0) != (v01 < 0.0)) e[3] = interp_pt(x0, z0, v00, x0, z1, v01);
                auto push_e = [&](int ia, int ib) { segs.push_back({e[ia], e[ib], false}); };
                switch (mask) {
                    case 1: case 14: push_e(3, 0); break;
                    case 2: case 13: push_e(0, 1); break;
                    case 3: case 12: push_e(3, 1); break;
                    case 4: case 11: push_e(1, 2); break;
                    case 5: push_e(3, 2); push_e(0, 1); break;
                    case 6: case 9: push_e(0, 2); break;
                    case 7: case 8: push_e(3, 2); break;
                    case 10: push_e(3, 0); push_e(1, 2); break;
                    default: break;
                }
            }
        }

        const double weld_tol = 0.12 * gs;
        for (size_t i = 0; i < segs.size(); ++i) {
            if (segs[i].used) continue;
            segs[i].used = true;
            std::deque<std::array<double, 2>> chain = {segs[i].a, segs[i].b};
            bool extended = true;
            while (extended) {
                extended = false;
                for (size_t j = 0; j < segs.size(); ++j) {
                    if (segs[j].used) continue;
                    if (std::hypot(segs[j].a[0] - chain.back()[0], segs[j].a[1] - chain.back()[1]) < weld_tol) {
                        chain.push_back(segs[j].b); segs[j].used = true; extended = true;
                    } else if (std::hypot(segs[j].b[0] - chain.back()[0], segs[j].b[1] - chain.back()[1]) < weld_tol) {
                        chain.push_back(segs[j].a); segs[j].used = true; extended = true;
                    } else if (std::hypot(segs[j].b[0] - chain.front()[0], segs[j].b[1] - chain.front()[1]) < weld_tol) {
                        chain.push_front(segs[j].a); segs[j].used = true; extended = true;
                    } else if (std::hypot(segs[j].a[0] - chain.front()[0], segs[j].a[1] - chain.front()[1]) < weld_tol) {
                        chain.push_front(segs[j].b); segs[j].used = true; extended = true;
                    }
                }
            }
            if (chain.size() < 6) continue;
            std::vector<std::array<double, 2>> loop(chain.begin(), chain.end());
            const bool closed_loop = std::hypot(loop.front()[0] - loop.back()[0], loop.front()[1] - loop.back()[1]) < 1.5 * gs;
            if (closed_loop && loop.size() > 6) loop.pop_back();
            const size_t m = loop.size();
            std::vector<std::array<double, 2>> sm = loop;
            for (int pass = 0; pass < 2; ++pass) {
                for (size_t k = 0; k < m; ++k) {
                    if (!closed_loop && (k == 0 || k + 1 == m)) continue;
                    const auto& p_prev = loop[(k + m - 1) % m];
                    const auto& p_next = loop[(k + 1) % m];
                    sm[k][0] = 0.22 * p_prev[0] + 0.56 * loop[k][0] + 0.22 * p_next[0];
                    sm[k][1] = 0.22 * p_prev[1] + 0.56 * loop[k][1] + 0.22 * p_next[1];
                }
                loop = sm;
            }
            lk.shore_loops.push_back(std::move(loop));
        }
        if (!lk.shore_loops.empty()) {
            size_t best_i = 0;
            for (size_t i = 1; i < lk.shore_loops.size(); ++i) {
                if (lk.shore_loops[i].size() > lk.shore_loops[best_i].size()) best_i = i;
            }
            lk.shoreline = lk.shore_loops[best_i];
        }
    }
}

IslandBody3D::BankProfile IslandBody3D::bank_profile(int rid,double s) const {
    const auto &reach=reaches.at(rid);
    const auto axis=sample_river_axis(reach,s);
    const auto &a=reach.stations[axis.next-1],&b=reach.stations[axis.next];
    const int bay=receiving_bay(*this,reach);
    const auto p=banks::profile(a,b,axis.fraction,1.,bay>=0 ? &lakes[bay] : nullptr,reach.into_lake>=0);
    BankProfile out;
    auto &lines=out.lines;
    lines[0]={axis.x,axis.z};
    for (int i=0;i<2;++i) {
        auto side=p.side(i==0);
        const double sign=i ? -1. : 1.;
        const double width=(alluvial_banks ? side.shoulder.v : side.half.v)-sign*side.center.v;
        const auto point=[&](double offset) {
            return std::array<double,2>{axis.x+sign*axis.nx*offset,axis.z+sign*axis.nz*offset};
        };
        // 从平滑槽底过渡到常流岸坡的切点，受本地平均水深限制。
        lines[1+i]=point(width*bank_ramp(width,p.mean.v));
        lines[3+i]=point(width);
        if (!alluvial_banks || width<=2. || side.bend.v<=.05 || p.depth.v<=0.) continue;
        const double r=banks::ramp(width,p.mean).v;
        const double base=p.depth.v/(width*(1.-r));
        auto add=[&](double u){out.slopes[i][out.count[i]++]=point(width*u);};
        if (side.outside) {
            const double band=banks::scarp_width(side,base,r).v;
            if (band>=.99) continue;
            for (double k:{0.,r,.5,1.-r,1.}) add(.5+(k-.5)*band);
        } else if (side.hard.v<1.) {
            const double toe=banks::bar_toe(r).v;
            for (double k:{toe*(1.-r),toe,1.-r}) add(k);
        }
    }
    return out;
}

ContinuousSurfaceSample IslandBody3D::sample_surface(double x, double z) const {
    return sample_surface_impl(x, z, SurfaceDetail::full);
}

ContinuousSurfaceSample IslandBody3D::sample_hydraulic_surface(double x, double z) const {
    return sample_surface_impl(x, z, SurfaceDetail::hydraulic);
}

ContinuousSurfaceSample IslandBody3D::sample_collision_surface(double x, double z) const {
    return sample_surface_impl(x, z, SurfaceDetail::collision);
}

ContinuousSurfaceSample IslandBody3D::sample_surface_impl(double x, double z, SurfaceDetail detail) const {
    ContinuousSurfaceSample out;
    if (rows < 4 || cols < 4) return out;
    const bool surface_details = detail == SurfaceDetail::full || detail == SurfaceDetail::collision;

    const double u = (x - x0_m) / spacing_m;
    const double v = (z - z0_m) / spacing_m;
    if (pages) pages->ensure(u, v, surface_details ? std::max(2.4, 92. / spacing_m) + 1e-7 : 0.);
    const auto& local_ctrl_rock_m = pages ? pages->fields[0] : ctrl_rock_m;
    const auto& local_ctrl_soil_m = pages ? pages->fields[1] : ctrl_soil_m;
    const auto& local_ctrl_alluvium_m = pages ? pages->fields[2] : ctrl_alluvium_m;
    const auto& local_ctrl_strat_top_m = pages ? pages->fields[3] : ctrl_strat_top_m;
    const auto& local_ctrl_skel_top_m = pages ? pages->fields[4] : ctrl_skel_top_m;
    const auto& local_ctrl_wt_m = pages ? pages->fields[5] : ctrl_wt_m;
    const SplinePatch patch(rows, cols, u, v);
    out.coast_dist_m = patch.eval(ctrl_coast_m, spacing_m);
    out.land = (out.coast_dist_m > 0.0);

    double rgx = 0.0, rgz = 0.0, sgx = 0.0, sgz = 0.0;
    double rock_base = patch.eval(local_ctrl_rock_m, spacing_m, &rgx, &rgz);
    const double soil_base = std::max(0.0, patch.eval(local_ctrl_soil_m, spacing_m, &sgx, &sgz));
    const double alluv_base = surface_details
        ? std::clamp(patch.eval(local_ctrl_alluvium_m, spacing_m), 0.0, soil_base) : 0.0;
    out.strat_top_y = patch.eval(local_ctrl_strat_top_m, spacing_m);
    out.skel_top_y = patch.eval(local_ctrl_skel_top_m, spacing_m);
    if (surface_details) out.water_table_y = patch.eval(local_ctrl_wt_m, spacing_m);

    // 地表、法线和湖岸射线反复查询同一岛，构造波束参数只依赖岛体身份和轴向。
    struct HarmonicCache {
        uint64_t seed;
        int64_t node;
        int island;
        double axis;
        StructuralHarmonics field;
    };
    thread_local HarmonicCache cache{seed, node_id, island_id, plate_axis_rad,
                                    StructuralHarmonics::make(seed, node_id, island_id, plate_axis_rad)};
    if (cache.seed != seed || cache.node != node_id || cache.island != island_id || cache.axis != plate_axis_rad) {
        cache = {seed, node_id, island_id, plate_axis_rad, StructuralHarmonics::make(seed, node_id, island_id, plate_axis_rad)};
    }
    const auto& harm = cache.field;
    const double coast_fade = smoothstep3(std::max(0.0, out.coast_dist_m) / 140.0);
    const double macro_grad = std::hypot(rgx + sgx, rgz + sgz);
    out.macro_slope_deg = std::atan(macro_grad) * 180.0 / kPi;
    if (surface_details && out.land) {
        const double rk_ring = 0.25 * (
            eval_bspline(local_ctrl_rock_m, rows, cols, u + 2.4, v, spacing_m) +
            eval_bspline(local_ctrl_rock_m, rows, cols, u - 2.4, v, spacing_m) +
            eval_bspline(local_ctrl_rock_m, rows, cols, u, v + 2.4, spacing_m) +
            eval_bspline(local_ctrl_rock_m, rows, cols, u, v - 2.4, spacing_m));
        out.ridge_convex_m = rock_base - rk_ring;
    }
    const double steep_w = smoothstep3((std::hypot(rgx, rgz) - 0.22) / 0.14);
    const double bare_w = std::exp(-soil_base / 0.18) * steep_w * coast_fade;

    using banks::Field;
    const Field world_x(x,1.,0.),world_z(z,0.,1.);
    Field grade_x(rgx+sgx),grade_z(rgz+sgz),relief;
    double hgx=0.,hgz=0.,dw=0.,dd=0.;
    const double micro_struct=harm.eval(x,z,bare_w,&hgx,&hgz,alluvial_banks ? &dw : nullptr,solution_bed);
    const double bed_step=structural_bedding_step(rock_base,out.strat_top_y,out.skel_top_y,strat,
                                                   solution_bed || bare_w > .03 ? bare_w : 0.,
                                                   alluvial_banks ? &dd : nullptr);
    Field uncarved(rock_base+soil_base+micro_struct+bed_step,rgx+sgx+hgx,rgz+sgz+hgz);
    if (alluvial_banks) {
        const auto field=[&](const auto &grid) {
            double dx,dz;
            const double h=patch.eval(grid,spacing_m,&dx,&dz);
            return Field(h,dx,dz);
        };
        const Field soil(soil_base,sgx,sgz),coast=field(ctrl_coast_m);
        const auto rh=patch.hessian(local_ctrl_rock_m,spacing_m),sh=patch.hessian(local_ctrl_soil_m,spacing_m);
        grade_x={rgx+sgx,rh[0]+sh[0],rh[1]+sh[1]};
        grade_z={rgz+sgz,rh[1]+sh[1],rh[2]+sh[2]};
        if (bare_w>0.) {
            const auto slope=banks::length({rgx,rh[0],rh[1]},{rgz,rh[1],rh[2]});
            const double e=std::exp(-soil_base/.18);
            const Field bare=Field(e,-sgx*e/.18,-sgz*e/.18)*banks::smooth((slope-.22)/.14)*banks::smooth(coast/140.);
            const auto top=field(local_ctrl_strat_top_m);
            const double gain=dw+bed_step/bare_w;
            uncarved.x+=gain*bare.x+dd*(top.x-rgx)/std::max(1.e-6,strat.scale);
            uncarved.z+=gain*bare.z+dd*(top.z-rgz)/std::max(1.e-6,strat.scale);
        }
        if (soil_base>.12 && macro_grad<.39) {
            relief=banks::terrace(world_x,world_z,soil,field(local_ctrl_alluvium_m),uncarved-field(local_ctrl_wt_m),
                banks::length(grade_x,grade_z),coast,plate_axis_rad,harm.phase[0]);
            // 常水位以下的湖床、咽喉和水下深泓由湖盆冲淤控制。漫滩微地形只在
            // 消落上缘逐渐出现，按距湖框的外扩距离连续退出影响，避免切断湖心通路。
            if (relief.v!=0. && !buckets.empty()) {
                const int ix=std::clamp(int(std::floor((x-x0_m)/CHUNK_SIZE_M)),0,bucket_cols-1);
                const int iz=std::clamp(int(std::floor((z-z0_m)/CHUNK_SIZE_M)),0,bucket_rows-1);
                for (int id:buckets[size_t(iz)*bucket_cols+ix].lake_ids) {
                    const auto &lk=lakes[id];
                    const auto outside=banks::max(banks::max(lk.west-world_x,world_x-lk.east),
                                                  banks::max(lk.north-world_z,world_z-lk.south));
                    const auto exposure=banks::smooth((uncarved-lk.spill_m-.20)/
                        std::max(.1,lk.level_curve_m.back()-lk.spill_m-.20));
                    relief=relief*banks::max(exposure,banks::smooth(outside/96.));
                }
            }
            uncarved=uncarved+relief;
        }
    }
    rock_base += micro_struct + bed_step;
    out.original_rock_y = rock_base;

    double ground_y = alluvial_banks ? uncarved.v : rock_base + soil_base;
    double rock_y = rock_base;
    double alluv_m = alluv_base;
    double gx = uncarved.x;
    double gz = uncarved.z;
    uint8_t zone = (soil_base < 0.14 && std::hypot(gx, gz) > 0.50) ? 4 : 0;

    // 真实成因崖脚崩积倒石堆裙带：仅在顺上坡 45~90 m 确有陡峭裸岩山崖供石的麓坡带连片发育（彻底告别随机山腰麻点！）
    double upslope_cliff_feed = 0.0;
    const double rgrad = std::hypot(rgx, rgz);
    if (surface_details && out.land && soil_base >= 0.08 && rgrad >= 0.21 && rgrad < 0.54) {
        const double ux_dir = rgx / rgrad, uz_dir = rgz / rgrad;
        for (double up_d : {48.0, 92.0}) {
            const double uu = (x + ux_dir * up_d - x0_m) / spacing_m;
            const double uv = (z + uz_dir * up_d - z0_m) / spacing_m;
            double urgx = 0.0, urgz = 0.0;
            (void)eval_bspline(local_ctrl_rock_m, rows, cols, uu, uv, spacing_m, &urgx, &urgz);
            const double usl = std::max(0.0, eval_bspline(local_ctrl_soil_m, rows, cols, uu, uv, spacing_m));
            const double ugrad = std::hypot(urgx, urgz);
            const double cliff_src = smoothstep3((ugrad - 0.28) / 0.14) * (1.0 - smoothstep3((usl - 0.06) / 0.14));
            upslope_cliff_feed = std::max(upslope_cliff_feed, cliff_src);
        }
    }

    // 查所在 256m 空间分块的局部湖盆与连续河段带状冲淤场（O(1) 局部开销）
    if (!buckets.empty()) {
        const int bc = std::clamp(int(std::floor((x - x0_m) / CHUNK_SIZE_M)), 0, bucket_cols - 1);
        const int br = std::clamp(int(std::floor((z - z0_m) / CHUNK_SIZE_M)), 0, bucket_rows - 1);
        const auto& bkt = buckets[size_t(br) * bucket_cols + bc];

        // 连续河段冲淤横断面合成（同一河段找最近投影，多支流汇口用光滑最小值过渡）
        struct BestProj {
            int rid = -1;
            int sid = 0;
            double t = 0.0, n = 0.0, d2 = 1e18;
        };
        std::array<BestProj, 4> bests;
        int n_bests = 0;

        for (int32_t code : bkt.reach_segs) {
            const int rid = code >> 16;
            const int sid = code & 0xFFFF;
            const auto& st = reaches[rid].stations;
            double t = 0.0, n = 0.0, d2 = 0.0;
            project_to_segment(x, z, st[sid].x, st[sid].z, st[sid + 1].x, st[sid + 1].z, t, n, d2);
            // 弦用于粗筛，给曲线离弦距离留出一段弧长的余量。
            const double radius = 0.5 * std::max(st[sid].w_fp_m, st[sid + 1].w_fp_m) + 10.0 +
                                  (st[sid + 1].s_m - st[sid].s_m);
            if (d2 >= radius * radius) continue;
            int slot = -1;
            for (int k = 0; k < n_bests; ++k) {
                if (bests[k].rid == rid) { slot = k; break; }
            }
            if (slot >= 0) {
                if (d2 < bests[slot].d2) bests[slot] = {rid, sid, t, n, d2};
            } else if (n_bests < 4) {
                bests[n_bests++] = {rid, sid, t, n, d2};
            } else {
                int worst = 0;
                for (int k = 1; k < 4; ++k) if (bests[k].d2 > bests[worst].d2) worst = k;
                if (d2 < bests[worst].d2) bests[worst] = {rid, sid, t, n, d2};
            }
        }

        if (solution_bed && !bkt.lake_cores.empty()) {
            double tx, tz, sx, sz;
            const double top = patch.eval(local_ctrl_strat_top_m, spacing_m, &tx, &tz);
            const double skel = patch.eval(local_ctrl_skel_top_m, spacing_m, &sx, &sz);
            const auto cut = banks::solution_depth(strat, Field(top, tx, tz), uncarved,
                Field(soil_base, sgx, sgz), Field(skel, sx, sz), world_x, world_z, bkt.lake_cores, lakes);
            uncarved = uncarved - cut;
            ground_y = uncarved.v;
            gx = uncarved.x;
            gz = uncarved.z;
            rock_y -= cut.v;
        }
        double best_dist = 1e18;
        const double uncut_ground = ground_y;
        const double uncut_rock = rock_y;
        for (int k = 0; k < n_bests; ++k) {
            auto& bp = bests[k];
            const auto axis = project_river_curve(reaches[bp.rid].stations, x, z, bp.sid, bp.t, bp.n, bp.d2);
            const auto& a = reaches[bp.rid].stations[bp.sid];
            const auto& b = reaches[bp.rid].stations[bp.sid + 1];
            const double f = bp.t;
            if (alluvial_banks) {
                const auto &reach=reaches[bp.rid];
                const int bay=receiving_bay(*this,reach);
                double w=0.,alluv=0.,cv=0.;
                uint8_t kind=0;
                const auto h=banks::carve(reach,bp.sid,f,bp.n,axis,world_x,world_z,uncarved,grade_x,grade_z,
                    bay>=0 ? &lakes[bay] : nullptr,relief,w,alluv,cv,kind,solution_bed);
                if (w<=0.) continue;
                if (h.v<ground_y) {
                    ground_y=h.v;gx=h.x;gz=h.z;
                    rock_y=std::min(rock_y,h.v-alluv);
                }
                alluv_m=std::max(alluv_m,w*alluv);
                out.chan_valley_w=std::max(out.chan_valley_w,cv);
                if (std::abs(bp.n)<best_dist && kind) {
                    best_dist=std::abs(bp.n);zone=kind;
                    out.reach_id=bp.rid;out.reach_s_m=a.s_m+f*(b.s_m-a.s_m);out.reach_n_m=bp.n;
                }
                continue;
            }
            RiverStation interp = a;
            interp.s_m = a.s_m + f * (b.s_m - a.s_m);
            interp.x = axis.x;
            interp.z = axis.z;
            interp.z_orig = ground_y;
            interp.z_thalweg = a.z_thalweg + f * (b.z_thalweg - a.z_thalweg);
            interp.z_rock_bed = a.z_rock_bed + f * (b.z_rock_bed - a.z_rock_bed);
            interp.w_bf_m = a.w_bf_m + f * (b.w_bf_m - a.w_bf_m);
            interp.d_bf_m = a.d_bf_m + f * (b.d_bf_m - a.d_bf_m);
            interp.d_max_m = a.d_max_m + f * (b.d_max_m - a.d_max_m);
            interp.w_fp_m = a.w_fp_m + f * (b.w_fp_m - a.w_fp_m);
            interp.asymmetry = a.asymmetry + f * (b.asymmetry - a.asymmetry);

            const auto& reach = reaches[bp.rid];
            // 源头第一站已接纳上游汇水。只在首末站以外的径向端盖退回母床。
            double end_fade = 1.;
            if ((bp.sid == 0 && f == 0.) || (bp.sid + 2 == int(reach.stations.size()) && f == 1.)) {
                const double along = ((x - axis.x) * axis.dx + (z - axis.z) * axis.dz) /
                                     std::max(1.e-9, std::hypot(axis.dx, axis.dz));
                end_fade = 1. - smoothstep3(std::abs(along) / std::max(1., .5 * interp.w_bf_m));
            }

            double ch_bed = ground_y, ch_rock = rock_y, w_ch = 0.0, ch_alluv = 0.0, cv_w = 0.0;
            uint8_t ch_zone = 0;
            const double hard_left = (1.0 - f) * a.hard_left + f * b.hard_left;
            const double hard_right = (1.0 - f) * a.hard_right + f * b.hard_right;
            const double dx = axis.dx, dz = axis.dz;
            const double cross = -dz * (x - interp.x) + dx * (z - interp.z);
            const double endcap_side = bp.d2 > 1e-12
                ? std::clamp(std::abs(cross) / std::max(1e-9, std::sqrt((dx * dx + dz * dz) * bp.d2)), 0.0, 1.0)
                : 1.0;
            evaluate_channel_cross_profile(interp, bp.n, hard_left, hard_right, endcap_side,
                                           ch_bed, ch_rock, w_ch, ch_alluv, ch_zone, &cv_w);
            const int bay = receiving_bay(*this, reach);
            if (bay >= 0) {
                // 浅滩横向随母床起伏，不能用中轴的绝对高程去削平倾斜的湖底。
                const auto& lake = lakes[bay];
                const double flood = lake.level_curve_m.back();
                const double bank_y = a.z_orig + f * (b.z_orig - a.z_orig);
                const double valley = smoothstep5((bank_y - flood) / (lake.natural_flood_ceiling_m() - flood));
                const double relief = (1.0 - valley) * (uncut_ground - bank_y);
                ch_bed += relief;
                ch_rock += relief;
                // 冲刷在常年湖岸接触带展开，造床水深以外的上游河岸沿用普通冲淤断面。
                if (reach.into_lake >= 0 && interp.d_max_m > 0. && bank_y < lake.spill_m + interp.d_max_m) {
                    const double half = .5 * interp.w_bf_m;
                    const double offset = .56 * half * interp.asymmetry * endcap_side;
                    const double side = half + (bp.n < 0. ? offset : -offset);
                    const double gradient = (dx * gz - dz * gx) / std::max(1.e-9, std::hypot(dx, dz));
                    const double cut = mouth_shoulder_cut(interp, std::abs(bp.n) - half, side,
                        .5 * interp.w_fp_m + 10. - half, bp.n < 0. ? -gradient : gradient);
                    const double open = 1. - smoothstep3((bank_y - lake.spill_m) / interp.d_max_m);
                    const double soft = 1. - (bp.n < 0. ? hard_right : hard_left);
                    const double delta = cut * open * soft * endcap_side;
                    ch_bed -= delta;
                    ch_rock -= delta;
                }
            }
            w_ch *= end_fade;
            cv_w *= end_fade;
            if (w_ch > 0.0) {
                ground_y = std::min(ground_y, uncut_ground - w_ch * std::max(0.0, uncut_ground - ch_bed));
                rock_y = std::min(rock_y, uncut_rock - w_ch * std::max(0.0, uncut_rock - ch_rock));
                alluv_m = std::max(alluv_m, w_ch * ch_alluv);
                out.chan_valley_w = std::max(out.chan_valley_w, cv_w);
                if (std::abs(bp.n) < best_dist && ch_zone != 0) {
                    best_dist = std::abs(bp.n);
                    zone = ch_zone;
                    out.reach_id = bp.rid;
                    out.reach_s_m = interp.s_m;
                    out.reach_n_m = bp.n;
                }
            }
        }

        out.river_cut_m = uncut_ground - ground_y;
        // 检查地表落水洞/返泉天然缓漏斗凹陷（圆顺过渡，避免单顶点深刺）
        for (int32_t cid : bkt.cavity_ids) {
            const auto& cv = cavities[cid];
            if (cv.kind != 0 || cv.nodes.empty()) continue;
            auto apply_portal = [&](const SubsurfaceNode& portal, bool open, bool sink) {
                if (!open) return;
                const double d = std::hypot(x - portal.x, z - portal.z);
                const double r_p = std::max(18.0, portal.rx_m * 3.2);
                if (d < r_p) {
                    const double f = 1.0 - smoothstep5(d / r_p);
                    if (subsurface_network) {
                        const auto dist = banks::length(world_x-portal.x,world_z-portal.z);
                        // 溶蚀塌陷形成内陡外缓的落水漏斗，出泉冲刷留下较宽的浅潭。
                        const auto apron = 1.-banks::smoother(dist/r_p);
                        const auto pit = 1.-banks::smoother(dist/(portal.rx_m*(sink ? 1.45 : 2.4)));
                        const auto h = Field(ground_y,gx,gz) - portal.ry_m*(.35*apron+.65*pit);
                        ground_y=h.v; gx=h.x; gz=h.z;
                    } else if (alluvial_banks) {
                        const Field surface(ground_y,gx,gz);
                        const auto h=surface-(1.-banks::smoother(banks::length(world_x-portal.x,world_z-portal.z)/r_p))*
                            banks::clamp(.35*(surface-portal.y),.8,2.8);
                        ground_y=h.v;gx=h.x;gz=h.z;
                    } else ground_y -= f * std::min(2.8, std::max(0.8, 0.35 * (ground_y - portal.y)));
                    rock_y = std::min(rock_y, ground_y);
                    zone = 5;
                }
            };
            apply_portal(cv.nodes.front(), cv.open_inlet, true);
            apply_portal(cv.nodes.back(), cv.open_outlet, false);
        }

        // 到此已合成溶蚀、河槽和洞口的实床及梯度。逐核回溯湖水路径只确定湖区
        // 归属和沉积物，对天然碰撞面没有贡献。走水和全属性查询仍执行原路径。
        if (detail == SurfaceDetail::full || detail == SurfaceDetail::hydraulic) {
            double nearest_ridge = std::numeric_limits<double>::infinity();
            for (int32_t lid : bkt.lake_ids) {
                const auto& lk = spatial_lake(lid);
                const double high = std::min(lk.level_curve_m.back(), lk.spill_m + 0.45);
                if (uncut_ground > high + 0.20 || x < lk.west || x > lk.east || z < lk.north || z > lk.south) continue;
                const double field = lake_storage::sample_lake_access(lk, x, z);
                if (field >= high + 1.15) continue;
                const double ridge = field <= high - 0.35 ? field : lake_path_ridge(lk, bkt, x, z);
                if (ridge > high + 0.35) continue;
                const double w = 2.0 * smoothstep3((high + 0.20 - uncut_ground) / 1.8) *
                                 smoothstep3((high + 0.35 - ridge) / 0.6);
                out.lake_basin_w = std::max(out.lake_basin_w, w);
                if (uncut_ground <= high && ridge < nearest_ridge) {
                    nearest_ridge = ridge;
                    out.lake_id = lid;
                    zone = 3;
                    alluv_m = std::max(alluv_m, std::min(soil_base, 0.45));
                }
            }
        }
    }

    out.ground_y = ground_y;
    if (detail != SurfaceDetail::bed) {
        out.bottom_y = compute_island_bottom(rim_m, cliff_m, max_shore_m, std::max(0.0, out.coast_dist_m),
                                             x, z, harm, rock_base + soil_base, ground_y);
    }
    if (!surface_details) return out;
    rock_y = std::min(ground_y, std::max(out.skel_top_y, rock_y));
    out.rock_y = rock_y;
    out.soil_m = std::max(0.0, ground_y - rock_y);
    out.alluvium_m = std::clamp(alluv_m, 0.0, out.soil_m);
    out.water_table_y = std::clamp(out.water_table_y, out.skel_top_y + 1.0, out.ground_y);
    out.bedrock_lith = lith_at(out.rock_y - 0.05, out.strat_top_y, out.skel_top_y, strat);

    // 旧档保留原有的法线。v3 的梯度随上面各段连续场解析传播。
    if (out.land && !alluvial_banks) {
        constexpr double h = 0.75;
        const auto quick_y = [&](double qx, double qz) {
            return sample_surface_impl(qx, qz, SurfaceDetail::bed).ground_y;
        };
        gx = (quick_y(x + h, z) - quick_y(x - h, z)) / (2.0 * h);
        gz = (quick_y(x, z + h) - quick_y(x, z - h)) / (2.0 * h);
    }

    const double nlen = std::sqrt(gx * gx + 1.0 + gz * gz);
    out.nx = -gx / nlen;
    out.ny = 1.0 / nlen;
    out.nz = -gz / nlen;
    out.slope_deg = std::atan(std::hypot(gx, gz)) * 180.0 / kPi;
    if (out.soil_m < 0.06 && out.slope_deg >= 31.0 && zone == 0) zone = 4;
    out.zone = zone;
    if (zone != 1 && zone != 3 && upslope_cliff_feed > 0.15 && out.soil_m >= 0.08) {
        const double foot_window = smoothstep3((out.macro_slope_deg - 12.5) / 5.5) *
                                   (1.0 - smoothstep3((out.macro_slope_deg - 24.5) / 4.0));
        out.talus_m = upslope_cliff_feed * foot_window * std::min(1.4, 0.85 * out.soil_m + 0.12);
    }

    if (!out.land) out.surface_mat = SUB_AIR;
    else if (out.alluvium_m > 0.12) out.surface_mat = SUB_ALLUVIUM;
    else if (out.talus_m > 0.15) out.surface_mat = SUB_TALUS;
    else if (out.soil_m >= 0.06) out.surface_mat = SUB_REGOLITH;
    else {
        switch (out.bedrock_lith) {
            case LI_LIME: out.surface_mat = SUB_LIMESTONE; break;
            case LI_MARL: out.surface_mat = SUB_MARL; break;
            case LI_GABBRO: out.surface_mat = SUB_GABBRO; break;
            case LI_SERP: out.surface_mat = SUB_SERPENTINITE; break;
            default: out.surface_mat = SUB_PUMICE; break;
        }
    }
    return out;
}

GeologyPoint3D IslandBody3D::sample_geology_3d(double x, double y, double z, const WaterMomentState* water) const {
    return geology_in_column(x,y,z,sample_surface(x,z),water);
}

GeologyPoint3D IslandBody3D::geology_in_column(double x, double y, double z,
        const ContinuousSurfaceSample& surf, const WaterMomentState* water) const {
    GeologyPoint3D pt;
    pt.ground_y = surf.ground_y;
    pt.rock_y = surf.rock_y;
    pt.water_table_y = surf.water_table_y;
    pt.bottom_y = surf.bottom_y;
    if (!surf.land || y > surf.ground_y || y < surf.bottom_y) {
        pt.mat = SUB_AIR;
        pt.inside_island = false;
        return pt;
    }
    pt.inside_island = true;
    pt.pore_head_m = std::max(0.0, surf.water_table_y - y);
    pt.saturated = (pt.pore_head_m > 0.0);

    // 1. 先检查是否落在天然三维地下空间或断层矿脉带内
    if (!buckets.empty()) {
        const int bc = std::clamp(int(std::floor((x - x0_m) / CHUNK_SIZE_M)), 0, bucket_cols - 1);
        const int br = std::clamp(int(std::floor((z - z0_m) / CHUNK_SIZE_M)), 0, bucket_rows - 1);
        const auto& bkt = buckets[size_t(br) * bucket_cols + bc];

        for (int32_t cid : bkt.cavity_ids) {
            const auto& cv = cavities[cid];
            for (size_t path_index=0; path_index<=cv.branches.size(); ++path_index) {
              const auto& path = path_index ? cv.branches[path_index-1] : cv.nodes;
              if (subsurface_network && cv.kind==2 && y>=surf.skel_top_y) continue;
              for (size_t i = 0; i + 1 < path.size(); ++i) {
                const auto& a = path[i];
                const auto& b = path[i + 1];
                const double vx = b.x - a.x, vy = b.y - a.y, vz = b.z - a.z;
                const double l2 = vx * vx + vy * vy + vz * vz;
                const double h2 = vx*vx+vz*vz;
                const bool ore = subsurface_network && cv.kind == 1;
                const double u = (x-a.x)*vx + (z-a.z)*vz;
                if (ore && (u < 0. || u > h2)) continue;
                const double t = ore ? u/std::max(1.e-9,h2) :
                    (l2 > 1e-9 ? std::clamp((u+(y-a.y)*vy)/l2,0.,1.) : 0.);
                const double cx = a.x + t * vx, cy = a.y + t * vy, cz = a.z + t * vz;
                const double rx = std::max(0.5, a.rx_m + t * (b.rx_m - a.rx_m));
                const double ry = std::max(0.5, a.ry_m + t * (b.ry_m - a.ry_m));

                if (cv.kind == 1) {
                    // 倾斜构造断层矿脉片：判断到倾斜断裂平面的法向距离
                    if (y >= surf.rock_y - 2.0 || y <= surf.skel_top_y + 4.0) continue;
                    const double strike_rad = ore ? std::atan2(vz,vx) : cv.strike_deg * kPi / 180.0;
                    const double dip_rad = cv.dip_deg * kPi / 180.0;
                    const double horiz_n = -(x - cx) * std::sin(strike_rad) + (z - cz) * std::cos(strike_rad);
                    const double plane_dist = std::abs(horiz_n * std::sin(dip_rad) + (y - cy) * std::cos(dip_rad));
                    const double vertical_span = std::abs(y - cy) / ry;
                    if (plane_dist <= rx && vertical_span <= 1.0 &&
                        (!ore || std::hypot(plane_dist/rx, vertical_span) <= 1.)) {
                        // 矿脉中心偶有小型张裂晶洞，其余为高硬度热液金属矿脉
                        const double vug = std::sin(0.08 * x + 0.07 * y - 0.06 * z);
                        if (plane_dist < 0.28 * rx && vug > 0.78) {
                            pt.mat = pt.saturated ? SUB_CAVE_WATER : SUB_CAVE_AIR;
                            pt.cavity_id = cv.id;
                            pt.ksat_m_day = subsurface_mat_ksat_m_day(pt.mat);
                            return pt;
                        }
                        if (ore) pt.cavity_id = cv.id;
                        pt.mat = SUB_ORE_VEIN;
                        pt.tensile_mpa = 14.5;
                        pt.repose_deg = 82.0;
                        pt.ksat_m_day = subsurface_mat_ksat_m_day(pt.mat);
                        return pt;
                    }
                } else {
                    // 岩溶溶洞/暗河（拱顶平底自然洞腔）或深部浮石气泡巨洞
                    const double rough = 1.0 + 0.14 * std::sin(0.19 * x + 0.13 * z) * std::cos(0.23 * y);
                    const double dh2 = ((x - cx) * (x - cx) + (z - cz) * (z - cz)) / (rx * rx * rough * rough);
                    // 溶洞下部被暗河掏平，上部呈稳定力学拱形
                    const double dy = (y - cy) / (y >= cy ? ry * rough : 0.72 * ry);
                    if (dh2 + dy * dy <= 1.0) {
                        const double floor_y = cy - 0.72 * ry;
                        double wd = a.water_depth_m + t * (b.water_depth_m - a.water_depth_m);
                        if (subsurface_network && water && cv.kind==0 && size_t(cid)<water->cavity_flow_m3s.size())
                            wd *= std::pow(water->cavity_flow_m3s[cid]/cv.flow_mean_m3s,.6);
                        const bool in_stream = wd > .001 && y <= floor_y + wd;
                        // 有出口的岩溶通道按洞底水带及返泉水头判断壅水，避免整洞被区域潜水面涂满。
                        const double head = subsurface_network ? cv.nodes.back().y : surf.water_table_y-3.;
                        pt.mat = (in_stream || (cv.kind==0 && y<head)) ? SUB_CAVE_WATER : SUB_CAVE_AIR;
                        pt.saturated = (pt.mat == SUB_CAVE_WATER);
                        pt.cavity_id = cv.id;
                        pt.ksat_m_day = subsurface_mat_ksat_m_day(pt.mat);
                        return pt;
                    }
                }
              }
            }
        }
    }

    // 2. 表层松散覆盖层（真三维挖掘无支护会按各自休止角发生坍塌！）
    if (y > surf.rock_y) {
        if (surf.alluvium_m > 0.05 && y <= surf.rock_y + surf.alluvium_m) {
            pt.mat = SUB_ALLUVIUM;
            pt.tensile_mpa = 0.0;
            pt.repose_deg = pt.saturated ? 24.0 : 32.0; // 饱水砂砾流沙化休止角更低！
        } else if (surf.talus_m > 0.1 && surf.slope_deg > 24.0) {
            pt.mat = SUB_TALUS;
            pt.tensile_mpa = 0.0;
            pt.repose_deg = 36.0;
        } else {
            pt.mat = SUB_REGOLITH;
            pt.tensile_mpa = 0.02; // 微弱毛细/黏土内聚力
            pt.repose_deg = pt.saturated ? 19.0 : 27.5;
        }
        pt.ksat_m_day = subsurface_mat_ksat_m_day(pt.mat);
        return pt;
    }

    // 3. 三维褶皱基岩层序与浮石骨架层
    const uint8_t li = lith_at(y, surf.strat_top_y, surf.skel_top_y, strat);
    switch (li) {
        case LI_LIME:
            pt.mat = SUB_LIMESTONE;
            pt.tensile_mpa = 8.2;
            pt.repose_deg = 78.0;
            break;
        case LI_MARL:
            pt.mat = SUB_MARL;
            pt.tensile_mpa = 2.6;
            pt.repose_deg = 54.0;
            break;
        case LI_GABBRO:
            pt.mat = SUB_GABBRO;
            pt.tensile_mpa = 16.0;
            pt.repose_deg = 85.0;
            break;
        case LI_SERP:
            pt.mat = SUB_SERPENTINITE;
            pt.tensile_mpa = 6.4;
            pt.repose_deg = 70.0;
            break;
        default:
            pt.mat = SUB_PUMICE;
            pt.tensile_mpa = 1.9;
            pt.repose_deg = 68.0;
            break;
    }
    pt.ksat_m_day = subsurface_mat_ksat_m_day(pt.mat);
    return pt;
}

namespace {
void validate_calendar_weather(const LocalWaterForcing& weather) {
    weather.validate_antecedent();
    if (weather.rain_mm.empty() || weather.rain_mm.size() != weather.temp_c.size() ||
        !(weather.day_seconds > 0. && std::isfinite(weather.day_seconds))) {
        throw std::invalid_argument("Invalid island weather series or day length");
    }
    for (size_t i = 0; i < weather.rain_mm.size(); ++i) {
        if (!(weather.rain_mm[i] >= 0.) || !std::isfinite(weather.rain_mm[i]) || !std::isfinite(weather.temp_c[i]))
            throw std::invalid_argument("Invalid island rain or temperature");
    }
}
} // namespace

IslandWaterCalendar::IslandWaterCalendar(const IslandBody3D& body, LocalWaterForcing weather, int first_day)
    : body_(body), weather_(std::move(weather)), first_day_(first_day) {
    validate_calendar_weather(weather_);
    if (first_day < 0) throw std::invalid_argument("Negative calendar origin");
}

size_t IslandWaterCalendar::indexed_days() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return starts_.size();
}

WaterMomentState IslandWaterCalendar::solve(int day, double seconds, const std::vector<HydraulicNodeOverride>* overrides) {
    if (day < first_day_) throw std::invalid_argument("Day before calendar origin");
    std::lock_guard<std::mutex> lock(mutex_);
    auto state = body_.solve_calendar_day(weather_, day - first_day_, seconds, overrides, this);
    state.day = day;
    return state;
}

WaterMomentState IslandBody3D::solve_water_moment(const LocalWaterForcing& weather, int day, double seconds,
                                                  const std::vector<HydraulicNodeOverride>* overrides) const {
    validate_calendar_weather(weather);
    return solve_calendar_day(weather, day, seconds, overrides, nullptr);
}

WaterMomentState IslandBody3D::solve_calendar_day(const LocalWaterForcing& weather, int day, double seconds,
        const std::vector<HydraulicNodeOverride>* overrides, IslandWaterCalendar* calendar) const {
    if (day < 0 || size_t(day) >= weather.rain_mm.size() || !(seconds >= 0. && seconds <= weather.day_seconds))
        throw std::invalid_argument("Requested time outside island weather series");
    const double day_s = weather.day_seconds;
    const double frac_day = seconds / day_s;
    const auto* start = calendar && !calendar->starts_.empty()
        ? &calendar->starts_[std::min(size_t(day), calendar->starts_.size() - 1)] : nullptr;

    // 1. 接续上年 336 天前期雨雪 + 当年至目标时刻的快流/融雪/慢基流双水库积分（毫秒级！）
    double snow_pack_mm = 0.0;
    double fast_store_mm = 0.0;
    double slow_store_mm = mean_runoff_mm * bfi * (slow_days / year_days);
    constexpr double kTauFastDays = fast_days;
    constexpr double kTauSlowDays = slow_days;
    constexpr double kBfi = bfi;
    const double runoff_ratio = yield_ratio(mean_runoff_mm, mean_rain_mm);
    const double mean_daily_ro = mean_runoff_mm / 336.0;

    auto step_hydrology = [&](double rain_mm, double temp_ref_c, double dt_days, double& q_total_mm_day, double& q_base_mm_day) {
        // 按本岛有效集水海拔校正气温（融雪在日温 > 0.5°C 时按度日系数释放）
        const double local_temp = temp_ref_c;
        double liquid_mm = 0.0;
        if (local_temp <= snow_c) {
            snow_pack_mm += rain_mm * dt_days;
        } else {
            const double melt = std::min(snow_pack_mm, melt_mm_c_day * (local_temp - snow_c) * dt_days);
            snow_pack_mm -= melt;
            liquid_mm = rain_mm * dt_days + melt;
        }
        const double eff_in = liquid_mm * runoff_ratio;
        fast_store_mm += (1.0 - kBfi) * eff_in;
        slow_store_mm += kBfi * eff_in;

        const double decay_f = -std::expm1(-dt_days / kTauFastDays);
        const double decay_s = -std::expm1(-dt_days / kTauSlowDays);
        const double out_f = fast_store_mm * decay_f;
        const double out_s = slow_store_mm * decay_s;
        fast_store_mm -= out_f;
        slow_store_mm -= out_s;

        q_base_mm_day = out_s / dt_days;
        q_total_mm_day = (out_f + out_s) / dt_days;
    };

    WaterMomentState state;
    state.day = day;
    state.seconds = seconds;
    const size_t n_lakes = lakes.size();
    state.lake_stage_m.resize(n_lakes);
    state.lake_volume_m3.resize(n_lakes);
    state.lake_area_m2.resize(n_lakes);
    state.lake_outflow_m3s.resize(n_lakes);
    const double loss_ms = kLakeLossMDay / day_s;
    const double mean_rain_ms = (mean_rain_mm * 0.001 / 336.0) / day_s;
    std::vector<double> spill_storage_m3(n_lakes);
    for (size_t l = 0; l < n_lakes; ++l) {
        const auto& lake = lakes[l];
        const auto spill = bracket_lake_curve(lake.level_curve_m, lake.spill_m);
        spill_storage_m3[l] = spill.sample(lake.vol_curve_m3);
        if (start) continue;
        const double initial = lake_balance_level(lake, lake.mean_inflow_m3s, loss_ms - mean_rain_ms);
        // 旧 ZIB1 的第七档可能在溢口以下，从档案自身的曲线插值得真满溢库容。
        if (initial >= lake.spill_m) {
            state.lake_volume_m3[l] = lake.level_curve_m[kLakeSpillKnot] == lake.spill_m
                ? lake.max_volume_m3 : spill_storage_m3[l];
        } else {
            state.lake_volume_m3[l] = bracket_lake_curve(lake.level_curve_m, initial).sample(lake.vol_curve_m3);
        }
    }

    auto lake_area = [](const ContinuousLake& lake, double storage) {
        return storage <= 0.0 ? 0.0 : bracket_lake_curve(lake.vol_curve_m3, storage, 1.2).sample(lake.area_curve_m2);
    };
    auto lake_stage = [](const ContinuousLake& lake, double storage) {
        return storage <= 0.0 ? lake.floor_m
            : bracket_lake_curve(lake.vol_curve_m3, storage, ContinuousLake::high_stage_fraction).sample(lake.level_curve_m);
    };
    auto step_lakes = [&](double rain_mm, double dt_days, double factor) {
        const double rain_ms = rain_mm * 0.001 / day_s;
        const int sub = std::max(1, int(std::ceil(dt_days * 6.0)));
        const double sub_s = (dt_days * day_s) / sub;
        for (size_t l = 0; l < n_lakes; ++l) {
            const auto& lake = lakes[l];
            const double inflow = lake.mean_inflow_m3s * factor;
            const double sill_storage = spill_storage_m3[l];
            const auto& volume = lake.vol_curve_m3;
            const auto& level = lake.level_curve_m;
            const double top_span = volume.back() - volume[kLakeSpillKnot];
            const bool single_spill_segment = level[kLakeSpillKnot] <= lake.spill_m && top_span > 0.0;
            const double top_gradient = single_spill_segment ? (level.back() - level[kLakeSpillKnot]) / top_span : 0.0;
            double storage = state.lake_volume_m3[l];
            for (int ss = 0; ss < sub; ++ss) {
                const double net_inflow = inflow + (rain_ms - loss_ms) * lake_area(lake, storage);
                const double available = std::max(0.0, storage + net_inflow * sub_s);
                if (available <= sill_storage) {
                    storage = available;
                    continue;
                }
                // 隐式宽顶堰。溢流解位于满溢库容与本子步可用库容之间。
                double lo = sill_storage, hi = available;
                for (int iter = 0; iter < 24; ++iter) {
                    const double vol = 0.5 * (lo + hi);
                    const double stage = single_spill_segment ? level[kLakeSpillKnot] + top_gradient *
                        std::min(vol - volume[kLakeSpillKnot], ContinuousLake::high_stage_fraction * top_span) : lake_stage(lake, vol);
                    if (vol + sub_s * lake_weir_discharge(lake, stage) < available) lo = vol;
                    else hi = vol;
                }
                storage = 0.5 * (lo + hi);
            }
            state.lake_volume_m3[l] = storage;
        }
    };

    // 陆面产流和湖盆蓄排共用一条时间线，年界不重置库容。
    double q_tot = mean_daily_ro, q_base = mean_daily_ro * kBfi;
    auto step_day = [&](double rain_mm, double temp_c, double dt_days) {
        step_hydrology(rain_mm, temp_c, dt_days, q_tot, q_base);
        step_lakes(rain_mm, dt_days, q_tot / std::max(1e-4, mean_daily_ro));
    };
    auto remember = [&] {
        if (calendar) calendar->starts_.push_back({snow_pack_mm, fast_store_mm, slow_store_mm,
                                                    q_tot, q_base, state.lake_volume_m3});
    };
    int from = 0;
    if (start) {
        from = int(start - calendar->starts_.data());
        snow_pack_mm = start->snow;
        fast_store_mm = start->fast;
        slow_store_mm = start->slow;
        q_tot = start->runoff;
        q_base = start->baseflow;
        state.lake_volume_m3 = start->lakes;
    } else {
        for (size_t i = 0; i < weather.antecedent_rain_mm.size(); ++i)
            step_day(weather.antecedent_rain_mm[i], weather.antecedent_temp_c[i], 1.0);
        remember();
    }
    for (int d = from; d < day; ++d) {
        step_day(weather.rain_mm[d], weather.temp_c[d], 1.);
        remember();
    }
    // 零点继承前一整日结束状态。当天的雨雪只按实际经过的时间参与，部分日永不写回日界。
    if (frac_day > 0.) step_day(weather.rain_mm[day], weather.temp_c[day], frac_day);
    for (size_t l = 0; l < n_lakes; ++l) {
        const auto& lake = lakes[l];
        const double storage = state.lake_volume_m3[l];
        state.lake_stage_m[l] = lake_stage(lake, storage);
        state.lake_area_m2[l] = lake_area(lake, storage);
        state.lake_outflow_m3s[l] = lake_weir_discharge(lake, state.lake_stage_m[l]);
    }

    state.snow_mm = snow_pack_mm;
    state.fast_mm = fast_store_mm;
    state.slow_mm = slow_store_mm;
    state.runoff_mm_day = q_tot;
    state.baseflow_mm_day = q_base;
    state.runoff_factor = std::max(0.04, q_tot / std::max(1e-4, mean_daily_ro));
    state.baseflow_factor = std::max(0.24, q_base / std::max(1e-4, mean_daily_ro * kBfi));
    state.topsoil_saturation = std::clamp(0.14 + 0.58 * (fast_store_mm / std::max(3.5, mean_daily_ro * 2.5)) +
                                          0.24 * std::min(1.25, state.baseflow_factor), 0.0, 1.0);

    // 2. 地下暗河当刻流量
    state.cavity_flow_m3s.resize(cavities.size(), 0.0);
    for (size_t c = 0; c < cavities.size(); ++c) {
        if (!subsurface_network && cavities[c].kind == 0) {
            state.cavity_flow_m3s[c] = cavities[c].flow_mean_m3s * (0.65 * state.baseflow_factor + 0.35 * state.runoff_factor);
        }
    }

    // 3. 求解全岛每条连续河段沿程流量与「正常流 + 浅滩槛托水 + 下游回水曲线」连续水位
    const size_t nr = reaches.size();
    state.reach_flow_m3s.resize(nr);
    state.reach_stage_m.resize(nr);
    state.reach_max_depth_m.resize(nr);
    state.reach_wet_width_m.resize(nr);
    state.reach_velocity_ms.resize(nr);
    std::vector<double> crest_s(nr, 0.0);

    for (size_t r = 0; r < nr; ++r) {
        const auto& rc = reaches[r];
        const size_t ns = rc.stations.size();
        state.reach_flow_m3s[r].resize(ns);
        state.reach_stage_m[r].resize(ns);
        state.reach_max_depth_m[r].resize(ns);
        state.reach_wet_width_m[r].resize(ns);
        state.reach_velocity_ms[r].resize(ns);

        const double lake_q_add = (rc.from_lake >= 0) ? state.lake_outflow_m3s[rc.from_lake] : 0.0;
        const auto* source = rc.from_lake >= 0 ? &lakes[rc.from_lake] : nullptr;
        const double lake_mean_sub = source ? source->mean_inflow_m3s : 0.0;
        if (source) crest_s[r] = rc.stations[lake_crest_station(rc, *source)].s_m;

        const double storm_excess = smoothstep3((state.runoff_factor - 0.68) / 0.42);
        for (size_t i = 0; i < ns; ++i) {
            const auto& st = rc.stations[i];
            if (rc.is_ephemeral) {
                // 上游暴雨临时山溪：平时雨水全数下渗（干沟 q=0），仅大雨/强融雪超渗时起流走水
                state.reach_flow_m3s[r][i] = (storm_excess > 1e-3) ? (st.q_mean_m3s * state.runoff_factor * storm_excess) : 0.0;
                continue;
            }
            // 常流河由岩溶/裂隙基岩含水层持续补给基流（常态日不干缩成几厘米细水丝；仅久旱极枯日小溪沟水位合理回落）
            const double perennial_w = smoothstep3((st.area_km2 - 0.55) / 2.2);
            const double local_mult = perennial_w * (0.45 * state.runoff_factor + 0.55 * state.baseflow_factor) +
                                      (1.0 - perennial_w) * (0.55 * state.runoff_factor + 0.45 * state.baseflow_factor);
            const double local_release = source ? smoothstep3((st.s_m - crest_s[r] - 2.0) / 14.0) : 1.0;
            const double net_local_q = std::max(0.0, st.q_mean_m3s - lake_mean_sub) * local_mult * local_release;
            const double q_now = std::max(0.0, lake_q_add + net_local_q);
            state.reach_flow_m3s[r][i] = q_now;
        }
    }

    // 同河段并联分流。自然出流在返泉站合流，原有下游与入湖水量不变。
    // 每段只允许一条干路，支洞为盲洞。不得在低水期从断面借水。
    if (subsurface_network) {
        for (size_t i=0; i<nr; ++i) {
            const auto& r = reaches[i];
            if (r.into_cavity < 0) continue;
            auto& q = state.reach_flow_m3s[i];
            const auto& sink = r.stations[r.sink_station];
            const double fraction = cavities[r.into_cavity].flow_mean_m3s / sink.q_mean_m3s;
            const double flow = fraction * *std::min_element(q.begin()+r.sink_station, q.begin()+r.spring_station);
            state.cavity_flow_m3s[r.into_cavity] = flow;
            for (int j=r.sink_station; j<r.spring_station; ++j) q[j] -= flow;
        }
    }

    // 应用可选动态人工水工节点源汇与关闸截流（抽水器 ±Q 与水坝蓄水控泄，沿下游河段守恒传递）
    struct CrestOverride { double crest = -1e9; double inflow = 0.0; bool closed = false; };
    std::vector<std::vector<CrestOverride>> station_crest_override;
    if (overrides && !overrides->empty()) {
        station_crest_override.resize(nr);
        for (size_t r = 0; r < nr; ++r) station_crest_override[r].resize(reaches[r].stations.size());
        for (const auto& ov : *overrides) {
            if (ov.reach_id < 0 || size_t(ov.reach_id) >= nr) continue;
            const size_t ns = reaches[ov.reach_id].stations.size();
            if (ov.station_id < 0 || size_t(ov.station_id) >= ns) continue;
            if (ov.crest_elev_m > -1e8) {
                if (state.reach_dam_influence.empty()) {
                    state.reach_dam_influence.resize(nr);
                    state.reach_overbank_extra_m.resize(nr);
                    for (size_t r = 0; r < nr; ++r) {
                        state.reach_dam_influence[r].assign(reaches[r].stations.size(), -1);
                        state.reach_overbank_extra_m[r].resize(reaches[r].stations.size());
                    }
                }
                auto& control = station_crest_override[ov.reach_id][ov.station_id];
                control.crest = std::max(control.crest, ov.crest_elev_m);
                control.inflow = std::max(control.inflow, state.reach_flow_m3s[ov.reach_id][ov.station_id]);
                control.closed = control.closed || ov.gate_width_m == 0.0;
            }
            double dq = ov.source_sink_m3s;
            if (ov.gate_width_m == 0.0) {
                dq -= state.reach_flow_m3s[ov.reach_id][ov.station_id];
            }
            if (std::abs(dq) > 1e-6) {
                int cur_r = ov.reach_id, cur_s = ov.station_id;
                for (int hop = 0; hop < 16 && cur_r >= 0 && size_t(cur_r) < nr; ++hop) {
                    auto& qv = state.reach_flow_m3s[cur_r];
                    for (size_t si = size_t(std::max(0, cur_s)); si < qv.size(); ++si) {
                        qv[si] = std::max(0.0, qv[si] + dq);
                    }
                    const auto& rc = reaches[cur_r];
                    cur_s = rc.down_station;
                    cur_r = rc.down_reach;
                }
            }
        }
    }

    // 自下游干流向上游支流反推回水顶托连续水位（保证汇口与湖口处水位 100% 连续无跌落断崖！）
    for (size_t r = 0; r < nr; ++r) {
        const auto& rc = reaches[r];
        const size_t ns = rc.stations.size();
        const ContinuousLake* source = rc.from_lake >= 0 ? &lakes[rc.from_lake] : nullptr;
        const double source_stage = source ? state.lake_stage_m[rc.from_lake] : -1e9;
        const double source_flow = source ? state.lake_outflow_m3s[rc.from_lake] : 0.0;
        const double outlet_s = crest_s[r];
        double down_stage = -1e9;
        int dam = -1;
        if (rc.into_lake >= 0) {
            down_stage = state.lake_stage_m[rc.into_lake];
        } else if (rc.down_reach >= 0 && rc.down_station >= 0 && !state.reach_stage_m[rc.down_reach].empty()) {
            down_stage = state.reach_stage_m[rc.down_reach][rc.down_station];
            if (!state.reach_dam_influence.empty()) dam = state.reach_dam_influence[rc.down_reach][rc.down_station];
        }

        const double receiving_stage = down_stage;
        bool bay = rc.into_lake >= 0;
        for (int i = int(ns) - 1; i >= 0; --i) {
            const auto& st = rc.stations[i];
            const double q = state.reach_flow_m3s[r][i];
            // 只从河口连续向上辨认湖湾。越过第一道天然河岸后，局部低洼不能重置边界。
            // 固定几何边界，涨水时不能突然把有流速的断面重置成静水。
            const bool terminal = size_t(i + 1) == ns;
            bay = bay && dam < 0 && (terminal || ((!source || st.s_m > outlet_s) &&
                st.z_orig <= std::min(lakes[rc.into_lake].spill_m, receiving_stage)));
            const bool joined = rc.down_reach >= 0 && receiving_stage > -1.e8;
            // 直排岛缘的天然溢流同样逐段结算摩阻，末站取自由出流的正常水位。
            const bool free_outlet = source && source_flow > 1.e-5 && source_stage > source->spill_m && dam < 0;
            double stage_local;
            bool backwater = false;
            if (bay || (joined && terminal && q > 1.e-4)) {
                stage_local = receiving_stage;
            } else if (q <= 1e-4) {
                const double dry_stage = rc.is_ephemeral
                                             ? (st.z_thalweg - 0.45)
                                             : ((st.z_sill > st.z_thalweg + 0.15) ? (st.z_sill - 0.02) : (st.z_thalweg - 0.05));
                stage_local = dry_stage;
            } else if ((rc.into_lake >= 0 || joined || free_outlet) && dam < 0 && !terminal) {
                // 河口和支流汇口从已知尾水位逐段解复合断面摩阻。
                const double ds = rc.stations[i + 1].s_m - st.s_m;
                backwater = true;
                stage_local = backwater_stage(st, q, ds, down_stage);
            } else {
                // 复合自收束抛物线内槽（A(d) ∝ d^1.65, Rh ∝ d -> Q/Q_bf = (d/d_bf)^2.317）与弯道/浅滩槛水力耦合求解
                const double q_bf = std::max(0.05, st.q_bf_m3s);
                const double q_ratio = q / q_bf;
                const double pool_excess = std::max(0.0, st.d_max_m - st.d_bf_m);
                const double d_norm = (q_ratio <= 1.0)
                                          ? (st.d_bf_m * std::pow(q_ratio, 0.432) + pool_excess)
                                          : (st.d_max_m + 0.52 * st.d_bf_m * (std::pow(q_ratio, 0.60) - 1.0));
                const double stage_norm = st.z_thalweg + d_norm;
                const double sill_b = std::max(1.25, .60 * st.w_bf_m);
                const double h_over_sill = std::pow(q / (1.55 * sill_b), 2.0 / 3.0);
                const double stage_sill = st.z_sill + h_over_sill;
                stage_local = std::max(stage_norm, stage_sill);
            }
            double stage = (rc.is_ephemeral && q <= 1e-4) ? stage_local : std::max(stage_local, down_stage);
            if (source && !bay) {
                if (source_flow > 1e-5 && source_stage > source->spill_m) {
                    // 宽顶堰的临界水深为堰上总水头的 2/3，余下 1/3 转为流速水头。
                    const double funnel = std::clamp(2. * source->outlet_width_m, 15., 40.);
                    const double mix = smoothstep3((st.s_m - outlet_s) / funnel);
                    const double drawdown = (source_stage - source->spill_m) / 3.;
                    const double available = source_stage - mix * drawdown;
                    // 自由跌水段从临界水深进入下游。缓流近似不能把已转换的速度水头加回堰后。
                    if (free_outlet) stage = std::min(stage, available);
                    stage = available + mix * (stage - available);
                } else {
                    const double mix = smoothstep3((st.s_m - outlet_s - 4.0) / 32.0);
                    // 湖面未达溢槛时，湖侧引线仍由湖水水平回填。堰后孤潭以
                    // 本地槽底与下游回水为准，不把湖水跨越干槛送往下游。
                    if (st.s_m <= outlet_s) stage = source_stage;
                    else {
                        const double dry = std::min(source_stage, st.z_thalweg - 0.03);
                        stage = dry + mix * (stage - dry);
                        // 下游孤潭的静水面可向上游回填到实床，不能随退水插值
                        // 在同一潭内反坡。到槛前仍受湖水上限约束。
                        if (dam < 0 && !rc.is_ephemeral)
                            stage = std::max(stage, std::min(source_stage, down_stage));
                    }
                }
            }
            if (rc.into_lake >= 0) {
                if (source && dam < 0) stage = std::min(source_stage, stage);
                stage = bay ? receiving_stage : std::max(down_stage, stage);
            }
            if (dam >= 0 && !(down_stage > stage_local && stage >= stage_local && (!rc.is_ephemeral || q > 1e-4))) dam = -1;
            const auto* control = station_crest_override.empty() ? nullptr : &station_crest_override[r][i];
            if (control && control->crest > -1e8 &&
                (q > 1e-5 || control->inflow > 1e-5 || stage > st.z_thalweg + 1e-3)) {
                const double weir_b = std::max(2.0, st.w_bf_m);
                const double h_weir = (q > 1e-4) ? std::pow(q / (1.705 * weir_b), 2.0 / 3.0) : 0.0;
                const double crest_head = control->crest + h_weir;
                if (crest_head > stage) {
                    const bool blocks = control->closed || (size_t(i + 1) < ns &&
                        (state.reach_flow_m3s[r][i + 1] <= 1e-5 || crest_head > state.reach_stage_m[r][i + 1] + 0.35));
                    dam = int(state.dam_controls.size());
                    state.dam_controls.push_back({int(r), i, blocks});
                    stage = crest_head;
                }
            }
            if (!state.reach_dam_influence.empty()) state.reach_dam_influence[r][i] = dam;
            state.reach_stage_m[r][i] = stage;
            const double step_s = (i > 0) ? std::max(1.0, st.s_m - rc.stations[i - 1].s_m) : 15.0;
            const double backwater_len = std::max(45.0, 1.8 * st.d_max_m / std::max(0.0015, st.slope));
            const double decay = std::clamp(-std::expm1(-step_s / backwater_len), 0.04, 0.45);
            // 自由排向岛缘的常流河也受下一站实水面顶托。衰减的是人工壅水
            // 的附加影响，不能让同一深潭的上游水位反低于下游。
            down_stage = rc.into_lake >= 0 || joined || free_outlet || (!rc.is_ephemeral && dam < 0)
                ? stage : stage - std::max(0.0, stage - stage_local) * decay;

            const double d_max = std::max(0.0, state.reach_stage_m[r][i] - st.z_thalweg);
            state.reach_max_depth_m[r][i] = d_max;
            if (d_max <= 0.0) {
                state.reach_wet_width_m[r][i] = 0.0;
                state.reach_velocity_ms[r][i] = 0.0;
            } else {
                const double bank_depth = backwater ? st.d_max_m : std::max(0.25, st.d_max_m);
                double w_wet = d_max < bank_depth
                    ? st.w_bf_m * std::pow(d_max / bank_depth, 0.46)
                    : st.w_bf_m + (st.w_fp_m - st.w_bf_m) * inundated_fraction(d_max - bank_depth, bank_depth);
                if (dam >= 0) {
                    const double overbank_h = std::max(0.0, stage - (st.z_thalweg + st.d_max_m));
                    if (overbank_h > 0.05) {
                        const double extra = std::clamp(overbank_h * 28.0, 0.0, 220.0);
                        state.reach_overbank_extra_m[r][i] = extra;
                        state.max_overbank_extra_m = std::max(state.max_overbank_extra_m, extra);
                        const double thal_n = 0.28 * st.w_bf_m * st.asymmetry;
                        const double radius = 0.5 * st.w_fp_m + extra;
                        const int steps = std::max(1, int(std::ceil((radius + std::abs(thal_n)) / 12.0)));
                        double connected_width = 0.0;
                        for (double edge : {-radius, radius}) {
                            double prev_bed = st.z_thalweg;
                            const double step = std::abs(edge - thal_n) / steps;
                            for (int j = 1; j <= steps; ++j) {
                                const double n = thal_n + (edge - thal_n) * j / steps;
                                const auto ground = sample_surface_impl(st.x - st.tz * n, st.z + st.tx * n, SurfaceDetail::bed);
                                if (!ground.land) break;
                                if (ground.ground_y >= stage) {
                                    connected_width += step * (stage - prev_bed) / (ground.ground_y - prev_bed);
                                    break;
                                }
                                connected_width += step;
                                prev_bed = ground.ground_y;
                            }
                        }
                        w_wet = connected_width;
                    }
                }
                const bool flat_sheet = backwater && st.d_max_m == 0.;
                const double area_wet = std::max(0.05, (flat_sheet ? 1. : 0.64) * w_wet * d_max);
                state.reach_wet_width_m[r][i] = w_wet;
                state.reach_velocity_ms[r][i] = bay ? 0.0 : q / area_wet;
                if (!bay) state.total_surface_water_m3 += area_wet * step_s;
            }
        }
        if (rc.down_reach < 0 && rc.into_lake < 0 && !state.reach_flow_m3s[r].empty()) {
            state.total_outflow_m3s += state.reach_flow_m3s[r].back();
        }
    }
    for (double lv : state.lake_volume_m3) state.total_surface_water_m3 += lv;
    return state;
}

std::vector<DeepReachMetric> IslandBody3D::measure_deep_reaches(const WaterMomentState& water, double depth_threshold_m) const {
    std::vector<DeepReachMetric> results;
    for (size_t r = 0; r < reaches.size(); ++r) {
        const auto& rc = reaches[r];
        if (rc.is_ephemeral || (!rc.is_main_stem && rc.order < 2)) continue;
        const auto& depths = water.reach_max_depth_m[r];
        const auto& widths = water.reach_wet_width_m[r];
        const auto& flows = water.reach_flow_m3s[r];

        DeepReachMetric best;
        best.reach_id = int(r);
        best.threshold_m = depth_threshold_m;

        int run_start = -1;
        for (int i = 0; i <= int(rc.stations.size()); ++i) {
            bool in_lake_backwater = false;
            if (i < int(rc.stations.size()) && rc.into_lake >= 0 && size_t(rc.into_lake) < lakes.size()) {
                const double lk_sp = lakes[rc.into_lake].spill_m;
                if (rc.stations[i].z_thalweg < lk_sp + 1.2 || (rc.length_m - rc.stations[i].s_m) < 180.0) {
                    in_lake_backwater = true;
                }
            }
            const bool deep = (i < int(rc.stations.size())) && !in_lake_backwater &&
                              (depths[i] >= depth_threshold_m) && (flows[i] > 1e-3);
            if (deep && run_start < 0) {
                run_start = i;
            } else if (!deep && run_start >= 0) {
                const int i0 = run_start, i1 = i - 1;
                double len = rc.stations[i1].s_m - rc.stations[i0].s_m;
                // 线性内插两端跨越 threshold_m 的亚站距弧长
                if (i0 > 0 && depths[i0] > depths[i0 - 1]) {
                    len += (rc.stations[i0].s_m - rc.stations[i0 - 1].s_m) *
                           (depths[i0] - depth_threshold_m) / (depths[i0] - depths[i0 - 1]);
                }
                if (i1 + 1 < int(rc.stations.size()) && depths[i1] > depths[i1 + 1]) {
                    len += (rc.stations[i1 + 1].s_m - rc.stations[i1].s_m) *
                           (depths[i1] - depth_threshold_m) / (depths[i1] - depths[i1 + 1]);
                }
                if (len > best.max_continuous_len_m) {
                    const int mid = (i0 + i1) / 2;
                    best.max_continuous_len_m = len;
                    best.mid_wet_width_m = widths[mid];
                    double pk = 0.0;
                    for (int k = i0; k <= i1; ++k) pk = std::max(pk, depths[k]);
                    best.peak_depth_m = pk;
                    best.inflow_m3s = flows[i0];
                    best.outflow_m3s = flows[i1];
                    best.center_x = rc.stations[mid].x;
                    best.center_z = rc.stations[mid].z;
                }
                run_start = -1;
            }
        }
        if (best.max_continuous_len_m > 0.0 || rc.is_main_stem) results.push_back(best);
    }
    std::sort(results.begin(), results.end(), [](const DeepReachMetric& a, const DeepReachMetric& b) {
        return a.max_continuous_len_m > b.max_continuous_len_m;
    });
    return results;
}

std::pair<double, double> IslandBody3D::evaluate_continuous_water(double x, double z,
                                                                  const ContinuousSurfaceSample& surf,
                                                                  const WaterMomentState& water, int32_t* wet_lake,
                                                                  double query_bed_y, bool /*material_only*/, int* flooded_lakes,
                                                                  double* throat_river_w, WaterSection* section) const {
    if (section) *section = {};
    int32_t local_lake;
    if (throat_river_w && !wet_lake) wet_lake = &local_lake;
    if (throat_river_w) *throat_river_w = 1.;
    if (flooded_lakes) *flooded_lakes = 0;
    if (wet_lake) *wet_lake = -1;
    if (!surf.land || buckets.empty()) return {surf.ground_y - 25.0, -25.0};
    const double ground = std::isfinite(query_bed_y) ? std::min(surf.ground_y, query_bed_y) : surf.ground_y;
    const bool excavated = ground < surf.ground_y;

    const int bc = std::clamp(int(std::floor((x - x0_m) / CHUNK_SIZE_M)), 0, bucket_cols - 1);
    const int br = std::clamp(int(std::floor((z - z0_m) / CHUNK_SIZE_M)), 0, bucket_rows - 1);

    // 桶在构建时已包含河槽和湖盆的外缘缓冲，跨块查询仍看到同一批局部要素。
    const auto& bucket = buckets[size_t(br) * bucket_cols + bc];
    struct Cand {
        int rid, sid;
        double t, n, d2, extra;
        double depth = -1.e9, weight = 0.;
    };
    std::array<Cand, 6> cands{};
    int nc = 0;
    auto project = [&](int32_t code, bool overbank, Cand& c) {
        const int rid = code >> 16, sid = code & 0xFFFF;
        if (size_t(rid) >= water.reach_stage_m.size()) return false;
        const auto* extra = overbank ? &water.reach_overbank_extra_m[rid] : nullptr;
        if (extra && std::max((*extra)[sid], (*extra)[sid + 1]) <= 0.0) return false;
        const auto& st = reaches[rid].stations;
        double t = 0.0, n = 0.0, d2 = 0.0;
        project_to_segment(x, z, st[sid].x, st[sid].z, st[sid + 1].x, st[sid + 1].z, t, n, d2);
        if (!water.reach_dam_influence.empty()) {
            int arc = sid;
            project_river_curve(st, x, z, arc, t, n, d2);
            if (arc != sid || !restrict_dam_projection(*this, water, rid, sid, x, z, t)) return false;
        }
        const double extra_r = extra ? (1.0 - t) * (*extra)[sid] + t * (*extra)[sid + 1] : 0.0;
        const double radius = 0.5 * std::max(st[sid].w_fp_m, st[sid + 1].w_fp_m) + 24.0 + extra_r;
        if (d2 > radius * radius || (overbank && extra_r <= 0.0)) return false;
        c = {rid, sid, t, n, d2, extra_r};
        return true;
    };
    if (!bucket.reach_segs.empty()) {
        for (int32_t code : bucket.reach_segs) {
            Cand c;
            if (!project(code, false, c)) continue;
            auto slot = std::find_if(cands.begin(), cands.begin() + nc, [&](const Cand& a) { return a.rid == c.rid; });
            if (slot == cands.begin() + nc && nc < int(cands.size())) {
                cands[nc++] = c;
            } else {
                if (slot == cands.end()) {
                    slot = std::max_element(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.d2 < b.d2; });
                }
                if (c.d2 < slot->d2) *slot = c;
            }
        }
    }
    std::vector<Cand> flooded;
    if (water.max_overbank_extra_m > 0.0) {
        std::vector<int32_t> segments;
        const double pad = water.max_overbank_extra_m;
        const int r0 = std::max(0, int(std::floor((z - z0_m - pad) / CHUNK_SIZE_M)));
        const int r1 = std::min(bucket_rows - 1, int(std::floor((z - z0_m + pad) / CHUNK_SIZE_M)));
        const int c0 = std::max(0, int(std::floor((x - x0_m - pad) / CHUNK_SIZE_M)));
        const int c1 = std::min(bucket_cols - 1, int(std::floor((x - x0_m + pad) / CHUNK_SIZE_M)));
        for (int r = r0; r <= r1; ++r) {
            for (int col = c0; col <= c1; ++col) {
                const auto& entries = buckets[size_t(r) * bucket_cols + col].reach_segs;
                segments.insert(segments.end(), entries.begin(), entries.end());
            }
        }
        std::sort(segments.begin(), segments.end());
        for (auto it = segments.begin(), end = std::unique(segments.begin(), segments.end()); it != end; ++it) {
            Cand c;
            if (project(*it, true, c)) flooded.push_back(c);
        }
    }

    double best_stage = -1e9;
    double best_signed_depth = -1e9;

    // 河口与湖侧使用同一条沿程水线。平水段和河口端斜率为零，保持各站解值且不超调。
    auto channel_stage = [&](int rid, int sid, double t) {
        const auto& reach = reaches[rid];
        const auto& st = reach.stations;
        const auto& h = water.reach_stage_m[rid];
        const double dh = h[sid + 1] - h[sid];
        if (reach.into_lake < 0) return h[sid] + t * dh;
        auto gradient = [&](int i) {
            if (i == 0 || size_t(i + 1) == st.size()) return 0.;
            const double a = (h[i] - h[i-1]) / std::max(1.e-9, st[i].s_m - st[i-1].s_m);
            const double b = (h[i+1] - h[i]) / std::max(1.e-9, st[i+1].s_m - st[i].s_m);
            return a*b > 0. ? 2.*a*b/(a+b) : 0.;
        };
        const double ds = st[sid + 1].s_m - st[sid].s_m;
        return h[sid] + smoothstep3(t)*dh +
            ds*t*(1.-t)*((1.-t)*gradient(sid) - t*gradient(sid+1));
    };
    auto channel_weight = [](double n, double half, double asym) {
        const double side = n < asym ? half + asym : half - asym;
        return 1. - smoothstep3(std::abs(n - asym) / std::max(1.e-6, side));
    };

    // 出口权重和水位归属分别求解。整条槛前引线保持静水，过槛才开始加速。
    // 动水先占据内槽，再展至谷肩。即使湖水与河水相差不足 1 mm，权重仍连续。
    double current = 1.;
    if (surf.reach_id >= 0 && size_t(surf.reach_id) < reaches.size()) {
        const auto& rc = reaches[surf.reach_id];
        if (rc.from_lake >= 0 && size_t(rc.from_lake) < water.lake_stage_m.size()) {
            const auto& lk = lakes[rc.from_lake];
            const double run = std::clamp(2. * lk.outlet_width_m, 15., 40.);
            const double across = std::abs(surf.reach_n_m) / std::max(1., .5 * lk.outlet_width_m);
            const double t = (surf.reach_s_m - lk.outlet_crest_s_m) / run;
            current = smoothstep3(t - .35 * smoothstep3(across) * (1. - smoothstep3(t)));
        }
    }
    int storage = -1;
    // 湖水的带符号深度同时受实床和通往同一湖盆的分水梁约束。
    for (int32_t lid : bucket.lake_ids) {
        if (size_t(lid) >= water.lake_stage_m.size() || water.lake_volume_m3[lid] <= 1.0) continue;
        const auto& lk = spatial_lake(lid);
        const double stg = water.lake_stage_m[lid];
        if (ground > stg + 1.0) continue;
        const double field = lake_storage::sample_lake_access(lk, x, z);
        if (!excavated && field >= stg + 1.15) continue;
        // 动态岸线由同一连通场的连续余头与实床相交。禁止在外域标签交界
        // 把整根水柱判干。挖开终点时仍需从自然种子穿过实际中途阻水脊。
        double ridge = field;
        double crest = field - lake_storage::sample_lake_spill_loss(lk, x, z);
        if (excavated || lk.access.head.empty()) {
            ridge = lake_path_ridge(lk, bucket, x, z, &crest, excavated ? ground :
                std::numeric_limits<double>::quiet_NaN(), stg);
        }
        if (!std::isfinite(ridge)) continue;
        const double head = stg - ridge;
        // 盆内越过局部高点后恢复静水等势面。外坡只保留扣除损失的可用水头。
        const double support = smoothstep3(head / std::max(1.e-6,lk.level_curve_m.back()-lk.spill_m));
        double sd = std::min(stg-ground, head + support * std::max(0.,ridge-ground));
        if (excavated || lk.access.head.empty())
            sd = lake_storage::lake_surface_stage(stg, ground, ridge, crest) - ground;
        // 投影由完整河谷的候选断面给出。地表材质标签在漫滩外缘及多河交叠处
        // 会消失或换河，不能借它决定静水是否允许越槛。
        bool outlet = false;
        if (lk.out_reach >= 0) {
            for (int k=0; k<nc; ++k) {
                auto c=cands[k];
                if (c.rid != lk.out_reach) continue;
                const auto& st=reaches[c.rid].stations;
                project_river_curve(st,x,z,c.sid,c.t,c.n,c.d2);
                const double along=st[c.sid].s_m+c.t*(st[c.sid+1].s_m-st[c.sid].s_m)-lk.outlet_crest_s_m;
                outlet = along > 0.;
                if (outlet) {
                    // 同一断面横向共用水头，谷肩在水位与实床的交线上收尖。
                    // 过堰后的速度水头已在沿程求解，不能再对水深乘横向衰减。
                    const double plain=.5*((1.-c.t)*st[c.sid].w_fp_m+c.t*st[c.sid+1].w_fp_m);
                    const double share=smoothstep3((plain+24.-std::abs(c.n))/14.);
                    sd-=share*std::max(0.,sd-(channel_stage(c.rid,c.sid,c.t)-ground));
                }
                break;
            }
        }
        const bool stored = ridge <= crest + .0005 && !outlet;
        if (flooded_lakes && sd > 0. && stored) ++*flooded_lakes;
        if (sd > best_signed_depth) {
            best_signed_depth = sd;
            best_stage = ground + sd;
            storage = stored ? lid : -1;
            if (wet_lake) *wet_lake = sd > 0. ? storage : -1;
        }
    }

    // 2. 连续河段沿程水位场求交（严格校验分水梁与邻河隔离，绝不跨谷漫淹隔壁河道！）
    auto evaluate_reach = [&](Cand& c) {
        const auto& reach = reaches[c.rid];
        const auto axis = water.reach_dam_influence.empty()
            ? project_river_curve(reach.stations, x, z, c.sid, c.t, c.n, c.d2)
            : river_curve(reach.stations[c.sid], reach.stations[c.sid + 1], c.t);
        const auto& depths = water.reach_max_depth_m[c.rid];
        const auto& flows = water.reach_flow_m3s[c.rid];
        const double d_here = (1.0 - c.t) * depths[c.sid] + c.t * depths[c.sid + 1];
        const double q_here = (1.0 - c.t) * flows[c.sid] + c.t * flows[c.sid + 1];
        if (d_here <= 1e-3 && q_here <= 1e-5) return;
        const auto& st_vec = reaches[c.rid].stations;
        const auto& sa = st_vec[c.sid];
        const auto& sb = st_vec[c.sid + 1];
        const double stg = channel_stage(c.rid, c.sid, c.t);
        const double cx = axis.x, cz = axis.z;
        const double hw_bf = 0.5 * (sa.w_bf_m + c.t * (sb.w_bf_m - sa.w_bf_m));
        const double asym = (sa.asymmetry + c.t * (sb.asymmetry - sa.asymmetry)) * 0.56 * hw_bf;
        const double tx = axis.dx, tz = axis.dz;
        const double tl = std::max(1e-6, std::hypot(tx, tz));
        const double nx_ch = -tz / tl, nz_ch = tx / tl;
        const double thal_x = cx + nx_ch * asym;
        const double thal_z = cz + nz_ch * asym;

        double max_r = 0.5 * (sa.w_fp_m + c.t * (sb.w_fp_m - sa.w_fp_m)) + c.extra;
        if (c.extra > 0.0 && (std::abs(c.n) >= max_r || ground >= stg)) return;
        double max_ridge = -1e9;
        if (c.extra > 0.0) {
            const int steps = std::max(1, int(std::ceil(std::hypot(x - thal_x, z - thal_z) / 12.0)));
            for (int i = 0; i < steps; ++i) {
                const double f = double(i) / steps;
                const auto bed = sample_surface_impl(thal_x + f * (x - thal_x), thal_z + f * (z - thal_z), SurfaceDetail::bed);
                if (!bed.land || bed.ground_y >= stg) return;
                max_ridge = std::max(max_ridge, bed.ground_y);
            }
        } else if (std::abs(c.n) > 0.20 * hw_bf) {
            // 过了平岸线还要复核同一条岸肩。只沿查询距离等分会让采样点随
            // 终点滑离窄脊，在同一干脊背后反复放出和收回整根水柱。
            const double shoulder = std::copysign(hw_bf,c.n)-asym;
            if (solution_bed && std::abs(c.n)>hw_bf && ground<stg) {
                // 平岸过渡带可能在肩线内侧隆起。用肩线及其最后四分段的中点
                // 固定取样，不让外滩的投影跨过这条低脊后重新出现水带。
                for (double part : {.875, 1.}) {
                    const double f = part * shoulder / (c.n - asym);
                    const double y = sample_surface_impl(thal_x + f*(x-thal_x), thal_z + f*(z-thal_z),
                                                         SurfaceDetail::bed).ground_y;
                    max_ridge = std::max(max_ridge, y);
                }
            }
            for (double f : {0.25, 0.5, 0.75}) {
                const double y = sample_surface_impl(thal_x + f * (x - thal_x), thal_z + f * (z - thal_z), SurfaceDetail::bed).ground_y;
                max_ridge = std::max(max_ridge, y);
            }
        }
        // 在实际漫滩接回母床前连续收水。
        const bool valley = reach.into_lake >= 0 && c.extra == 0.;
        const double fade_width = valley ? std::max(.5, max_r - .5 * hw_bf) :
            std::clamp(max_r - .75 * hw_bf, .5, 8.);
        // 洪水可以沿连通实床淹过名义漫滩。在坡肩回接母床的 10 m 内消散余头，
        // 不在低于当日水位的窄槽内收束。人工坝仍使用求解器给出的淹没域。
        const bool natural = solution_bed && water.reach_dam_influence.empty();
        const double edge_at = natural ? (max_r + 10. - std::abs(c.n)) / 10. :
            (max_r - std::abs(c.n)) / fade_width;
        double edge = (natural || valley) ? smoothstep3(edge_at) : smoothstep5(edge_at);
        // 落水漏斗与返泉潭会越出窄河的漫滩线。洞口实床已被同一半径的溶蚀
        // 形态切低，不能在还没到达潭岸时按未溶蚀的河宽把水截断。
        if (solution_bed && subsurface_network && reach.into_cavity >= 0 && c.extra == 0.) {
            const auto& cv=cavities[reach.into_cavity];
            for (const auto* pit : {&cv.nodes.front(), &cv.nodes.back()}) {
                const double radius=std::max(18.,pit->rx_m*3.2);
                const double d=std::hypot(x-pit->x,z-pit->z);
                if (d<radius) edge=std::max(edge,smoothstep3((radius-d)/(.5*radius)));
            }
        }
        double sd = stg - ground;
        // 只让高出水位的干脊降低有效水面，连续过渡到零水深。
        const double bank = smoothstep3((std::abs(c.n) - 0.20 * hw_bf) / std::max(1.0, 0.8 * hw_bf));
        if (c.extra > 0.0) sd = std::min(sd, 2.0 * (stg - max_ridge));
        else sd -= bank * std::max(0.0, sd - 2.0 * (stg - max_ridge));
        // 漫滩入水时仅侧向消散动水高于静水的余头，不缩短湖水水柱。
        const double base = storage >= 0 && receiving_bay(*this, reach) == storage
            ? std::max(-.03, best_signed_depth) : -.03;
        // 接坡段的过水范围由未挖的来水路径决定。仅挖低末点不能让一条
        // 本来已收干的侧向水舌延伸进另一条干沟。槽内仍按改后床高求交。
        if (excavated && natural && std::abs(c.n) > max_r && edge < 1. && base <= 0.) {
            const double supply = std::min(sd, stg - surf.ground_y);
            const double lateral = base + (supply - base) * edge;
            if (lateral <= 0.) sd = std::min(sd, supply);
        }
        if (sd > base) sd = base + (sd - base) * edge;
        c.depth = sd;
        c.weight = channel_weight(c.n, hw_bf, asym);
    };
    for (int k = 0; k < nc; ++k) evaluate_reach(cands[k]);
    for (auto& c : flooded) evaluate_reach(c);

    auto merge_reach = [&](const Cand& c) {
        const auto& reach = reaches[c.rid];
        double sd = c.depth;
        if (sd <= best_signed_depth) return;
        if (reach.down_reach >= 0 && nc > 1 && water.reach_dam_influence.empty()) {
            // 对正在汇流的主、支流，支流高于主河的水头在主河岸内逐渐释放。
            // 以偏心深泓为主河水位边界，避免支流横断面越过汇口覆盖下游。
            for (int k = 0; k < nc; ++k) {
                const auto& host = cands[k];
                // 主槽水柱在零点两侧用同一横向权重。过零就退出会把
                // 支沟整根水柱重新放到主槽肩部，制造湿湿跳变。
                if (host.rid != reach.down_reach) continue;
                // 汇口端盖延伸到汇入点下游时，已在主河断面内的支流水柱
                // 只能受本断面水位支撑。出口两侧也不能把上游支沟水位带过陡段。
                if (solution_bed && reach.down_station >= 0 && host.sid >= reach.down_station &&
                    size_t(reach.down_station) < water.reach_stage_m[host.rid].size() && host.depth > -1.e8) {
                    const auto& v=reaches[host.rid].stations;
                    const double plain=.5*((1.-host.t)*v[host.sid].w_fp_m + host.t*v[host.sid+1].w_fp_m);
                    const double share=smoothstep3((plain+20.-std::abs(host.n))/10.);
                    const double excess=std::max(0.,channel_stage(c.rid,c.sid,c.t)-
                        water.reach_stage_m[host.rid][reach.down_station]);
                    const double limit=channel_stage(host.rid,host.sid,host.t)+excess-ground;
                    sd-=share*(1.-c.weight)*std::max(0.,sd-limit);
                }
                sd -= host.weight * std::max(0., sd - std::max(0., host.depth));
                break;
            }
        }
        const double eff_stage = ground + sd;
        if (sd > best_signed_depth) {
            best_signed_depth = sd;
            best_stage = eff_stage;
            if (section) {
                const auto& v=reach.stations;
                *section={c.rid, v[c.sid].s_m+c.t*(v[c.sid+1].s_m-v[c.sid].s_m), c.n,
                          channel_stage(c.rid,c.sid,c.t)};
            }
            // 按连通湖盆和 2 mm 床高量化精度判定水体归属。保留完整的水动力余头。
            if (wet_lake) *wet_lake = storage >= 0 && receiving_bay(*this,reach) == storage &&
                ground < water.lake_stage_m[storage] && eff_stage <= water.lake_stage_m[storage]+.002 ? storage : -1;
        }
    };
    for (int k = 0; k < nc; ++k) merge_reach(cands[k]);
    for (const auto& c : flooded) merge_reach(c);

    if (throat_river_w) *throat_river_w = wet_lake && *wet_lake >= 0 ? 0. : current;
    if (best_stage < -1e8) return {surf.ground_y - 25.0, -25.0};
    return {best_stage, best_signed_depth};
}

std::vector<uint8_t> IslandBody3D::serialize_zib1(bool paged) const {
    if (pages || (paged && !subsurface_network)) throw std::invalid_argument("ZIB1 分页写出需要完整 v4 实体");
    std::vector<std::vector<uint8_t>> blocks;
    std::vector<uint8_t> payload;
    payload.reserve(size_t(rows) * size_t(cols) * 8);

    pod_write(payload, seed);
    pod_write(payload, node_id);
    pod_write(payload, int32_t(island_id));
    pod_write(payload, int32_t(rows));
    pod_write(payload, int32_t(cols));
    pod_write(payload, x0_m);
    pod_write(payload, z0_m);
    pod_write(payload, spacing_m);
    pod_write(payload, rim_m);
    pod_write(payload, cliff_m);
    pod_write(payload, max_shore_m);
    pod_write(payload, peak_m);
    pod_write(payload, plate_axis_rad);
    pod_write(payload, island_age);
    pod_write(payload, mean_rain_mm);
    pod_write(payload, mean_runoff_mm);
    pod_write(payload, ref_height_m);
    pod_write(payload, lapse_c_km);
    const size_t strat_offset = payload.size();
    pod_write(payload, strat);
    // v1 原位保留 on 与 t_cap 之间的对齐字节，避免将对象未初始化的填充写入档案。
    std::fill(payload.begin() + strat_offset + offsetof(StratRec, on) + sizeof(strat.on),
              payload.begin() + strat_offset + offsetof(StratRec, t_cap), uint8_t{0});

    // 二维 Lorenzo 预测差分编码 8 张连续样条控制场
    encode_field_lorenzo(payload, ctrl_coast_m, rows, cols, 20.0);       // 5 cm 岸距精度
    if (paged) IslandBodyPages::pack_fields(*this, blocks);
    else {
        encode_field_lorenzo(payload, ctrl_rock_m, rows, cols, 500.0);       // 2 mm 高程精度
        encode_field_lorenzo(payload, ctrl_soil_m, rows, cols, 1000.0);      // 1 mm 覆土精度
        encode_field_lorenzo(payload, ctrl_alluvium_m, rows, cols, 1000.0);  // 1 mm 冲积精度
        encode_field_lorenzo(payload, ctrl_strat_top_m, rows, cols, 100.0);  // 1 cm 层界精度
        encode_field_lorenzo(payload, ctrl_skel_top_m, rows, cols, 100.0);   // 1 cm 骨架精度
        encode_field_lorenzo(payload, ctrl_wt_m, rows, cols, 100.0);         // 1 cm 潜水面精度
    }
    encode_field_lorenzo(payload, ctrl_runoff_mm, rows, cols, 10.0);     // 0.1 mm 径流精度

    auto write_zz = [&](int64_t diff) {
        const uint64_t zz = (uint64_t(diff) << 1) ^ uint64_t(diff >> 63);
        write_varint(payload, zz);
    };

    write_varint(payload, reaches.size());
    for (const auto& r : reaches) {
        pod_write(payload, int32_t(r.id));
        pod_write(payload, int32_t(r.order));
        pod_write(payload, uint8_t((r.is_main_stem ? 1u : 0u) | (r.is_ephemeral ? 2u : 0u)));
        pod_write(payload, int32_t(r.down_reach));
        pod_write(payload, int32_t(r.down_station));
        pod_write(payload, int32_t(r.into_lake));
        pod_write(payload, int32_t(r.from_lake));
        if (subsurface_network) {
            pod_write(payload, int32_t(r.into_cavity));
            pod_write(payload, int32_t(r.from_cavity));
            pod_write(payload, int32_t(r.sink_station));
            pod_write(payload, int32_t(r.spring_station));
        }
        pod_write(payload, float(r.length_m));
        write_varint(payload, r.stations.size());
        // 沿程一阶定点差分编码断面站（毫米/厘米级无损几何精度，消除 double 随机尾数膨胀）
        int64_t px = 0, pz = 0, pzo = 0, pzt = 0, pzr = 0, pzs = 0;
        int64_t pa = 0, pqm = 0, pw = 0, pdb = 0, pdm = 0, pwf = 0, pasym = 0, pd50 = 0;
        for (const auto& st : r.stations) {
            const int64_t qx = std::llround(st.x * 100.0);
            const int64_t qz = std::llround(st.z * 100.0);
            const int64_t qzo = std::llround(st.z_orig * 500.0);
            const int64_t qzt = std::llround(st.z_thalweg * 500.0);
            const int64_t qzr = std::llround(st.z_rock_bed * 500.0);
            const int64_t qzs = std::llround(st.z_sill * 500.0);
            const int64_t qa = std::llround(st.area_km2 * 1000.0);
            const int64_t qqm = std::llround(st.q_mean_m3s * 10000.0);
            const int64_t qw = std::llround(st.w_bf_m * 100.0);
            const int64_t qdb = std::llround(st.d_bf_m * 500.0);
            const int64_t qdm = std::llround(st.d_max_m * 500.0);
            const int64_t qwf = std::llround(st.w_fp_m * 50.0);
            const int64_t qasym = std::llround(st.asymmetry * 1000.0);
            const int64_t qd50 = std::llround(st.d50_mm * 10.0);

            write_zz(qx - px); px = qx;
            write_zz(qz - pz); pz = qz;
            write_zz(qzo - pzo); pzo = qzo;
            write_zz(qzt - pzt); pzt = qzt;
            write_zz(qzr - pzr); pzr = qzr;
            write_zz(qzs - pzs); pzs = qzs;
            write_zz(qa - pa); pa = qa;
            write_zz(qqm - pqm); pqm = qqm;
            write_zz(qw - pw); pw = qw;
            write_zz(qdb - pdb); pdb = qdb;
            write_zz(qdm - pdm); pdm = qdm;
            write_zz(qwf - pwf); pwf = qwf;
            write_zz(qasym - pasym); pasym = qasym;
            write_zz(qd50 - pd50); pd50 = qd50;
            const uint8_t flags = uint8_t((st.lith & 0x0Fu) | (st.hard_left ? 0x10u : 0u) | (st.hard_right ? 0x20u : 0u));
            payload.push_back(flags);
        }
    }

    write_varint(payload, lakes.size());
    for (const auto& lk : lakes) {
        pod_write(payload, int32_t(lk.id));
        pod_write(payload, lk.cx); pod_write(payload, lk.cz);
        pod_write(payload, lk.west); pod_write(payload, lk.east);
        pod_write(payload, lk.north); pod_write(payload, lk.south);
        pod_write(payload, lk.floor_m); pod_write(payload, lk.spill_m);
        pod_write(payload, lk.outlet_x); pod_write(payload, lk.outlet_z);
        pod_write(payload, lk.outlet_width_m);
        pod_write(payload, lk.direct_area_km2); pod_write(payload, lk.total_area_km2);
        pod_write(payload, lk.mean_inflow_m3s);
        pod_write(payload, lk.max_area_m2); pod_write(payload, lk.max_volume_m3);
        pod_write(payload, int32_t(lk.out_reach));
        pod_write(payload, lk.level_curve_m);
        pod_write(payload, lk.area_curve_m2);
        pod_write(payload, lk.vol_curve_m3);
        write_varint(payload, lk.core_pts.size());
        for (const auto& p : lk.core_pts) {
            pod_write(payload, float(p[0]));
            pod_write(payload, float(p[1]));
        }
    }

    write_varint(payload, cavities.size());
    for (const auto& cv : cavities) {
        pod_write(payload, int32_t(cv.id));
        pod_write(payload, cv.kind);
        pod_write(payload, uint8_t((cv.open_inlet ? 1 : 0) | (cv.open_outlet ? 2 : 0)));
        pod_write(payload, float(cv.flow_mean_m3s));
        pod_write(payload, float(cv.strike_deg));
        pod_write(payload, float(cv.dip_deg));
        write_varint(payload, cv.nodes.size());
        for (const auto& nd : cv.nodes) pod_write(payload, nd);
        if (subsurface_network) {
            write_varint(payload, cv.branches.size());
            for (const auto& path : cv.branches) {
                write_varint(payload, path.size());
                for (const auto& nd : path) pod_write(payload, nd);
            }
        }
    }

    write_varint(payload, breaklines.size());
    for (const auto& bl : breaklines) {
        pod_write(payload, bl.kind);
        write_varint(payload, bl.pts.size());
        for (const auto& pt : bl.pts) {
            pod_write(payload, float(pt[0]));
            pod_write(payload, float(pt[1]));
            pod_write(payload, float(pt[2]));
        }
    }

    if (!lakes.empty()) {
        pod_write(payload, solution_bed ? ContinuousLake::solution_cache_tag : ContinuousLake::packed_lake_cache_archive_tag);
        auto write_grid = [&](const auto& grid, size_t size) {
            const auto r = uint32_t(grid.rows), c = uint32_t(grid.cols);
            if (!ContinuousLake::valid_grid_dimensions(r, c) || uint64_t(r) * c != size ||
                !std::isfinite(grid.west) || !std::isfinite(grid.north) ||
                (size && !(std::isfinite(grid.step) && grid.step > 0.0)))
                throw std::invalid_argument("ZIB1 湖盆网格尺寸或步长无效");
            pod_write(payload, grid.west);
            pod_write(payload, grid.north);
            pod_write(payload, r);
            pod_write(payload, c);
            pod_write(payload, grid.step);
        };
        for (const auto& lake : lakes) {
            const auto& basin = lake.basin;
            write_grid(basin, basin.exterior.size());
            std::vector<uint8_t> detail;
            auto& records = paged ? detail : payload;
            for (size_t first = 0; first < basin.exterior.size(); first += 8) {
                uint8_t packed = 0;
                for (size_t bit = 0; bit < 8 && first + bit < basin.exterior.size(); ++bit) {
                    if (basin.exterior[first + bit]) packed |= uint8_t(1u << bit);
                }
                records.push_back(packed);
            }
            const auto& access = lake.access;
            write_grid(access, access.head.size());
            if (access.head.size() != access.spill_loss.size() ||
                (!access.head.empty() && lake.core_access_m.size() != lake.core_pts.size()))
                throw std::invalid_argument("ZIB1 湖盆连通场记录不完整");
            encode_field_lorenzo(records, access.head, access.rows, access.cols, ContinuousLake::access_archive_scale);
            encode_field_lorenzo(records, access.spill_loss, access.rows, access.cols, ContinuousLake::access_archive_scale);
            if (!access.head.empty()) {
                for (const auto& core : lake.core_access_m) pod_write(records, core);
            }
            if (paged) {
                if (access.head.empty()) throw std::invalid_argument("ZIB1 缺少可分页的湖盆连通场");
                blocks.push_back(lzss_pack_blocks(detail));
            }
        }
    }

    if (paged) {
        for (const auto& block : blocks) {
            pod_write(payload, uint32_t(block.size()));
            pod_write(payload, compute_crc32(block.data(), block.size()));
        }
        pod_write(payload, uint32_t(blocks.size()));
    }
    const auto compressed = lzss_pack_blocks(payload);
    std::vector<uint8_t> archive;
    archive.reserve(compressed.size() + 16);
    archive.push_back('Z'); archive.push_back('I'); archive.push_back('B'); archive.push_back('1');
    const uint32_t version = paged ? 5 : subsurface_network ? 4 : (alluvial_banks ? 3 : 2);
    pod_write(archive, version);
    const uint32_t comp_len = uint32_t(compressed.size());
    pod_write(archive, comp_len);
    const uint32_t crc = compute_crc32(compressed.data(), compressed.size());
    pod_write(archive, crc);
    archive.insert(archive.end(), compressed.begin(), compressed.end());
    for (const auto& block : blocks) archive.insert(archive.end(), block.begin(), block.end());
    return archive;
}

IslandBody3D IslandBody3D::deserialize_zib1(const uint8_t* data, size_t size,
    const std::function<void(const std::vector<uint8_t>&)>& validate_payload) {
    if (!data || size < 16) throw std::invalid_argument("ZIB1: archive smaller than header");
    if (std::memcmp(data, "ZIB1", 4) != 0) throw std::invalid_argument("ZIB1: invalid magic header");
    size_t hpos = 4;
    const uint32_t version = pod_read<uint32_t>(data, size, hpos);
    if (version == 5) {
        // 编辑器和离线工具的内存读包保持完整对象语义，调用结束后不依赖输入字节。
        auto b = open_zib1(size, [data](size_t off, size_t n) {
            return std::vector<uint8_t>(data + off, data + off + n);
        }, [&](const auto& index, uint32_t) { if (validate_payload) validate_payload(index); });
        auto& pg = *b.pages;
        for (size_t i = 0; i < pg.grid_count; ++i) pg.grid(int(i / pg.across), int(i % pg.across));
        b.ctrl_rock_m = std::move(pg.fields[0]);
        b.ctrl_soil_m = std::move(pg.fields[1]);
        b.ctrl_alluvium_m = std::move(pg.fields[2]);
        b.ctrl_strat_top_m = std::move(pg.fields[3]);
        b.ctrl_skel_top_m = std::move(pg.fields[4]);
        b.ctrl_wt_m = std::move(pg.fields[5]);
        for (size_t i = 0; i < b.lakes.size(); ++i) {
            b.spatial_lake(i);
            b.lakes[i] = std::move(*pg.lakes[i]);
        }
        b.pages.reset();
        b.rebuild_spatial_index(true);
        return b;
    }
    if (version < 1 || version > 4) throw std::invalid_argument("ZIB1: unsupported format version");
    const uint32_t comp_len = pod_read<uint32_t>(data, size, hpos);
    const uint32_t expected_crc = pod_read<uint32_t>(data, size, hpos);
    if (size != 16 + size_t(comp_len)) throw std::invalid_argument("ZIB1: payload length mismatch");
    if (compute_crc32(data + 16, comp_len) != expected_crc) {
        throw std::invalid_argument("ZIB1: CRC32 checksum verification failed");
    }

    const auto payload = lzss_decompress(data + 16, comp_len, version >= 2);
    if (validate_payload) validate_payload(payload);
    return decode_records(payload, version, {});
}

IslandBody3D IslandBody3D::decode_records(const std::vector<uint8_t>& payload, uint32_t version,
                                         std::shared_ptr<IslandBodyPages> storage) {
    const uint8_t* p = payload.data();
    const size_t n = payload.size();
    size_t pos = 0;

    IslandBody3D body;
    body.pages = std::move(storage);
    body.alluvial_banks = version >= 3;
    body.subsurface_network = version >= 4;
    body.seed = pod_read<uint64_t>(p, n, pos);
    body.node_id = pod_read<int64_t>(p, n, pos);
    body.island_id = int(pod_read<int32_t>(p, n, pos));
    body.rows = int(pod_read<int32_t>(p, n, pos));
    body.cols = int(pod_read<int32_t>(p, n, pos));
    if (body.rows < 4 || body.cols < 4 || body.rows > 8192 || body.cols > 8192) {
        throw std::invalid_argument("ZIB1: invalid control grid dimensions");
    }
    body.x0_m = pod_read<double>(p, n, pos);
    body.z0_m = pod_read<double>(p, n, pos);
    body.spacing_m = pod_read<double>(p, n, pos);
    body.rim_m = pod_read<double>(p, n, pos);
    body.cliff_m = pod_read<double>(p, n, pos);
    body.max_shore_m = pod_read<double>(p, n, pos);
    body.peak_m = pod_read<double>(p, n, pos);
    body.plate_axis_rad = pod_read<double>(p, n, pos);
    body.island_age = pod_read<double>(p, n, pos);
    body.mean_rain_mm = pod_read<double>(p, n, pos);
    body.mean_runoff_mm = pod_read<double>(p, n, pos);
    body.ref_height_m = pod_read<double>(p, n, pos);
    body.lapse_c_km = pod_read<double>(p, n, pos);
    body.strat = pod_read<StratRec>(p, n, pos);

    body.ctrl_coast_m = decode_field_lorenzo(p, n, pos, body.rows, body.cols, 20.0);
    if (!body.pages) {
        body.ctrl_rock_m = decode_field_lorenzo(p, n, pos, body.rows, body.cols, 500.0);
        body.ctrl_soil_m = decode_field_lorenzo(p, n, pos, body.rows, body.cols, 1000.0);
        body.ctrl_alluvium_m = decode_field_lorenzo(p, n, pos, body.rows, body.cols, 1000.0);
        body.ctrl_strat_top_m = decode_field_lorenzo(p, n, pos, body.rows, body.cols, 100.0);
        body.ctrl_skel_top_m = decode_field_lorenzo(p, n, pos, body.rows, body.cols, 100.0);
        body.ctrl_wt_m = decode_field_lorenzo(p, n, pos, body.rows, body.cols, 100.0);
    }
    body.ctrl_runoff_mm = decode_field_lorenzo(p, n, pos, body.rows, body.cols, 10.0);

    auto read_zz = [&]() -> int64_t {
        const uint64_t zz = read_varint(p, n, pos);
        return int64_t((zz >> 1) ^ (~(zz & 1ull) + 1ull));
    };

    const size_t nr = size_t(read_varint(p, n, pos));
    body.reaches.resize(nr);
    for (size_t i = 0; i < nr; ++i) {
        auto& r = body.reaches[i];
        r.id = int(pod_read<int32_t>(p, n, pos));
        r.order = int(pod_read<int32_t>(p, n, pos));
        const uint8_t rflags = pod_read<uint8_t>(p, n, pos);
        r.is_main_stem = (rflags & 1u) != 0;
        r.is_ephemeral = (rflags & 2u) != 0;
        r.down_reach = int(pod_read<int32_t>(p, n, pos));
        r.down_station = int(pod_read<int32_t>(p, n, pos));
        r.into_lake = int(pod_read<int32_t>(p, n, pos));
        r.from_lake = int(pod_read<int32_t>(p, n, pos));
        if (body.subsurface_network) {
            r.into_cavity = pod_read<int32_t>(p,n,pos);
            r.from_cavity = pod_read<int32_t>(p,n,pos);
            r.sink_station = pod_read<int32_t>(p,n,pos);
            r.spring_station = pod_read<int32_t>(p,n,pos);
        }
        r.length_m = double(pod_read<float>(p, n, pos));
        const size_t ns = size_t(read_varint(p, n, pos));
        if (ns < 2) throw std::invalid_argument("ZIB1 河段断面数少于 2");
        r.stations.resize(ns);
        int64_t px = 0, pz = 0, pzo = 0, pzt = 0, pzr = 0, pzs = 0;
        int64_t pa = 0, pqm = 0, pw = 0, pdb = 0, pdm = 0, pwf = 0, pasym = 0, pd50 = 0;
        for (size_t j = 0; j < ns; ++j) {
            auto& st = r.stations[j];
            px += read_zz(); st.x = double(px) / 100.0;
            pz += read_zz(); st.z = double(pz) / 100.0;
            pzo += read_zz(); st.z_orig = double(pzo) / 500.0;
            pzt += read_zz(); st.z_thalweg = double(pzt) / 500.0;
            pzr += read_zz(); st.z_rock_bed = double(pzr) / 500.0;
            pzs += read_zz(); st.z_sill = double(pzs) / 500.0;
            pa += read_zz(); st.area_km2 = double(pa) / 1000.0;
            pqm += read_zz(); st.q_mean_m3s = double(pqm) / 10000.0;
            pw += read_zz(); st.w_bf_m = double(pw) / 100.0;
            pdb += read_zz(); st.d_bf_m = double(pdb) / 500.0;
            pdm += read_zz(); st.d_max_m = double(pdm) / 500.0;
            pwf += read_zz(); st.w_fp_m = double(pwf) / 50.0;
            pasym += read_zz(); st.asymmetry = double(pasym) / 1000.0;
            pd50 += read_zz(); st.d50_mm = double(pd50) / 10.0;
            if (pos >= n) throw std::invalid_argument("ZIB1: truncated station flags");
            const uint8_t flags = p[pos++];
            st.lith = uint8_t(flags & 0x0Fu);
            st.hard_left = (flags & 0x10u) != 0;
            st.hard_right = (flags & 0x20u) != 0;
            st.s_m = (j == 0) ? 0.0 : (r.stations[j - 1].s_m + std::hypot(st.x - r.stations[j - 1].x, st.z - r.stations[j - 1].z));
        }
        recover_channel_hydraulics(r);
    }

    const size_t nl = size_t(read_varint(p, n, pos));
    body.lakes.resize(nl);
    for (size_t i = 0; i < nl; ++i) {
        auto& lk = body.lakes[i];
        lk.id = int(pod_read<int32_t>(p, n, pos));
        lk.cx = pod_read<double>(p, n, pos); lk.cz = pod_read<double>(p, n, pos);
        lk.west = pod_read<double>(p, n, pos); lk.east = pod_read<double>(p, n, pos);
        lk.north = pod_read<double>(p, n, pos); lk.south = pod_read<double>(p, n, pos);
        lk.floor_m = pod_read<double>(p, n, pos); lk.spill_m = pod_read<double>(p, n, pos);
        lk.outlet_x = pod_read<double>(p, n, pos); lk.outlet_z = pod_read<double>(p, n, pos);
        lk.outlet_width_m = pod_read<double>(p, n, pos);
        lk.direct_area_km2 = pod_read<double>(p, n, pos); lk.total_area_km2 = pod_read<double>(p, n, pos);
        lk.mean_inflow_m3s = pod_read<double>(p, n, pos);
        lk.max_area_m2 = pod_read<double>(p, n, pos); lk.max_volume_m3 = pod_read<double>(p, n, pos);
        lk.out_reach = int(pod_read<int32_t>(p, n, pos));
        lk.level_curve_m = pod_read<std::array<double, 9>>(p, n, pos);
        lk.area_curve_m2 = pod_read<std::array<double, 9>>(p, n, pos);
        lk.vol_curve_m3 = pod_read<std::array<double, 9>>(p, n, pos);
        const size_t ncp = size_t(read_varint(p, n, pos));
        lk.core_pts.resize(ncp);
        for (size_t j = 0; j < ncp; ++j) {
            const float sx = pod_read<float>(p, n, pos);
            const float sz = pod_read<float>(p, n, pos);
            lk.core_pts[j] = {double(sx), double(sz)};
        }
    }

    const size_t nc = size_t(read_varint(p, n, pos));
    if (nc > 65535 || nc > (n-pos)/19) throw std::invalid_argument("ZIB1 地下实体数越界");
    body.cavities.resize(nc);
    for (size_t i = 0; i < nc; ++i) {
        auto& cv = body.cavities[i];
        cv.id = int(pod_read<int32_t>(p, n, pos));
        cv.kind = pod_read<uint8_t>(p, n, pos);
        const uint8_t flags = pod_read<uint8_t>(p, n, pos);
        cv.open_inlet = (flags & 1u) != 0;
        cv.open_outlet = (flags & 2u) != 0;
        cv.flow_mean_m3s = double(pod_read<float>(p, n, pos));
        cv.strike_deg = double(pod_read<float>(p, n, pos));
        cv.dip_deg = double(pod_read<float>(p, n, pos));
        auto read_path = [&](std::vector<SubsurfaceNode>& path) {
            const auto count = read_varint(p,n,pos);
            if (count < 2 || count > (n-pos)/sizeof(SubsurfaceNode))
                throw std::invalid_argument("ZIB1 地下路径点数无效");
            path.resize(size_t(count));
            for (auto& nd : path) {
                nd = pod_read<SubsurfaceNode>(p,n,pos);
                if (!std::isfinite(nd.x+nd.y+nd.z+nd.rx_m+nd.ry_m+nd.water_depth_m)
                    || nd.rx_m <= 0. || nd.ry_m <= 0. || nd.water_depth_m < 0.)
                    throw std::invalid_argument("ZIB1 地下路径坐标或半径无效");
            }
        };
        read_path(cv.nodes);
        if (body.subsurface_network) {
            const auto count = read_varint(p,n,pos);
            if (count > (n-pos)/(2*sizeof(SubsurfaceNode))) throw std::invalid_argument("ZIB1 支洞数越界");
            cv.branches.resize(size_t(count));
            for (auto& branch : cv.branches) read_path(branch);
        }
    }
    if (body.subsurface_network) underground::validate(body);

    const size_t nb = size_t(read_varint(p, n, pos));
    body.breaklines.resize(nb);
    for (size_t i = 0; i < nb; ++i) {
        auto& bl = body.breaklines[i];
        bl.kind = pod_read<uint8_t>(p, n, pos);
        const size_t np = size_t(read_varint(p, n, pos));
        bl.pts.resize(np);
        for (size_t j = 0; j < np; ++j) {
            const float x = pod_read<float>(p, n, pos);
            const float y = pod_read<float>(p, n, pos);
            const float z = pod_read<float>(p, n, pos);
            bl.pts[j] = {double(x), double(y), double(z)};
        }
    }

    bool has_lake_cache = false;
    if (pos < n) {
        const auto tag = pod_read<uint32_t>(p, n, pos);
        body.solution_bed = tag == ContinuousLake::solution_cache_tag;
        const bool packed_cache = body.solution_bed || tag == ContinuousLake::packed_lake_cache_archive_tag;
        has_lake_cache = packed_cache || tag == ContinuousLake::lake_cache_archive_tag;
        if (!has_lake_cache && tag != ContinuousLake::basin_archive_tag)
            throw std::invalid_argument("ZIB1 湖盆拓扑记录标记无效");
        auto read_grid = [&](auto& grid) {
            grid.west = pod_read<double>(p, n, pos);
            grid.north = pod_read<double>(p, n, pos);
            const auto r = pod_read<uint32_t>(p, n, pos), c = pod_read<uint32_t>(p, n, pos);
            if (has_lake_cache) grid.step = pod_read<double>(p, n, pos);
            const size_t count = size_t(uint64_t(r) * c);
            if (!ContinuousLake::valid_grid_dimensions(r, c) ||
                !std::isfinite(grid.west) || !std::isfinite(grid.north) ||
                (count && !(std::isfinite(grid.step) && grid.step > 0.0)))
                throw std::invalid_argument("ZIB1 湖盆网格尺寸或步长无效");
            grid.rows = int(r);
            grid.cols = int(c);
            return count;
        };
        auto read_samples = [&](std::vector<float>& samples, size_t count) {
            const size_t bytes = count * sizeof(float);
            if (bytes > n - pos) throw std::invalid_argument("ZIB1 湖盆连通场截断");
            samples.resize(count);
            if (bytes) std::memcpy(samples.data(), p + pos, bytes);
            pos += bytes;
            if (std::any_of(samples.begin(), samples.end(), [](float x) { return !std::isfinite(x); }))
                throw std::invalid_argument("ZIB1 湖盆连通场有非有限样本");
        };
        for (auto& lake : body.lakes) {
            auto& basin = lake.basin;
            const size_t count = read_grid(basin);
            if (body.pages) {
                if (!packed_cache || !read_grid(lake.access)) throw std::invalid_argument("ZIB1 湖盆索引不完整");
                continue;
            }
            const size_t bytes = packed_cache ? (count + 7) / 8 : count;
            if (bytes > n - pos) throw std::invalid_argument("ZIB1 湖盆拓扑网格截断");
            if (packed_cache) {
                basin.exterior.resize(count);
                for (size_t i = 0; i < count; ++i) basin.exterior[i] = (p[pos + i / 8] >> (i % 8)) & 1u;
            } else {
                basin.exterior.assign(p + pos, p + pos + count);
            }
            pos += bytes;
            if (!has_lake_cache) continue;
            auto& access = lake.access;
            const size_t samples = read_grid(access);
            if (packed_cache) {
                access.head = decode_field_lorenzo(p, n, pos, access.rows, access.cols, ContinuousLake::access_archive_scale);
                access.spill_loss = decode_field_lorenzo(p, n, pos, access.rows, access.cols, ContinuousLake::access_archive_scale);
            } else {
                read_samples(access.head, samples);
                read_samples(access.spill_loss, samples);
            }
            if (samples) {
                lake.core_access_m.resize(lake.core_pts.size());
                for (auto& core : lake.core_access_m) core = pod_read<std::array<double, 2>>(p, n, pos);
            }
        }
    }
    if (pos != n) throw std::invalid_argument("ZIB1 子记录流有多余字节");
    if (body.pages) {
        if (!body.lakes.empty() && !has_lake_cache) throw std::invalid_argument("ZIB1 湖盆目录丢失");
        body.pages->prepare(body);
    }
    body.rebuild_spatial_index(has_lake_cache);
    return body;
}

}  // namespace skyisle::island
