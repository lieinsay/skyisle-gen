#include "skyisle/island/island_body_3d.hpp"
#include "wet_triangle.hpp"
#include "island_body_network_mesh.hpp"
#include "skyisle/island/island_body_survey.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <numeric>
#include <queue>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace skyisle::island {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kLakeThresholdM2 = 80000.0; // Cowardin 8 公顷湖泊面积档

double now_ms_views() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

inline uint64_t hash_2d_views(int64_t ix, int64_t iz, uint64_t salt) {
    uint64_t h = salt ^ (uint64_t(ix) * 0x9E3779B97F4A7C15ull) ^ (uint64_t(iz) * 0xBF58476D1CE4E5B9ull);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBull;
    h ^= h >> 31;
    return h;
}

inline double hash_unit_views(uint64_t h) {
    return double(h >> 11) * (1.0 / 9007199254740992.0);
}

inline double smoothstep3(double x) {
    const double t = std::clamp(x, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

inline void bspline_w4(double t, double w[4], double dw[4]) {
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

double eval_coast_fast(const IslandBody3D& body, double x, double z, double* dx_out = nullptr, double* dz_out = nullptr) {
    const double u = std::clamp((x - body.x0_m) / body.spacing_m, 1.0, std::max(1.0, double(body.cols - 3) - 1e-7));
    const double v = std::clamp((z - body.z0_m) / body.spacing_m, 1.0, std::max(1.0, double(body.rows - 3) - 1e-7));
    const int j0 = int(std::floor(u)) - 1;
    const int i0 = int(std::floor(v)) - 1;
    double wx[4], dwx[4], wz[4], dwz[4];
    bspline_w4(u - std::floor(u), wx, dwx);
    bspline_w4(v - std::floor(v), wz, dwz);
    double val = 0.0, gx = 0.0, gz = 0.0;
    for (int di = 0; di < 4; ++di) {
        const int r = std::clamp(i0 + di, 0, body.rows - 1);
        const float* row = body.ctrl_coast_m.data() + size_t(r) * body.cols;
        double rv = 0.0, rdx = 0.0;
        for (int dj = 0; dj < 4; ++dj) {
            const int c = std::clamp(j0 + dj, 0, body.cols - 1);
            const double f = double(row[c]);
            rv += wx[dj] * f;
            rdx += dwx[dj] * f;
        }
        val += wz[di] * rv;
        gx += wz[di] * rdx;
        gz += dwz[di] * rv;
    }
    if (dx_out) *dx_out = gx / body.spacing_m;
    if (dz_out) *dz_out = gz / body.spacing_m;
    return val;
}

uint8_t lith_to_submat(uint8_t li) {
    switch (li) {
        case LI_LIME: return SUB_LIMESTONE;
        case LI_MARL: return SUB_MARL;
        case LI_GABBRO: return SUB_GABBRO;
        case LI_SERP: return SUB_SERPENTINITE;
        default: return SUB_PUMICE;
    }
}

uint8_t classify_vertex_landform(const ContinuousSurfaceSample& s, bool hard_v, bool is_ephemeral_reach = false) {
    if (!is_ephemeral_reach && (s.zone == 1 || s.chan_valley_w >= 1.0)) return LF_CHANNEL_BED;
    if (s.zone == 3 || s.lake_basin_w >= 1.0) return LF_LAKE_BASIN;
    if ((hard_v && s.slope_deg >= 24.5 && s.soil_m < 0.18) || (s.slope_deg >= 26.5 && s.soil_m < 0.16)) {
        return LF_BARE_CLIFF;
    }
    if (s.coast_dist_m < 40.0) return LF_COASTAL_RIM;
    if (s.chan_valley_w >= 0.34 || (s.zone == 2 && s.lake_basin_w < 0.35)) {
        return LF_ALLUVIAL_VALLEY;
    }
    if (s.surface_mat == SUB_TALUS || s.talus_m >= 0.14) {
        return LF_TALUS_SLOPE;
    }
    // 裸岩山脊必须同时满足薄土与正地形山脊凸度/明显坡肩，杜绝低平盆地误标为山脊
    if (s.soil_m < 0.095 && (s.ridge_convex_m >= 1.4 || s.macro_slope_deg >= 6.8)) return LF_ROCK_RIDGE;
    if (s.macro_slope_deg >= 7.5) return LF_REGOLITH_SLOPE;
    return LF_GENTLE_PLATEAU;
}

struct Pt2 {
    double x = 0.0, z = 0.0;
    uint8_t hard = 0;
};

struct TriWork {
    int32_t a = 0, b = 0, c = 0;
    bool bad = false;
    double right = 1.e20;
};

struct EKey {
    int32_t u = 0, v = 0;
    bool operator==(const EKey& o) const { return u == o.u && v == o.v; }
};

struct EKeyHash {
    size_t operator()(const EKey& e) const {
        return (size_t(uint32_t(e.u)) << 32) ^ size_t(uint32_t(e.v));
    }
};

inline EKey uedge(int32_t a, int32_t b) { return a < b ? EKey{a, b} : EKey{b, a}; }

inline double orient2(double ax, double az, double bx, double bz, double cx, double cz) {
    return (bx - ax) * (cz - az) - (bz - az) * (cx - ax);
}

inline bool in_cc_ccw(const Pt2& a, const Pt2& b, const Pt2& c, const Pt2& p) {
    const double ax = a.x - p.x, az = a.z - p.z;
    const double bx = b.x - p.x, bz = b.z - p.z;
    const double cx = c.x - p.x, cz = c.z - p.z;
    const double a2 = ax * ax + az * az, b2 = bx * bx + bz * bz, c2 = cx * cx + cz * cz;
    const double det = ax * (bz * c2 - cz * b2) - az * (bx * c2 - cx * b2) + a2 * (bx * cz - cx * bz);
    return det > 1e-11;
}

inline bool seg_cross(const Pt2& p1, const Pt2& p2, const Pt2& q1, const Pt2& q2) {
    const double o1 = orient2(p1.x, p1.z, p2.x, p2.z, q1.x, q1.z);
    const double o2 = orient2(p1.x, p1.z, p2.x, p2.z, q2.x, q2.z);
    const double o3 = orient2(q1.x, q1.z, q2.x, q2.z, p1.x, p1.z);
    const double o4 = orient2(q1.x, q1.z, q2.x, q2.z, p2.x, p2.z);
    return (o1 * o2 < -1e-12) && (o3 * o4 < -1e-12);
}

std::vector<std::array<int32_t, 3>> cdt_tile(const std::vector<Pt2>& raw_pts,
                                             const std::vector<std::array<int32_t, 2>>& constraints) {
    const int32_t n = int32_t(raw_pts.size());
    if (n < 3) return {};

    double xmin = raw_pts[0].x, xmax = raw_pts[0].x, zmin = raw_pts[0].z, zmax = raw_pts[0].z;
    for (const auto& p : raw_pts) {
        xmin = std::min(xmin, p.x); xmax = std::max(xmax, p.x);
        zmin = std::min(zmin, p.z); zmax = std::max(zmax, p.z);
    }
    const double cx = 0.5 * (xmin + xmax), cz = 0.5 * (zmin + zmax);
    const double sc = 2.0 / std::max(1.0, std::max(xmax - xmin, zmax - zmin));

    std::vector<Pt2> pts(n + 3);
    for (int32_t i = 0; i < n; ++i) {
        pts[i] = {(raw_pts[i].x - cx) * sc, (raw_pts[i].z - cz) * sc, raw_pts[i].hard};
    }
    pts[n] = {-4.0, -4.0, 0};
    pts[n + 1] = {4.0, -4.0, 0};
    pts[n + 2] = {0.0, 4.5, 0};

    std::vector<TriWork> tris;
    tris.reserve(size_t(n) * 2 + 16);
    tris.push_back({n, n + 1, n + 2, false});
    std::vector<std::pair<int32_t, int32_t>> poly;
    poly.reserve(64);

    // 按 x 扫描。外接圆已完全落在扫描线左侧的面不再参与新点的空圆检验。
    std::vector<int32_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return pts[a].x == pts[b].x ? a < b : pts[a].x < pts[b].x;
    });
    std::vector<std::array<int32_t, 3>> out;
    out.reserve(size_t(n) * 2);
    for (int32_t pi : order) {
        const Pt2& pt = pts[pi];
        poly.clear();
        for (auto& t : tris) {
            if (t.right < pt.x) {
                t.bad = true;
                if (t.a < n && t.b < n && t.c < n) out.push_back({t.a, t.b, t.c});
                continue;
            }
            if (in_cc_ccw(pts[t.a], pts[t.b], pts[t.c], pt)) {
                t.bad = true;
                poly.push_back({t.a, t.b});
                poly.push_back({t.b, t.c});
                poly.push_back({t.c, t.a});
            }
        }
        for (size_t i = 0; i < poly.size(); ++i) {
            if (poly[i].first < 0) continue;
            bool shared = false;
            for (size_t j = i + 1; j < poly.size(); ++j) {
                if (poly[j].first < 0) continue;
                if ((poly[i].first == poly[j].second && poly[i].second == poly[j].first) ||
                    (poly[i].first == poly[j].first && poly[i].second == poly[j].second)) {
                    poly[j].first = -1;
                    shared = true;
                }
            }
            if (shared) poly[i].first = -1;
        }
        tris.erase(std::remove_if(tris.begin(), tris.end(), [](const TriWork& t) { return t.bad; }), tris.end());
        for (const auto& e : poly) {
            if (e.first < 0) continue;
            const double a2 = orient2(pts[e.first].x, pts[e.first].z, pts[e.second].x, pts[e.second].z, pt.x, pt.z);
            if (std::abs(a2) <= 1e-14) continue;
            if (a2 > 0.0) tris.push_back({e.first, e.second, pi, false});
            else tris.push_back({e.second, e.first, pi, false});
            const auto& a = pts[e.first]; const auto& b = pts[e.second];
            const double ax = a.x-pt.x, az = a.z-pt.z, bx = b.x-pt.x, bz = b.z-pt.z;
            const double aa = ax*ax+az*az, bb = bx*bx+bz*bz;
            const double dx = (aa*bz-bb*az) / (2.*a2), dz = (bb*ax-aa*bx) / (2.*a2);
            tris.back().right = pt.x + dx + std::hypot(dx, dz) + 1.e-9;
        }
    }
    for (const auto& t : tris) {
        if (t.a >= n || t.b >= n || t.c >= n) continue;
        out.push_back({t.a, t.b, t.c});
    }
    if (constraints.empty() || out.empty()) return out;

    std::unordered_map<EKey, std::array<int32_t, 2>, EKeyHash> edge_tris;
    edge_tris.reserve(out.size() * 2);
    auto reg = [&](int32_t ti) {
        const auto& tr = out[ti];
        for (int s = 0; s < 3; ++s) {
            const EKey ek = uedge(tr[s], tr[(s + 1) % 3]);
            auto it = edge_tris.find(ek);
            if (it == edge_tris.end()) edge_tris[ek] = {ti, -1};
            else if (it->second[0] < 0) it->second[0] = ti;
            else if (it->second[1] < 0 && it->second[0] != ti) it->second[1] = ti;
        }
    };
    auto unreg = [&](int32_t ti) {
        const auto& tr = out[ti];
        for (int s = 0; s < 3; ++s) {
            const EKey ek = uedge(tr[s], tr[(s + 1) % 3]);
            auto it = edge_tris.find(ek);
            if (it == edge_tris.end()) continue;
            if (it->second[0] == ti) { it->second[0] = it->second[1]; it->second[1] = -1; }
            else if (it->second[1] == ti) it->second[1] = -1;
            if (it->second[0] < 0) edge_tris.erase(it);
        }
    };
    for (int32_t ti = 0; ti < int32_t(out.size()); ++ti) reg(ti);

    for (const auto& ce : constraints) {
        const int32_t u = ce[0], v = ce[1];
        if (u < 0 || v < 0 || u >= n || v >= n || u == v) continue;
        if (edge_tris.find(uedge(u, v)) != edge_tris.end()) continue;
        std::deque<EKey> q;
        for (const auto& kv : edge_tris) {
            if (kv.first.u == u || kv.first.u == v || kv.first.v == u || kv.first.v == v) continue;
            if (kv.second[0] >= 0 && kv.second[1] >= 0 && seg_cross(pts[u], pts[v], pts[kv.first.u], pts[kv.first.v])) {
                q.push_back(kv.first);
            }
        }
        int guard = 0;
        const int max_flips = int(q.size()) * 8 + 32;
        while (!q.empty() && guard++ < max_flips) {
            const EKey ek = q.front();
            q.pop_front();
            auto it = edge_tris.find(ek);
            if (it == edge_tris.end() || it->second[0] < 0 || it->second[1] < 0) continue;
            if (!seg_cross(pts[u], pts[v], pts[ek.u], pts[ek.v])) continue;
            const int32_t t0 = it->second[0], t1 = it->second[1];
            auto opp = [&](const std::array<int32_t, 3>& tr, int32_t a, int32_t b) -> int32_t {
                for (int32_t w : tr) if (w != a && w != b) return w;
                return -1;
            };
            const int32_t w0 = opp(out[t0], ek.u, ek.v), w1 = opp(out[t1], ek.u, ek.v);
            if (w0 < 0 || w1 < 0 || w0 == w1) continue;
            const double c1 = orient2(pts[w0].x, pts[w0].z, pts[w1].x, pts[w1].z, pts[ek.u].x, pts[ek.u].z);
            const double c2 = orient2(pts[w0].x, pts[w0].z, pts[w1].x, pts[w1].z, pts[ek.v].x, pts[ek.v].z);
            if (c1 * c2 >= -1e-13) { q.push_back(ek); continue; }
            unreg(t0); unreg(t1);
            if (c1 > 0.0) { out[t0] = {w0, w1, ek.u}; out[t1] = {w1, w0, ek.v}; }
            else { out[t0] = {w1, w0, ek.u}; out[t1] = {w0, w1, ek.v}; }
            reg(t0); reg(t1);
            const EKey nek = uedge(w0, w1);
            if (!(nek == uedge(u, v)) && w0 != u && w0 != v && w1 != u && w1 != v &&
                seg_cross(pts[u], pts[v], pts[w0], pts[w1])) {
                q.push_back(nek);
            }
        }
    }
    return out;
}

// Liang-Barsky 精确线段裁剪到瓦片闭区间 [west, east] × [north, south]
bool clip_segment_to_box(double x0, double z0, double x1, double z1,
                         double west, double north, double east, double south,
                         double& cx0, double& cz0, double& cx1, double& cz1) {
    const double dx = x1 - x0, dz = z1 - z0;
    double t0 = 0.0, t1 = 1.0;
    auto clip_edge = [&](double p, double q) -> bool {
        if (std::abs(p) < 1e-15) return q >= -1e-9;
        const double r = q / p;
        if (p < 0.0) {
            if (r > t1) return false;
            if (r > t0) t0 = r;
        } else {
            if (r < t0) return false;
            if (r < t1) t1 = r;
        }
        return true;
    };
    if (!clip_edge(-dx, x0 - west)) return false;
    if (!clip_edge(dx, east - x0)) return false;
    if (!clip_edge(-dz, z0 - north)) return false;
    if (!clip_edge(dz, south - z0)) return false;
    if (t1 < t0) return false;
    cx0 = std::clamp(x0 + t0 * dx, west, east);
    cz0 = std::clamp(z0 + t0 * dz, north, south);
    cx1 = std::clamp(x0 + t1 * dx, west, east);
    cz1 = std::clamp(z0 + t1 * dz, north, south);
    return std::hypot(cx1 - cx0, cz1 - cz0) > 0.08;
}

inline double quant32(double v) {
    return double(std::llround(v * 32.0)) * (1.0 / 32.0);
}

inline uint64_t qkey_xz(double x, double z) {
    const int64_t qx = std::llround(x * 32.0);
    const int64_t qz = std::llround(z * 32.0);
    return (uint64_t(uint32_t(qx)) << 32) | uint64_t(uint32_t(qz));
}

struct WorldFeatureSeg {
    double x0 = 0.0, z0 = 0.0, x1 = 0.0, z1 = 0.0;
    uint8_t hard = 0;
    uint8_t constrain = 1;
    int32_t reach_id = -1;
    int32_t station_id = -1;
};

// Marching-Squares 抽取并牛顿投影精确 coast_dist_m == 0 光滑闭合外海岸线
std::vector<WorldFeatureSeg> extract_coastline_segments(const IslandBody3D& body) {
    const double gs = 12.0;
    const double x_lo = body.x0_m + body.spacing_m;
    const double z_lo = body.z0_m + body.spacing_m;
    const double x_hi = body.x0_m + (body.cols - 2) * body.spacing_m;
    const double z_hi = body.z0_m + (body.rows - 2) * body.spacing_m;
    const int gcols = std::max(4, int(std::ceil((x_hi - x_lo) / gs)) + 1);
    const int grows = std::max(4, int(std::ceil((z_hi - z_lo) / gs)) + 1);

    std::vector<double> fval(size_t(grows) * size_t(gcols));
    for (int r = 0; r < grows; ++r) {
        const double z = z_lo + r * gs;
        for (int c = 0; c < gcols; ++c) {
            fval[size_t(r) * gcols + c] = eval_coast_fast(body, x_lo + c * gs, z);
        }
    }

    auto interp = [&](double x1, double z1, double v1, double x2, double z2, double v2) -> std::array<double, 2> {
        const double d = v2 - v1;
        const double t = std::abs(d) > 1e-9 ? std::clamp(-v1 / d, 0.01, 0.99) : 0.5;
        double px = x1 + t * (x2 - x1), pz = z1 + t * (z2 - z1);
        double gx = 0.0, gz = 0.0;
        const double fv = eval_coast_fast(body, px, pz, &gx, &gz);
        const double g2 = gx * gx + gz * gz;
        if (g2 > 1e-6) {
            const double step = std::clamp(fv / g2, -6.0, 6.0);
            px -= step * gx;
            pz -= step * gz;
        }
        return {quant32(px), quant32(pz)};
    };

    std::vector<WorldFeatureSeg> out;
    out.reserve(4096);
    for (int r = 0; r + 1 < grows; ++r) {
        for (int c = 0; c + 1 < gcols; ++c) {
            const double v00 = fval[size_t(r) * gcols + c];
            const double v10 = fval[size_t(r) * gcols + c + 1];
            const double v11 = fval[size_t(r + 1) * gcols + c + 1];
            const double v01 = fval[size_t(r + 1) * gcols + c];
            const int mask = (v00 >= 0.0 ? 1 : 0) | (v10 >= 0.0 ? 2 : 0) | (v11 >= 0.0 ? 4 : 0) | (v01 >= 0.0 ? 8 : 0);
            if (mask == 0 || mask == 15) continue;
            const double x0 = x_lo + c * gs, x1 = x0 + gs;
            const double z0 = z_lo + r * gs, z1 = z0 + gs;
            std::array<double, 2> e[4];
            if ((v00 >= 0.0) != (v10 >= 0.0)) e[0] = interp(x0, z0, v00, x1, z0, v10);
            if ((v10 >= 0.0) != (v11 >= 0.0)) e[1] = interp(x1, z0, v10, x1, z1, v11);
            if ((v01 >= 0.0) != (v11 >= 0.0)) e[2] = interp(x0, z1, v01, x1, z1, v11);
            if ((v00 >= 0.0) != (v01 >= 0.0)) e[3] = interp(x0, z0, v00, x0, z1, v01);
            auto push = [&](int a, int b) {
                if (std::hypot(e[a][0] - e[b][0], e[a][1] - e[b][1]) > 0.35) {
                    out.push_back({e[a][0], e[a][1], e[b][0], e[b][1], 0, 1, -1, -1});
                }
            };
            switch (mask) {
                case 1: case 14: push(3, 0); break;
                case 2: case 13: push(0, 1); break;
                case 3: case 12: push(3, 1); break;
                case 4: case 11: push(1, 2); break;
                case 5: push(3, 2); push(0, 1); break;
                case 6: case 9: push(0, 2); break;
                case 7: case 8: push(3, 2); break;
                case 10: push(3, 0); push(1, 2); break;
                default: break;
            }
        }
    }
    return out;
}

}  // namespace

std::vector<std::array<double,6>> IslandBody3D::stream_edges(const WaterMomentState& water) const {
    std::vector<std::array<double,6>> edges;
    if (!subsurface_network) return edges;
    for (const auto& cv : cavities) {
        if (cv.kind!=0) continue;
        const double ratio=std::pow(water.cavity_flow_m3s.at(cv.id)/cv.flow_mean_m3s,.6);
        for (size_t i=0; i<cv.nodes.size(); ++i)
            edges.push_back(underground::stream_edge(cv,i,ratio));
    }
    return edges;
}

WholeIslandBase3D IslandBody3D::build_whole_island_base(int threads, double tile_size_m) const {
    const double t0_ms = now_ms_views();
    WholeIslandBase3D base;
    if (rows < 4 || cols < 4) return base;

    const double tile_m = std::clamp(tile_size_m, 256.0, 1024.0);
    const double domain_w = x0_m;
    const double domain_n = z0_m;
    const double domain_e = x0_m + (cols - 1) * spacing_m;
    const double domain_s = z0_m + (rows - 1) * spacing_m;
    const int tcols = std::max(1, int(std::ceil((domain_e - domain_w) / tile_m)));
    const int trows = std::max(1, int(std::ceil((domain_s - domain_n) / tile_m)));
    const int ntiles = trows * tcols;

    // 在同一世界坐标掩码中圈定湖岸和进出水口。留两圈外接圆余量覆盖边界相交面。
    const int stride = int(std::ceil((domain_e - domain_w) / 8.)) + 1;
    const int lines = int(std::ceil((domain_s - domain_n) / 8.)) + 1;
    std::vector<uint8_t> fine(size_t(stride) * lines);
    auto mark = [&](double x, double z, double radius) {
        const int u = int((x - domain_w) / 8.), v = int((z - domain_n) / 8.);
        const int n = int(std::ceil(radius / 8.)) + 4;
        for (int j = std::max(0, v-n); j <= std::min(lines-1, v+n); ++j)
            for (int i = std::max(0, u-n); i <= std::min(stride-1, u+n); ++i)
                if ((j-v)*(j-v)+(i-u)*(i-u) <= n*n) fine[size_t(j)*stride+i] = 1;
    };
    auto refined = [&](double x, double z) {
        const int i = int((x-domain_w)/8.), j = int((z-domain_n)/8.);
        return i >= 0 && i < stride && j >= 0 && j < lines && fine[size_t(j)*stride+i];
    };
    for (const auto& lake : lakes)
        for (const auto& loop : lake.shore_loops)
            for (const auto& p : loop) mark(p[0], p[1], 40.);
    for (const auto& r : reaches) {
        if (r.stations.empty()) continue;
        if (r.from_lake >= 0) {
            const auto& lk = lakes[r.from_lake];
            mark(lk.outlet_x, lk.outlet_z, 150.);
            mark(r.stations.front().x, r.stations.front().z, 150.);
        }
        if (r.into_lake >= 0) {
            const auto& lake = lakes[r.into_lake];
            for (auto i = r.stations.rbegin(); i != r.stations.rend(); ++i) {
                mark(i->x, i->z, 150.);
                if (i->z_orig > lake.spill_m) break;
            }
        }
    }

    // 1. 汇集全岛统一世界特征线段（外海岸线、7 道河槽流线、非凸湖岸闭合环、硬岩山崖折线），按瓦片桶精确裁剪
    std::vector<std::vector<WorldFeatureSeg>> tile_segs(ntiles);
    auto register_seg = [&](const WorldFeatureSeg& seg) {
        const double xlo = std::min(seg.x0, seg.x1) - 0.1, xhi = std::max(seg.x0, seg.x1) + 0.1;
        const double zlo = std::min(seg.z0, seg.z1) - 0.1, zhi = std::max(seg.z0, seg.z1) + 0.1;
        const int c0 = std::clamp(int(std::floor((xlo - domain_w) / tile_m)), 0, tcols - 1);
        const int c1 = std::clamp(int(std::floor((xhi - domain_w) / tile_m)), 0, tcols - 1);
        const int r0 = std::clamp(int(std::floor((zlo - domain_n) / tile_m)), 0, trows - 1);
        const int r1 = std::clamp(int(std::floor((zhi - domain_n) / tile_m)), 0, trows - 1);
        for (int r = r0; r <= r1; ++r) {
            for (int c = c0; c <= c1; ++c) {
                tile_segs[r * tcols + c].push_back(seg);
            }
        }
    };

    for (const auto& cs : extract_coastline_segments(*this)) register_seg(cs);

    // 以连续样条深泓为中心，保留窄沟和急弯，不跳过隔站的转向。
    for (size_t r = 0; r < reaches.size(); ++r) {
        const auto& st = reaches[r].stations;
        if (st.size() < 2) continue;
        // 常流河使用 7 道顺流护肩流线；上游暴雨临时细沟使用 3 道轻量顺谷流线，兼顾雨天走水顺滑与网格精简
        const bool ephem = reaches[r].is_ephemeral;
        const int n_lanes = ephem ? 3 : 7;
        for (int li = 0; li < n_lanes; ++li) {
            const int lane = ephem ? (li == 0 ? 0 : (li == 1 ? 3 : 4)) : li;
            // 在弧长上重算每条线的轴、偏心与断面，外岸不能复用轴线的中点。
            auto point = [&](double s) {
                const auto axis = sample_river_axis(reaches[r], s);
                const auto& a = st[axis.next-1];
                const auto& b = st[axis.next];
                const double hw = .5 * (a.w_bf_m + axis.fraction * (b.w_bf_m - a.w_bf_m));
                const double sign = lane % 2 == 1 ? -1. : 1.;
                std::array<double,2> p{axis.x, axis.z};
                if (lane) {
                    constexpr int feature[] = {0,2,1,4,3,4,3};
                    p = bank_lines(int(r),s)[feature[lane]];
                    if (lane >= 5) {
                        const double skirt = sign * std::clamp(.65 * hw, 3.2, 8.5);
                        p[0] += axis.nx * skirt;
                        p[1] += axis.nz * skirt;
                    }
                }
                return p;
            };
            auto first = point(st.front().s_m);
            for (size_t i=1; i<st.size(); ++i) {
                const auto& a = st[i];
                const auto last = point(a.s_m);
                const uint8_t hard = lane >= 3 && (lane % 2 == 1 ? a.hard_right : a.hard_left);
                const auto emit = [&](auto&& self, double s0, const auto& p, double s1, const auto& q) -> void {
                    const double sm = .5*(s0+s1);
                    const auto m = point(sm);
                    const double sag = std::hypot(m[0]-.5*(p[0]+q[0]), m[1]-.5*(p[1]+q[1]));
                    if (sag > .08 && s1-s0 > .5) {
                        self(self,s0,p,sm,m);
                        self(self,sm,m,s1,q);
                    } else if (std::hypot(q[0]-p[0],q[1]-p[1]) > .12) {
                        register_seg({quant32(p[0]),quant32(p[1]),quant32(q[0]),quant32(q[1]),
                                      hard,uint8_t(lane <= 4),lane == 0 ? int32_t(r) : -1,
                                      lane == 0 ? int32_t(i-1) : -1});
                    }
                };
                emit(emit, st[i-1].s_m, first, a.s_m, last);
                first = last;
            }
        }
    }

    // 非凸湖泊岸线环及内外法向缓冲点
    for (const auto& lk : lakes) {
        for (const auto& loop : lk.shore_loops) {
            const size_t nsh = loop.size();
            if (nsh < 5) continue;
            const bool closed = std::hypot(loop.front()[0] - loop.back()[0], loop.front()[1] - loop.back()[1]) < 45.0;
            const size_t lim = closed ? nsh : (nsh - 1);
            for (double shift : {0.0, -7.5, 7.5}) {
                for (size_t i = 0; i < lim; ++i) {
                    const auto& p0 = loop[i];
                    const auto& p1 = loop[(i + 1) % nsh];
                    const double dx = p1[0] - p0[0], dz = p1[1] - p0[1];
                    const double d = std::hypot(dx, dz);
                    if (d < 0.4) continue;
                    const double nx = -dz / d, nz = dx / d;
                    const double ax = quant32(p0[0] + shift * nx), az = quant32(p0[1] + shift * nz);
                    const double bx = quant32(p1[0] + shift * nx), bz = quant32(p1[1] + shift * nz);
                    register_seg({ax, az, bx, bz, 0, uint8_t(shift == 0.0 ? 1 : 0), -1, -1});
                }
            }
        }
    }

    // 硬岩山崖/岩脊特征折线
    for (const auto& bl : breaklines) {
        for (size_t i = 0; i + 1 < bl.pts.size(); ++i) {
            const double ax = quant32(bl.pts[i][0]), az = quant32(bl.pts[i][2]);
            const double bx = quant32(bl.pts[i + 1][0]), bz = quant32(bl.pts[i + 1][2]);
            if (std::hypot(bx - ax, bz - az) > 0.35) {
                register_seg({ax, az, bx, bz, 1, 1, -1, -1});
            }
        }
    }

    // 2. 多线程并行剖分全岛 512m 瓦片（共享边界先做纯一维确定性去重，保证跨瓦片 100% 严丝合缝无裂缝！）
    struct TileMeshOut {
        std::vector<Pt2> pts;
        std::vector<std::array<int32_t, 3>> tris;
        std::vector<std::array<int32_t, 4>> chan_edges; // (u, v, reach_id, station_id)
    };
    std::vector<TileMeshOut> tile_outs(ntiles);
    std::atomic<int> next_tile{0};
    const int n_workers = std::clamp(threads, 1, 16);

    auto tile_worker = [&]() {
        constexpr double kRot = 19.3 * kPi / 180.0;
        const double cos_r = std::cos(kRot), sin_r = std::sin(kRot);

        while (true) {
            const int tid = next_tile.fetch_add(1);
            if (tid >= ntiles) break;
            const int tr = tid / tcols, tc = tid % tcols;
            const double west = quant32(domain_w + tc * tile_m);
            const double north = quant32(domain_n + tr * tile_m);
            const double east = quant32(west + tile_m);
            const double south = quant32(north + tile_m);

            // 快速跳过纯虚空瓦片
            bool maybe_land = !tile_segs[tid].empty();
            for (int sy = 0; sy <= 4 && !maybe_land; ++sy) {
                for (int sx = 0; sx <= 4 && !maybe_land; ++sx) {
                    if (eval_coast_fast(*this, west + 0.25 * sx * tile_m, north + 0.25 * sy * tile_m) > -35.0) {
                        maybe_land = true;
                    }
                }
            }
            if (!maybe_land) continue;

            struct ClippedSeg {
                double x0, z0, x1, z1;
                uint8_t hard, constrain;
                int32_t reach_id, station_id;
            };
            std::vector<ClippedSeg> clipped;
            clipped.reserve(tile_segs[tid].size());

            // 四条边界上的一维候选坐标列表：[0] x=west, [1] x=east, [2] z=north, [3] z=south
            std::vector<std::pair<double, uint8_t>> b_west, b_east, b_north, b_south;
            constexpr double kEdgeStep = 32.0;
            for (double z = north; z <= south + 1e-6; z = quant32(z + kEdgeStep)) {
                const double qz = std::min(south, z);
                b_west.push_back({qz, 0});
                b_east.push_back({qz, 0});
            }
            b_west.push_back({south, 0}); b_east.push_back({south, 0});
            for (double x = west; x <= east + 1e-6; x = quant32(x + kEdgeStep)) {
                const double qx = std::min(east, x);
                b_north.push_back({qx, 0});
                b_south.push_back({qx, 0});
            }
            b_north.push_back({east, 0}); b_south.push_back({east, 0});

            // 两侧瓦片以同一世界坐标决定细边界，避免跨块 T 接头。
            const int subdiv = int(std::round(tile_m / 4.));
            for (int j = 1; j < subdiv; ++j) {
                const double x = quant32(west + j * tile_m / subdiv);
                const double z = quant32(north + j * tile_m / subdiv);
                if (refined(west,z)) b_west.push_back({z,0});
                if (refined(east,z)) b_east.push_back({z,0});
                if (refined(x,north)) b_north.push_back({x,0});
                if (refined(x,south)) b_south.push_back({x,0});
            }
            auto check_border_pt = [&](double x, double z, uint8_t hard, bool axis) {
                if (refined(x,z)) {
                    if (!axis) return;
                    hard = 2; // 深泓穿过共边的固定交点，发射前单独布局。
                }
                if (std::abs(x - west) < 1e-4) b_west.push_back({z, hard});
                if (std::abs(x - east) < 1e-4) b_east.push_back({z, hard});
                if (std::abs(z - north) < 1e-4) b_north.push_back({x, hard});
                if (std::abs(z - south) < 1e-4) b_south.push_back({x, hard});
            };

            std::unordered_map<int, std::vector<Pt2>> crossings;
            for (const auto& s : tile_segs[tid]) {
                // 极短的裁剪片段也要先登记交点，否则相邻瓦片的边界集合不同。
                if (s.reach_id >= 0) {
                    auto cross = [&](bool vertical, double v) {
                        const double a = vertical ? s.x0 : s.z0, b = vertical ? s.x1 : s.z1;
                        if (a == b || v < std::min(a,b) || v > std::max(a,b)) return;
                        const double f = (v-a)/(b-a);
                        const double x = quant32(s.x0+f*(s.x1-s.x0)), z = quant32(s.z0+f*(s.z1-s.z0));
                        if (x < west || x > east || z < north || z > south) return;
                        check_border_pt(x,z,0,true);
                        crossings[s.reach_id].push_back({x,z,0});
                    };
                    cross(true,west); cross(true,east); cross(false,north); cross(false,south);
                }
                double cx0 = 0, cz0 = 0, cx1 = 0, cz1 = 0;
                if (!clip_segment_to_box(s.x0, s.z0, s.x1, s.z1, west, north, east, south, cx0, cz0, cx1, cz1)) continue;
                cx0 = quant32(cx0); cz0 = quant32(cz0);
                cx1 = quant32(cx1); cz1 = quant32(cz1);
                if (std::hypot(cx1 - cx0, cz1 - cz0) <= 0.12) continue;
                check_border_pt(cx0, cz0, s.hard, s.reach_id >= 0);
                check_border_pt(cx1, cz1, s.hard, s.reach_id >= 0);
                clipped.push_back({cx0, cz0, cx1, cz1, s.hard, s.constrain, s.reach_id, s.station_id});
            }

            TileMeshOut& out = tile_outs[tid];
            out.pts.reserve(1024);
            constexpr double kCellHash = 2.0;
            std::unordered_map<uint64_t, std::vector<int32_t>> ghash;
            auto bkey = [](int64_t gx, int64_t gz) -> uint64_t {
                return (uint64_t(uint32_t(gx)) << 32) | uint64_t(uint32_t(gz));
            };
            auto insert_raw = [&](double x, double z, uint8_t hard) -> int32_t {
                const int64_t gx = int64_t(std::floor(x / kCellHash));
                const int64_t gz = int64_t(std::floor(z / kCellHash));
                for (int64_t dz = -1; dz <= 1; ++dz) {
                    for (int64_t dx = -1; dx <= 1; ++dx) {
                        auto it = ghash.find(bkey(gx + dx, gz + dz));
                        if (it == ghash.end()) continue;
                        for (int32_t id : it->second) {
                            if (std::hypot(out.pts[id].x - x, out.pts[id].z - z) < 1e-3) {
                                if (hard) out.pts[id].hard = 1;
                                return id;
                            }
                        }
                    }
                }
                const int32_t id = int32_t(out.pts.size());
                out.pts.push_back({x, z, hard});
                ghash[bkey(gx, gz)].push_back(id);
                return id;
            };

            // 严格一维排序去重插入四条共享边界顶点（相邻瓦片看到同一条边界的输入完全相同，结果逐位一致）
            auto emit_1d = [&](std::vector<std::pair<double, uint8_t>>& arr, bool fixed_x, double fixed_val) {
                // 沿每条细边把最近格点移到深泓交点。线性分摊相邻间距，保留端角。
                const double start = fixed_x ? north : west;
                std::vector<std::pair<int,double>> anchors{{0,start}};
                for (const auto& p : arr) if (p.second == 2) {
                    const int k = int(std::round((p.first-start)*subdiv/tile_m));
                    if (k > 0 && k < subdiv) anchors.emplace_back(k,p.first);
                }
                if (anchors.size() > 1) {
                    anchors.emplace_back(subdiv,start+tile_m);
                    std::sort(anchors.begin(),anchors.end());
                    arr.erase(std::remove_if(arr.begin(),arr.end(),[](auto p){return p.second==2;}),arr.end());
                    for (auto& p : arr) {
                        if (!(fixed_x ? refined(fixed_val,p.first) : refined(p.first,fixed_val))) continue;
                        const int k = int(std::round((p.first-start)*subdiv/tile_m));
                        if (k == 0 || k == subdiv) continue;
                        const auto hi = std::lower_bound(anchors.begin(),anchors.end(),k,
                            [](auto a,int b){return a.first<b;});
                        const auto lo = hi-1;
                        const int left = std::max(lo->first,k-4), right = std::min(hi->first,k+4);
                        const double l = left == lo->first ? lo->second : start+left*tile_m/subdiv;
                        const double h = right == hi->first ? hi->second : start+right*tile_m/subdiv;
                        p.first = quant32(l + (h-l)*(k-left)/(right-left));
                    }
                }
                std::sort(arr.begin(), arr.end(), [](const auto& a, const auto& b) {
                    if (std::abs(a.first - b.first) > 1e-6) return a.first < b.first;
                    return a.second > b.second;
                });
                double last_v = -1e18;
                int32_t last_id = -1;
                for (const auto& item : arr) {
                    if (item.first - last_v < 0.45) {
                        if (item.second && last_id >= 0) out.pts[last_id].hard = 1;
                        continue;
                    }
                    last_v = item.first;
                    last_id = fixed_x ? insert_raw(fixed_val, item.first, item.second)
                                      : insert_raw(item.first, fixed_val, item.second);
                }
            };
            emit_1d(b_west, true, west);
            emit_1d(b_east, true, east);
            emit_1d(b_north, false, north);
            emit_1d(b_south, false, south);
            const int32_t border_count = int32_t(out.pts.size());

            auto add_pt = [&](double x, double z, uint8_t hard, double min_d) -> int32_t {
                x = quant32(std::clamp(x, west, east));
                z = quant32(std::clamp(z, north, south));
                const bool on_b = (std::abs(x - west) < 0.46 || std::abs(x - east) < 0.46 ||
                                   std::abs(z - north) < 0.46 || std::abs(z - south) < 0.46);
                if (on_b) {
                    // 吸附到最近的确定性边界点，绝不新增或改动边界顶点集！
                    int32_t best_id = -1;
                    double best_d2 = 1e18;
                    for (int32_t bi = 0; bi < border_count; ++bi) {
                        const double d2 = (out.pts[bi].x - x) * (out.pts[bi].x - x) + (out.pts[bi].z - z) * (out.pts[bi].z - z);
                        if (d2 < best_d2) { best_d2 = d2; best_id = bi; }
                    }
                    if (best_id >= 0 && hard) out.pts[best_id].hard = 1;
                    return best_id;
                }
                const int64_t gx = int64_t(std::floor(x / kCellHash));
                const int64_t gz = int64_t(std::floor(z / kCellHash));
                const int rad = std::max(1, int(std::ceil(min_d / kCellHash)));
                double tol2 = min_d * min_d;
                int32_t nearest = -1;
                for (int64_t dz = -rad; dz <= rad; ++dz) {
                    for (int64_t dx = -rad; dx <= rad; ++dx) {
                        auto it = ghash.find(bkey(gx + dx, gz + dz));
                        if (it == ghash.end()) continue;
                        for (int32_t id : it->second) {
                            const double d2 = (out.pts[id].x - x) * (out.pts[id].x - x) + (out.pts[id].z - z) * (out.pts[id].z - z);
                            if (d2 < tol2) { nearest = id; tol2 = d2; }
                        }
                    }
                }
                if (nearest >= 0) {
                    if (hard) out.pts[nearest].hard = 1;
                    return nearest;
                }
                return insert_raw(x,z,hard);
            };

            std::vector<std::array<int32_t, 2>> constraints;
            constraints.reserve(clipped.size() * 2);
            // 优先登记深泓，岸脚、岸肩和湖岸共享最小间距内的同一顶点。
            std::vector<EKey> fine_edges;
            constexpr double spacing = 3.25;
            std::stable_partition(clipped.begin(), clipped.end(), [](const ClippedSeg& s) { return s.reach_id >= 0; });
            for (const auto& cs : clipped) {
                const double seg_len = std::hypot(cs.x1 - cs.x0, cs.z1 - cs.z0);
                const bool detail = refined(cs.x0,cs.z0) || refined(cs.x1,cs.z1);
                const int nsub = std::max(1, int(std::ceil(seg_len / (detail ? 4.5 : 26.))));
                const double separation = detail ? spacing : .48;
                auto feature_point = [&](double x, double z) {
                    const int id = add_pt(x,z,cs.hard,separation);
                    if (cs.reach_id < 0 || id >= border_count || id < 0) return id;
                    auto it = crossings.find(cs.reach_id);
                    if (it == crossings.end()) return id;
                    // 近边的重复深泓样点归入本河真实交点，不能吸附到相邻的干岸顶点。
                    const Pt2* nearest = nullptr;
                    double distance = 2.*separation+.5;
                    for (const auto& p : it->second) {
                        const double d = std::hypot(p.x-x,p.z-z);
                        if (d < distance) { distance=d; nearest=&p; }
                    }
                    return nearest ? add_pt(nearest->x,nearest->z,0,separation) : id;
                };
                int32_t prev_id = feature_point(cs.x0,cs.z0);
                for (int k = 1; k <= nsub; ++k) {
                    const double f = double(k) / double(nsub);
                    const int32_t cid = feature_point(cs.x0 + f * (cs.x1 - cs.x0), cs.z0 + f * (cs.z1 - cs.z0));
                    if (prev_id >= 0 && cid >= 0 && prev_id != cid) {
                        if (cs.constrain) {
                            if (detail) fine_edges.push_back(uedge(prev_id,cid));
                            else constraints.push_back({prev_id,cid});
                        }
                        if (cs.reach_id >= 0) out.chan_edges.push_back({prev_id, cid, cs.reach_id, cs.station_id});
                    }
                    prev_id = cid;
                }
            }
            // 实际落水漏斗及返泉潭用环形采样保留坑壁，瓦片边界仍沿用共同点集。
            if (subsurface_network) for (const auto& cv : cavities) {
                if (cv.kind!=0) continue;
                for (const auto* n : {&cv.nodes.front(),&cv.nodes.back()}) {
                    if (n->x<west-22 || n->x>east+22 || n->z<north-22 || n->z>south+22) continue;
                    for (int k=0; k<7; ++k) for (int j=0; j<std::max(1,k*8); ++j) {
                        const double phi=2.*kPi*j/std::max(1,k*8);
                        const double x=n->x+k*.5*n->rx_m*std::cos(phi), z=n->z+k*.5*n->rx_m*std::sin(phi);
                        if (x>west && x<east && z>north && z<south)
                            add_pt(x,z,0,refined(x,z) ? spacing : n->rx_m*.21);
                    }
                }
            }
            // 先放 4 m 格，再在遗漏的空圆内补点。候选间距 0.5 m，覆盖半径不超过
            // 3.25+sqrt(2)/4 m。由正弦定理，细区空圆面边长 < 8 m、最小角 > 25°。
            bool any_fine = false;
            for (int j = 1; j < subdiv; ++j) for (int i = 1; i < subdiv; ++i) {
                const double x = west+i*tile_m/subdiv, z = north+j*tile_m/subdiv;
                if (!refined(x,z)) continue;
                any_fine = true;
                add_pt(x,z,0,spacing);
            }
            if (any_fine) {
                const int side = int(std::ceil(tile_m*2.))+1;
                std::vector<uint8_t> covered(size_t(side)*side);
                auto paint = [&](const Pt2& p) {
                    const double u = (p.x-west)*2., v = (p.z-north)*2.;
                    for (int j = std::max(0,int(v)-6); j <= std::min(side-1,int(v)+7); ++j) {
                        const double half = std::sqrt(std::max(0., 4.*spacing*spacing-(j-v)*(j-v)));
                        const int lo = std::max(0,int(std::floor(u-half))+1), hi = std::min(side,int(std::ceil(u+half)));
                        if (lo < hi) std::fill_n(covered.data()+size_t(j)*side+lo, hi-lo, uint8_t(1));
                    }
                };
                for (const auto& p : out.pts) paint(p);
                for (int j = 1; j+1 < side; ++j) for (int i = 1; i+1 < side; ++i) {
                    if (covered[size_t(j)*side+i]) continue;
                    const double x = west+i*.5, z = north+j*.5;
                    if (refined(x,z)) paint(out.pts[add_pt(x,z,0,spacing)]);
                }
            }

            // 三档非正交旋转六角自适应背景点（严格禁止散点打入 7 流线河道护肩条带内部，同时加密地貌过渡带！）
            struct BgTier { double step; int mode; };
            const BgTier tiers[3] = {{15.5, 0}, {30.0, 1}, {58.0, 2}};
            const double cx4[4] = {west, east, east, west}, cz4[4] = {north, north, south, south};

            for (int ti = 0; ti < 3; ++ti) {
                const double step = tiers[ti].step;
                const double row_h = step * 0.8660254037844386;
                double umin = 1e18, umax = -1e18, vmin = 1e18, vmax = -1e18;
                for (int c = 0; c < 4; ++c) {
                    const double u = cx4[c] * cos_r + cz4[c] * sin_r;
                    const double v = -cx4[c] * sin_r + cz4[c] * cos_r;
                    umin = std::min(umin, u); umax = std::max(umax, u);
                    vmin = std::min(vmin, v); vmax = std::max(vmax, v);
                }
                const int64_t iv0 = int64_t(std::floor(vmin / row_h)) - 1, iv1 = int64_t(std::ceil(vmax / row_h)) + 1;
                const int64_t iu0 = int64_t(std::floor(umin / step)) - 1, iu1 = int64_t(std::ceil(umax / step)) + 1;
                for (int64_t iv = iv0; iv <= iv1; ++iv) {
                    const double odd = (iv & 1) ? 0.5 * step : 0.0;
                    for (int64_t iu = iu0; iu <= iu1; ++iu) {
                        const uint64_t h1 = hash_2d_views(iu, iv, seed + uint64_t(ti) * 1337ull);
                        const uint64_t h2 = hash_2d_views(iv, iu, seed + uint64_t(ti) * 7919ull + 99ull);
                        const double u = double(iu) * step + odd + (hash_unit_views(h1) - 0.5) * 0.42 * step;
                        const double v = double(iv) * row_h + (hash_unit_views(h2) - 0.5) * 0.42 * row_h;
                        const double wx = u * cos_r - v * sin_r;
                        const double wz = u * sin_r + v * cos_r;
                        if (wx <= west + 1.5 || wx >= east - 1.5 || wz <= north + 1.5 || wz >= south - 1.5) continue;
                        if (refined(wx,wz)) continue;
                        const double cd_fast = eval_coast_fast(*this, wx, wz);
                        if (cd_fast < 1.8) continue;
                        const auto s = sample_surface(wx, wz);
                        // 禁止随机背景散点落入 7 流线河道护肩条带内，彻底消除斜跨三角形切碎水边！
                        if (s.chan_valley_w > 0.78) continue;
                        if (tiers[ti].mode == 2) {
                            add_pt(wx, wz, 0, 0.58 * step);
                        } else {
                            bool accept = false;
                            const bool on_transition = (std::abs(s.macro_slope_deg - 7.5) < 1.6) ||
                                                       (std::abs(s.soil_m - 0.095) < 0.045) ||
                                                       (s.talus_m > 0.08);
                            if (tiers[ti].mode == 0) {
                                accept = (s.zone == 3 || s.zone == 4 || s.zone == 5) ||
                                         (s.chan_valley_w > 0.28) ||
                                         (s.slope_deg > 24.5 && s.soil_m < 0.22);
                            } else {
                                accept = on_transition || (s.zone != 0) || (s.slope_deg > 18.5) ||
                                         (s.soil_m < 0.16) || (s.coast_dist_m < 65.0);
                            }
                            if (accept) add_pt(wx, wz, (s.zone == 4) ? 1 : 0, 0.58 * step);
                        }
                    }
                }
            }

            // 细区用 Gabriel 边预处理约束。若直径圆含第三点，吸附到最接近中点的
            // 共点后递归分段。两段均严格变短，交叉线就近共点，且不会强翻出针尖面。
            std::unordered_set<EKey,EKeyHash> seen;
            const auto constrain = [&](auto&& self, EKey e) -> void {
                if (!seen.insert(e).second) return;
                const auto& a = out.pts[e.u];
                const auto& b = out.pts[e.v];
                const double x = .5*(a.x+b.x), z = .5*(a.z+b.z);
                double best = (a.x-x)*(a.x-x) + (a.z-z)*(a.z-z) + 1.e-8;
                int split = -1;
                if (best * 2. >= spacing*spacing) {
                    const double rad = std::sqrt(best);
                    for (int j=int(std::floor((z-rad)/kCellHash)); j<=int(std::floor((z+rad)/kCellHash)); ++j)
                        for (int i=int(std::floor((x-rad)/kCellHash)); i<=int(std::floor((x+rad)/kCellHash)); ++i) {
                            const auto it = ghash.find(bkey(i,j));
                            if (it == ghash.end()) continue;
                            for (const int k : it->second) {
                                if (k == e.u || k == e.v) continue;
                                const auto& p = out.pts[k];
                                const double d = (p.x-x)*(p.x-x) + (p.z-z)*(p.z-z);
                                if (d < best) { best=d; split=k; }
                            }
                        }
                }
                if (split < 0) constraints.push_back({e.u,e.v});
                else { self(self,uedge(e.u,split)); self(self,uedge(split,e.v)); }
            };
            for (const auto& edge : fine_edges) constrain(constrain,edge);

            auto raw_tris = cdt_tile(out.pts, constraints);
            out.tris.reserve(raw_tris.size());
            for (const auto& tr : raw_tris) {
                const double mx = (out.pts[tr[0]].x + out.pts[tr[1]].x + out.pts[tr[2]].x) / 3.0;
                const double mz = (out.pts[tr[0]].z + out.pts[tr[1]].z + out.pts[tr[2]].z) / 3.0;
                if (eval_coast_fast(*this, mx, mz) >= 0.0) {
                    out.tris.push_back(tr);
                }
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(n_workers);
    for (int w = 0; w < n_workers; ++w) pool.emplace_back(tile_worker);
    for (auto& th : pool) th.join();

    // 3. 全局定点键值焊接全部瓦片顶点，消除所有瓦片共享边重复点
    std::unordered_map<uint64_t, uint32_t> global_vmap;
    global_vmap.reserve(524288);
    std::vector<Pt2> gpts;
    gpts.reserve(450000);
    std::vector<std::array<uint32_t, 3>> gtris;
    gtris.reserve(900000);

    std::unordered_set<uint64_t> seen_chan_edge;
    std::vector<uint32_t> raw_chan_edges;
    std::vector<int32_t> raw_chan_reach, raw_chan_station;

    for (int tid = 0; tid < ntiles; ++tid) {
        const auto& to = tile_outs[tid];
        if (to.tris.empty()) continue;
        std::vector<int32_t> used(to.pts.size(), -1);
        for (const auto& tr : to.tris) {
            used[tr[0]] = 1; used[tr[1]] = 1; used[tr[2]] = 1;
        }
        for (const auto& ce : to.chan_edges) {
            if (eval_coast_fast(*this, 0.5 * (to.pts[ce[0]].x + to.pts[ce[1]].x),
                                0.5 * (to.pts[ce[0]].z + to.pts[ce[1]].z)) >= 0.0) {
                used[ce[0]] = 1; used[ce[1]] = 1;
            }
        }
        for (size_t i = 0; i < to.pts.size(); ++i) {
            if (used[i] < 0) continue;
            const uint64_t k = qkey_xz(to.pts[i].x, to.pts[i].z);
            auto it = global_vmap.find(k);
            if (it == global_vmap.end()) {
                const uint32_t gid = uint32_t(gpts.size());
                global_vmap[k] = gid;
                gpts.push_back(to.pts[i]);
                used[i] = int32_t(gid);
            } else {
                if (to.pts[i].hard) gpts[it->second].hard = 1;
                used[i] = int32_t(it->second);
            }
        }
        for (const auto& tr : to.tris) {
            const uint32_t a = uint32_t(used[tr[0]]), b = uint32_t(used[tr[1]]), c = uint32_t(used[tr[2]]);
            if (a == b || b == c || c == a) continue;
            gtris.push_back({a, b, c});
        }
        for (const auto& ce : to.chan_edges) {
            if (used[ce[0]] < 0 || used[ce[1]] < 0) continue;
            const uint32_t u = uint32_t(used[ce[0]]), v = uint32_t(used[ce[1]]);
            if (u == v) continue;
            const uint64_t ek = (uint64_t(std::min(u, v)) << 32) | uint64_t(std::max(u, v));
            if (seen_chan_edge.insert(ek).second) {
                raw_chan_edges.push_back(u);
                raw_chan_edges.push_back(v);
                raw_chan_reach.push_back(ce[2]);
                raw_chan_station.push_back(ce[3]);
            }
        }
    }

    const uint32_t nv = uint32_t(gpts.size());
    const uint32_t nt = uint32_t(gtris.size());
    if (nv < 3 || nt == 0) return base;

    // 4. 并行求值全部顶点的精确三维连续地表属性与连续地貌过渡场
    base.vertex_count = nv;
    base.triangle_count = nt;
    base.xyz.resize(size_t(nv) * 3);
    base.soil_wt_f32.resize(size_t(nv) * 2);
    base.normals_f32.resize(size_t(nv) * 3);
    base.vertex_blend_f32.resize(size_t(nv) * 4);
    base.vertex_hydro.resize(nv);
    std::vector<ContinuousSurfaceSample> vsamples(nv);

    std::atomic<uint32_t> v_cursor{0};
    auto eval_worker = [&]() {
        while (true) {
            const uint32_t start = v_cursor.fetch_add(2048);
            if (start >= nv) break;
            const uint32_t end = std::min(nv, start + 2048);
            for (uint32_t i = start; i < end; ++i) {
                auto s = sample_surface(gpts[i].x, gpts[i].z);
                if (s.coast_dist_m < 0.0) s.coast_dist_m = 0.0;
                s.land = true;
                vsamples[i] = s;
                base.xyz[size_t(i) * 3 + 0] = gpts[i].x;
                base.xyz[size_t(i) * 3 + 1] = s.ground_y;
                base.xyz[size_t(i) * 3 + 2] = gpts[i].z;
                base.soil_wt_f32[size_t(i) * 2 + 0] = float(s.soil_m);
                base.soil_wt_f32[size_t(i) * 2 + 1] = float(std::max(0.0, s.ground_y - s.water_table_y));
                base.normals_f32[size_t(i) * 3 + 0] = float(s.nx);
                base.normals_f32[size_t(i) * 3 + 1] = float(s.ny);
                base.normals_f32[size_t(i) * 3 + 2] = float(s.nz);
                const bool ephem_r = (s.reach_id >= 0 && size_t(s.reach_id) < reaches.size() && reaches[s.reach_id].is_ephemeral);
                const double disp_chan_w = ephem_r ? std::min(s.chan_valley_w, 0.46) : s.chan_valley_w;
                const float talus_norm = float(std::clamp(s.talus_m / 0.28, 0.0, 2.0));
                const float coast_rim_w = float(1.0 - smoothstep3((s.coast_dist_m - 26.0) / 26.0));
                const float ridge_prom_w = float(std::max(smoothstep3((s.ridge_convex_m - 1.2) / 2.6),
                                                          smoothstep3((s.macro_slope_deg - 6.8) / 3.6)));
                base.vertex_blend_f32[size_t(i) * 4 + 0] = float(s.macro_slope_deg);
                base.vertex_blend_f32[size_t(i) * 4 + 1] = (s.coast_dist_m < 65.0) ? coast_rim_w : -ridge_prom_w;
                base.vertex_blend_f32[size_t(i) * 4 + 2] = float(disp_chan_w);
                base.vertex_blend_f32[size_t(i) * 4 + 3] = (s.lake_basin_w > 0.05) ? float(s.lake_basin_w) : -talus_norm;
                base.vertex_hydro[i] = {
                    s.reach_id, s.lake_id,
                    float(s.reach_s_m), float(s.reach_n_m),
                    float(s.alluvium_m), float(s.slope_deg), float(s.coast_dist_m), s.zone
                };
                if (ephem_r && vsamples[i].zone == 1) {
                    vsamples[i].zone = 2;
                    vsamples[i].chan_valley_w = disp_chan_w;
                }
            }
        }
    };
    pool.clear();
    for (int w = 0; w < n_workers; ++w) pool.emplace_back(eval_worker);
    for (auto& th : pool) th.join();

    // 包围盒与中心原点
    std::array<double, 3> low = {1e18, 1e18, 1e18}, high = {-1e18, -1e18, -1e18};
    double min_bot_y = 1e18;
    for (uint32_t i = 0; i < nv; ++i) {
        for (int a = 0; a < 3; ++a) {
            low[a] = std::min(low[a], base.xyz[size_t(i) * 3 + a]);
            high[a] = std::max(high[a], base.xyz[size_t(i) * 3 + a]);
        }
        min_bot_y = std::min(min_bot_y, vsamples[i].bottom_y);
    }
    base.surface_low = low;
    base.surface_high = high;
    base.full_low = {low[0], std::min(low[1], min_bot_y), low[2]};
    base.full_high = high;
    base.origin = {0.5 * (low[0] + high[0]), 0.5 * (low[1] + high[1]), 0.5 * (low[2] + high[2])};

    base.rel_xyz_f32.resize(size_t(nv) * 3);
    for (uint32_t i = 0; i < nv; ++i) {
        base.rel_xyz_f32[size_t(i) * 3 + 0] = float(base.xyz[size_t(i) * 3 + 0] - base.origin[0]);
        base.rel_xyz_f32[size_t(i) * 3 + 1] = float(base.xyz[size_t(i) * 3 + 1] - base.origin[1]);
        base.rel_xyz_f32[size_t(i) * 3 + 2] = float(base.xyz[size_t(i) * 3 + 2] - base.origin[2]);
    }

    // 5. 全岛 60m 六角汇流划分真实流域（补齐湖口下游连接并按真实支流拓扑计算精确 Strahler 河序！）
    const int n_reaches = int(reaches.size());
    std::vector<int> eff_down(n_reaches, -1);
    for (int r = 0; r < n_reaches; ++r) {
        eff_down[r] = reaches[r].down_reach;
        if (eff_down[r] < 0 && reaches[r].into_lake >= 0) {
            const int lid = reaches[r].into_lake;
            if (lakes[lid].out_reach >= 0) {
                eff_down[r] = lakes[lid].out_reach;
            } else {
                // 查找在湖溢口下游 260m 内承接出流的河段
                double best_d = 260.0;
                for (int r2 = 0; r2 < n_reaches; ++r2) {
                    if (r2 == r || reaches[r2].stations.empty()) continue;
                    const auto& s0 = reaches[r2].stations.front();
                    const double d = std::hypot(s0.x - lakes[lid].outlet_x, s0.z - lakes[lid].outlet_z);
                    if (d < best_d && s0.z_thalweg <= lakes[lid].spill_m + 3.5) {
                        best_d = d;
                        eff_down[r] = r2;
                    }
                }
            }
        }
    }

    std::vector<int> tree_parent(n_reaches);
    std::iota(tree_parent.begin(), tree_parent.end(), 0);
    auto uf_find = [&](int x) {
        while (tree_parent[x] != x) { tree_parent[x] = tree_parent[tree_parent[x]]; x = tree_parent[x]; }
        return x;
    };
    auto uf_union = [&](int a, int b) {
        if (a < 0 || b < 0) return;
        a = uf_find(a); b = uf_find(b);
        if (a != b) tree_parent[b] = a;
    };
    for (int r = 0; r < n_reaches; ++r) {
        if (eff_down[r] >= 0) uf_union(r, eff_down[r]);
        if (reaches[r].from_lake >= 0 && lakes[reaches[r].from_lake].out_reach >= 0) {
            uf_union(r, lakes[reaches[r].from_lake].out_reach);
        }
        if (reaches[r].into_cavity >= 0) {
            for (int r2 = 0; r2 < n_reaches; ++r2) {
                if (reaches[r2].from_cavity == reaches[r].into_cavity) uf_union(r, r2);
            }
        }
    }

    std::unordered_map<int, int> root_to_tree;
    int n_trees = 0;
    std::vector<int> reach_tree(n_reaches, -1);
    for (int r = 0; r < n_reaches; ++r) {
        const int root = uf_find(r);
        auto it = root_to_tree.find(root);
        if (it == root_to_tree.end()) {
            root_to_tree[root] = n_trees;
            reach_tree[r] = n_trees++;
        } else {
            reach_tree[r] = it->second;
        }
    }

    struct TreeStats {
        int max_order = 0;
        int headwaters = 0;
        double longest_m = 0.0;
        double outlet_x = 0.0, outlet_z = 0.0, outlet_y = 1e18;
    };
    std::vector<TreeStats> tstats(n_trees);
    std::vector<int> in_deg(n_reaches, 0);
    for (int r = 0; r < n_reaches; ++r) {
        if (eff_down[r] >= 0 && eff_down[r] != r) in_deg[eff_down[r]]++;
    }

    // 按真实支流汇合拓扑迭代计算精确 Strahler 河序（两支同级交汇升一级）
    std::vector<int> true_strahler(n_reaches, 1);
    for (int r = 0; r < n_reaches; ++r) {
        // 源头若已汇集 >=0.75 km²（相当两条 0.3km² 源头溪沟交汇），起始记为 2 级
        if (!reaches[r].stations.empty() && reaches[r].stations.front().area_km2 >= 0.75) true_strahler[r] = 2;
    }
    for (int pass = 0; pass < n_reaches; ++pass) {
        std::vector<int> max_in(n_reaches, 0), cnt_max(n_reaches, 0);
        for (int r = 0; r < n_reaches; ++r) {
            const int dn = eff_down[r];
            if (dn < 0 || dn == r) continue;
            const int ord = true_strahler[r];
            if (ord > max_in[dn]) { max_in[dn] = ord; cnt_max[dn] = 1; }
            else if (ord == max_in[dn]) { cnt_max[dn]++; }
        }
        bool changed = false;
        for (int r = 0; r < n_reaches; ++r) {
            if (max_in[r] == 0) continue;
            const int cand = max_in[r] + (cnt_max[r] >= 2 ? 1 : 0);
            if (cand > true_strahler[r]) { true_strahler[r] = cand; changed = true; }
        }
        if (!changed) break;
    }

    std::vector<double> dist_to_mouth(n_reaches, 0.0);
    for (int pass = 0; pass < n_reaches; ++pass) {
        bool changed = false;
        for (int r = 0; r < n_reaches; ++r) {
            const int dn = eff_down[r];
            const double cand = reaches[r].length_m + ((dn >= 0 && dn != r) ? dist_to_mouth[dn] : 0.0);
            if (cand > dist_to_mouth[r] + 1e-3) { dist_to_mouth[r] = cand; changed = true; }
        }
        if (!changed) break;
    }
    for (int r = 0; r < n_reaches; ++r) {
        const int tid = reach_tree[r];
        auto& ts = tstats[tid];
        ts.max_order = std::max({ts.max_order, true_strahler[r], reaches[r].order});
        if (in_deg[r] == 0) ts.headwaters++;
        ts.longest_m = std::max(ts.longest_m, dist_to_mouth[r]);
        if (!reaches[r].stations.empty()) {
            const auto& last = reaches[r].stations.back();
            if (eff_down[r] < 0 && last.z_thalweg < ts.outlet_y) {
                ts.outlet_y = last.z_thalweg;
                ts.outlet_x = last.x;
                ts.outlet_z = last.z;
            }
        }
    }
    for (int r = 0; r < n_reaches; ++r) {
        auto& ts = tstats[reach_tree[r]];
        if (ts.outlet_y > 1e17 && !reaches[r].stations.empty()) {
            const auto& last = reaches[r].stations.back();
            if (last.z_thalweg < ts.outlet_y) {
                ts.outlet_y = last.z_thalweg;
                ts.outlet_x = last.x;
                ts.outlet_z = last.z;
            }
        }
    }

    // 60m 六角格 Priority-Flood 将全岛每一寸山坡精确归入所属流域或无河海岸坡面
    const double hdx = 60.0, hdz = 60.0 * 0.8660254037844386;
    const int hcols = std::max(4, int(std::ceil((domain_e - domain_w) / hdx)));
    const int hrows = std::max(4, int(std::ceil((domain_s - domain_n) / hdz)));
    const size_t htot = size_t(hrows) * size_t(hcols);
    std::vector<double> hx(htot), hz(htot), hh(htot, 1e9);
    std::vector<uint8_t> hland(htot, 0), hrim(htot, 0);
    for (int r = 0; r < hrows; ++r) {
        for (int c = 0; c < hcols; ++c) {
            const size_t k = size_t(r) * hcols + c;
            const double x = domain_w + (c + 0.5 * (r & 1)) * hdx;
            const double z = domain_n + r * hdz;
            hx[k] = x; hz[k] = z;
            if (eval_coast_fast(*this, x, z) >= 0.0) {
                hland[k] = 1;
                hh[k] = sample_surface(x, z).ground_y;
            }
        }
    }
    auto hex_nb = [&](int r, int c, int out_n[6]) -> int {
        const int odd = r & 1;
        const int dr[6] = {0, 0, -1, -1, 1, 1};
        const int dc[6] = {-1, 1, odd - 1, odd, odd - 1, odd};
        int cnt = 0;
        for (int i = 0; i < 6; ++i) {
            const int nr = r + dr[i], nc = c + dc[i];
            if (nr >= 0 && nr < hrows && nc >= 0 && nc < hcols) out_n[cnt++] = nr * hcols + nc;
        }
        return cnt;
    };

    using PQ = std::pair<double, int32_t>;
    std::priority_queue<PQ, std::vector<PQ>, std::greater<PQ>> pq;
    std::vector<uint8_t> hclosed(htot, 0);
    std::vector<int32_t> hparent(htot, -1), horder;
    horder.reserve(htot);
    int nbs[6];
    for (int r = 0; r < hrows; ++r) {
        for (int c = 0; c < hcols; ++c) {
            const int32_t k = r * hcols + c;
            if (!hland[k]) continue;
            const int d = hex_nb(r, c, nbs);
            bool rim = (d < 6);
            for (int i = 0; i < d && !rim; ++i) if (!hland[nbs[i]]) rim = true;
            if (rim) {
                hrim[k] = 1;
                hclosed[k] = 1;
                pq.push({hh[k], k});
            }
        }
    }

    // 河道深泓所在的六角格直接绑定对应河网树编号
    std::vector<int32_t> hex_cat(htot, -1);
    for (int r = 0; r < n_reaches; ++r) {
        const int tid = reach_tree[r];
        for (const auto& st : reaches[r].stations) {
            const int hr = std::clamp(int(std::llround((st.z - domain_n) / hdz)), 0, hrows - 1);
            const int hc = std::clamp(int(std::llround((st.x - domain_w) / hdx - 0.5 * (hr & 1))), 0, hcols - 1);
            const size_t hk = size_t(hr) * hcols + hc;
            if (hland[hk]) hex_cat[hk] = tid;
        }
    }

    std::vector<double> hfill = hh;
    while (!pq.empty()) {
        const auto [elev, k] = pq.top();
        pq.pop();
        horder.push_back(k);
        const int r = k / hcols, c = k % hcols;
        const int d = hex_nb(r, c, nbs);
        for (int i = 0; i < d; ++i) {
            const int32_t j = nbs[i];
            if (!hland[j] || hclosed[j]) continue;
            hclosed[j] = 1;
            hparent[j] = k;
            hfill[j] = std::max(hh[j], elev + 1e-4);
            pq.push({hfill[j], j});
        }
    }

    // 无河海岸坡面按 ~600m 海岸扇区归并为“其他”集水坡面单元
    std::unordered_map<uint64_t, int32_t> rim_sector_cat;
    int total_cats = n_trees;
    std::vector<std::array<double, 2>> extra_outlets;
    for (int32_t k : horder) {
        if (hex_cat[k] >= 0) continue;
        int best_j = hparent[k];
        const int r = k / hcols, c = k % hcols;
        const int d = hex_nb(r, c, nbs);
        double best_slope = 0.0;
        for (int i = 0; i < d; ++i) {
            const int32_t j = nbs[i];
            if (!hland[j]) continue;
            const double sl = (hfill[k] - hfill[j]) / std::max(1.0, std::hypot(hx[k] - hx[j], hz[k] - hz[j]));
            if (sl > best_slope && hex_cat[j] >= 0) {
                best_slope = sl;
                best_j = j;
            }
        }
        if (best_j >= 0 && hex_cat[best_j] >= 0) {
            hex_cat[k] = hex_cat[best_j];
        } else {
            const uint64_t skey = (uint64_t(uint32_t(int(std::floor(hx[k] / 600.0)))) << 32) |
                                  uint64_t(uint32_t(int(std::floor(hz[k] / 600.0))));
            auto it = rim_sector_cat.find(skey);
            if (it == rim_sector_cat.end()) {
                rim_sector_cat[skey] = total_cats;
                extra_outlets.push_back({hx[k], hz[k]});
                hex_cat[k] = total_cats++;
            } else {
                hex_cat[k] = it->second;
            }
        }
    }

    if (total_cats == 0) {
        total_cats = 1;
        extra_outlets.push_back({base.origin[0], base.origin[2]});
    }

    // 将每个网格顶点映射到其所属流域（1..total_cats）
    base.vertex_catchment.resize(nv, 1);
    for (uint32_t i = 0; i < nv; ++i) {
        const auto& s = vsamples[i];
        int cid = -1;
        if (s.reach_id >= 0 && s.reach_id < n_reaches) {
            cid = reach_tree[s.reach_id];
        } else {
            const double vx = base.xyz[size_t(i) * 3 + 0], vz = base.xyz[size_t(i) * 3 + 2];
            const int hr0 = std::clamp(int(std::llround((vz - domain_n) / hdz)), 0, hrows - 1);
            const int hc0 = std::clamp(int(std::llround((vx - domain_w) / hdx - 0.5 * (hr0 & 1))), 0, hcols - 1);
            double best_d2 = 1e18;
            for (int dr = -2; dr <= 2; ++dr) {
                const int rr = hr0 + dr;
                if (rr < 0 || rr >= hrows) continue;
                for (int dc = -2; dc <= 2; ++dc) {
                    const int cc = hc0 + dc;
                    if (cc < 0 || cc >= hcols) continue;
                    const size_t hk = size_t(rr) * hcols + cc;
                    if (hex_cat[hk] < 0) continue;
                    const double d2 = (hx[hk] - vx) * (hx[hk] - vx) + (hz[hk] - vz) * (hz[hk] - vz);
                    if (d2 < best_d2) { best_d2 = d2; cid = hex_cat[hk]; }
                }
            }
        }
        base.vertex_catchment[i] = uint32_t(std::clamp(cid, 0, total_cats - 1) + 1);
    }

    // 6. 按 16×16 地理瓦片重排三角形（与 water_view.py 严格同构），同时统计地貌九分类面积、流域面积与外海岸边
    const double chunk_step = std::max({high[0] - low[0], high[2] - low[2], 1.0}) / 16.0;
    std::vector<uint8_t> tri_tile(nt);
    std::array<uint32_t, 256> tile_counts{};
    for (uint32_t t = 0; t < nt; ++t) {
        const uint32_t v0 = gtris[t][0];
        const int tx = std::clamp(int((base.xyz[size_t(v0) * 3 + 0] - low[0]) / chunk_step), 0, 15);
        const int tz = std::clamp(int((base.xyz[size_t(v0) * 3 + 2] - low[2]) / chunk_step), 0, 15);
        const uint8_t key = uint8_t(tz * 16 + tx);
        tri_tile[t] = key;
        tile_counts[key]++;
    }
    base.chunk_tri_offsets[0] = 0;
    for (int k = 0; k < 256; ++k) base.chunk_tri_offsets[k + 1] = base.chunk_tri_offsets[k] + tile_counts[k];

    std::array<uint32_t, 256> write_cur{};
    for (int k = 0; k < 256; ++k) {
        write_cur[k] = base.chunk_tri_offsets[k];
        base.chunk_min[k] = {1e18, 1e18, 1e18};
        base.chunk_max[k] = {-1e18, -1e18, -1e18};
    }

    base.triangles.resize(size_t(nt) * 3);
    base.tri_landform.resize(nt);
    base.tri_hard_face.resize(nt);
    std::vector<double> cat_area_m2(total_cats, 0.0);
    double total_island_area_m2 = 0.0;

    std::unordered_map<EKey, std::pair<int, std::pair<uint32_t, uint32_t>>, EKeyHash> edge_usage;
    edge_usage.reserve(size_t(nt) * 2);

    struct HotspotCand {
        uint8_t lf;
        double score;
        double x, y, z;
    };
    std::vector<HotspotCand> hot_cands;
    hot_cands.reserve(4096);

    for (uint32_t t = 0; t < nt; ++t) {
        uint32_t a = gtris[t][0], b = gtris[t][1], c = gtris[t][2];
        const double ax = base.xyz[size_t(a) * 3], ay = base.xyz[size_t(a) * 3 + 1], az = base.xyz[size_t(a) * 3 + 2];
        double bx = base.xyz[size_t(b) * 3], by = base.xyz[size_t(b) * 3 + 1], bz = base.xyz[size_t(b) * 3 + 2];
        double cx = base.xyz[size_t(c) * 3], cy = base.xyz[size_t(c) * 3 + 1], cz = base.xyz[size_t(c) * 3 + 2];

        double ux = bx - ax, uy = by - ay, uz = bz - az;
        double vx = cx - ax, vy = cy - ay, vz = cz - az;
        double fnx = uy * vz - uz * vy;
        double fny = uz * vx - ux * vz;
        double fnz = ux * vy - uy * vx;
        if (fny < 0.0) {
            std::swap(b, c);
            std::swap(bx, cx); std::swap(by, cy); std::swap(bz, cz);
            fnx = -fnx; fny = -fny; fnz = -fnz;
        }
        const double area_horiz = 0.5 * std::abs(fny);
        const double flen = std::hypot(fnx, std::hypot(fny, fnz));
        const double ny_unit = flen > 1e-12 ? (fny / flen) : 1.0;
        const double face_slope_deg = std::acos(std::clamp(ny_unit, 0.0, 1.0)) * 180.0 / kPi;

        const auto& sa = vsamples[a];
        const auto& sb = vsamples[b];
        const auto& sc = vsamples[c];
        const double mean_soil = (sa.soil_m + sb.soil_m + sc.soil_m) / 3.0;
        const int hard_cnt = int(gpts[a].hard) + int(gpts[b].hard) + int(gpts[c].hard);
        const bool is_hard_cliff = (face_slope_deg >= 26.5) &&
                                   ((mean_soil < 0.16) || (hard_cnt >= 2 && mean_soil < 0.22));

        uint8_t lf = classify_vertex_landform(sa, gpts[a].hard != 0);
        const int ch_corners = int(sa.zone == 1) + int(sb.zone == 1) + int(sc.zone == 1);
        const int lk_corners = int(sa.zone == 3) + int(sb.zone == 3) + int(sc.zone == 3);
        if (ch_corners >= 2) lf = LF_CHANNEL_BED;
        else if (lk_corners >= 2) lf = LF_LAKE_BASIN;
        else if (is_hard_cliff) lf = LF_BARE_CLIFF;
        else if (std::min({sa.coast_dist_m, sb.coast_dist_m, sc.coast_dist_m}) < 38.0) lf = LF_COASTAL_RIM;
        else if (ch_corners == 1 || sa.zone == 2 || sb.zone == 2 || sc.zone == 2) lf = LF_ALLUVIAL_VALLEY;

        const uint8_t key = tri_tile[t];
        const uint32_t dst = write_cur[key]++;
        base.triangles[size_t(dst) * 3 + 0] = a;
        base.triangles[size_t(dst) * 3 + 1] = b;
        base.triangles[size_t(dst) * 3 + 2] = c;
        base.tri_landform[dst] = lf;
        base.tri_hard_face[dst] = is_hard_cliff ? 1 : 0;

        for (uint32_t vid : {a, b, c}) {
            for (int axis = 0; axis < 3; ++axis) {
                const double coord = base.xyz[size_t(vid) * 3 + axis];
                base.chunk_min[key][axis] = std::min(base.chunk_min[key][axis], coord);
                base.chunk_max[key][axis] = std::max(base.chunk_max[key][axis], coord);
            }
            cat_area_m2[base.vertex_catchment[vid] - 1] += area_horiz / 3.0;
        }
        total_island_area_m2 += area_horiz;
        base.landform_area_m2[lf] += area_horiz;
        base.landform_tri_count[lf]++;
        base.surface_mat_area_m2[std::min<uint8_t>(sa.surface_mat, SUB_MAT_COUNT - 1)] += area_horiz;
        base.bedrock_mat_area_m2[lith_to_submat(sa.bedrock_lith)] += area_horiz;
        if (is_hard_cliff) {
            base.hard_cliff_tri_count++;
            base.hard_cliff_area_m2 += area_horiz;
            gpts[a].hard = gpts[b].hard = gpts[c].hard = 1;
        }

        // 记录高显著度典型地貌点候选
        if ((dst & 7u) == 0u && area_horiz > 8.0) {
            double score = 0.0;
            if (lf == LF_BARE_CLIFF) score = face_slope_deg * (1.0 + 0.01 * ((ay + by + cy) / 3.0 - rim_m));
            else if (lf == LF_ROCK_RIDGE) score = (ay + by + cy) / 3.0 - rim_m;
            else if (lf == LF_TALUS_SLOPE) score = (sa.talus_m + sb.talus_m + sc.talus_m) * face_slope_deg;
            else if (lf == LF_ALLUVIAL_VALLEY) score = (sa.alluvium_m + sb.alluvium_m + sc.alluvium_m) * 20.0;
            else if (lf == LF_CHANNEL_BED && sa.reach_id >= 0) score = reaches[sa.reach_id].stations.front().w_bf_m + (sa.soil_m * 2.0);
            else if (lf == LF_LAKE_BASIN && sa.lake_id >= 0) score = lakes[sa.lake_id].max_area_m2 * 1e-4;
            else if (lf == LF_GENTLE_PLATEAU && sa.coast_dist_m > 600.0) score = 20.0 - face_slope_deg;
            else if (lf == LF_COASTAL_RIM) score = std::max(0.,38.-sa.coast_dist_m)+face_slope_deg;
            else if (lf == LF_REGOLITH_SLOPE) score = mean_soil*face_slope_deg;
            if (score > 12.0) {
                hot_cands.push_back({lf, score, (ax + bx + cx) / 3.0, (ay + by + cy) / 3.0, (az + bz + cz) / 3.0});
            }
        }

        const uint32_t vs[3] = {a, b, c};
        for (int s = 0; s < 3; ++s) {
            const uint32_t u = vs[s], v = vs[(s + 1) % 3];
            const EKey ek = uedge(int32_t(u), int32_t(v));
            auto it = edge_usage.find(ek);
            if (it == edge_usage.end()) edge_usage.emplace(ek, std::make_pair(1, std::make_pair(u, v)));
            else it->second.first++;
        }
    }

    // 整理并重排流域编号：有调查河网的流域按面积从大到小排在最前，稳定分配 channel_rank
    struct CatOrder {
        int old_idx;
        bool has_tree;
        double area;
    };
    std::vector<CatOrder> corder(total_cats);
    for (int i = 0; i < total_cats; ++i) {
        corder[i] = {i, i < n_trees && tstats[i].longest_m > 50.0, cat_area_m2[i]};
    }
    std::sort(corder.begin(), corder.end(), [](const CatOrder& a, const CatOrder& b) {
        if (a.has_tree != b.has_tree) return a.has_tree > b.has_tree;
        return a.area > b.area;
    });

    std::vector<uint32_t> old_to_new_cat(total_cats);
    base.catchments.resize(total_cats);
    const double major_area_thresh = std::max(4.5e6, 0.018 * total_island_area_m2);
    int cur_rank = 0;
    for (int ni = 0; ni < total_cats; ++ni) {
        const int oi = corder[ni].old_idx;
        old_to_new_cat[oi] = uint32_t(ni + 1);
        BodyCatchmentInfo info;
        info.id = uint32_t(ni + 1);
        info.area_m2 = cat_area_m2[oi];
        if (corder[ni].has_tree) {
            info.tree_id = oi;
            info.channel_rank = ++cur_rank;
            info.stream_order = tstats[oi].max_order;
            info.headwaters = tstats[oi].headwaters;
            info.longest_channel_m = tstats[oi].longest_m;
            info.major_scale = (info.stream_order >= 3 && info.area_m2 >= major_area_thresh);
        }
        base.catchments[ni] = info;
    }

    for (uint32_t i = 0; i < nv; ++i) {
        base.vertex_catchment[i] = old_to_new_cat[base.vertex_catchment[i] - 1];
    }

    // 为每个流域定位精确网格出口顶点 outlet_node
    std::vector<double> best_out_score(total_cats, 1e18);
    for (uint32_t i = 0; i < nv; ++i) {
        const uint32_t cid = base.vertex_catchment[i] - 1;
        const auto& info = base.catchments[cid];
        double sc = base.xyz[size_t(i) * 3 + 1];
        if (info.tree_id >= 0) {
            const auto& ts = tstats[info.tree_id];
            sc = std::hypot(base.xyz[size_t(i) * 3] - ts.outlet_x, base.xyz[size_t(i) * 3 + 2] - ts.outlet_z);
        }
        if (sc < best_out_score[cid]) {
            best_out_score[cid] = sc;
            base.catchments[cid].outlet_node = i;
        }
    }

    // 填充每个顶点的打包分类元数据 vertex_meta
    base.vertex_meta.resize(nv);
    for (uint32_t i = 0; i < nv; ++i) {
        const auto& s = vsamples[i];
        const uint8_t lf = classify_vertex_landform(s, gpts[i].hard != 0);
        const uint8_t smat = std::clamp<uint8_t>(s.surface_mat, 1, 9);
        const uint8_t bmat = lith_to_submat(s.bedrock_lith);
        const uint32_t hflag = gpts[i].hard ? 1u : 0u;
        const uint32_t cat = std::min<uint32_t>(base.vertex_catchment[i], 4095u);
        base.vertex_meta[i] = uint32_t(lf & 0x0Fu) |
                              (uint32_t(smat & 0x0Fu) << 4) |
                              (uint32_t(bmat & 0x0Fu) << 8) |
                              (hflag << 12) |
                              (cat << 13);
    }

    // 筛选空间分散的代表性地貌热点（加上深水河段与非凸湖盆精确热点）
    std::sort(hot_cands.begin(), hot_cands.end(), [](const HotspotCand& a, const HotspotCand& b) {
        return a.score > b.score;
    });
    std::array<int, LF_CLASS_COUNT> lf_picked{};
    auto near_lake_mouth = [&](double x, double z) {
        for (const auto& reach : reaches) {
            if (reach.into_lake < 0 || reach.stations.empty()) continue;
            const auto& tip = reach.stations.back();
            if (std::hypot(x - tip.x, z - tip.z) < 80.0) return true;
        }
        for (const auto& lk : lakes) {
            if (lk.out_reach >= 0 && std::hypot(x - lk.outlet_x, z - lk.outlet_z) < 80.0) return true;
        }
        return false;
    };
    for (const auto& r : reaches) {
        if (!r.is_main_stem || r.stations.empty()) continue;
        const RiverStation* best = nullptr;
        for (const auto& st : r.stations) {
            if ((!best || st.d_max_m > best->d_max_m) && !near_lake_mouth(st.x, st.z)) best = &st;
        }
        if (!best) continue;
        const auto& st = *best;
        base.hotspots.push_back({LF_CHANNEL_BED, st.x, st.z_thalweg, st.z, 260.0, st.d_max_m});
        if (++lf_picked[LF_CHANNEL_BED] >= 4) break;
    }
    for (const auto& lk : lakes) {
        if (lk.max_area_m2 < 25000.0) continue;
        base.hotspots.push_back({LF_LAKE_BASIN, lk.cx, lk.spill_m, lk.cz,
                                 std::clamp(std::sqrt(lk.max_area_m2) * 2.4, 320.0, 1400.0), lk.max_area_m2});
        if (++lf_picked[LF_LAKE_BASIN] >= 4) break;
    }
    for (const auto& hc : hot_cands) {
        if (lf_picked[hc.lf] >= 4) continue;
        if (hc.lf == LF_CHANNEL_BED && near_lake_mouth(hc.x, hc.z)) continue;
        bool too_close = false;
        for (const auto& ex : base.hotspots) {
            if (ex.landform == hc.lf && std::hypot(ex.x - hc.x, ex.z - hc.z) < 1300.0) {
                too_close = true;
                break;
            }
        }
        if (too_close) continue;
        base.hotspots.push_back({hc.lf, hc.x, hc.y, hc.z, hc.lf == LF_GENTLE_PLATEAU ? 950.0 : 380.0, hc.score});
        lf_picked[hc.lf]++;
    }

    // 7. 提取闭合外海岸边 coast_edges（所有单侧陆地三角形的边界边），并无缝缝合空岛临空崖壁 + 倒锥浮石底壳！
    base.coast_edges.reserve(edge_usage.size() / 16);
    for (const auto& kv : edge_usage) {
        if (kv.second.first != 1) continue;
        const uint32_t u = kv.second.second.first, v = kv.second.second.second;
        // 仅纳入真正位于外海岸附近的单侧边
        if (std::min(vsamples[u].coast_dist_m, vsamples[v].coast_dist_m) < 48.0) {
            base.coast_edges.push_back(u);
            base.coast_edges.push_back(v);
        }
    }
    base.channel_edges = std::move(raw_chan_edges);
    base.channel_edge_reach = std::move(raw_chan_reach);
    base.channel_edge_station = std::move(raw_chan_station);

    // 7A. 构建空岛三维临空断崖壁裙边 + 倒锥浮石底壳闭合网格
    {
        std::unordered_map<uint32_t, std::array<uint32_t, 3>> rim_rings; // surface_vid -> [band0, band1, band2]
        rim_rings.reserve(base.coast_edges.size());
        auto push_bot_v = [&](double wx, double wy, double wz, double nx, double ny, double nz, uint8_t mat) -> uint32_t {
            const uint32_t id = uint32_t(base.bottom_mat_u8.size());
            base.bottom_rel_xyz_f32.push_back(float(wx - base.origin[0]));
            base.bottom_rel_xyz_f32.push_back(float(wy - base.origin[1]));
            base.bottom_rel_xyz_f32.push_back(float(wz - base.origin[2]));
            const double nl = std::max(1e-6, std::hypot(nx, std::hypot(ny, nz)));
            base.bottom_normals_f32.push_back(float(nx / nl));
            base.bottom_normals_f32.push_back(float(ny / nl));
            base.bottom_normals_f32.push_back(float(nz / nl));
            base.bottom_mat_u8.push_back(mat);
            return id;
        };

        // 底壳沿地表三角形的同一组水平坐标反向铺面。顶点 i 的下方就是底点 i，
        // 不再独立提取第二道海岸或向岛内平移岸线。按面积累加底面法线。
        base.bottom_rel_xyz_f32.reserve((nv+base.coast_edges.size())*3);
        base.bottom_normals_f32.reserve((nv+base.coast_edges.size())*3);
        base.bottom_tris.reserve(nt*3+base.coast_edges.size()*6);
        for (uint32_t i=0;i<nv;++i) {
            const auto &p=vsamples[i];
            const auto mat=lith_to_submat(lith_at(p.bottom_y+3.,p.strat_top_y,p.skel_top_y,strat));
            push_bot_v(base.xyz[3*i],p.bottom_y,base.xyz[3*i+2],0.,0.,0.,mat);
        }
        for (size_t j=0;j<base.triangles.size();j+=3) {
            const auto a=base.triangles[j],b=base.triangles[j+2],c=base.triangles[j+1];
            base.bottom_tris.insert(base.bottom_tris.end(),{a,b,c});
            const auto &p=base.bottom_rel_xyz_f32;
            const double ux=p[3*b]-p[3*a],uy=p[3*b+1]-p[3*a+1],uz=p[3*b+2]-p[3*a+2];
            const double vx=p[3*c]-p[3*a],vy=p[3*c+1]-p[3*a+1],vz=p[3*c+2]-p[3*a+2];
            for (auto i:{a,b,c}) {
                base.bottom_normals_f32[3*i]+=float(uy*vz-uz*vy);
                base.bottom_normals_f32[3*i+1]+=float(uz*vx-ux*vz);
                base.bottom_normals_f32[3*i+2]+=float(ux*vy-uy*vx);
            }
        }
        for (uint32_t i=0;i<nv;++i) {
            auto *n=base.bottom_normals_f32.data()+3*i;
            const double len=std::hypot(n[0],std::hypot(n[1],n[2]));
            if (len<1.e-9) {n[0]=0.f;n[1]=-1.f;n[2]=0.f;continue;}
            for (int k=0;k<3;++k) n[k]=float(n[k]/len);
        }

        auto get_rim_chain = [&](uint32_t sv) -> std::array<uint32_t, 3> {
            auto it = rim_rings.find(sv);
            if (it != rim_rings.end()) return it->second;
            const double wx = base.xyz[size_t(sv) * 3 + 0];
            const double wy = base.xyz[size_t(sv) * 3 + 1];
            const double wz = base.xyz[size_t(sv) * 3 + 2];
            double cgx = 0.0, cgz = 0.0;
            (void)eval_coast_fast(*this, wx, wz, &cgx, &cgz);
            const double gl = std::hypot(cgx, cgz);
            // 指向岛外的水平单位法线 (-∇coast_dist)
            const double out_nx = gl > 1e-6 ? (-cgx / gl) : 0.0;
            const double out_nz = gl > 1e-6 ? (-cgz / gl) : 1.0;

            const auto& s = vsamples[sv];
            const double wall_drop = std::max(28.0, cliff_m);
            const double y1 = wy - 0.46 * std::min(wall_drop,wy-s.bottom_y);

            const uint8_t m0 = lith_to_submat(lith_at(wy - 1.0, s.strat_top_y, s.skel_top_y, strat));
            const uint8_t m1 = lith_to_submat(lith_at(y1, s.strat_top_y, s.skel_top_y, strat));


            const uint32_t b0 = push_bot_v(wx, wy, wz, out_nx, 0.12, out_nz, m0);
            const uint32_t b1 = push_bot_v(wx, std::max(s.bottom_y, y1), wz, out_nx, -0.15, out_nz, m1);
            const uint32_t b2 = sv;
            auto *normal=base.bottom_normals_f32.data()+3*b2;
            normal[0]=float(out_nx*.8);normal[1]=-.6f;normal[2]=float(out_nz*.8);
            std::array<uint32_t, 3> arr = {b0, b1, b2};
            rim_rings[sv] = arr;
            return arr;
        };

        for (size_t e = 0; e + 1 < base.coast_edges.size(); e += 2) {
            const auto ru = get_rim_chain(base.coast_edges[e]);
            const auto rv = get_rim_chain(base.coast_edges[e + 1]);
            // 上层临空岩壁带与下层浮石过渡带（双面朝外定向）
            base.bottom_tris.insert(base.bottom_tris.end(), {rv[0], ru[0], ru[1], rv[0], ru[1], rv[1]});
            base.bottom_tris.insert(base.bottom_tris.end(), {rv[1], ru[1], ru[2], rv[1], ru[2], rv[2]});
        }

    }

    // 7B. 构建全部天然三维地下空间实体网格（溶洞廊道 + 地下暗河水面 + 倾斜断层热液矿脉片 + 深部浮石巨洞）
    auto push_cav_v = [&](double wx, double wy, double wz, double nx, double ny, double nz, uint32_t meta) -> uint32_t {
        const uint32_t id = uint32_t(base.cavity_meta_u32.size());
        base.cavity_rel_xyz_f32.push_back(float(wx - base.origin[0]));
        base.cavity_rel_xyz_f32.push_back(float(wy - base.origin[1]));
        base.cavity_rel_xyz_f32.push_back(float(wz - base.origin[2]));
        const double nl = std::max(1e-6, std::hypot(nx, std::hypot(ny, nz)));
        base.cavity_normals_f32.push_back(float(nx / nl));
        base.cavity_normals_f32.push_back(float(ny / nl));
        base.cavity_normals_f32.push_back(float(nz / nl));
        base.cavity_meta_u32.push_back(meta);
        return id;
    };

    for (const auto& cv : cavities) {
        if (cv.nodes.size() < 2) continue;
        SubsurfaceCavitySummary sum;
        sum.id = cv.id;
        sum.kind = cv.kind;
        sum.open_inlet = cv.open_inlet;
        sum.open_outlet = cv.open_outlet;
        sum.flow_mean_m3s = cv.flow_mean_m3s;
        sum.min_y = 1e18; sum.max_y = -1e18;
        sum.inlet = {cv.nodes.front().x, cv.nodes.front().y, cv.nodes.front().z};
        sum.outlet = {cv.nodes.back().x, cv.nodes.back().y, cv.nodes.back().z};

        double burial_acc = 0.0;
        for (size_t i = 0; i < cv.nodes.size(); ++i) {
            const auto& nd = cv.nodes[i];
            sum.max_span_m = std::max(sum.max_span_m, 2.0 * std::max(nd.rx_m, nd.ry_m));
            sum.min_y = std::min(sum.min_y, nd.y - nd.ry_m);
            sum.max_y = std::max(sum.max_y, nd.y + nd.ry_m);
            const auto sf = sample_surface(nd.x, nd.z);
            burial_acc += std::max(0.0, sf.ground_y - nd.y);
            if (i > 0) {
                const auto& pr = cv.nodes[i - 1];
                const double dlen = std::hypot(nd.x - pr.x, std::hypot(nd.y - pr.y, nd.z - pr.z));
                sum.length_m += dlen;
                const double mw = 0.5 * (nd.water_depth_m + pr.water_depth_m);
                if (mw > 0.02) sum.water_volume_m3 += dlen * mw * (nd.rx_m + pr.rx_m) * 0.72;
            }
        }
        sum.mean_burial_m = burial_acc / double(cv.nodes.size());
        const auto& mid_nd = cv.nodes[cv.nodes.size() / 2];
        sum.center = {mid_nd.x, mid_nd.y, mid_nd.z};
        if (subsurface_network) {
            underground::draw_network(*this,cv,base,push_cav_v,sum);
            base.cavity_summaries.push_back(sum);
            continue;
        }
        if (cv.kind==1) {
            sum.max_span_m=0.;
            for (const auto& n : cv.nodes) {
                sum.max_span_m=std::max(sum.max_span_m,2.*n.rx_m);
                sum.vertical_extent_m=std::max(sum.vertical_extent_m,2.*n.ry_m*std::sin(cv.dip_deg*kPi/180.));
            }
        }
        base.cavity_summaries.push_back(sum);

        const uint32_t wall_meta = uint32_t(cv.id & 0xFFFF) | (uint32_t(cv.kind & 0x0F) << 16);
        const uint32_t water_meta = wall_meta | (1u << 20);

        if (cv.kind == 1) {
            // 倾斜构造断层热液矿脉三维岩脉板（双侧带厚度棱柱）
            const double sr = cv.strike_deg * kPi / 180.0;
            const double dr = cv.dip_deg * kPi / 180.0;
            // 断层面倾向法向与沿倾斜上下向量
            const double pnx = -std::sin(sr) * std::sin(dr);
            const double pny = std::cos(dr);
            const double pnz = std::cos(sr) * std::sin(dr);
            const double ux = -std::sin(sr) * (-std::cos(dr));
            const double uy = std::sin(dr);
            const double uz = std::cos(sr) * (-std::cos(dr));

            std::vector<std::array<uint32_t, 4>> rings;
            rings.reserve(cv.nodes.size());
            for (const auto& nd : cv.nodes) {
                const double half_t = std::max(1.2, nd.rx_m);
                const double half_h = std::max(4.0, nd.ry_m);
                const uint32_t v0 = push_cav_v(nd.x + pnx * half_t + ux * half_h, nd.y + pny * half_t + uy * half_h, nd.z + pnz * half_t + uz * half_h, pnx, pny, pnz, wall_meta);
                const uint32_t v1 = push_cav_v(nd.x - pnx * half_t + ux * half_h, nd.y - pny * half_t + uy * half_h, nd.z - pnz * half_t + uz * half_h, -pnx, -pny, -pnz, wall_meta);
                const uint32_t v2 = push_cav_v(nd.x - pnx * half_t - ux * half_h, nd.y - pny * half_t - uy * half_h, nd.z - pnz * half_t - uz * half_h, -pnx, -pny, -pnz, wall_meta);
                const uint32_t v3 = push_cav_v(nd.x + pnx * half_t - ux * half_h, nd.y + pny * half_t - uy * half_h, nd.z + pnz * half_t - uz * half_h, pnx, pny, pnz, wall_meta);
                rings.push_back({v0, v1, v2, v3});
            }
            for (size_t i = 0; i + 1 < rings.size(); ++i) {
                for (int s = 0; s < 4; ++s) {
                    const int sn = (s + 1) % 4;
                    base.cavity_tris.insert(base.cavity_tris.end(), {
                        rings[i][s], rings[i + 1][s], rings[i + 1][sn],
                        rings[i][s], rings[i + 1][sn], rings[i][sn]
                    });
                }
            }
        } else {
            // 12 边形拱顶平底自然溶洞廊道 / 浮石巨洞三维管体 + 洞内地下暗河水面带
            constexpr int kSides = 12;
            std::vector<std::array<uint32_t, kSides>> rings(cv.nodes.size());
            std::vector<std::pair<uint32_t, uint32_t>> stream_ribbon;

            for (size_t i = 0; i < cv.nodes.size(); ++i) {
                const auto& nd = cv.nodes[i];
                const size_t i0 = i > 0 ? (i - 1) : 0;
                const size_t i1 = (i + 1 < cv.nodes.size()) ? (i + 1) : (cv.nodes.size() - 1);
                double tx = cv.nodes[i1].x - cv.nodes[i0].x;
                double tz = cv.nodes[i1].z - cv.nodes[i0].z;
                const double tl = std::hypot(tx, tz);
                if (tl < 1e-4) { tx = 1.0; tz = 0.0; } else { tx /= tl; tz /= tl; }
                const double rx_dir = -tz, rz_dir = tx;
                const double rx = std::max(2.2, nd.rx_m);
                const double ry = std::max(2.0, nd.ry_m);

                for (int s = 0; s < kSides; ++s) {
                    const double ang = (2.0 * kPi * s) / double(kSides);
                    const double ca = std::cos(ang), sa = std::sin(ang);
                    const double rough = 1.0 + 0.12 * std::sin(3.0 * ang + 0.35 * double(i));
                    const double local_y = (sa >= 0.0 ? ry * rough : 0.72 * ry) * sa;
                    const double local_x = rx * rough * ca;
                    rings[i][s] = push_cav_v(nd.x + rx_dir * local_x, nd.y + local_y, nd.z + rz_dir * local_x,
                                             rx_dir * ca, sa, rz_dir * ca, wall_meta);
                }

                if (nd.water_depth_m > 0.03) {
                    const double wy = nd.y - 0.72 * ry + std::min(ry * 1.1, nd.water_depth_m);
                    const double ww = rx * 0.82;
                    const uint32_t wl = push_cav_v(nd.x - rx_dir * ww, wy, nd.z - rz_dir * ww, 0.0, 1.0, 0.0, water_meta);
                    const uint32_t wr = push_cav_v(nd.x + rx_dir * ww, wy, nd.z + rz_dir * ww, 0.0, 1.0, 0.0, water_meta);
                    stream_ribbon.push_back({wl, wr});
                }
            }
            for (size_t i = 0; i + 1 < rings.size(); ++i) {
                for (int s = 0; s < kSides; ++s) {
                    const int sn = (s + 1) % kSides;
                    base.cavity_tris.insert(base.cavity_tris.end(), {
                        rings[i][s], rings[i + 1][s], rings[i + 1][sn],
                        rings[i][s], rings[i + 1][sn], rings[i][sn]
                    });
                }
            }
            // 两端封盖（闭合洞端）
            for (size_t end_i : {size_t(0), rings.size() - 1}) {
                const auto& nd = cv.nodes[end_i];
                const uint32_t center_v = push_cav_v(nd.x, nd.y, nd.z, 0.0, end_i == 0 ? 1.0 : -1.0, 0.0, wall_meta);
                for (int s = 0; s < kSides; ++s) {
                    const int sn = (s + 1) % kSides;
                    if (end_i == 0) base.cavity_tris.insert(base.cavity_tris.end(), {center_v, rings[end_i][sn], rings[end_i][s]});
                    else base.cavity_tris.insert(base.cavity_tris.end(), {center_v, rings[end_i][s], rings[end_i][sn]});
                }
            }
            for (size_t i = 0; i + 1 < stream_ribbon.size(); ++i) {
                base.cavity_tris.insert(base.cavity_tris.end(), {
                    stream_ribbon[i].first, stream_ribbon[i + 1].first, stream_ribbon[i + 1].second,
                    stream_ribbon[i].first, stream_ribbon[i + 1].second, stream_ribbon[i].second
                });
            }
        }
    }

    // 7C. 构建三维连续地下潜水面网格（120m 分辨率）与硬岩折线三维线框
    {
        const double wstep = 120.0;
        const int wcols = std::max(4, int(std::ceil((domain_e - domain_w) / wstep)) + 1);
        const int wrows = std::max(4, int(std::ceil((domain_s - domain_n) / wstep)) + 1);
        std::vector<int32_t> wgrid(size_t(wrows) * size_t(wcols), -1);
        for (int r = 0; r < wrows; ++r) {
            const double wz = domain_n + r * wstep;
            for (int c = 0; c < wcols; ++c) {
                const double wx = domain_w + c * wstep;
                if (eval_coast_fast(*this, wx, wz) < 8.0) continue;
                const auto s = sample_surface(wx, wz);
                const auto sx = sample_surface(wx + 20.0, wz);
                const auto sz = sample_surface(wx, wz + 20.0);
                const double gx = (sx.water_table_y - s.water_table_y) / 20.0;
                const double gz = (sz.water_table_y - s.water_table_y) / 20.0;
                const double nl = std::sqrt(gx * gx + 1.0 + gz * gz);
                const uint32_t id = uint32_t(base.wt_rel_xyz_f32.size() / 3);
                base.wt_rel_xyz_f32.push_back(float(wx - base.origin[0]));
                base.wt_rel_xyz_f32.push_back(float(s.water_table_y - base.origin[1]));
                base.wt_rel_xyz_f32.push_back(float(wz - base.origin[2]));
                base.wt_normals_f32.push_back(float(-gx / nl));
                base.wt_normals_f32.push_back(float(1.0 / nl));
                base.wt_normals_f32.push_back(float(-gz / nl));
                wgrid[size_t(r) * wcols + c] = int32_t(id);
            }
        }
        for (int r = 0; r + 1 < wrows; ++r) {
            for (int c = 0; c + 1 < wcols; ++c) {
                const int32_t a = wgrid[size_t(r) * wcols + c], b = wgrid[size_t(r) * wcols + c + 1];
                const int32_t d = wgrid[size_t(r + 1) * wcols + c], e = wgrid[size_t(r + 1) * wcols + c + 1];
                if (a >= 0 && b >= 0 && d >= 0 && e >= 0) {
                    base.wt_tris.insert(base.wt_tris.end(), {uint32_t(a), uint32_t(d), uint32_t(e), uint32_t(a), uint32_t(e), uint32_t(b)});
                }
            }
        }

        for (const auto& bl : breaklines) {
            for (size_t i = 0; i + 1 < bl.pts.size(); ++i) {
                for (size_t k : {i, i + 1}) {
                    base.breakline_rel_xyz_f32.push_back(float(bl.pts[k][0] - base.origin[0]));
                    base.breakline_rel_xyz_f32.push_back(float(bl.pts[k][1] + 0.35 - base.origin[1]));
                    base.breakline_rel_xyz_f32.push_back(float(bl.pts[k][2] - base.origin[2]));
                }
            }
        }
    }

    // 7D. 构建整岛五层实心三维地质层体（表土层 / 海相灰岩泥灰岩沉积层 / 辉长岩结晶基底 / 深部蛇纹岩层 / 闭孔浮石底壳）
    //     外圈节点吸附至 coast_dist == 0 光滑海岸线并提取有向封口侧壁边，供「整岛三维地层逐层剥离 + 垂直爆炸全貌」60FPS 实时渲染
    {
        const double sstep = 90.0;
        const int scols = std::max(4, int(std::ceil((domain_e - domain_w) / sstep)) + 1);
        const int srows = std::max(4, int(std::ceil((domain_s - domain_n) / sstep)) + 1);
        const size_t stotal = size_t(srows) * size_t(scols);
        std::vector<double> scd(stotal, -1000.0);
        for (int r = 0; r < srows; ++r) {
            const double wz = domain_n + r * sstep;
            for (int c = 0; c < scols; ++c) {
                scd[size_t(r) * scols + c] = eval_coast_fast(*this, domain_w + c * sstep, wz);
            }
        }

        std::vector<int32_t> sgrid(stotal, -1);
        std::vector<std::array<double, 2>> s_world_xz;
        s_world_xz.reserve(stotal / 2);

        for (int r = 0; r < srows; ++r) {
            for (int c = 0; c < scols; ++c) {
                const size_t k = size_t(r) * scols + c;
                const double cd0 = scd[k];
                bool keep = (cd0 >= 0.0);
                if (!keep && cd0 >= -0.62 * sstep) {
                    if ((r > 0 && scd[k - scols] >= 0.0) || (r + 1 < srows && scd[k + scols] >= 0.0) ||
                        (c > 0 && scd[k - 1] >= 0.0) || (c + 1 < scols && scd[k + 1] >= 0.0)) {
                        keep = true;
                    }
                }
                if (!keep) continue;
                double wx = domain_w + c * sstep;
                double wz = domain_n + r * sstep;
                // 将外圈临岸节点沿岸距梯度投影吸附到光滑海岸线 (cd ≈ 0.5m)，消除 90m 阶梯锯齿外缘
                if (cd0 < 8.0) {
                    for (int it = 0; it < 2; ++it) {
                        const double cur_cd = eval_coast_fast(*this, wx, wz);
                        const double gcx = (eval_coast_fast(*this, wx + 4.0, wz) - eval_coast_fast(*this, wx - 4.0, wz)) / 8.0;
                        const double gcz = (eval_coast_fast(*this, wx, wz + 4.0) - eval_coast_fast(*this, wx, wz - 4.0)) / 8.0;
                        const double g2 = gcx * gcx + gcz * gcz;
                        if (g2 > 1e-4) {
                            const double step_lim = std::clamp((0.5 - cur_cd) / std::sqrt(g2), -0.68 * sstep, 0.68 * sstep);
                            wx += step_lim * (gcx / std::sqrt(g2));
                            wz += step_lim * (gcz / std::sqrt(g2));
                        }
                    }
                }
                sgrid[k] = int32_t(s_world_xz.size());
                s_world_xz.push_back({wx, wz});
            }
        }

        const uint32_t ns_v = uint32_t(s_world_xz.size());
        base.strata_vertex_count = ns_v;
        base.strata_xz_f32.resize(size_t(ns_v) * 2);
        base.strata_y_f32.resize(size_t(ns_v) * 6);
        base.strata_aux_f32.resize(size_t(ns_v) * 2);
        base.strata_mat_u32.resize(ns_v);

        const double sc = std::max(1e-6, strat.scale);
        std::atomic<uint32_t> sc_cur{0};
        auto strata_worker = [&]() {
            while (true) {
                const uint32_t i0 = sc_cur.fetch_add(1024);
                if (i0 >= ns_v) break;
                const uint32_t i1 = std::min(ns_v, i0 + 1024);
                for (uint32_t i = i0; i < i1; ++i) {
                    const double wx = s_world_xz[i][0], wz = s_world_xz[i][1];
                    auto s = sample_surface(wx, wz);
                    const double h0 = s.ground_y;
                    const double bot = std::min(h0 - 3.5, s.bottom_y);
                    const double h1 = std::clamp(s.rock_y, bot, h0);
                    const double sed_bot = std::max(s.skel_top_y, s.strat_top_y - strat.t_sed * sc);
                    const double gab_bot = std::max(s.skel_top_y, s.strat_top_y - (strat.t_sed + strat.t_gab) * sc);
                    const double h2 = std::clamp(sed_bot, bot, h1);
                    const double h3 = std::clamp(gab_bot, bot, h2);
                    const double h4 = std::clamp(s.skel_top_y, bot, h3);
                    const double h5 = std::min(h4, bot);

                    base.strata_xz_f32[size_t(i) * 2 + 0] = float(wx - base.origin[0]);
                    base.strata_xz_f32[size_t(i) * 2 + 1] = float(wz - base.origin[2]);
                    base.strata_y_f32[size_t(i) * 6 + 0] = float(h0 - base.origin[1]);
                    base.strata_y_f32[size_t(i) * 6 + 1] = float(h1 - base.origin[1]);
                    base.strata_y_f32[size_t(i) * 6 + 2] = float(h2 - base.origin[1]);
                    base.strata_y_f32[size_t(i) * 6 + 3] = float(h3 - base.origin[1]);
                    base.strata_y_f32[size_t(i) * 6 + 4] = float(h4 - base.origin[1]);
                    base.strata_y_f32[size_t(i) * 6 + 5] = float(h5 - base.origin[1]);
                    base.strata_aux_f32[size_t(i) * 2 + 0] = float(s.strat_top_y - base.origin[1]);
                    base.strata_aux_f32[size_t(i) * 2 + 1] = float(s.water_table_y - base.origin[1]);

                    const uint32_t m_soil = (s.alluvium_m > 0.12) ? SUB_ALLUVIUM : (s.talus_m > 0.14 ? SUB_TALUS : SUB_REGOLITH);
                    const uint8_t li_sed = lith_at(h1 - 0.8, s.strat_top_y, s.skel_top_y, strat);
                    const uint32_t m_sed = (li_sed == LI_MARL) ? SUB_MARL : SUB_LIMESTONE;
                    base.strata_mat_u32[i] = (m_soil & 0xFFu) | ((m_sed & 0xFFu) << 8);
                }
            }
        };
        pool.clear();
        for (int w = 0; w < n_workers; ++w) pool.emplace_back(strata_worker);
        for (auto& th : pool) th.join();

        base.strata_tris.reserve(size_t(ns_v) * 6);
        std::unordered_map<uint64_t, uint8_t> dir_edges;
        dir_edges.reserve(size_t(ns_v) * 6);
        auto add_dir_e = [&](uint32_t u, uint32_t v) {
            dir_edges[(uint64_t(u) << 32) | uint64_t(v)] = 1;
        };

        for (int r = 0; r + 1 < srows; ++r) {
            for (int c = 0; c + 1 < scols; ++c) {
                const int32_t v00 = sgrid[size_t(r) * scols + c];
                const int32_t v10 = sgrid[size_t(r) * scols + c + 1];
                const int32_t v01 = sgrid[size_t(r + 1) * scols + c];
                const int32_t v11 = sgrid[size_t(r + 1) * scols + c + 1];
                auto push_st_tri = [&](uint32_t a, uint32_t b, uint32_t d) {
                    const double ax = base.strata_xz_f32[size_t(a) * 2], az = base.strata_xz_f32[size_t(a) * 2 + 1];
                    const double bx = base.strata_xz_f32[size_t(b) * 2], bz = base.strata_xz_f32[size_t(b) * 2 + 1];
                    const double dx = base.strata_xz_f32[size_t(d) * 2], dz = base.strata_xz_f32[size_t(d) * 2 + 1];
                    // 顶视逆时针 (fny = (dz-az)*(bx-ax) - (bx-ax)... -> orient > 0 保证上法线 +Y)
                    const double fny = (az - bz) * (dx - ax) - (ax - bx) * (dz - az);
                    if (std::abs(fny) < 1.0) return;
                    if (fny < 0.0) std::swap(b, d);
                    base.strata_tris.insert(base.strata_tris.end(), {a, b, d});
                    add_dir_e(a, b); add_dir_e(b, d); add_dir_e(d, a);
                };
                if (v00 >= 0 && v01 >= 0 && v11 >= 0) {
                    push_st_tri(uint32_t(v00), uint32_t(v01), uint32_t(v11));
                    if (v10 >= 0) push_st_tri(uint32_t(v00), uint32_t(v11), uint32_t(v10));
                } else if (v00 >= 0 && v10 >= 0 && v11 >= 0) {
                    push_st_tri(uint32_t(v00), uint32_t(v11), uint32_t(v10));
                    if (v01 >= 0) push_st_tri(uint32_t(v10), uint32_t(v00), uint32_t(v01));
                } else if (v00 >= 0 && v01 >= 0 && v10 >= 0) {
                    push_st_tri(uint32_t(v00), uint32_t(v01), uint32_t(v10));
                } else if (v10 >= 0 && v01 >= 0 && v11 >= 0) {
                    push_st_tri(uint32_t(v10), uint32_t(v01), uint32_t(v11));
                }
            }
        }
        base.strata_tri_count = uint32_t(base.strata_tris.size() / 3);

        // 提取严格无反向配对的有向外边界环边（保证五层实心地层外围断崖 100% 闭合封口）
        for (size_t t = 0; t < base.strata_tris.size(); t += 3) {
            const uint32_t vs[3] = {base.strata_tris[t], base.strata_tris[t + 1], base.strata_tris[t + 2]};
            for (int e = 0; e < 3; ++e) {
                const uint32_t u = vs[e], v = vs[(e + 1) % 3];
                if (dir_edges.find((uint64_t(v) << 32) | uint64_t(u)) == dir_edges.end()) {
                    base.strata_rim_edges.push_back(u);
                    base.strata_rim_edges.push_back(v);
                }
            }
        }
        base.strata_rim_edge_count = uint32_t(base.strata_rim_edges.size() / 2);

        // 积分五层实心地质体全岛总体积（km³）、平均厚度与最大厚度（m）
        double tot_a = 0.0;
        std::array<double, 5> vol_m3{};
        for (size_t t = 0; t < base.strata_tris.size(); t += 3) {
            const uint32_t a = base.strata_tris[t], b = base.strata_tris[t + 1], d = base.strata_tris[t + 2];
            const double ax = base.strata_xz_f32[size_t(a) * 2], az = base.strata_xz_f32[size_t(a) * 2 + 1];
            const double bx = base.strata_xz_f32[size_t(b) * 2], bz = base.strata_xz_f32[size_t(b) * 2 + 1];
            const double dx = base.strata_xz_f32[size_t(d) * 2], dz = base.strata_xz_f32[size_t(d) * 2 + 1];
            const double area = 0.5 * std::abs((bx - ax) * (dz - az) - (bz - az) * (dx - ax));
            tot_a += area;
            for (int L = 0; L < 5; ++L) {
                const double ta = std::max(0.0, double(base.strata_y_f32[size_t(a) * 6 + L] - base.strata_y_f32[size_t(a) * 6 + L + 1]));
                const double tb = std::max(0.0, double(base.strata_y_f32[size_t(b) * 6 + L] - base.strata_y_f32[size_t(b) * 6 + L + 1]));
                const double td = std::max(0.0, double(base.strata_y_f32[size_t(d) * 6 + L] - base.strata_y_f32[size_t(d) * 6 + L + 1]));
                vol_m3[L] += area * (ta + tb + td) / 3.0;
                base.strata_max_thick_m[L] = std::max({base.strata_max_thick_m[L], ta, tb, td});
            }
        }
        for (int L = 0; L < 5; ++L) {
            base.strata_volume_km3[L] = vol_m3[L] * 1e-9;
            base.strata_mean_thick_m[L] = (tot_a > 1.0) ? (vol_m3[L] / tot_a) : 0.0;
        }
    }

    base.build_ms = now_ms_views() - t0_ms;
    return base;
}

WholeWaterFrame3D IslandBody3D::evaluate_water_view_frame(const WholeIslandBase3D& base,
                                                          const WaterMomentState& water,
                                                          double rain_today_mm) const {
    const double t0_ms = now_ms_views();
    WholeWaterFrame3D frame;
    const uint32_t nv = base.vertex_count;
    const uint32_t nt = base.triangle_count;
    if (nv == 0 || nt == 0) return frame;

    // 1. 建立控制体单元索引表（Cell 0: 坡面径流/散水；Cells 1..Ns: 连续河段各断面控制体；Cells Ns+1..Ns+Nl: 湖盆蓄水控制体）
    std::vector<uint32_t> reach_cell_base(reaches.size(), 0);
    uint32_t cursor_cell = 1;
    for (size_t r = 0; r < reaches.size(); ++r) {
        reach_cell_base[r] = cursor_cell;
        cursor_cell += uint32_t(reaches[r].stations.size());
    }
    const uint32_t lake_cell_base = cursor_cell;
    cursor_cell += uint32_t(lakes.size());
    frame.cell_count = cursor_cell;

    struct CellReadingRec {
        double volume_m3 = 0.0;
        double inflow_m3s = 0.0;
        double outflow_m3s = 0.0;
        uint32_t incoming = 0;
    };
    std::vector<CellReadingRec> cells(frame.cell_count);

    std::vector<uint32_t> station_in_cnt(cursor_cell, 0);
    for (size_t r = 0; r < reaches.size(); ++r) {
        const auto& rc = reaches[r];
        const size_t ns = rc.stations.size();
        for (size_t i = 0; i < ns; ++i) {
            const uint32_t cid = reach_cell_base[r] + uint32_t(i);
            const double q = water.reach_flow_m3s[r][i];
            cells[cid].inflow_m3s = (i > 0) ? water.reach_flow_m3s[r][i - 1] : q;
            cells[cid].outflow_m3s = q;
            if (i > 0 && water.reach_flow_m3s[r][i - 1] > 1e-4) station_in_cnt[cid]++;
        }
        if (rc.down_reach >= 0 && rc.down_station >= 0 && !water.reach_flow_m3s[r].empty() && water.reach_flow_m3s[r].back() > 1e-4) {
            const uint32_t dst = reach_cell_base[rc.down_reach] + uint32_t(rc.down_station);
            station_in_cnt[dst]++;
            cells[dst].inflow_m3s = std::max(cells[dst].inflow_m3s, water.reach_flow_m3s[rc.down_reach][rc.down_station]);
        }
        if (rc.into_lake >= 0 && !water.reach_flow_m3s[r].empty() && water.reach_flow_m3s[r].back() > 1e-4) {
            const uint32_t lcid = lake_cell_base + uint32_t(rc.into_lake);
            station_in_cnt[lcid]++;
            cells[lcid].inflow_m3s += water.reach_flow_m3s[r].back();
        }
    }

    // 登记当刻有效蓄水体 bodies.bin（区分 >= 8 公顷的湖盆蓄水与 < 8 公顷的小型洼地蓄水）
    std::vector<int32_t> lake_to_body(lakes.size(), -1);
    std::vector<uint8_t> body_is_large;
    for (size_t l = 0; l < lakes.size(); ++l) {
        const uint32_t lcid = lake_cell_base + uint32_t(l);
        cells[lcid].volume_m3 = water.lake_volume_m3[l];
        cells[lcid].inflow_m3s = std::max(cells[lcid].inflow_m3s, lakes[l].mean_inflow_m3s * water.runoff_factor);
        cells[lcid].outflow_m3s = water.lake_outflow_m3s[l];
        if (cells[lcid].inflow_m3s > 1e-4 && station_in_cnt[lcid] == 0) station_in_cnt[lcid] = 1;

        if (water.lake_volume_m3[l] <= 1.0 || water.lake_area_m2[l] <= 4.0) continue;
        const int32_t bid = int32_t(body_is_large.size());
        lake_to_body[l] = bid;
        const bool is_large = water.lake_area_m2[l] >= kLakeThresholdM2;
        body_is_large.push_back(is_large ? 1 : 0);
        if (is_large) frame.lake_count++;
        else frame.small_basin_count++;
        frame.bodies_f64.insert(frame.bodies_f64.end(), {
            double(lakes[l].id + 1),
            water.lake_area_m2[l],
            water.lake_volume_m3[l],
            lakes[l].spill_m,
            lakes[l].floor_m
        });
    }
    for (uint32_t c = 0; c < frame.cell_count; ++c) cells[c].incoming = station_in_cnt[c];

    // 2. 并行求值全岛全部顶点的当刻连续水位、有符号水深及水体源归属（河段 vs 湖盆 vs 雨天坡面薄流）
    struct VertexWaterEval {
        double stage_m = -1e9;
        double signed_depth_m = -25.0;
        uint8_t kind = 0;          // 0 其他地表水, 1 河道流水, 2 湖盆>=8ha, 3 暴雨山溪, 4 小型洼地蓄水
        int32_t body_id = -1;
        int32_t lake_id = -1;
        uint32_t cell_id = 0;
    };
    std::vector<VertexWaterEval> veval(nv);

    std::atomic<uint32_t> vcur{0};
    const int n_workers = 8;
    auto water_v_worker = [&]() {
        while (true) {
            const uint32_t s0 = vcur.fetch_add(2048);
            if (s0 >= nv) break;
            const uint32_t s1 = std::min(nv, s0 + 2048);
            for (uint32_t i = s0; i < s1; ++i) {
                const double x = base.xyz[size_t(i) * 3 + 0];
                const double y = base.xyz[size_t(i) * 3 + 1];
                const double z = base.xyz[size_t(i) * 3 + 2];
                const auto& vh = base.vertex_hydro[i];
                ContinuousSurfaceSample surf;
                surf.land = true;
                surf.ground_y = y;
                surf.coast_dist_m = vh.coast_dist_m;
                surf.alluvium_m = vh.alluvium_m;
                surf.slope_deg = vh.slope_deg;
                surf.zone = vh.zone;
                surf.reach_id = vh.reach_id;
                surf.reach_s_m = vh.reach_s_m;
                surf.reach_n_m = vh.reach_n_m;
                surf.lake_id = vh.lake_id;

                int32_t wet_lake = -1;
                WaterSection source;
                double current = 1.;
                const auto [stg, sdep] = evaluate_continuous_water(x, z, surf, water, &wet_lake,
                    std::numeric_limits<double>::quiet_NaN(), false, nullptr, &current, &source);
                // 槛前引线与湖面同高，胜出的水柱可能由河段断面提供。整条河有流量
                // 不表示这些静水顶点也是急流。按实际供水断面与湖位确定水系台类别。
                if (wet_lake < 0 && sdep > 0. && source.reach >= 0) {
                    const int lid = reaches[source.reach].from_lake;
                    if (lid >= 0 && size_t(lid) < water.lake_stage_m.size() &&
                        source.along_m <= lakes[lid].outlet_crest_s_m &&
                        std::abs(stg - water.lake_stage_m[lid]) <= .002)
                        wet_lake = lid;
                }
                VertexWaterEval ev;
                ev.stage_m = stg;
                ev.signed_depth_m = sdep;

                // 判定最近的控制水体（湖盆或河段断面）以赋予精确水域类别与水账单元
                if (wet_lake >= 0 && lake_to_body[wet_lake] >= 0) {
                    const int32_t bid = lake_to_body[wet_lake];
                    ev.lake_id = wet_lake;
                    ev.body_id = bid;
                    ev.kind = body_is_large[bid] ? 2 : 4;
                    ev.cell_id = lake_cell_base + uint32_t(wet_lake);
                } else if (surf.reach_id >= 0 && size_t(surf.reach_id) < reaches.size()) {
                    const auto& rc = reaches[surf.reach_id];
                    const auto next = std::lower_bound(rc.stations.begin(), rc.stations.end(), surf.reach_s_m,
                        [](const RiverStation& station, double along) { return station.s_m < along; });
                    size_t best_si = size_t(next - rc.stations.begin());
                    if (best_si && (next == rc.stations.end() || surf.reach_s_m - (next - 1)->s_m <= next->s_m - surf.reach_s_m))
                        --best_si;
                    ev.cell_id = reach_cell_base[surf.reach_id] + uint32_t(best_si);
                    const double q = water.reach_flow_m3s[surf.reach_id][best_si];
                    if (q > 1e-4 && sdep > 0. && current > 0.) {
                        ev.kind = rc.is_ephemeral ? 3 : 1; // 1=常流河道流水，3=大雨临时起流的上游暴雨山溪
                    } else {
                        ev.kind = 0; // 暴雨漫过河岸的低平河漫滩积水或静潭归其他地表水
                    }
                }
                // 严守雨天积水三层契约：实体三维水面网格仅表达真实汇流与洼地蓄水，绝不在山坡平铺 1cm 假水皮！
                veval[i] = ev;
            }
        }
    };
    std::vector<std::thread> pool;
    for (int w = 0; w < n_workers; ++w) pool.emplace_back(water_v_worker);
    for (auto& th : pool) th.join();

    // 3. 统计各流域当刻过水河段边数 flowing_edges
    const size_t n_cats = base.catchments.size();
    frame.catchment_flowing_edges.assign(n_cats, 0);
    frame.catchment_wet_area_m2.assign(n_cats, 0.0);
    for (size_t e = 0; e < base.channel_edge_reach.size(); ++e) {
        const int rid = base.channel_edge_reach[e];
        const int sid = base.channel_edge_station[e];
        if (rid < 0 || size_t(rid) >= reaches.size()) continue;
        const int c_sid = std::clamp(sid, 0, int(reaches[rid].stations.size()) - 1);
        if (water.reach_flow_m3s[rid][c_sid] > 1e-4 && water.reach_max_depth_m[rid][c_sid] > 0.005) {
            const uint32_t u = base.channel_edges[e * 2];
            const uint32_t cat_id = base.vertex_catchment[u];
            if (cat_id >= 1 && cat_id <= n_cats) frame.catchment_flowing_edges[cat_id - 1]++;
        }
    }

    // 4. 高岸可能在水位查询时被提前排除。只对没有水源的干顶点借相邻湿点的水面
    // 求负高差。先在全岛共边选最近湿点，再逐面导出，避免两面各自外推导致岸线开裂。
    constexpr double mesh_depth_m = 0.08;
    std::vector<uint32_t> adjacent(nv, nv);
    const auto distance_sq = [&](uint32_t a, uint32_t b) {
        const double dx = base.xyz[3*a] - base.xyz[3*b], dz = base.xyz[3*a+2] - base.xyz[3*b+2];
        return dx*dx + dz*dz;
    };
    for (size_t t = 0; t < size_t(nt)*3; t += 3) {
        const auto* tri = base.triangles.data() + t;
        for (int j = 0; j < 3; ++j) {
            const auto v = tri[j];
            if (veval[v].signed_depth_m != -25.) continue;
            auto& nearest = adjacent[v];
            for (int k = 1; k <= 2; ++k) {
                const auto u = tri[(j+k)%3];
                if (veval[u].signed_depth_m <= 0.) continue;
                if (nearest == nv || std::pair{distance_sq(v, u), u} < std::pair{distance_sq(v, nearest), nearest})
                    nearest = u;
            }
        }
    }
    for (uint32_t v = 0; v < nv; ++v) {
        if (adjacent[v] == nv) continue;
        const auto u = adjacent[v];
        const double diff = veval[u].stage_m - base.xyz[3*v+1];
        if (diff < 0.) {
            veval[v].signed_depth_m = diff;
            continue;
        }
        // 背水低地明明低于邻水位却被分水脊隔断。-25 是无水源哨兵，
        // 直接插值会把岸线吸到第一排湿顶点。沿最近共边找连续水域的边界，
        // 反解供网格裁切的负值；所有共面共用，保留干湿符号和原始湿点水深。
        double dry = 0., wet = 1.;
        const double length = std::sqrt(distance_sq(v, u));
        while ((wet - dry) * length > .001) {
            const double t = (dry + wet) * .5;
            const double x = base.xyz[3*v] + t * (base.xyz[3*u] - base.xyz[3*v]);
            const double z = base.xyz[3*v+2] + t * (base.xyz[3*u+2] - base.xyz[3*v+2]);
            const auto surf = sample_hydraulic_surface(x, z);
            if (surf.land && evaluate_continuous_water(x, z, surf, water).second > 0.) wet = t;
            else dry = t;
        }
        const double t = (dry + wet) * .5;
        veval[v].signed_depth_m = -veval[u].signed_depth_m * t / (1. - t);
    }

    // 5. 只沿共享的正水深边合并。以整片连通水域的峰值深度判定是否保留，
    // 实际边界始终用同一组带符号深度求零交点。
    std::vector<uint32_t> root(nv);
    std::iota(root.begin(),root.end(),0u);
    auto component = [&](uint32_t i) {
        while (root[i] != i) { root[i] = root[root[i]]; i = root[i]; }
        return i;
    };
    for (size_t t = 0; t < size_t(nt)*3; t += 3) {
        uint32_t deep = nv;
        for (int j = 0; j < 3; ++j) {
            uint32_t v = base.triangles[t+j];
            if (veval[v].signed_depth_m <= 0.) continue;
            v = component(v);
            if (deep == nv) { deep = v; continue; }
            if (veval[v].signed_depth_m > veval[deep].signed_depth_m) std::swap(v,deep);
            root[v] = deep;
        }
    }
    struct WetCornerEntry {
        uint32_t vertex;
        float depth;
        uint32_t meta;
    };
    static_assert(sizeof(WetCornerEntry) == 12, "WetCornerEntry must match water_view.py 12-byte layout");
    std::vector<WetCornerEntry> entries;
    entries.reserve(size_t(nt) / 2);
    std::vector<float> split_shore_depths;

    for (int chunk_id = 0; chunk_id < 256; ++chunk_id) {
        const uint32_t t_start = base.chunk_tri_offsets[chunk_id];
        const uint32_t t_end = base.chunk_tri_offsets[chunk_id + 1];
        frame.chunk_water_offset[chunk_id] = uint32_t(entries.size());
        frame.chunk_max_y[chunk_id] = base.chunk_max[chunk_id][1];

        for (uint32_t t = t_start; t < t_end; ++t) {
            const uint32_t vs[3] = {
                base.triangles[size_t(t) * 3 + 0],
                base.triangles[size_t(t) * 3 + 1],
                base.triangles[size_t(t) * 3 + 2]
            };
            const VertexWaterEval* ev[3] = {&veval[vs[0]], &veval[vs[1]], &veval[vs[2]]};
            int best_c = 0;
            for (int c = 1; c < 3; ++c) {
                if (ev[c]->signed_depth_m > ev[best_c]->signed_depth_m) best_c = c;
            }
            if (ev[best_c]->signed_depth_m <= 0. ||
                veval[component(vs[best_c])].signed_depth_m < mesh_depth_m) continue;
            float d_corner[3];
            for (int c = 0; c < 3; ++c) {
                d_corner[c] = float(ev[c]->signed_depth_m);
                if (d_corner[c] > 0.)
                    frame.chunk_max_y[chunk_id] = std::max(frame.chunk_max_y[chunk_id], ev[c]->stage_m);
            }
            const WetTriangle wet(d_corner[0], d_corner[1], d_corner[2]);
            const double ax = base.xyz[size_t(vs[0]) * 3], az = base.xyz[size_t(vs[0]) * 3 + 2];
            const double bx = base.xyz[size_t(vs[1]) * 3], bz = base.xyz[size_t(vs[1]) * 3 + 2];
            const double cx = base.xyz[size_t(vs[2]) * 3], cz = base.xyz[size_t(vs[2]) * 3 + 2];
            const double tri_area = 0.5 * std::abs((bx - ax) * (cz - az) - (bz - az) * (cx - ax));
            const double wet_area = tri_area * wet.fraction_above(0.);

            const uint8_t kind = ev[best_c]->kind;
            const int32_t body_id = ev[best_c]->body_id;
            const uint32_t cell_id = ev[best_c]->cell_id;
            // 湖泊保留源库容。河道和漫滩只统计可见湿面内的水柱，不能重复记到湖里。
            if (cell_id < lake_cell_base) cells[cell_id].volume_m3 += tri_area * wet.mean_positive_depth();

            const uint32_t cat_id = base.vertex_catchment[vs[best_c]];
            if (cat_id >= 1 && cat_id <= n_cats) frame.catchment_wet_area_m2[cat_id - 1] += wet_area;
            if (kind == 1) {
                frame.river_area_gt_1cm_m2 += tri_area * wet.fraction_above(.01);
                frame.river_area_gt_1m_m2 += tri_area * wet.fraction_above(1.);
                frame.river_area_gt_3m_m2 += tri_area * wet.fraction_above(3.);
            }

            const uint32_t lake_bit = (body_id >= 0 && body_is_large[body_id]) ? 8u : 0u;
            const uint32_t feature_code = uint32_t((body_id + 1) * 16) + lake_bit + uint32_t(kind & 7u);

            // 检查是否跨越湖口溢流线（同一三角面内湖溢口高程穿过顶点高程区间）
            uint32_t split_idx = 0xffffffffu;
            if (ev[best_c]->lake_id >= 0 && body_id >= 0) {
                const double sp = lakes[ev[best_c]->lake_id].spill_m;
                const double y0 = base.xyz[size_t(vs[0]) * 3 + 1];
                const double y1 = base.xyz[size_t(vs[1]) * 3 + 1];
                const double y2 = base.xyz[size_t(vs[2]) * 3 + 1];
                if (std::min({y0, y1, y2}) < sp && std::max({y0, y1, y2}) > sp && kind != 2 && kind != 4) {
                    split_idx = frame.split_shores++;
                    split_shore_depths.push_back(float(sp - y0));
                    split_shore_depths.push_back(float(sp - y1));
                    split_shore_depths.push_back(float(sp - y2));
                }
            }

            const uint32_t metas[3] = {cell_id, feature_code, split_idx};
            for (int c = 0; c < 3; ++c) {
                entries.push_back({vs[c], d_corner[c], metas[c]});
            }
        }
        frame.chunk_water_count[chunk_id] = uint32_t(entries.size()) - frame.chunk_water_offset[chunk_id];
    }

    frame.water_vertices = uint32_t(entries.size());
    const size_t entry_bytes = entries.size() * sizeof(WetCornerEntry);
    const size_t shore_bytes = split_shore_depths.size() * sizeof(float);
    frame.surface_payload.resize(entry_bytes + shore_bytes);
    if (entry_bytes) std::memcpy(frame.surface_payload.data(), entries.data(), entry_bytes);
    if (shore_bytes) std::memcpy(frame.surface_payload.data() + entry_bytes, split_shore_depths.data(), shore_bytes);

    // 序列化 cells.bin (<dddI = 28 bytes/cell)
    frame.cells_payload.resize(size_t(frame.cell_count) * 28);
    uint8_t* cp = frame.cells_payload.data();
    for (uint32_t i = 0; i < frame.cell_count; ++i) {
        std::memcpy(cp, &cells[i].volume_m3, 8);
        std::memcpy(cp + 8, &cells[i].inflow_m3s, 8);
        std::memcpy(cp + 16, &cells[i].outflow_m3s, 8);
        std::memcpy(cp + 24, &cells[i].incoming, 4);
        cp += 28;
    }

    // 6. 构建地下暗河/岩溶连通管道记录
    auto nearest_mesh_vertex = [&](double tx, double tz) -> uint32_t {
        uint32_t best = 0;
        double bd2 = 1e18;
        // 抽样粗定位再局部精查
        for (uint32_t i = 0; i < nv; i += 13) {
            const double d2 = (base.xyz[size_t(i) * 3] - tx) * (base.xyz[size_t(i) * 3] - tx) +
                              (base.xyz[size_t(i) * 3 + 2] - tz) * (base.xyz[size_t(i) * 3 + 2] - tz);
            if (d2 < bd2) { bd2 = d2; best = i; }
        }
        const double r2 = std::max(400.0, bd2 * 2.5);
        for (uint32_t i = 0; i < nv; ++i) {
            const double dx = base.xyz[size_t(i) * 3] - tx;
            if (dx * dx > r2) continue;
            const double dz = base.xyz[size_t(i) * 3 + 2] - tz;
            const double d2 = dx * dx + dz * dz;
            if (d2 < bd2) { bd2 = d2; best = i; }
        }
        return best;
    };

    auto trace_reach_branch = [&](double px, double pz, bool upstream,
                                  std::vector<uint32_t>& out_cells,
                                  std::vector<std::array<double, 5>>& out_cross) {
        int best_r = -1, best_s = 0;
        double bd2 = 220.0 * 220.0;
        for (size_t r = 0; r < reaches.size(); ++r) {
            for (size_t s = 0; s < reaches[r].stations.size(); ++s) {
                const double d2 = (reaches[r].stations[s].x - px) * (reaches[r].stations[s].x - px) +
                                  (reaches[r].stations[s].z - pz) * (reaches[r].stations[s].z - pz);
                if (d2 < bd2) { bd2 = d2; best_r = int(r); best_s = int(s); }
            }
        }
        if (best_r < 0) return;
        int cr = best_r, cs = best_s;
        while (cr >= 0 && out_cross.size() < 96) {
            const auto& st = reaches[cr].stations[cs];
            const double q = water.reach_flow_m3s[cr][cs];
            const double lv = water.reach_stage_m[cr][cs];
            const uint32_t cid = reach_cell_base[cr] + uint32_t(cs);
            out_cells.push_back(cid);
            if (q > 1e-5) {
                out_cross.push_back({st.x, lv, st.z, double(cid), q});
            }
            if (upstream) {
                if (cs > 0) --cs;
                else break;
            } else {
                if (cs + 1 < int(reaches[cr].stations.size())) ++cs;
                else if (reaches[cr].down_reach >= 0 && reaches[cr].down_station >= 0) {
                    cs = reaches[cr].down_station;
                    cr = reaches[cr].down_reach;
                } else break;
            }
        }
    };

    int pipe_idx = 0;
    for (size_t c = 0; c < cavities.size(); ++c) {
        const auto& cv = cavities[c];
        if (cv.kind != 0 || cv.nodes.size() < 2) continue;
        WholeWaterFrame3D::PipePassageRecord p;
        p.id = pipe_idx++;
        p.inlet_node = nearest_mesh_vertex(cv.nodes.front().x, cv.nodes.front().z);
        p.spring_node = nearest_mesh_vertex(cv.nodes.back().x, cv.nodes.back().z);
        p.inlet = {base.xyz[size_t(p.inlet_node) * 3], base.xyz[size_t(p.inlet_node) * 3 + 1], base.xyz[size_t(p.inlet_node) * 3 + 2]};
        p.spring = {base.xyz[size_t(p.spring_node) * 3], base.xyz[size_t(p.spring_node) * 3 + 1], base.xyz[size_t(p.spring_node) * 3 + 2]};
        p.inlet_cell = veval[p.inlet_node].cell_id;
        p.spring_cell = veval[p.spring_node].cell_id;

        double len = 0.0, area_acc = 0.0, stock = 0.0;
        for (size_t i = 0; i < cv.nodes.size(); ++i) {
            area_acc += 0.78 * cv.nodes[i].rx_m * cv.nodes[i].ry_m;
            if (i > 0) {
                const double dl = std::hypot(cv.nodes[i].x - cv.nodes[i - 1].x,
                                             std::hypot(cv.nodes[i].y - cv.nodes[i - 1].y, cv.nodes[i].z - cv.nodes[i - 1].z));
                len += dl;
                stock += dl * 0.5 * (cv.nodes[i].water_depth_m + cv.nodes[i - 1].water_depth_m) *
                         (cv.nodes[i].rx_m + cv.nodes[i - 1].rx_m) * 0.65;
            }
        }
        p.length_m = len;
        p.side_m = std::sqrt(std::max(0.25, area_acc / double(cv.nodes.size())));
        p.covered = !cv.open_inlet;
        p.return_m3s = (c < water.cavity_flow_m3s.size()) ? water.cavity_flow_m3s[c] : cv.flow_mean_m3s;
        p.stock_m3 = stock * std::clamp(0.55 + 0.45 * water.baseflow_factor, 0.25, 1.8);
        if (!p.covered) trace_reach_branch(p.inlet[0], p.inlet[2], true, p.before_cells, p.before_crossings);
        trace_reach_branch(p.spring[0], p.spring[2], false, p.after_cells, p.after_crossings);
        frame.pipes.push_back(std::move(p));
    }

    frame.eval_ms = now_ms_views() - t0_ms;
    return frame;
}

VoxelGeologyVolume IslandBody3D::sample_voxel_geology(double center_x, double center_z,
                                                      double span_xz_m, double voxel_m,
                                                      int max_ny, int threads) const {
    const double t0_ms = now_ms_views();
    VoxelGeologyVolume vol;
    const double step = std::clamp(voxel_m, 1.0, 16.0);
    const int nx = std::clamp(int(std::lround(span_xz_m / step)), 16, 112);
    const int nz = nx;
    vol.voxel_m = step;
    vol.nx = nx;
    vol.nz = nz;
    vol.x0 = std::floor((center_x - 0.5 * double(nx) * step) / step) * step;
    vol.z0 = std::floor((center_z - 0.5 * double(nz) * step) / step) * step;

    std::vector<ContinuousSurfaceSample> cols_surf(size_t(nx) * size_t(nz));
    double s_min_y = 1e18, s_max_y = -1e18, b_min_y = 1e18;
    bool any_land = false;
    for (int iz = 0; iz < nz; ++iz) {
        const double wz = vol.z0 + (double(iz) + 0.5) * step;
        for (int ix = 0; ix < nx; ++ix) {
            const double wx = vol.x0 + (double(ix) + 0.5) * step;
            const auto s = sample_surface(wx, wz);
            cols_surf[size_t(iz) * size_t(nx) + size_t(ix)] = s;
            if (s.land) {
                any_land = true;
                s_min_y = std::min(s_min_y, s.ground_y);
                s_max_y = std::max(s_max_y, s.ground_y);
                b_min_y = std::min(b_min_y, s.bottom_y);
            }
        }
    }
    if (!any_land) {
        vol.ny = 16;
        vol.y0 = rim_m - 8.0 * step;
        vol.surface_min_y = vol.y0;
        vol.surface_max_y = vol.y0 + 16.0 * step;
        vol.rg_vol.assign(size_t(nx) * size_t(vol.ny) * size_t(nz) * 2, 0);
        vol.eval_ms = now_ms_views() - t0_ms;
        return vol;
    }

    vol.surface_min_y = s_min_y;
    vol.surface_max_y = s_max_y;
    const double y_top = std::ceil((s_max_y + step) / step) * step;
    const int cap_ny = std::clamp(max_ny, 32, 160);
    const int full_ny = int(std::ceil((y_top - b_min_y) / step)) + 1;
    vol.ny = std::clamp(full_ny, 24, cap_ny);
    vol.y0 = y_top - double(vol.ny) * step;

    vol.rg_vol.assign(size_t(nx) * size_t(vol.ny) * size_t(nz) * 2, 0);
    const int n_workers = std::clamp(threads, 1, 16);
    std::vector<std::array<uint32_t, SUB_MAT_COUNT>> thr_counts(n_workers);
    std::atomic<int> z_cur{0};

    auto worker = [&](int wid) {
        auto& local_cnt = thr_counts[wid];
        while (true) {
            const int iz = z_cur.fetch_add(1);
            if (iz >= nz) break;
            const double wz = vol.z0 + (double(iz) + 0.5) * step;
            const int br = !buckets.empty() ? std::clamp(int(std::floor((wz - z0_m) / CHUNK_SIZE_M)), 0, bucket_rows - 1) : 0;

            for (int ix = 0; ix < nx; ++ix) {
                const auto& sf = cols_surf[size_t(iz) * size_t(nx) + size_t(ix)];
                if (!sf.land) continue;
                const double wx = vol.x0 + (double(ix) + 0.5) * step;
                const int bc = !buckets.empty() ? std::clamp(int(std::floor((wx - x0_m) / CHUNK_SIZE_M)), 0, bucket_cols - 1) : 0;
                const bool has_cavs = !buckets.empty() && !buckets[size_t(br) * size_t(bucket_cols) + size_t(bc)].cavity_ids.empty();

                for (int iy = 0; iy < vol.ny; ++iy) {
                    const double wy = vol.y0 + (double(iy) + 0.5) * step;
                    if (wy > sf.ground_y || wy < sf.bottom_y) continue;

                    uint8_t mat = SUB_AIR;
                    bool sat = (wy <= sf.water_table_y);
                    bool in_cav = false;

                    if (has_cavs) {
                        const auto gp = sample_geology_3d(wx, wy, wz);
                        if (!gp.inside_island || gp.mat == SUB_AIR) continue;
                        mat = gp.mat;
                        sat = gp.saturated;
                        in_cav = (gp.cavity_id >= 0);
                    } else if (wy > sf.rock_y) {
                        if (sf.alluvium_m > 0.05 && wy <= sf.rock_y + sf.alluvium_m) mat = SUB_ALLUVIUM;
                        else if (sf.talus_m > 0.12) mat = SUB_TALUS;
                        else mat = SUB_REGOLITH;
                    } else {
                        mat = lith_to_submat(lith_at(wy, sf.strat_top_y, sf.skel_top_y, strat));
                    }

                    const size_t idx2 = ((size_t(iz) * size_t(vol.ny) + size_t(iy)) * size_t(nx) + size_t(ix)) * 2;
                    vol.rg_vol[idx2 + 0] = mat;
                    vol.rg_vol[idx2 + 1] = uint8_t((sat ? 1u : 0u) | (in_cav ? 2u : 0u));
                    if (mat < SUB_MAT_COUNT) local_cnt[mat]++;
                }
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(n_workers);
    for (int w = 0; w < n_workers; ++w) pool.emplace_back(worker, w);
    for (auto& th : pool) th.join();

    for (int w = 0; w < n_workers; ++w) {
        for (size_t m = 0; m < SUB_MAT_COUNT; ++m) vol.mat_counts[m] += thr_counts[w][m];
    }
    vol.eval_ms = now_ms_views() - t0_ms;
    return vol;
}

}  // namespace skyisle::island
