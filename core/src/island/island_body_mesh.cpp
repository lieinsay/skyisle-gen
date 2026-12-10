#include "skyisle/island/island_body_3d.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace skyisle::island {

namespace {

constexpr double kPi = 3.14159265358979323846;

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// 确定性平面位置哈希（保证跨相邻空间块的共享边界与背景抖动逐位一致）
inline uint64_t hash_2d(int64_t ix, int64_t iz, uint64_t salt) {
    uint64_t h = salt ^ (uint64_t(ix) * 0x9E3779B97F4A7C15ull) ^ (uint64_t(iz) * 0xBF58476D1CE4E5B9ull);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBull;
    h ^= h >> 31;
    return h;
}

inline double hash_unit(uint64_t h) {
    return double(h >> 11) * (1.0 / 9007199254740992.0); // [0, 1)
}

struct Point2D {
    double x = 0.0, z = 0.0;
    uint8_t hard = 0;
};

struct TriIdx {
    int32_t a = 0, b = 0, c = 0;
    bool bad = false;
};

struct EdgeKey {
    int32_t u = 0, v = 0;
    bool operator==(const EdgeKey& o) const { return u == o.u && v == o.v; }
};

struct EdgeKeyHash {
    size_t operator()(const EdgeKey& e) const {
        return (size_t(uint32_t(e.u)) << 32) ^ size_t(uint32_t(e.v));
    }
};

inline EdgeKey undirected_edge(int32_t a, int32_t b) {
    return a < b ? EdgeKey{a, b} : EdgeKey{b, a};
}

inline double orient2d(double ax, double az, double bx, double bz, double cx, double cz) {
    return (bx - ax) * (cz - az) - (bz - az) * (cx - ax);
}

// 归一化坐标下的外接圆包含测试（要求三角形 a,b,c 满足 orient2d > 0 逆时针定向）
inline bool in_circumcircle_ccw(const Point2D& a, const Point2D& b, const Point2D& c, const Point2D& p) {
    const double ax = a.x - p.x, az = a.z - p.z;
    const double bx = b.x - p.x, bz = b.z - p.z;
    const double cx = c.x - p.x, cz = c.z - p.z;
    const double a2 = ax * ax + az * az;
    const double b2 = bx * bx + bz * bz;
    const double c2 = cx * cx + cz * cz;
    const double det = ax * (bz * c2 - cz * b2) - az * (bx * c2 - cx * b2) + a2 * (bx * cz - cx * bz);
    return det > 1e-11;
}

inline bool segments_properly_intersect(const Point2D& p1, const Point2D& p2, const Point2D& q1, const Point2D& q2) {
    const double o1 = orient2d(p1.x, p1.z, p2.x, p2.z, q1.x, q1.z);
    const double o2 = orient2d(p1.x, p1.z, p2.x, p2.z, q2.x, q2.z);
    const double o3 = orient2d(q1.x, q1.z, q2.x, q2.z, p1.x, p1.z);
    const double o4 = orient2d(q1.x, q1.z, q2.x, q2.z, p2.x, p2.z);
    return (o1 * o2 < -1e-12) && (o3 * o4 < -1e-12);
}

// Bowyer-Watson Delaunay 剖分 + Sloan 约束特征边翻转恢复
std::vector<std::array<int32_t, 3>> constrained_delaunay(const std::vector<Point2D>& raw_pts,
                                                         const std::vector<std::array<int32_t, 2>>& constraints) {
    const int32_t n = int32_t(raw_pts.size());
    if (n < 3) return {};

    // 归一化到 [-1, 1] 保证外接圆行列式双精度绝对稳健
    double xmin = raw_pts[0].x, xmax = raw_pts[0].x, zmin = raw_pts[0].z, zmax = raw_pts[0].z;
    for (const auto& p : raw_pts) {
        xmin = std::min(xmin, p.x); xmax = std::max(xmax, p.x);
        zmin = std::min(zmin, p.z); zmax = std::max(zmax, p.z);
    }
    const double cx = 0.5 * (xmin + xmax), cz = 0.5 * (zmin + zmax);
    const double scale = 2.0 / std::max(1.0, std::max(xmax - xmin, zmax - zmin));

    std::vector<Point2D> pts(n + 3);
    for (int32_t i = 0; i < n; ++i) {
        pts[i] = {(raw_pts[i].x - cx) * scale, (raw_pts[i].z - cz) * scale, raw_pts[i].hard};
    }
    // 包围超级三角形（逆时针）
    pts[n] = {-4.0, -4.0, 0};
    pts[n + 1] = {4.0, -4.0, 0};
    pts[n + 2] = {0.0, 4.5, 0};

    std::vector<TriIdx> tris;
    tris.reserve(size_t(n) * 2 + 16);
    tris.push_back({n, n + 1, n + 2, false});

    std::vector<std::pair<int32_t, int32_t>> polygon;
    polygon.reserve(64);

    for (int32_t p_idx = 0; p_idx < n; ++p_idx) {
        const Point2D& pt = pts[p_idx];
        polygon.clear();

        for (auto& t : tris) {
            if (t.bad) continue;
            if (in_circumcircle_ccw(pts[t.a], pts[t.b], pts[t.c], pt)) {
                t.bad = true;
                polygon.push_back({t.a, t.b});
                polygon.push_back({t.b, t.c});
                polygon.push_back({t.c, t.a});
            }
        }

        // 删除空腔内部成对反向抵消的公共边，只保留空腔外边界有向环
        for (size_t i = 0; i < polygon.size(); ++i) {
            if (polygon[i].first < 0) continue;
            bool shared = false;
            for (size_t j = i + 1; j < polygon.size(); ++j) {
                if (polygon[j].first < 0) continue;
                if ((polygon[i].first == polygon[j].second && polygon[i].second == polygon[j].first) ||
                    (polygon[i].first == polygon[j].first && polygon[i].second == polygon[j].second)) {
                    polygon[j].first = -1;
                    shared = true;
                }
            }
            if (shared) polygon[i].first = -1;
        }

        tris.erase(std::remove_if(tris.begin(), tris.end(), [](const TriIdx& t) { return t.bad; }), tris.end());

        for (const auto& e : polygon) {
            if (e.first < 0) continue;
            double area2 = orient2d(pts[e.first].x, pts[e.first].z, pts[e.second].x, pts[e.second].z, pt.x, pt.z);
            if (std::abs(area2) <= 1e-14) continue;
            if (area2 > 0.0) tris.push_back({e.first, e.second, p_idx, false});
            else tris.push_back({e.second, e.first, p_idx, false});
        }
    }

    // 移除关联超级三角形顶点的外部辅助面
    std::vector<std::array<int32_t, 3>> out;
    out.reserve(tris.size());
    for (const auto& t : tris) {
        if (t.a >= n || t.b >= n || t.c >= n) continue;
        out.push_back({t.a, t.b, t.c});
    }

    if (constraints.empty() || out.empty()) return out;

    // 约束特征边翻转恢复（保证河岸线、深泓线与硬岩山崖折线不被斜跨三角形切断）
    std::unordered_map<EdgeKey, std::array<int32_t, 2>, EdgeKeyHash> edge_tris;
    edge_tris.reserve(out.size() * 2);
    auto register_tri = [&](int32_t ti) {
        const auto& tr = out[ti];
        for (int s = 0; s < 3; ++s) {
            const EdgeKey ek = undirected_edge(tr[s], tr[(s + 1) % 3]);
            auto it = edge_tris.find(ek);
            if (it == edge_tris.end()) edge_tris[ek] = {ti, -1};
            else if (it->second[0] < 0) it->second[0] = ti;
            else if (it->second[1] < 0 && it->second[0] != ti) it->second[1] = ti;
        }
    };
    auto unregister_tri = [&](int32_t ti) {
        const auto& tr = out[ti];
        for (int s = 0; s < 3; ++s) {
            const EdgeKey ek = undirected_edge(tr[s], tr[(s + 1) % 3]);
            auto it = edge_tris.find(ek);
            if (it == edge_tris.end()) continue;
            if (it->second[0] == ti) { it->second[0] = it->second[1]; it->second[1] = -1; }
            else if (it->second[1] == ti) it->second[1] = -1;
            if (it->second[0] < 0) edge_tris.erase(it);
        }
    };
    for (int32_t ti = 0; ti < int32_t(out.size()); ++ti) register_tri(ti);

    for (const auto& ce : constraints) {
        const int32_t u = ce[0], v = ce[1];
        if (u < 0 || v < 0 || u >= n || v >= n || u == v) continue;
        if (edge_tris.find(undirected_edge(u, v)) != edge_tris.end()) continue;

        std::deque<EdgeKey> intersecting;
        for (const auto& kv : edge_tris) {
            if (kv.first.u == u || kv.first.u == v || kv.first.v == u || kv.first.v == v) continue;
            if (kv.second[0] >= 0 && kv.second[1] >= 0 &&
                segments_properly_intersect(pts[u], pts[v], pts[kv.first.u], pts[kv.first.v])) {
                intersecting.push_back(kv.first);
            }
        }

        int guard = 0;
        const int max_flips = int(intersecting.size()) * 8 + 32;
        while (!intersecting.empty() && guard++ < max_flips) {
            const EdgeKey ek = intersecting.front();
            intersecting.pop_front();
            auto it = edge_tris.find(ek);
            if (it == edge_tris.end() || it->second[0] < 0 || it->second[1] < 0) continue;
            if (!segments_properly_intersect(pts[u], pts[v], pts[ek.u], pts[ek.v])) continue;

            const int32_t t0 = it->second[0], t1 = it->second[1];
            auto opposite_of = [&](const std::array<int32_t, 3>& tr, int32_t a, int32_t b) -> int32_t {
                for (int32_t w : tr) if (w != a && w != b) return w;
                return -1;
            };
            const int32_t w0 = opposite_of(out[t0], ek.u, ek.v);
            const int32_t w1 = opposite_of(out[t1], ek.u, ek.v);
            if (w0 < 0 || w1 < 0 || w0 == w1) continue;

            // 检查四边形 (w0, ek.u, w1, ek.v) 是否严格凸，仅严格凸时可安全翻转对角线为 (w0, w1)
            const double c1 = orient2d(pts[w0].x, pts[w0].z, pts[w1].x, pts[w1].z, pts[ek.u].x, pts[ek.u].z);
            const double c2 = orient2d(pts[w0].x, pts[w0].z, pts[w1].x, pts[w1].z, pts[ek.v].x, pts[ek.v].z);
            if (c1 * c2 >= -1e-13) {
                intersecting.push_back(ek);
                continue;
            }

            unregister_tri(t0);
            unregister_tri(t1);
            if (c1 > 0.0) {
                out[t0] = {w0, w1, ek.u};
                out[t1] = {w1, w0, ek.v};
            } else {
                out[t0] = {w1, w0, ek.u};
                out[t1] = {w0, w1, ek.v};
            }
            register_tri(t0);
            register_tri(t1);

            const EdgeKey new_ek = undirected_edge(w0, w1);
            if (!(new_ek == undirected_edge(u, v)) &&
                w0 != u && w0 != v && w1 != u && w1 != v &&
                segments_properly_intersect(pts[u], pts[v], pts[w0], pts[w1])) {
                intersecting.push_back(new_ek);
            }
        }
    }
    return out;
}

}  // namespace

ChunkSurfaceMesh IslandBody3D::build_chunk_mesh(int chunk_x, int chunk_z, const WaterMomentState* water,
                                                double detail_scale) const {
    const double west = x0_m + double(chunk_x) * CHUNK_SIZE_M;
    const double north = z0_m + double(chunk_z) * CHUNK_SIZE_M;
    return build_window_mesh(west, north, west + CHUNK_SIZE_M, north + CHUNK_SIZE_M, water, detail_scale);
}

ChunkSurfaceMesh IslandBody3D::build_window_mesh(double west, double north, double east, double south,
                                                 const WaterMomentState* water, double detail_scale) const {
    const double t0 = now_ms();
    ChunkSurfaceMesh mesh;
    mesh.west = west; mesh.east = east; mesh.north = north; mesh.south = south;
    if (!(east > west && south > north) || rows < 4 || cols < 4) return mesh;

    const double span = std::max(east - west, south - north);
    // 根据窗口尺度自动调整基础点距：近景块（256m）河岸精细到 3.2m、坡面 18m；千米级总览图按比例自适应缩放以保持极速渲染
    const double scale_mult = std::max(0.5, detail_scale) * std::max(1.0, span / 900.0);
    const double min_merge_dist = 0.85 * scale_mult;
    const double cell_hash = std::max(0.5, min_merge_dist);

    std::vector<Point2D> pts;
    pts.reserve(4096);
    std::vector<std::array<int32_t, 2>> raw_constraints;
    raw_constraints.reserve(1024);

    // 空间网格哈希去重：保证无重合点，且硬棱/特征线属性优先保留
    std::unordered_map<uint64_t, std::vector<int32_t>> grid_hash;
    auto bucket_key = [&](int64_t gx, int64_t gz) -> uint64_t {
        return (uint64_t(uint32_t(gx)) << 32) | uint64_t(uint32_t(gz));
    };

    auto add_point = [&](double x, double z, uint8_t hard, double custom_min_dist = -1.0) -> int32_t {
        if (x < west - 1e-4 || x > east + 1e-4 || z < north - 1e-4 || z > south + 1e-4) return -1;
        x = std::clamp(x, west, east);
        z = std::clamp(z, north, south);
        const double tol = (custom_min_dist > 0.0) ? custom_min_dist : min_merge_dist;
        const double tol2 = tol * tol;
        const int64_t gx = int64_t(std::floor(x / cell_hash));
        const int64_t gz = int64_t(std::floor(z / cell_hash));
        const int rad = std::max(1, int(std::ceil(tol / cell_hash)));
        for (int64_t dz = -rad; dz <= rad; ++dz) {
            for (int64_t dx = -rad; dx <= rad; ++dx) {
                auto it = grid_hash.find(bucket_key(gx + dx, gz + dz));
                if (it == grid_hash.end()) continue;
                for (int32_t id : it->second) {
                    const double d2 = (pts[id].x - x) * (pts[id].x - x) + (pts[id].z - z) * (pts[id].z - z);
                    if (d2 < tol2) {
                        if (hard) pts[id].hard = 1;
                        return id;
                    }
                }
            }
        }
        const int32_t id = int32_t(pts.size());
        pts.push_back({x, z, hard});
        grid_hash[bucket_key(gx, gz)].push_back(id);
        return id;
    };

    // 1. 确定性边界共享点（只由全局世界坐标决定，跨相邻 256m 块无缝对齐）
    const double edge_step = 16.0 * scale_mult;
    add_point(west, north, 0);
    add_point(east, north, 0);
    add_point(east, south, 0);
    add_point(west, south, 0);

    const int64_t kx0 = int64_t(std::ceil(west / edge_step)), kx1 = int64_t(std::floor(east / edge_step));
    for (int64_t k = kx0; k <= kx1; ++k) {
        add_point(double(k) * edge_step, north, 0);
        add_point(double(k) * edge_step, south, 0);
    }
    const int64_t kz0 = int64_t(std::ceil(north / edge_step)), kz1 = int64_t(std::floor(south / edge_step));
    for (int64_t k = kz0; k <= kz1; ++k) {
        add_point(west, double(k) * edge_step, 0);
        add_point(east, double(k) * edge_step, 0);
    }

    // 收集命中本窗口的所有水系、湖盆与硬岩山崖折线桶
    const int bc0 = std::clamp(int(std::floor((west - x0_m) / CHUNK_SIZE_M)), 0, bucket_cols - 1);
    const int bc1 = std::clamp(int(std::floor((east - x0_m) / CHUNK_SIZE_M)), 0, bucket_cols - 1);
    const int br0 = std::clamp(int(std::floor((north - z0_m) / CHUNK_SIZE_M)), 0, bucket_rows - 1);
    const int br1 = std::clamp(int(std::floor((south - z0_m) / CHUNK_SIZE_M)), 0, bucket_rows - 1);

    std::vector<uint8_t> reach_seen(reaches.size(), 0);
    std::vector<uint8_t> lake_seen(lakes.size(), 0);
    std::vector<uint8_t> break_seen(breaklines.size(), 0);

    for (int br = br0; br <= br1; ++br) {
        for (int bc = bc0; bc <= bc1; ++bc) {
            const auto& bkt = buckets[size_t(br) * bucket_cols + bc];
            for (int32_t code : bkt.reach_segs) reach_seen[code >> 16] = 1;
            for (int32_t lid : bkt.lake_ids) lake_seen[lid] = 1;
            for (int32_t code : bkt.break_segs) break_seen[code >> 16] = 1;
        }
    }

    // 2. 嵌入顺应水流方向的 7 流线护肩河槽条带（深泓、常流内槽边、平岸槽肩与外侧干岸护肩约束线）
    for (size_t r = 0; r < reaches.size(); ++r) {
        if (!reach_seen[r]) continue;
        const auto& st = reaches[r].stations;
        for (int lane = 0; lane < 7; ++lane) {
            int32_t prev_id = -1;
            for (size_t i = 0; i + 1 < st.size(); ++i) {
                const auto& a = st[i];
                const auto& b = st[i + 1];
                const double pad = std::max(a.w_fp_m, b.w_fp_m) + 20.0;
                if (std::max(a.x, b.x) < west - pad || std::min(a.x, b.x) > east + pad ||
                    std::max(a.z, b.z) < north - pad || std::min(a.z, b.z) > south + pad) {
                    prev_id = -1;
                    continue;
                }
                const double seg_len = std::max(1.0, b.s_m - a.s_m);
                const double sub_step = std::max(3.5 * scale_mult, 0.35 * std::min(a.w_bf_m, b.w_bf_m));
                const int n_sub = std::clamp(int(std::ceil(seg_len / sub_step)), 1, 5);
                for (int s = 0; s < n_sub; ++s) {
                    const double f = double(s) / double(n_sub);
                    const double cx = a.x + f * (b.x - a.x);
                    const double cz = a.z + f * (b.z - a.z);
                    const double tx = a.tx + f * (b.tx - a.tx), tz = a.tz + f * (b.tz - a.tz);
                    const double tl = std::max(1e-6, std::hypot(tx, tz));
                    const double nx = -tz / tl, nz = tx / tl;
                    const double hw = std::max(1.5, 0.5 * (a.w_bf_m + f * (b.w_bf_m - a.w_bf_m)));
                    const double asym = (a.asymmetry + f * (b.asymmetry - a.asymmetry)) * 0.56 * hw;
                    const double skirt = std::clamp(0.65 * hw, 3.2, 8.5);
                    double n_off = 0.0;
                    uint8_t is_hard = 0;
                    if (lane == 0) n_off = asym;
                    else if (lane == 1) n_off = asym - 0.54 * (hw + asym);
                    else if (lane == 2) n_off = asym + 0.54 * (hw - asym);
                    else if (lane == 3) { n_off = -hw; is_hard = a.hard_right ? 1 : 0; }
                    else if (lane == 4) { n_off = hw; is_hard = a.hard_left ? 1 : 0; }
                    else if (lane == 5) { n_off = -(hw + skirt); is_hard = a.hard_right ? 1 : 0; }
                    else { n_off = hw + skirt; is_hard = a.hard_left ? 1 : 0; }

                    const int32_t cur_id = add_point(cx + nx * n_off, cz + nz * n_off, is_hard, 0.45 * scale_mult);
                    if (cur_id >= 0 && prev_id >= 0 && cur_id != prev_id) {
                        const double d = std::hypot(pts[cur_id].x - pts[prev_id].x, pts[cur_id].z - pts[prev_id].z);
                        if ((lane == 0 || lane >= 3) && d < 32.0 * scale_mult) raw_constraints.push_back({prev_id, cur_id});
                    }
                    prev_id = cur_id;
                }
            }
        }
    }

    // 3. 嵌入非凸湖盆零等高光滑闭合岸线环及法向偏移过渡环（精确贴合半岛、弯曲湖湾与湖心岛，涨水退水全程圆顺无台阶）
    for (size_t l = 0; l < lakes.size(); ++l) {
        if (!lake_seen[l]) continue;
        const auto& lk = lakes[l];
        for (const auto& loop : lk.shore_loops) {
            const size_t nsh = loop.size();
            if (nsh < 5) continue;
            const bool is_closed = std::hypot(loop.front()[0] - loop.back()[0], loop.front()[1] - loop.back()[1]) < 45.0;
            for (double n_shift : {0.0, -5.8 * scale_mult, 5.8 * scale_mult}) {
                int32_t first_id = -1, prev_id = -1;
                const size_t limit = is_closed ? nsh : (nsh - 1);
                for (size_t i = 0; i < limit; ++i) {
                    const auto& p0 = loop[i];
                    const auto& p1 = loop[(i + 1) % nsh];
                    const double dx = p1[0] - p0[0], dz = p1[1] - p0[1];
                    const double seg_d = std::hypot(dx, dz);
                    if (seg_d < 1e-3) continue;
                    const double nx = -dz / seg_d, nz = dx / seg_d;
                    const int n_sub = std::clamp(int(std::ceil(seg_d / (6.5 * scale_mult))), 1, 5);
                    for (int s = 0; s < n_sub; ++s) {
                        const double f = double(s) / double(n_sub);
                        const double sx = p0[0] + f * dx + n_shift * nx;
                        const double sz = p0[1] + f * dz + n_shift * nz;
                        const int32_t cid = add_point(sx, sz, 0);
                        if (cid >= 0) {
                            if (first_id < 0) first_id = cid;
                            if (n_shift == 0.0 && prev_id >= 0 && cid != prev_id &&
                                std::hypot(pts[cid].x - pts[prev_id].x, pts[cid].z - pts[prev_id].z) < 28.0 * scale_mult) {
                                raw_constraints.push_back({prev_id, cid});
                            }
                        }
                        prev_id = cid;
                    }
                }
                if (n_shift == 0.0 && is_closed && first_id >= 0 && prev_id >= 0 && first_id != prev_id &&
                    std::hypot(pts[first_id].x - pts[prev_id].x, pts[first_id].z - pts[prev_id].z) < 28.0 * scale_mult) {
                    raw_constraints.push_back({prev_id, first_id});
                }
            }
        }
    }

    // 4. 嵌入裸露硬岩山崖/岩脊约束折线（立住真岩石锋利棱角！）
    for (size_t bi = 0; bi < breaklines.size(); ++bi) {
        if (!break_seen[bi]) continue;
        const auto& bl = breaklines[bi];
        int32_t prev_id = -1;
        for (const auto& pt : bl.pts) {
            const int32_t cid = add_point(pt[0], pt[2], 1);
            if (cid >= 0 && prev_id >= 0 && cid != prev_id) {
                raw_constraints.push_back({prev_id, cid});
            }
            prev_id = cid;
        }
    }

    // 5. 非正交旋转抖动六角各向同性背景采样（彻底消灭 0°/45°/90° 米字格，且平地稀、岸崖密！）
    // 旋转 19.3° 黄金偏角晶格：在世界坐标系中无任何水平、垂直或 45° 对角网格排布
    constexpr double kRotRad = 19.3 * kPi / 180.0;
    const double cos_r = std::cos(kRotRad), sin_r = std::sin(kRotRad);

    // 先铺细密近岸/陡坡层（步长 ~5.5m），仅在河槽/漫滩/湖岸/陡岩崖附近落点；再铺中等与平地稀疏层（步长 ~11m, ~22m）
    struct Tier { double step; int mode; };
    const Tier tiers[3] = {
        {5.4 * scale_mult, 0},   // 仅水岸与陡崖带
        {11.2 * scale_mult, 1},  // 起伏山坡与河谷过渡带
        {22.5 * scale_mult, 2}   // 开阔连绵缓坡与台地（大幅省去废顶点）
    };

    const double corners_x[4] = {west, east, east, west};
    const double corners_z[4] = {north, north, south, south};

    for (int ti = 0; ti < 3; ++ti) {
        const double step = tiers[ti].step;
        const double row_h = step * 0.8660254037844386;
        double umin = 1e18, umax = -1e18, vmin = 1e18, vmax = -1e18;
        for (int c = 0; c < 4; ++c) {
            const double u = corners_x[c] * cos_r + corners_z[c] * sin_r;
            const double v = -corners_x[c] * sin_r + corners_z[c] * cos_r;
            umin = std::min(umin, u); umax = std::max(umax, u);
            vmin = std::min(vmin, v); vmax = std::max(vmax, v);
        }
        const int64_t iv0 = int64_t(std::floor(vmin / row_h)) - 1;
        const int64_t iv1 = int64_t(std::ceil(vmax / row_h)) + 1;
        const int64_t iu0 = int64_t(std::floor(umin / step)) - 1;
        const int64_t iu1 = int64_t(std::ceil(umax / step)) + 1;

        for (int64_t iv = iv0; iv <= iv1; ++iv) {
            const double odd_shift = (iv & 1) ? 0.5 * step : 0.0;
            for (int64_t iu = iu0; iu <= iu1; ++iu) {
                const uint64_t h1 = hash_2d(iu, iv, seed + uint64_t(ti) * 1337ull);
                const uint64_t h2 = hash_2d(iv, iu, seed + uint64_t(ti) * 7919ull + 99ull);
                // 蓝噪声抖动消除晶格直线共线性
                const double jx = (hash_unit(h1) - 0.5) * 0.44 * step;
                const double jz = (hash_unit(h2) - 0.5) * 0.44 * row_h;
                const double u = double(iu) * step + odd_shift + jx;
                const double v = double(iv) * row_h + jz;
                const double wx = u * cos_r - v * sin_r;
                const double wz = u * sin_r + v * cos_r;
                if (wx <= west + 0.5 * min_merge_dist || wx >= east - 0.5 * min_merge_dist ||
                    wz <= north + 0.5 * min_merge_dist || wz >= south - 0.5 * min_merge_dist) {
                    continue;
                }
                const auto s = sample_surface(wx, wz);
                if (s.coast_dist_m < -25.0 || s.chan_valley_w > 0.78) continue;

                bool accept = true;
                if (tiers[ti].mode == 0) {
                    accept = (s.zone == 2 || s.zone == 3 || s.zone == 4 || s.zone == 5) ||
                             (s.slope_deg > 22.0) || (s.soil_m < 0.16 && s.slope_deg > 11.5) || (std::abs(s.coast_dist_m) < 35.0);
                } else if (tiers[ti].mode == 1) {
                    accept = (s.zone != 0) || (s.slope_deg > 9.0) || (s.soil_m < 0.24) || (std::abs(s.coast_dist_m) < 90.0);
                }
                if (accept) {
                    add_point(wx, wz, (s.zone == 4) ? 1 : 0, 0.62 * step);
                }
            }
        }
    }

    if (pts.size() < 3) {
        mesh.build_ms = now_ms() - t0;
        return mesh;
    }

    // 6. 执行约束 Delaunay 三角剖分并求值全部顶点连续地质与连续水位属性
    auto raw_tris = constrained_delaunay(pts, raw_constraints);

    const size_t nv = pts.size();
    mesh.xyz.resize(nv * 3);
    mesh.rock_y.resize(nv);
    mesh.soil_m.resize(nv);
    mesh.water_stage_m.resize(nv, -1e9);
    mesh.signed_depth_m.resize(nv, -2.0);
    mesh.water_table_y.resize(nv);
    mesh.normals.resize(nv * 3);
    mesh.lith.resize(nv);
    mesh.mat.resize(nv);
    mesh.hard_vertex.resize(nv);

    std::vector<ContinuousSurfaceSample> samples(nv);
    for (size_t i = 0; i < nv; ++i) {
        const auto s = sample_surface(pts[i].x, pts[i].z);
        samples[i] = s;
        mesh.xyz[i * 3 + 0] = pts[i].x;
        mesh.xyz[i * 3 + 1] = s.ground_y;
        mesh.xyz[i * 3 + 2] = pts[i].z;
        mesh.rock_y[i] = s.rock_y;
        mesh.soil_m[i] = s.soil_m;
        mesh.water_table_y[i] = s.water_table_y;
        mesh.normals[i * 3 + 0] = float(s.nx);
        mesh.normals[i * 3 + 1] = float(s.ny);
        mesh.normals[i * 3 + 2] = float(s.nz);
        mesh.lith[i] = s.bedrock_lith;
        mesh.mat[i] = s.surface_mat;
        mesh.hard_vertex[i] = uint8_t(pts[i].hard || s.zone == 4);

        if (water) {
            const auto [stg, sdep] = evaluate_continuous_water(pts[i].x, pts[i].z, s, *water);
            mesh.water_stage_m[i] = stg;
            mesh.signed_depth_m[i] = sdep;
        }
    }

    // 过滤纯岛外虚空三角形，并计算面几何法线与硬岩山崖折面标记
    mesh.triangles.reserve(raw_tris.size() * 3);
    mesh.face_normals.reserve(raw_tris.size() * 3);
    mesh.hard_face.reserve(raw_tris.size());
    mesh.face_zone.reserve(raw_tris.size());

    for (const auto& tr : raw_tris) {
        const auto& sa = samples[tr[0]];
        const auto& sb = samples[tr[1]];
        const auto& sc = samples[tr[2]];
        if (!sa.land && !sb.land && !sc.land) continue;

        int32_t a = tr[0], b = tr[1], c = tr[2];
        const double ax = mesh.xyz[a * 3], ay = mesh.xyz[a * 3 + 1], az = mesh.xyz[a * 3 + 2];
        double bx = mesh.xyz[b * 3], by = mesh.xyz[b * 3 + 1], bz = mesh.xyz[b * 3 + 2];
        double cx = mesh.xyz[c * 3], cy = mesh.xyz[c * 3 + 1], cz = mesh.xyz[c * 3 + 2];

        // 统一使三角面几何法线朝上（ny > 0）
        double ux = bx - ax, uy = by - ay, uz = bz - az;
        double vx = cx - ax, vy = cy - ay, vz = cz - az;
        double fnx = uy * vz - uz * vy;
        double fny = uz * vx - ux * vz;
        double fnz = ux * vy - uy * vx;
        if (fny < 0.0) {
            std::swap(b, c);
            fnx = -fnx; fny = -fny; fnz = -fnz;
        }
        const double flen = std::hypot(fnx, std::hypot(fny, fnz));
        if (flen <= 1e-10) continue;
        fnx /= flen; fny /= flen; fnz /= flen;

        mesh.triangles.push_back(a);
        mesh.triangles.push_back(b);
        mesh.triangles.push_back(c);
        mesh.face_normals.push_back(float(fnx));
        mesh.face_normals.push_back(float(fny));
        mesh.face_normals.push_back(float(fnz));

        const double mean_soil = (sa.soil_m + sb.soil_m + sc.soil_m) / 3.0;
        const double face_slope_deg = std::acos(std::clamp(fny, 0.0, 1.0)) * 180.0 / kPi;
        const int hard_v_cnt = int(mesh.hard_vertex[a]) + int(mesh.hard_vertex[b]) + int(mesh.hard_vertex[c]);
        // 仅在真正陡立的露岩崖面（>= 26.5°）使用不抹圆面法线，平缓岩台保持光滑，消除跨台面横刺伪影
        const bool is_hard_cliff = (face_slope_deg >= 26.5) &&
                                   ((mean_soil < 0.16) || (hard_v_cnt >= 2 && mean_soil < 0.22));
        mesh.hard_face.push_back(is_hard_cliff ? 1 : 0);

        uint8_t fz = sa.zone;
        if (sb.zone == 1 || sc.zone == 1) fz = 1;
        else if (sb.zone == 3 || sc.zone == 3) fz = 3;
        else if (is_hard_cliff) fz = 4;
        mesh.face_zone.push_back(fz);
    }

    mesh.constrained_edges = std::move(raw_constraints);
    mesh.build_ms = now_ms() - t0;
    return mesh;
}

GeologicalCrossSection IslandBody3D::sample_cross_section(double x0, double z0, double x1, double z1,
                                                          int nx, int ny,
                                                          const WaterMomentState* water) const {
    const double t0 = now_ms();
    GeologicalCrossSection sec;
    sec.x0 = x0; sec.z0 = z0; sec.x1 = x1; sec.z1 = z1;
    sec.length_m = std::hypot(x1 - x0, z1 - z0);
    sec.nx = std::clamp(nx, 16, 1200);
    sec.ny = std::clamp(ny, 16, 600);

    sec.dist_m.resize(sec.nx);
    sec.ground_y.resize(sec.nx);
    sec.rock_y.resize(sec.nx);
    sec.sed_base_y.resize(sec.nx);
    sec.gabbro_base_y.resize(sec.nx);
    sec.skel_top_y.resize(sec.nx);
    sec.bottom_y.resize(sec.nx);
    sec.water_table_y.resize(sec.nx);
    sec.surface_water_y.assign(sec.nx, std::numeric_limits<double>::quiet_NaN());

    double y_lo = 1e18, y_hi = -1e18;
    std::vector<ContinuousSurfaceSample> col_surfs(sec.nx);
    for (int i = 0; i < sec.nx; ++i) {
        const double f = (sec.nx > 1) ? double(i) / double(sec.nx - 1) : 0.0;
        const double x = x0 + f * (x1 - x0);
        const double z = z0 + f * (z1 - z0);
        sec.dist_m[i] = f * sec.length_m;

        const auto s = sample_surface(x, z);
        col_surfs[i] = s;
        sec.ground_y[i] = s.ground_y;
        sec.rock_y[i] = s.rock_y;
        sec.skel_top_y[i] = s.skel_top_y;
        sec.bottom_y[i] = s.land ? s.bottom_y : s.ground_y;
        sec.water_table_y[i] = s.water_table_y;

        const double sc = std::max(1e-6, strat.scale);
        const double sed_bot = std::max(s.skel_top_y, s.strat_top_y - strat.t_sed * sc);
        const double gab_bot = std::max(s.skel_top_y, s.strat_top_y - (strat.t_sed + strat.t_gab) * sc);
        sec.sed_base_y[i] = std::min(s.rock_y, sed_bot);
        sec.gabbro_base_y[i] = std::min(sec.sed_base_y[i], gab_bot);

        if (water && s.land) {
            const auto [stg, sdep] = evaluate_continuous_water(x, z, s, *water);
            if (sdep > 0.005) {
                sec.surface_water_y[i] = stg;
                y_hi = std::max(y_hi, stg);
            }
        }
        if (s.land) {
            y_hi = std::max(y_hi, s.ground_y);
            y_lo = std::min(y_lo, s.bottom_y);
        }
    }

    if (y_lo >= y_hi) {
        y_lo = rim_m - 400.0;
        y_hi = rim_m + 400.0;
    } else {
        const double pad = std::max(15.0, 0.04 * (y_hi - y_lo));
        y_lo -= pad;
        y_hi += pad;
    }
    sec.y_min = y_lo;
    sec.y_max = y_hi;

    sec.mat_grid.assign(size_t(sec.ny) * size_t(sec.nx), SUB_AIR);
    sec.sat_grid.assign(size_t(sec.ny) * size_t(sec.nx), 0);

    for (int i = 0; i < sec.nx; ++i) {
        const auto& surf = col_surfs[i];
        if (!surf.land) continue;
        const double f = (sec.nx > 1) ? double(i) / double(sec.nx - 1) : 0.0;
        const double x = x0 + f * (x1 - x0);
        const double z = z0 + f * (z1 - z0);
        const SpatialBucket* bkt = nullptr;
        if (!buckets.empty()) {
            const int bc = std::clamp(int(std::floor((x - x0_m) / CHUNK_SIZE_M)), 0, bucket_cols - 1);
            const int br = std::clamp(int(std::floor((z - z0_m) / CHUNK_SIZE_M)), 0, bucket_rows - 1);
            bkt = &buckets[size_t(br) * bucket_cols + bc];
        }

        for (int j = 0; j < sec.ny; ++j) {
            const double fy = (sec.ny > 1) ? double(j) / double(sec.ny - 1) : 0.0;
            const double y = y_hi - fy * (y_hi - y_lo);
            if (y > surf.ground_y || y < surf.bottom_y) continue;
            const size_t idx = size_t(j) * sec.nx + i;
            bool sat = (y <= surf.water_table_y);
            uint8_t mat = SUB_AIR;
            bool hit_cavity = false;

            if (bkt) {
                for (int32_t cid : bkt->cavity_ids) {
                    const auto& cv = cavities[cid];
                    for (size_t k = 0; k + 1 < cv.nodes.size(); ++k) {
                        const auto& a = cv.nodes[k];
                        const auto& b = cv.nodes[k + 1];
                        const double vx = b.x - a.x, vy = b.y - a.y, vz = b.z - a.z;
                        const double l2 = vx * vx + vy * vy + vz * vz;
                        const double t = l2 > 1e-9 ? std::clamp(((x - a.x) * vx + (y - a.y) * vy + (z - a.z) * vz) / l2, 0.0, 1.0) : 0.0;
                        const double cx = a.x + t * vx, cy = a.y + t * vy, cz = a.z + t * vz;
                        const double rx = std::max(0.5, a.rx_m + t * (b.rx_m - a.rx_m));
                        const double ry = std::max(0.5, a.ry_m + t * (b.ry_m - a.ry_m));
                        if (cv.kind == 1) {
                            if (y >= surf.rock_y - 2.0 || y <= surf.skel_top_y + 4.0) continue;
                            const double sr = cv.strike_deg * kPi / 180.0, dr = cv.dip_deg * kPi / 180.0;
                            const double hn = -(x - cx) * std::sin(sr) + (z - cz) * std::cos(sr);
                            const double pd = std::abs(hn * std::sin(dr) + (y - cy) * std::cos(dr));
                            if (pd <= rx && std::abs(y - cy) <= ry) {
                                mat = (pd < 0.28 * rx && std::sin(0.08 * x + 0.07 * y - 0.06 * z) > 0.78)
                                          ? (sat ? SUB_CAVE_WATER : SUB_CAVE_AIR)
                                          : SUB_ORE_VEIN;
                                hit_cavity = true;
                                break;
                            }
                        } else {
                            const double rough = 1.0 + 0.14 * std::sin(0.19 * x + 0.13 * z) * std::cos(0.23 * y);
                            const double dh2 = ((x - cx) * (x - cx) + (z - cz) * (z - cz)) / (rx * rx * rough * rough);
                            const double dy = (y - cy) / (y >= cy ? ry * rough : 0.72 * ry);
                            if (dh2 + dy * dy <= 1.0) {
                                const double wd = a.water_depth_m + t * (b.water_depth_m - a.water_depth_m);
                                const bool in_s = (wd > 0.02 && y <= (cy - 0.72 * ry) + wd);
                                mat = (in_s || (cv.kind == 0 && y < surf.water_table_y - 3.0)) ? SUB_CAVE_WATER : SUB_CAVE_AIR;
                                sat = (mat == SUB_CAVE_WATER);
                                hit_cavity = true;
                                break;
                            }
                        }
                    }
                    if (hit_cavity) break;
                }
            }
            if (!hit_cavity) {
                if (y > surf.rock_y) {
                    if (surf.alluvium_m > 0.05 && y <= surf.rock_y + surf.alluvium_m) mat = SUB_ALLUVIUM;
                    else if (surf.talus_m > 0.1 && surf.slope_deg > 24.0) mat = SUB_TALUS;
                    else mat = SUB_REGOLITH;
                } else {
                    const uint8_t li = lith_at(y, surf.strat_top_y, surf.skel_top_y, strat);
                    mat = (li == LI_LIME) ? SUB_LIMESTONE : (li == LI_MARL) ? SUB_MARL :
                          (li == LI_GABBRO) ? SUB_GABBRO : (li == LI_SERP) ? SUB_SERPENTINITE : SUB_PUMICE;
                }
            }
            sec.mat_grid[idx] = mat;
            sec.sat_grid[idx] = sat ? 1 : 0;
        }
    }

    sec.eval_ms = now_ms() - t0;
    return sec;
}

OverviewRaster IslandBody3D::sample_overview_raster(double west, double north, double east, double south,
                                                    int width, int height,
                                                    const WaterMomentState* water) const {
    const double t0 = now_ms();
    OverviewRaster ras;
    ras.width = std::clamp(width, 16, 4096);
    ras.height = std::clamp(height, 16, 4096);
    const size_t total = size_t(ras.width) * size_t(ras.height);
    ras.land.assign(total, 0);
    ras.ground_y.assign(total, 0.0f);
    ras.soil_m.assign(total, 0.0f);
    ras.normals.assign(total * 3, 0.0f);
    ras.hard_mask.assign(total, 0);
    ras.water_depth.assign(total, 0.0f);
    ras.water_cov.assign(total, 0.0f);
    if (!(east > west && south > north) || rows < 4 || cols < 4) return ras;

    const double px_dx = (east - west) / double(ras.width);
    const double px_dz = (south - north) / double(ras.height);
    const double px_rad = 0.55 * std::max(px_dx, px_dz);

    for (int py = 0; py < ras.height; ++py) {
        const double wz = north + (double(py) + 0.5) * px_dz;
        for (int px = 0; px < ras.width; ++px) {
            const double wx = west + (double(px) + 0.5) * px_dx;
            const size_t idx = size_t(py) * ras.width + px;
            const auto s = sample_surface(wx, wz);
            if (!s.land) continue;
            ras.land[idx] = 1;
            ras.ground_y[idx] = float(s.ground_y);
            ras.soil_m[idx] = float(s.soil_m);
            ras.normals[idx * 3 + 0] = float(s.nx);
            ras.normals[idx * 3 + 1] = float(s.ny);
            ras.normals[idx * 3 + 2] = float(s.nz);
            ras.hard_mask[idx] = (s.zone == 4) ? 1 : 0;

            if (!water) continue;
            double best_dep = 0.0;
            double best_cov = 0.0;

            const auto [stg, sdep] = evaluate_continuous_water(wx, wz, s, *water);
            (void)stg;
            if (sdep > 0.0) {
                best_dep = sdep;
                best_cov = std::clamp(sdep / 0.08, 0.35, 1.0);
            }

            // 千米级总览图亚像素河道抗锯齿：若像素半径覆盖当刻湿润河槽，按几何交叠比例保留连续河网脉络
            if (!buckets.empty() && best_cov < 1.0) {
                const int bc = std::clamp(int(std::floor((wx - x0_m) / CHUNK_SIZE_M)), 0, bucket_cols - 1);
                const int br = std::clamp(int(std::floor((wz - z0_m) / CHUNK_SIZE_M)), 0, bucket_rows - 1);
                const auto& bkt = buckets[size_t(br) * bucket_cols + bc];
                for (int32_t code : bkt.reach_segs) {
                    const int rid = code >> 16, sid = code & 0xFFFF;
                    if (size_t(rid) >= water->reach_wet_width_m.size()) continue;
                    const auto& st = reaches[rid].stations;
                    const double vx = st[sid + 1].x - st[sid].x, vz = st[sid + 1].z - st[sid].z;
                    const double len2 = vx * vx + vz * vz;
                    const double t = len2 > 1e-9 ? std::clamp(((wx - st[sid].x) * vx + (wz - st[sid].z) * vz) / len2, 0.0, 1.0) : 0.0;
                    const double qx = st[sid].x + t * vx, qz = st[sid].z + t * vz;
                    const double dist = std::hypot(wx - qx, wz - qz);
                    const double wet_w = (1.0 - t) * water->reach_wet_width_m[rid][sid] + t * water->reach_wet_width_m[rid][sid + 1];
                    const double wet_d = (1.0 - t) * water->reach_max_depth_m[rid][sid] + t * water->reach_max_depth_m[rid][sid + 1];
                    if (wet_d <= 0.02 || wet_w <= 0.3) continue;
                    const double half_w = 0.5 * wet_w;
                    if (dist <= half_w + px_rad) {
                        const double sub_cov = std::clamp((half_w + px_rad - dist) / std::max(1.0, 2.0 * px_rad), 0.0, 1.0) *
                                               std::clamp(wet_w / std::max(2.0, 0.55 * px_dx), 0.32, 1.0);
                        if (sub_cov > best_cov) {
                            best_cov = sub_cov;
                            best_dep = std::max(best_dep, 0.75 * wet_d);
                        }
                    }
                }
            }
            ras.water_depth[idx] = float(best_dep);
            ras.water_cov[idx] = float(best_cov);
        }
    }

    ras.eval_ms = now_ms() - t0;
    return ras;
}

}  // namespace skyisle::island
