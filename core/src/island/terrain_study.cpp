#include "skyisle/island/terrain_study.hpp"
#include "skyisle/island/strat.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <queue>
#include <stdexcept>
#include <unordered_map>

namespace skyisle::island {
namespace {
constexpr int N = 6, K = (N + 1) * (N + 2) / 2;
using V2 = std::array<double, 2>;
using Bary = std::array<double, 3>;
using Index = std::array<int, 3>;
using Weights = std::array<double, 6>;
using Stencil = std::array<Weights, K>;
V2 diff(V2 a, V2 b) {
    return {a[0] - b[0], a[1] - b[1]};
}
double dot(V2 a, V2 b) {
    return a[0] * b[0] + a[1] * b[1];
}
double cross(V2 a, V2 b) {
    return a[0] * b[1] - a[1] * b[0];
}
V2 xy(const LocalNode &n) {
    return {n.x, n.z};
}
double top(const LocalNode &n) {
    return n.rock + n.soil;
}
int index(int i, int j) {
    return j * (N + 1) - j * (j - 1) / 2 + i;
}
double interpolate(Bary p, Bary values) {
    return p[0] * values[0] + p[1] * values[1] + p[2] * values[2];
}

struct Lattice {
    std::array<Bary, K> sites{};
    std::array<Index, N * N> faces{};
    std::array<double, K> mass{}, bubble{};
    Lattice() {
        int f = 0;
        for (int j = 0; j <= N; ++j)
            for (int i = 0; i <= N - j; ++i) {
                const int k = index(i, j);
                sites[k] = {double(N - i - j) / N, double(i) / N, double(j) / N};
                const auto &p = sites[k];
                bubble[k] = std::pow(27 * p[0] * p[1] * p[2], 2);
                if (i + j < N)
                    faces[f++] = {k, index(i + 1, j), index(i, j + 1)};
                if (i + j < N - 1)
                    faces[f++] = {index(i + 1, j), index(i + 1, j + 1), index(i, j + 1)};
            }
        for (auto t : faces)
            for (int k : t)
                mass[k] += 1. / (3 * N * N);
        double integral = 0.;
        for (int k = 0; k < K; ++k)
            integral += mass[k] * bubble[k];
        for (auto &b : bubble)
            b /= integral;
    }
};
const Lattice &lattice() {
    static const Lattice geometry;
    return geometry;
}

// Reduced Clough–Tocher cubic on three centroid subtriangles. Vertex values
// of this correction are zero. Across a soft edge both incident patches use
// the same endpoint slopes and the same linear normal derivative on the edge.
Stencil make_stencil(Bary projection) {
    constexpr std::array<V2, 3> pos = {V2{0, 0}, V2{1, 0}, V2{0, 1}};
    constexpr V2 center = {1. / 3, 1. / 3};
    Stencil out{};
    for (int dof = 0; dof < 6; ++dof) {
        std::array<V2, 3> g{};
        g[dof / 2][dof % 2] = 1.;
        Bary toward{}, from_center{}, left{}, right{}, middle{};
        for (int a = 0; a < 3; ++a)
            toward[a] = dot(g[a], diff(center, pos[a])) / 3;
        for (int a = 0; a < 3; ++a) {
            int b = (a + 1) % 3;
            V2 edge = diff(pos[b], pos[a]),
               to_center = diff(center, {(pos[a][0] + pos[b][0]) * .5, (pos[a][1] + pos[b][1]) * .5});
            const double ga = dot(g[a], edge), gb = dot(g[b], edge);
            left[a] = ga / 3;
            right[a] = -gb / 3;
            const double mid_height = (ga - gb) / 8;
            const double transverse =
                .5 * (dot(g[a], to_center) + dot(g[b], to_center)) - .75 * (ga + gb) * projection[a];
            middle[a] = 2 * (mid_height + transverse / 3) - .5 * (toward[a] + toward[b]);
        }
        for (int a = 0; a < 3; ++a)
            from_center[a] = (toward[a] + middle[a] + middle[(a + 2) % 3]) / 3;
        const double central = (from_center[0] + from_center[1] + from_center[2]) / 3;
        double mean = 0.;
        for (int k = 0; k < K; ++k) {
            const Bary &w = lattice().sites[k];
            const int far = int(std::min_element(w.begin(), w.end()) - w.begin()), a = (far + 1) % 3,
                      b = (far + 2) % 3;
            const double p = w[a] - w[far], q = w[b] - w[far], r = 3 * w[far];
            out[k][dof] = 3 * p * p * q * left[a] + 3 * p * q * q * right[a] +
                          3 * r * (p * p * toward[a] + q * q * toward[b]) + 6 * p * q * r * middle[a] +
                          3 * r * r * (p * from_center[a] + q * from_center[b]) + r * r * r * central;
            mean += lattice().mass[k] * out[k][dof];
        }
        // Zero value and first derivative on the macro edges. The discrete
        // integral uses the actual delivered facets, preserving loose volume
        // per original triangle, including nonuniform and hanging-edge fans.
        for (int k = 0; k < K; ++k)
            out[k][dof] -= mean * lattice().bubble[k];
    }
    return out;
}

struct Face {
    Index ids;
    int shape = 0;
    Weights dof{};
    Bary measured{};
};
struct Site {
    V2 gradient{};
    double gain = 1., support = 1.;
    int anchors = 0;
};

// Positive sublevel area and the integral of its water column, per unit area.
V2 wet_measure(Bary d) {
    std::sort(d.begin(), d.end());
    const auto [a, b, c] = d;
    if (c <= 0)
        return {0, 0};
    if (a >= 0)
        return {1, (a + b + c) / 3};
    if (b <= 0) {
        const double part = (c / (c - a)) * (c / (c - b));
        return {part, part * c / 3};
    }
    const double f = b / (b - a), g = c / (c - a);
    return {f + g * (1 - f), (g * (b + c) + (1 - g) * f * b) / 3};
}

void limit(double available, const Bary &changes, double &gain) {
    double loss = 0.;
    for (double c : changes)
        loss -= std::min(0., c);
    if (loss > available && loss > 0.)
        gain = std::min(gain, std::max(0., available / loss));
}
uint64_t bin_key(int x, int z) {
    return (uint64_t(uint32_t(x)) << 32) | uint32_t(z);
}
uint64_t edge_key(int a, int b) {
    return bin_key(std::min(a, b), std::max(a, b));
}

// Directional curvature changes with section azimuth. Fold reversed edges
// together, retaining enough precision to identify parallel survey lines.
int section_direction(V2 d) {
    constexpr int half_turn = 10000000;
    int angle = int(std::lround(std::atan2(d[1], d[0]) * half_turn / std::acos(-1.)));
    return (angle + half_turn) % half_turn;
}

struct CurvatureWindow {
    std::vector<double> samples;
    V2 lo{INFINITY, INFINITY}, hi{-INFINITY, -INFINITY};
    double median = 0.;
    void add(V2 center, double value) {
        samples.push_back(value);
        for (int j = 0; j < 2; ++j) {
            lo[j] = std::min(lo[j], center[j]);
            hi[j] = std::max(hi[j], center[j]);
        }
    }
    void finish() {
        std::sort(samples.begin(), samples.end());
        median = (samples[(samples.size() - 1) / 2] + samples[samples.size() / 2]) * .5;
    }
    bool brackets(V2 center) const {
        return samples.size() >= 2 && center[0] >= lo[0] && center[0] <= hi[0] &&
               center[1] >= lo[1] && center[1] <= hi[1];
    }
};

// Unit height at the actual edge midpoint. The edge trace has zero end
// gradients; its transverse derivative is zero on that edge from either
// side. Both derivatives vanish on the other two edges. Subtracting the
// interior bubble preserves the delivered triangle's exact material stock.
std::array<Bary, K> observed_basis(Bary proj) {
    std::array<Bary, K> out{};
    for (int e = 0; e < 3; ++e) {
        double alpha = .5 + 3 * proj[e], mean = 0.;
        for (int k = 0; k < K; ++k) {
            auto w = lattice().sites[k];
            double a = w[e], b = w[(e + 1) % 3], c = w[(e + 2) % 3];
            out[k][e] = 64 * a * a * b * b * (a * b + 3 * c * ((1 - alpha) * b + alpha * a));
            mean += out[k][e] * lattice().mass[k];
        }
        for (int k = 0; k < K; ++k)
            out[k][e] -= mean * lattice().bubble[k];
    }
    return out;
}

double admissible(const Bary &heights, V2 drainage, const std::array<double, K> &present,
                  const std::array<double, K> &cover, const std::array<Bary, K> &deltas) {
    double cap = 1.;
    for (int k = 0; k < K; ++k)
        limit(cover[k], deltas[k], cap);
    // Preserve the surveyed fall direction inside the parent. Arbitrary
    // diagonals introduced only for display/integration need not be divides.
    const double slope2 = drainage[0] * (heights[1] - heights[0]) + drainage[1] * (heights[2] - heights[0]);
    if (slope2 > 0.)
        for (auto t : lattice().faces) {
            int a = t[0], b = t[1], c = t[2];
            const auto &q = lattice().sites;
            V2 u = {q[b][1] - q[a][1], q[b][2] - q[a][2]}, v = {q[c][1] - q[a][1], q[c][2] - q[a][2]};
            const double det = cross(u, v), wb = cross(drainage, v) / det, wc = cross(u, drainage) / det;
            Bary change{};
            for (int j = 0; j < 3; ++j)
                change[j] = wb * (deltas[b][j] - deltas[a][j]) + wc * (deltas[c][j] - deltas[a][j]);
            limit(std::max(0., slope2 + wb * (present[b] - present[a]) + wc * (present[c] - present[a])), change,
                  cap);
        }
    // Original nonlevel boundary paths remain monotone at all six stations.
    for (int e = 0; e < 3; ++e) {
        double dz = (heights[(e + 1) % 3] - heights[e]) / N;
        if (dz == 0.)
            continue;
        auto at = [&](int j) { return e == 0 ? index(j, 0) : e == 1 ? index(N - j, j) : index(0, N - j); };
        double sign = dz > 0 ? 1. : -1.;
        for (int j = 0; j < N; ++j) {
            int a = at(j), b = at(j + 1);
            Bary change{};
            for (int k = 0; k < 3; ++k)
                change[k] = sign * (deltas[b][k] - deltas[a][k]);
            limit(std::max(0., sign * (dz + present[b] - present[a])), change, cap);
        }
    }
    return cap;
}
V2 gradient_direction(V2 e, V2 f, Bary h) {
    const double aa = dot(e, e), ab = dot(e, f), bb = dot(f, f), det = cross(e, f);
    const double u = h[1] - h[0], v = h[2] - h[0];
    return {(bb * u - ab * v) / (det * det), (aa * v - ab * u) / (det * det)};
}
} // namespace

struct TerrainStudy::Impl {
    const LocalMesh &bed;
    std::vector<Site> sites;
    std::vector<Face> faces;
    std::vector<Stencil> stencils;
    std::vector<std::array<Bary, K>> observed_stencils;
    std::unordered_map<uint64_t, std::vector<int>> bins;
    std::array<double, 6> box;
    std::array<double, 3> middle{};
    size_t full = 0, partial = 0;
    std::array<size_t, 3> observation_counts{};
    Impl(const LocalMesh &m, const std::vector<std::array<int, 2>> &observations,
         const std::vector<std::array<double, 4>> &values)
        : bed(m), sites(m.nodes.size()) {
        if (m.hydraulic || m.nodes.empty() || m.triangles.empty() || !(m.source_res > 0))
            throw std::invalid_argument("地形调查需要有效的原生岩土床面");
        if (observations.size() != values.size())
            throw std::invalid_argument("岩土边观测数量不符");
        for (size_t i = 0; i < observations.size(); ++i) {
            const auto [a, b] = observations[i];
            const auto h = values[i];
            if (a < 0 || b < 0 || a == b || size_t(a) >= m.nodes.size() || size_t(b) >= m.nodes.size() ||
                h[3] < 0 || !std::all_of(h.begin(), h.end(), [](double v) { return std::isfinite(v); }))
                throw std::invalid_argument("无效的同址岩土观测");
        }
        box = {INFINITY, INFINITY, INFINITY, -INFINITY, -INFINITY, -INFINITY};
        for (size_t i = 0; i < m.nodes.size(); ++i) {
            const auto &n = m.nodes[i];
            const double h = top(n);
            for (int k = 0; k < 3; ++k) {
                double q = k == 0 ? n.x : k == 1 ? h : n.z;
                box[k] = std::min(box[k], q);
                box[k + 3] = std::max(box[k + 3], q);
            }
            auto &site = sites[i];
            if (n.boundary)
                site.anchors |= Rim;
            if (n.soil <= 0.)
                site.anchors |= Rock;
            double xx = 0, xz = 0, zz = 0, bx = 0, bz = 0;
            std::vector<std::pair<double, int>> ring;
            for (int p = m.offsets[i]; p < m.offsets[i + 1]; ++p) {
                const auto &other = m.nodes[m.adjacent[p]];
                const V2 v = diff(xy(other), xy(n));
                const double w = 1. / dot(v, v), dh = top(other) - h;
                // The coarse slope is the predictor. A fine midpoint tests
                // it and constrains its own edge; it must not train this slope.
                xx += w * v[0] * v[0];
                xz += w * v[0] * v[1];
                zz += w * v[1] * v[1];
                bx += w * v[0] * dh;
                bz += w * v[1] * dh;
                if (dh != 0.)
                    ring.emplace_back(std::atan2(v[1], v[0]), dh > 0 ? 1 : -1);
            }
            std::sort(ring.begin(), ring.end());
            int turns = 0;
            for (size_t j = 0; j < ring.size(); ++j)
                turns += ring[j].second != ring[(j + 1) % ring.size()].second;
            const double det = xx * zz - xz * xz;
            if (turns != 2 || !(det > 0))
                site.anchors |= Critical;
            else
                site.gradient = {(zz * bx - xz * bz) / det, (xx * bz - xz * bx) / det};
        }
        // An equal-height ridge, thalweg, or flat platform must not become a
        // lower pass. Equal edges with a downhill and an uphill flank are
        // regular contours; they do not establish a geological breakline.
        std::unordered_map<uint64_t, unsigned> flat;
        for (const auto &t : m.triangles) {
            Index ids = {t.a, t.b, t.c};
            for (int k = 0; k < 3; ++k) {
                int u = ids[k], v = ids[(k + 1) % 3];
                double h = top(m.nodes[u]);
                if (h != top(m.nodes[v]))
                    continue;
                if (u > v)
                    std::swap(u, v);
                double flank = top(m.nodes[ids[(k + 2) % 3]]) - h;
                flat[bin_key(u, v)] |= flank < 0 ? 1u : flank > 0 ? 2u : 4u;
            }
        }
        std::vector<V2> tangent(sites.size());
        for (auto e : flat)
            if (e.second != 3) {
                int u = int(e.first >> 32), v = int(uint32_t(e.first));
                V2 dir = diff(xy(m.nodes[v]), xy(m.nodes[u]));
                double length = std::hypot(dir[0], dir[1]);
                dir = {dir[0] / length, dir[1] / length};
                for (int k : {u, v}) {
                    auto &site = sites[k];
                    // A level pass fixes the tangential derivative. A covered
                    // slope may still round across it. Two nonparallel equal
                    // grades require a horizontal tangent, just like a soil crest.
                    if (site.anchors & FlatGate) {
                        if (std::abs(cross(dir, tangent[k])) > 1e-10)
                            site.gradient = {};
                    } else {
                        tangent[k] = dir;
                        double along = dot(site.gradient, dir);
                        site.gradient = diff(site.gradient, {along * dir[0], along * dir[1]});
                        site.anchors |= FlatGate;
                    }
                }
            }
        for (auto &s : sites)
            if (s.anchors & (Rock | Rim))
                s.gain = 0.;
        if (!observations.empty())
            support_from_profiles(observations, values);
        std::map<Bary, int> shapes;
        faces.reserve(m.triangles.size());
        for (const auto &t : m.triangles) {
            Face f{{t.a, t.b, t.c}};
            V2 p[3] = {xy(m.nodes[t.a]), xy(m.nodes[t.b]), xy(m.nodes[t.c])};
            Bary proj{}, h{}, soil{};
            for (int j = 0; j < 3; ++j) {
                int next = (j + 1) % 3;
                V2 e = diff(p[next], p[j]);
                proj[j] = (dot(diff(p[(j + 2) % 3], p[j]), e) / dot(e, e) - .5) / 3.;
                h[j] = top(m.nodes[f.ids[j]]);
                soil[j] = m.nodes[f.ids[j]].soil;
            }
            auto inserted = shapes.emplace(proj, int(stencils.size()));
            if (inserted.second) {
                stencils.push_back(make_stencil(proj));
                observed_stencils.push_back(observed_basis(proj));
            }
            f.shape = inserted.first->second;
            for (int j = 0; j < 3; ++j)
                if (!(sites[f.ids[j]].anchors & (Rock | Rim))) {
                    const auto &g = sites[f.ids[j]].gradient;
                    const double strength = sites[f.ids[j]].support;
                    // A mixed soil/outcrop edge has no surveyed pinch-out
                    // location. Preserve its chord, while the covered edge
                    // of the same face can still follow its inferred slope.
                    Bary departure{};
                    for (int k = 0; k < 3; ++k)
                        if (k != j && !(sites[f.ids[k]].anchors & (Rock | Rim)))
                            departure[k] = dot(g, diff(p[k], p[j])) - (h[k] - h[j]);
                    f.dof[2 * j] = strength * (departure[1] - departure[0]);
                    f.dof[2 * j + 1] = strength * (departure[2] - departure[0]);
                }
            double cap = 1.;
            if (f.dof != Weights{}) {
                std::array<Bary, K> deltas{};
                std::array<double, K> cover{}, present{};
                for (int k = 0; k < K; ++k) {
                    const auto &s = stencils[f.shape][k];
                    for (int j = 0; j < 3; ++j)
                        deltas[k][j] = s[2 * j] * f.dof[2 * j] + s[2 * j + 1] * f.dof[2 * j + 1];
                    cover[k] = interpolate(lattice().sites[k], soil);
                }
                cap = admissible(h, gradient_direction(diff(p[1], p[0]), diff(p[2], p[0]), h), present, cover,
                                 deltas);
                for (int v : f.ids)
                    sites[v].gain = std::min(sites[v].gain, cap);
            }
            int id = int(faces.size());
            faces.push_back(f);
            for (int z = bin(std::min({p[0][1], p[1][1], p[2][1]}));
                 z <= bin(std::max({p[0][1], p[1][1], p[2][1]})); ++z)
                for (int x = bin(std::min({p[0][0], p[1][0], p[2][0]}));
                     x <= bin(std::max({p[0][0], p[1][0], p[2][0]})); ++x)
                    bins[bin_key(x, z)].push_back(id);
        }
        double nearest = INFINITY;
        for (size_t i = 0; i < sites.size(); ++i) {
            const auto &n = m.nodes[i];
            double d = std::hypot(n.x - (box[0] + box[3]) * .5, n.z - (box[2] + box[5]) * .5);
            if (d < nearest) {
                nearest = d;
                middle = {n.x, top(n), n.z};
            }
        }
        for (auto &f : faces)
            for (int j = 0; j < 6; ++j)
                f.dof[j] *= sites[f.ids[j / 2]].gain;
        for (auto &s : sites) {
            s.gain *= s.support;
            full += s.gain == 1.;
            partial += s.gain > 0. && s.gain < 1.;
        }
        register_observations(observations, values, flat);
    }
    void support_from_profiles(const std::vector<std::array<int, 2>> &edges,
                               const std::vector<std::array<double, 4>> &values) {
        // A fitted tangent is an inference. Test its midpoint departure
        // against registered profiles in this source cell and its neighbours,
        // on the same underlying rock. The weighted median minimizes absolute
        // profile error for a shared slope-strength in [0,1]. Withheld blocks
        // are never included; remote islands still have a slope-only trial.
        std::map<Index, std::vector<V2>> data;
        auto lith = [&](const LocalNode &n) {
            return bed.strat.on ? int(lith_at(n.rock, n.top, n.floor, bed.strat)) : 0;
        };
        for (size_t i = 0; i < edges.size(); ++i) {
            auto [u, v] = edges[i];
            const auto h = values[i];
            const auto &a = bed.nodes[u];
            const auto &b = bed.nodes[v];
            if (h[3] <= 0 || a.soil <= 0 || b.soil <= 0 || lith(a) != lith(b) || a.boundary || b.boundary)
                continue;
            double predict = dot(diff(sites[u].gradient, sites[v].gradient), diff(xy(b), xy(a))) / 8;
            double observed = ((h[1] - h[0]) + (h[1] - h[2])) * .5;
            if (std::abs(predict) <= 64 * std::numeric_limits<double>::epsilon() * std::max(1., std::abs(h[1])))
                continue;
            data[{bin((a.x + b.x) * .5), bin((a.z + b.z) * .5), lith(a)}].push_back(
                {observed / predict, std::abs(predict)});
        }
        std::map<Index, double> fit;
        for (size_t i = 0; i < sites.size(); ++i) {
            if (!sites[i].gain)
                continue;
            const auto &n = bed.nodes[i];
            Index key = {bin(n.x), bin(n.z), lith(n)};
            auto entry = fit.emplace(key, 1.);
            if (entry.second) {
                std::vector<V2> nearby;
                for (int dx = -1; dx <= 1; ++dx)
                    for (int dz = -1; dz <= 1; ++dz) {
                        auto it = data.find({key[0] + dx, key[1] + dz, key[2]});
                        if (it != data.end())
                            nearby.insert(nearby.end(), it->second.begin(), it->second.end());
                    }
                if (!nearby.empty()) {
                    std::sort(nearby.begin(), nearby.end());
                    double total = 0., running = 0.;
                    for (auto v : nearby)
                        total += v[1];
                    for (auto v : nearby) {
                        running += v[1];
                        if (2 * running >= total) {
                            entry.first->second = std::clamp(v[0], 0., 1.);
                            break;
                        }
                    }
                }
            }
            sites[i].support = entry.first->second;
        }
    }
    void register_observations(const std::vector<std::array<int, 2>> &edges,
                               const std::vector<std::array<double, 4>> &values,
                               const std::unordered_map<uint64_t, unsigned> &gates) {
        struct Observation {
            double offset, gain = 1.;
            bool seen = false, allowed = true, surveyed = true;
        };
        std::unordered_map<uint64_t, Observation> obs;
        using Window = std::array<int, 4>; // parent X, Z, underlying rock, section azimuth
        std::map<Window, CurvatureWindow> windows;
        auto lith = [&](const LocalNode &n) {
            return bed.strat.on ? int(lith_at(n.rock, n.top, n.floor, bed.strat)) : 0;
        };
        auto key_at = [&](V2 center, int rock, V2 d) {
            return Window{bin(center[0]), bin(center[1]), rock, section_direction(d)};
        };
        auto soft_edge = [&](int u, int v) {
            return !((sites[u].anchors | sites[v].anchors) & (Rock | Rim));
        };
        observation_counts[0] = edges.size();
        for (size_t i = 0; i < edges.size(); ++i) {
            auto [u, v] = edges[i];
            auto h = values[i];
            const auto key = edge_key(u, v);
            auto gate = gates.find(key);
            bool allowed = h[3] > 0 && soft_edge(u, v) && (gate == gates.end() || gate->second == 3);
            double offset = (h[1] - h[0]) * .5 + (h[1] - h[2]) * .5;
            if (!obs.emplace(key, Observation{offset, 1., false, allowed}).second)
                throw std::invalid_argument("岩土边观测重复");
            const auto &a = bed.nodes[u], &b = bed.nodes[v];
            if (!allowed || lith(a) != lith(b))
                continue;
            V2 center{(a.x + b.x) * .5, (a.z + b.z) * .5}, d = diff(xy(b), xy(a));
            Window w = key_at(center, lith(a), d);
            // Midpoint departure from a chord scales with the squared length
            // on a locally quadratic section. Retain the sign and physical units.
            const double curvature = offset / dot(d, d);
            for (int dx = -1; dx <= 1; ++dx)
                for (int dz = -1; dz <= 1; ++dz)
                    windows[{w[0] + dx, w[1] + dz, w[2], w[3]}].add(center, curvature);
        }
        if (obs.empty())
            return;
        for (auto &item : windows)
            item.second.finish();
        for (const auto &edge : bed.edges) {
            const int u = edge.a, v = edge.b;
            const auto key = edge_key(u, v);
            if (!soft_edge(u, v) || obs.count(key))
                continue;
            const auto &a = bed.nodes[u], &b = bed.nodes[v];
            auto gate = gates.find(key);
            if ((gate != gates.end() && gate->second != 3) || lith(a) != lith(b))
                continue;
            V2 center{(a.x + b.x) * .5, (a.z + b.z) * .5}, d = diff(xy(b), xy(a));
            auto window = windows.find(key_at(center, lith(a), d));
            if (window == windows.end() || !window->second.brackets(center))
                continue;
            double chord = top(b) - top(a);
            const auto &s = sites[u], &t = sites[v];
            double coarse = (s.gain * (dot(s.gradient, d) - chord) - t.gain * (dot(t.gradient, d) - chord)) / 8.;
            double roundoff = 64 * std::numeric_limits<double>::epsilon() * std::max({1.,std::abs(top(a)),std::abs(top(b))});
            if (std::abs(coarse) <= roundoff)
                continue;
            double offset = window->second.median * dot(d, d);
            if (coarse * offset <= 0.)
                offset = 0.; // conflicting evidence supports only the known chord
            obs.emplace(key, Observation{offset, 1., false, true, false});
        }
        for (auto &f : faces) {
            std::array<Observation *, 3> source{};
            Bary heights{}, soils{};
            for (int j = 0; j < 3; ++j) {
                int u = f.ids[j], v = f.ids[(j + 1) % 3];
                heights[j] = top(bed.nodes[u]);
                soils[j] = bed.nodes[u].soil;
                auto it = obs.find(edge_key(u, v));
                if (it == obs.end())
                    continue;
                auto &o = it->second;
                o.seen = true;
                if (!o.allowed)
                    continue;
                source[j] = &o;
                const int mid = j == 0 ? index(N / 2, 0) : j == 1 ? index(N / 2, N / 2) : index(0, N / 2);
                f.measured[j] = o.offset - change(f, mid, false);
            }
            if (f.measured == Bary{})
                continue;
            std::array<Bary, K> deltas{};
            std::array<double, K> present{}, cover{};
            for (int k = 0; k < K; ++k) {
                present[k] = change(f, k, false);
                cover[k] = interpolate(lattice().sites[k], soils) + present[k];
                for (int j = 0; j < 3; ++j)
                    deltas[k][j] = observed_stencils[f.shape][k][j] * f.measured[j];
            }
            V2 a = xy(bed.nodes[f.ids[0]]);
            V2 direction =
                gradient_direction(diff(xy(bed.nodes[f.ids[1]]), a), diff(xy(bed.nodes[f.ids[2]]), a), heights);
            const double cap = admissible(heights, direction, present, cover, deltas);
            for (auto *o : source)
                if (o)
                    o->gain = std::min(o->gain, cap);
        }
        for (const auto &kv : obs) {
            const auto &o = kv.second;
            if (!o.seen)
                throw std::invalid_argument("观测不在登记的三角网边上");
            if (!o.surveyed)
                continue;
            observation_counts[1] += o.allowed;
            observation_counts[2] += o.allowed && o.gain > 0.;
        }
        for (auto &f : faces)
            if (f.measured != Bary{})
                for (int j = 0; j < 3; ++j)
                    if (f.measured[j] != 0.)
                        f.measured[j] *= obs.at(edge_key(f.ids[j], f.ids[(j + 1) % 3])).gain;
    }
    int bin(double value) const {
        return int(std::floor(value / bed.source_res));
    }
    std::vector<int> window(const std::array<double, 4> &b, size_t budget) const {
        std::vector<int> ids;
        if (!(b[0] < b[2] && b[1] < b[3]) || !std::isfinite(b[0] + b[1] + b[2] + b[3]))
            throw std::invalid_argument("地形窗口坐标无效");
        if (b[2] < box[0] || b[0] > box[3] || b[3] < box[2] || b[1] > box[5])
            return ids;
        for (int z = bin(std::max(b[1], box[2])); z <= bin(std::min(b[3], box[5])); ++z)
            for (int x = bin(std::max(b[0], box[0])); x <= bin(std::min(b[2], box[3])); ++x) {
                auto i = bins.find(bin_key(x, z));
                if (i != bins.end())
                    ids.insert(ids.end(), i->second.begin(), i->second.end());
            }
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        ids.erase(std::remove_if(ids.begin(), ids.end(),
                                 [&](int id) {
                                     auto t = faces[id].ids;
                                     auto &a = bed.nodes[t[0]];
                                     auto &c = bed.nodes[t[1]];
                                     auto &d = bed.nodes[t[2]];
                                     return std::max({a.x, c.x, d.x}) < b[0] || std::min({a.x, c.x, d.x}) > b[2] ||
                                            std::max({a.z, c.z, d.z}) < b[1] || std::min({a.z, c.z, d.z}) > b[3];
                                 }),
                  ids.end());
        if (ids.size() > budget)
            throw std::length_error("调查范围过大，请放大后查看曲面");
        return ids;
    }
    Bary weights(const Face &f, double x, double z) const {
        V2 a = xy(bed.nodes[f.ids[0]]), u = diff(xy(bed.nodes[f.ids[1]]), a), v = diff(xy(bed.nodes[f.ids[2]]), a),
           d = diff({x, z}, a);
        double det = cross(u, v), p = cross(d, v) / det, q = cross(u, d) / det;
        return {1 - p - q, p, q};
    }
    double change(const Face &f, int k, bool measured = true) const {
        const auto &w = stencils[f.shape][k];
        double d = 0;
        for (int i = 0; i < 6; ++i)
            d += w[i] * f.dof[i];
        if (measured)
            for (int i = 0; i < 3; ++i)
                d += observed_stencils[f.shape][k][i] * f.measured[i];
        return d;
    }
};

TerrainStudy::TerrainStudy(const LocalMesh &m) : TerrainStudy(m, {}, {}) {}
TerrainStudy::TerrainStudy(const LocalMesh &m, const std::vector<std::array<int, 2>> &edges,
                           const std::vector<std::array<double, 4>> &values)
    : impl(std::make_unique<Impl>(m, edges, values)) {}
TerrainStudy::~TerrainStudy() = default;
std::array<double, 6> TerrainStudy::bounds() const {
    return impl->box;
}
std::array<double, 3> TerrainStudy::center() const {
    return impl->middle;
}
std::array<size_t, 4> TerrainStudy::counts() const {
    return {impl->sites.size(), impl->faces.size(), impl->full, impl->partial};
}
std::array<size_t, 3> TerrainStudy::observation_counts() const {
    return impl->observation_counts;
}

TerrainStudy::Sample TerrainStudy::sample(double x, double z) const {
    Sample out;
    out.x = x;
    out.z = z;
    const auto &p = *impl;
    if (!std::isfinite(x + z) || x < p.box[0] || x > p.box[3] || z < p.box[2] || z > p.box[5])
        return out;
    auto found = p.bins.find(bin_key(p.bin(x), p.bin(z)));
    if (found == p.bins.end())
        return out;
    for (int id : found->second) {
        const Face &f = p.faces[id];
        Bary w = p.weights(f, x, z);
        if (*std::min_element(w.begin(), w.end()) < -1e-10)
            continue;
        for (auto &b : w)
            b = b < 1e-11 ? 0. : std::min(1., b);
        const double sum = w[0] + w[1] + w[2];
        for (auto &b : w)
            b /= sum;
        double u = std::clamp(w[1] * N, 0., double(N)), v = std::clamp(w[2] * N, 0., double(N));
        int i = int(u), j = int(v);
        if (i + j >= N) {
            if (i > 0)
                --i;
            else
                --j;
        }
        u -= i;
        v -= j;
        Index micro = {index(i, j), index(i + 1, j), index(i, j + 1)};
        Bary b = {1 - u - v, u, v};
        if (u + v > 1. && i + j < N - 1) {
            micro = {index(i + 1, j + 1), index(i, j + 1), index(i + 1, j)};
            b = {u + v - 1, 1 - u, 1 - v};
        }
        Bary base{}, fine{};
        std::array<V2, 3> pos{};
        double layer_top = 0., floor = 0.;
        for (int k = 0; k < 3; ++k) {
            const int site = f.ids[k];
            const auto &n = p.bed.nodes[site];
            out.reference += w[k] * top(n);
            out.rock += w[k] * n.rock;
            out.strength += w[k] * p.sites[site].gain;
            layer_top += w[k] * n.top;
            floor += w[k] * n.floor;
            if (w[k] > 1e-9)
                out.anchors |= p.sites[site].anchors;
            for (int j_ = 0; j_ < 3; ++j_) {
                double a = lattice().sites[micro[j_]][k];
                base[j_] += a * top(n);
                pos[j_][0] += a * n.x;
                pos[j_][1] += a * n.z;
            }
        }
        for (int k = 0; k < 3; ++k)
            fine[k] = base[k] + p.change(f, micro[k]);
        auto slope = [&](Bary h) {
            V2 e = diff(pos[1], pos[0]), g = diff(pos[2], pos[0]);
            double h1 = h[1] - h[0], h2 = h[2] - h[0];
            return std::atan(std::hypot(h1 * g[1] - h2 * e[1], e[0] * h2 - g[0] * h1) / std::abs(cross(e, g))) *
                   180. / 3.14159265358979323846;
        };
        out.trial = interpolate(b, fine);
        out.reference_slope = slope(base);
        out.trial_slope = slope(fine);
        out.face = id;
        if (p.bed.strat.on)
            out.lithology = lith_at(out.rock, layer_top, floor, p.bed.strat);
        break;
    }
    return out;
}

TerrainStudy::Map TerrainStudy::map(const std::array<double, 4> &box, bool overview, double level) const {
    const auto &p = *impl;
    Map out;
    auto add = [&](double x, double z, double h, double d, double rock, double gain, double clearance) {
        const auto &o = p.middle;
        out.vertices.insert(out.vertices.end(), {float(x - o[0]), float(z - o[2]), float(h - o[1]), float(d),
                                                 float(rock - o[1]), float(gain), float(clearance)});
    };
    if (overview) {
        out.vertices.reserve(p.sites.size() * 7);
        out.triangles.reserve(p.faces.size() * 3);
        for (size_t i = 0; i < p.sites.size(); ++i) {
            const auto &n = p.bed.nodes[i];
            add(n.x, n.z, top(n), 0., n.rock, p.sites[i].gain, 0.);
        }
        // A common low-detail preview for both modes. Keep the control
        // vertices and one real canonical centroid wherever curvature is
        // resolved; exact section, picking and outlet reads use all 36 faces.
        for (size_t i = 0; i < p.faces.size(); ++i) {
            const auto &f = p.faces[i];
            const auto &t = p.bed.triangles[i];
            out.area += t.area;
            const uint32_t a = f.ids[0], b = f.ids[1], c = f.ids[2];
            const auto &u = p.bed.nodes[a];
            const auto &v = p.bed.nodes[b];
            const auto &w = p.bed.nodes[c];
            const double d = p.change(f, index(N / 3, N / 3)), h = (top(u) + top(v) + top(w)) / 3;
            out.max_change = std::max(out.max_change, std::abs(d));
            if (std::abs(d) <= 64 * std::numeric_limits<double>::epsilon() * std::max(1., std::abs(h))) {
                out.triangles.insert(out.triangles.end(), {a, b, c});
                continue;
            }
            const uint32_t k = uint32_t(out.vertices.size() / 7);
            add((u.x + v.x + w.x) / 3, (u.z + v.z + w.z) / 3, h, d, (u.rock + v.rock + w.rock) / 3,
                (p.sites[a].gain + p.sites[b].gain + p.sites[c].gain) / 3, 0.);
            out.triangles.insert(out.triangles.end(), {a, b, k, b, c, k, c, a, k});
        }
        out.parents = p.faces.size();
        return out;
    }
    for (int id : p.window(box, 30000)) {
        const auto &f = p.faces[id];
        Bary x{}, z{}, h{}, rock{}, gain{};
        for (int j = 0; j < 3; ++j) {
            const auto &n = p.bed.nodes[f.ids[j]];
            x[j] = n.x;
            z[j] = n.z;
            h[j] = top(n);
            rock[j] = n.rock;
            gain[j] = p.sites[f.ids[j]].gain;
        }
        ++out.parents;
        const uint32_t start = uint32_t(out.vertices.size() / 7);
        std::array<double, K> raw_depth{}, trial_depth{};
        Bary head{};
        if (std::isfinite(level))
            for (int j = 0; j < 3; ++j)
                head[j] = level - h[j];
        const double area = p.bed.triangles[id].area;
        out.area += area;
        double balance = 0.;
        for (int k = 0; k < K; ++k) {
            const auto &w = lattice().sites[k];
            const double d = p.change(f, k);
            raw_depth[k] = interpolate(w, head);
            trial_depth[k] = raw_depth[k] - d;
            balance += lattice().mass[k] * d;
            out.max_change = std::max(out.max_change, std::abs(d));
            add(interpolate(w, x), interpolate(w, z), interpolate(w, h), d, interpolate(w, rock),
                interpolate(w, gain), -raw_depth[k]);
        }
        out.max_volume_error = std::max(out.max_volume_error, std::abs(balance * area));
        for (Index t : lattice().faces) {
            for (int i : t)
                out.triangles.push_back(start + i);
            if (!std::isfinite(level))
                continue;
            V2 r = wet_measure({raw_depth[t[0]], raw_depth[t[1]], raw_depth[t[2]]});
            V2 c = wet_measure({trial_depth[t[0]], trial_depth[t[1]], trial_depth[t[2]]});
            for (int j = 0; j < 2; ++j) {
                out.reference_slice[j] += area * r[j] / (N * N);
                out.trial_slice[j] += area * c[j] / (N * N);
            }
        }
    }
    return out;
}

std::array<double, 4> TerrainStudy::outlet(double x, double z, double span) const {
    if (!(span > 0 && span <= 1000))
        throw std::invalid_argument("局部出口窗口应在 0～1000 米内");
    const auto probe = sample(x, z);
    if (probe.face < 0)
        throw std::invalid_argument("出口起点在岛面外");
    const auto &p = *impl;
    const auto ids = p.window({x - span / 2, z - span / 2, x + span / 2, z + span / 2}, 12000);
    std::unordered_map<uint64_t, int> incident;
    for (int fid : ids) {
        auto t = p.faces[fid].ids;
        for (int e = 0; e < 3; ++e)
            ++incident[edge_key(t[e], t[(e + 1) % 3])];
    }
    std::map<Index, int> shared;
    std::vector<V2> height;
    std::vector<uint8_t> boundary;
    std::vector<std::vector<int>> neighbors;
    std::vector<int> starts;
    for (int fid : ids) {
        const auto &f = p.faces[fid];
        Bary ground{};
        for (int j = 0; j < 3; ++j)
            ground[j] = top(p.bed.nodes[f.ids[j]]);
        std::array<int, K> row{};
        for (int k = 0; k < K; ++k) {
            const auto w = lattice().sites[k];
            auto zero = std::find(w.begin(), w.end(), 0.);
            int id = int(height.size());
            bool border = false;
            if (zero != w.end()) {
                int i = (int(zero - w.begin()) + 1) % 3, j = (i + 1) % 3;
                if (f.ids[i] > f.ids[j])
                    std::swap(i, j);
                const int u = f.ids[i], v = f.ids[j], fraction = int(std::lround(N * w[j]));
                Index key = fraction == 0 ? Index{u, u, 0} : fraction == N ? Index{v, v, 0} : Index{u, v, fraction};
                id = shared.emplace(key, id).first->second;
                for (int e = 0; e < 3; ++e)
                    if (w[(e + 2) % 3] == 0 && incident.at(edge_key(f.ids[e], f.ids[(e + 1) % 3])) == 1)
                        border = true;
            }
            row[k] = id;
            if (id == int(height.size())) {
                double h = interpolate(w, ground);
                height.push_back({h, h + p.change(f, k)});
                boundary.push_back(0);
                neighbors.emplace_back();
            }
            if (border)
                boundary[id] = 1;
        }
        const Bary w = fid == probe.face ? p.weights(f, x, z) : Bary{};
        for (auto t : lattice().faces) {
            for (int j = 0; j < 3; ++j) {
                int u = row[t[j]], v = row[t[(j + 1) % 3]];
                neighbors[u].push_back(v);
                neighbors[v].push_back(u);
            }
            if (fid != probe.face)
                continue;
            const auto &seq = lattice().sites;
            V2 a = {seq[t[0]][1], seq[t[0]][2]}, b = diff({seq[t[1]][1], seq[t[1]][2]}, a),
               c = diff({seq[t[2]][1], seq[t[2]][2]}, a), q = diff({w[1], w[2]}, a);
            double det = cross(b, c), s = cross(q, c) / det, r = cross(b, q) / det;
            if (std::min({1 - s - r, s, r}) >= -1e-9)
                for (int k : t)
                    starts.push_back(row[k]);
        }
    }
    if (starts.empty())
        throw std::logic_error("测点缺少相连的细调查面");
    std::array<double, 4> result{};
    for (int variant = 0; variant < 2; ++variant) {
        const double at = variant ? probe.trial : probe.reference;
        using Item = std::pair<double, int>;
        std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pending;
        std::vector<double> cost(height.size(), INFINITY);
        for (int k : starts) {
            cost[k] = std::max(at, height[k][variant]);
            pending.emplace(cost[k], k);
        }
        bool reached = false;
        while (!pending.empty()) {
            auto [h, u] = pending.top();
            pending.pop();
            if (h != cost[u])
                continue;
            if (boundary[u]) {
                result[variant] = h;
                result[variant + 2] = h - at;
                reached = true;
                break;
            }
            for (int v : neighbors[u]) {
                double next = std::max(h, height[v][variant]);
                if (next < cost[v]) {
                    cost[v] = next;
                    pending.emplace(next, v);
                }
            }
        }
        if (!reached)
            throw std::logic_error("测点无法连到调查窗边界");
    }
    return result;
}
} // namespace skyisle::island
