#include "skyisle/island/island_body_survey.hpp"
#include "island_body_river.hpp"

#include <cmath>
#include <stdexcept>

namespace skyisle::island {

RiverAxisPoint sample_river_axis(const ContinuousReach& reach, double s) {
    if (reach.stations.size() < 2 || !std::isfinite(s)) throw std::invalid_argument("invalid river axis");
    const auto& stations = reach.stations;
    const auto next = std::lower_bound(stations.begin() + 1, stations.end(), s,
        [](const RiverStation& a, double along) { return a.s_m < along; });
    const size_t j = std::min(size_t(next - stations.begin()), stations.size() - 1);
    const auto& a = stations[j-1];
    const auto& b = stations[j];
    const double t = std::clamp((s - a.s_m) / (b.s_m - a.s_m), 0., 1.);
    const auto axis = river_curve(a, b, t);
    const double len = std::max(1.e-9, std::hypot(axis.dx, axis.dz));
    const double nx = -axis.dz / len, nz = axis.dx / len;
    const double offset = .28 * (a.asymmetry + t*(b.asymmetry-a.asymmetry)) *
                                (a.w_bf_m + t*(b.w_bf_m-a.w_bf_m));
    const double x = axis.x + nx*offset, z = axis.z + nz*offset;
    return {x, z, nx, nz, j, t};
}

std::vector<std::array<double, 2>> lake_profile_path(const IslandBody3D& body, int lake, double x, double z) {
    using Point = std::array<double,2>;
    const auto& lk = body.lakes.at(lake);
    if (!std::isfinite(x) || !std::isfinite(z) || x<lk.west-256 || x>lk.east+256 ||
        z<lk.north-256 || z>lk.south+256) throw std::invalid_argument("invalid lake profile endpoint");
    const Point a{x,z}, b{lk.cx,lk.cz};
    auto length = [](Point p, Point q) { return std::hypot(p[0]-q[0],p[1]-q[1]); };
    auto depth = [&](Point p) { return lk.spill_m-body.sample_hydraulic_surface(p[0],p[1]).ground_y; };
    // 按天然岸线以下两端较浅的一端约束通路。回放各种天气时保持同一条线。
    const double shallow = .5 * std::min(depth(a), depth(b));
    auto clear = [&](Point p, Point q) {
        const int n = int(std::ceil(length(p,q)/.5));
        for (int i=1; i<n; ++i) {
            const double t = double(i)/n;
            if (depth({p[0]+t*(q[0]-p[0]),p[1]+t*(q[1]-p[1])}) < shallow) return false;
        }
        return true;
    };
    if (shallow > 0. && !clear(a,b)) {
        std::vector<std::pair<double,size_t>> options;
        for (size_t j=0; j<lk.core_pts.size(); ++j) {
            const auto p = lk.core_pts[j];
            if (depth(p)>=shallow) options.emplace_back(length(a,p)+length(p,b),j);
        }
        std::sort(options.begin(),options.end());
        for (const auto& option : options) {
            const auto p = lk.core_pts[option.second];
            if (clear(a,p) && clear(p,b)) return {a,p,b};
        }
    }
    // 不能证实存在更深通路时保留直线，交给多日实测显示实际干段。
    return {a,b};
}

namespace {

struct Sample {
    double along, x, z, nx, nz, depth, flow;
};

struct RiverSurveyor {
    const IslandBody3D& body;
    const WaterMomentState& water;
    int reach;

    double depth(double x, double z) const {
        const auto ground = body.sample_hydraulic_surface(x, z);
        if (!ground.land || ground.reach_id != reach || ground.zone == 5) return 0.;
        int32_t lake = -1;
        const auto value = body.evaluate_continuous_water(x, z, ground, water, &lake);
        return lake < 0 ? std::max(0., value.second) : 0.;
    }

    Sample thalweg(double s) const {
        const auto [x, z, nx, nz, j, t] = sample_river_axis(body.reaches[reach], s);
        const auto& q = water.reach_flow_m3s[reach];
        return {s, x, z, nx, nz, depth(x,z), q[j-1] + t*(q[j]-q[j-1])};
    }

    // 搜至两侧首个断点。若遇到另一河段或入湖，截在归属改变处，不跨干埂累加。
    RiverSectionReading section(const Sample& p, double threshold) const {
        RiverSectionReading result{reach, p.along, 0., p.depth};
        if (p.depth <= threshold || p.flow <= 0. || std::hypot(p.nx, p.nz) < .99) return result;
        constexpr double step = .1;
        const double diagonal = std::hypot(body.cols, body.rows) * body.spacing_m;
        for (int side : {-1, 1}) {
            double end = 0.;
            auto deep = [&](double n) {
                const double d = depth(p.x + side*n*p.nx, p.z + side*n*p.nz);
                result.max_depth_m = std::max(result.max_depth_m, d);
                return d > threshold;
            };
            while (end < diagonal && deep(end + step)) end += step;
            double dry = end + step;
            for (int k = 0; k < 8; ++k) {
                const double mid = .5*(end + dry);
                if (deep(mid)) end = mid; else dry = mid;
            }
            result.width_m += end;
        }
        return result;
    }

    // 从固定测点向上、下游沿偏心深泓实测，取包含该点的一段。浅滩打断即停。
    DeepReachMetric span(double along) const {
        DeepReachMetric result;
        result.reach_id = reach;
        const auto& stations = body.reaches[reach].stations;
        const auto middle = thalweg(along);
        auto deep = [&](const Sample& p) { return p.depth > result.threshold_m && p.flow > 0.; };
        if (!deep(middle)) return result;
        result.peak_depth_m = middle.depth;
        std::vector<Sample> path;
        for (int sign : {-1, 1}) {
            Sample last = middle;
            const double stop = sign < 0 ? stations.front().s_m : stations.back().s_m;
            while (sign*(stop - last.along) > 0.) {
                auto next = thalweg(last.along + sign * std::min(.5, std::abs(stop - last.along)));
                const bool crossed = !deep(next);
                if (crossed) {
                    auto inside = last;
                    for (int k = 0; k < 10; ++k) {
                        const auto mid = thalweg(.5*(inside.along + next.along));
                        if (deep(mid)) inside = mid; else next = mid;
                    }
                    next = inside;
                }
                result.max_continuous_len_m += std::hypot(next.x-last.x, next.z-last.z);
                result.peak_depth_m = std::max(result.peak_depth_m, next.depth);
                path.push_back(next);
                last = next;
                if (crossed) break;
            }
            if (sign < 0) {
                result.inflow_m3s = last.flow;
                std::reverse(path.begin(), path.end());
                path.push_back(middle);
            } else result.outflow_m3s = last.flow;
        }
        double remaining = .5*result.max_continuous_len_m;
        for (size_t i = 1; i < path.size(); ++i) {
            const auto& a = path[i-1];
            const auto& b = path[i];
            const double ds = std::hypot(b.x-a.x, b.z-a.z);
            if (ds > 0. && remaining <= ds) {
                const auto mid = thalweg(a.along + remaining/ds*(b.along-a.along));
                result.center_x = mid.x;
                result.center_z = mid.z;
                result.mid_wet_width_m = section(mid, result.threshold_m).width_m;
                break;
            }
            remaining -= ds;
        }
        return result;
    }
};

} // namespace

RiverSurvey survey_island_rivers(const IslandBody3D& body, const WaterMomentState& water, double x, double z) {
    if (water.reach_flow_m3s.size() != body.reaches.size() || water.reach_stage_m.size() != body.reaches.size() ||
        water.lake_stage_m.size() != body.lakes.size())
        throw std::invalid_argument("river survey: incompatible water state");
    RiverSurvey survey;
    std::vector<int> main;
    for (size_t i = 0; i < body.reaches.size(); ++i) {
        const auto& r = body.reaches[i];
        if (water.reach_flow_m3s[i].size() != r.stations.size() || water.reach_stage_m[i].size() != r.stations.size())
            throw std::invalid_argument("river survey: incompatible stations");
        if (r.is_main_stem && r.stations.size() >= 2) main.push_back(int(i));
    }
    std::stable_sort(main.begin(), main.end(), [&](int a, int b) {
        return body.reaches[a].length_m > body.reaches[b].length_m;
    });
    for (int id : main) {
        if (survey.sections.size() == 2) break;
        const auto& st = body.reaches[id].stations;
        const RiverSurveyor reader{body, water, id};
        auto& sections = survey.sections.emplace_back();
        for (size_t j = 0; j < sections.size(); ++j) {
            const double s = st.front().s_m + (st.back().s_m-st.front().s_m)*(j+1)/4.;
            sections[j] = reader.section(reader.thalweg(s), 0.);
        }
    }
    if (std::isfinite(x) && std::isfinite(z)) {
        const auto at = body.sample_hydraulic_surface(x,z);
        if (std::find(main.begin(), main.end(), at.reach_id) != main.end()) {
            const RiverSurveyor reader{body, water, at.reach_id};
            if (reader.depth(x,z) > survey.pool.threshold_m)
                survey.pool = reader.span(at.reach_s_m);
        }
    }
    return survey;
}

} // namespace skyisle::island
