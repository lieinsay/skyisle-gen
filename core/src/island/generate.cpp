// 整群生成的编排（island.generate 的算法部分）与粗版降采样（lod._block_reduce 同式）。
#include "skyisle/island/generate.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>

#include "skyisle/island/build.hpp"
#include "skyisle/island/body_group.hpp"
#include "skyisle/island/climate.hpp"
#include "skyisle/island/landforms.hpp"
#include "skyisle/island/local_passages.hpp"
#include "skyisle/island/resources.hpp"
#include "skyisle/island/rivernet.hpp"
#include "skyisle/island/settle.hpp"

namespace skyisle::island {

namespace {
double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

void prepare_watershed_initial(GeneratedGroup& output, const NodeInputs& inp, const PlanetView& pv,
        const Config& config, const GenerationOptions& options, std::vector<LocalMesh>& water_targets,
        std::optional<Group>& detail_source, GridD& regional_shift, std::vector<std::vector<double>>& mesh_shifts) {
    Config reference = config;
    reference.num["surface.enabled"] = 1;
    reference.num["watershed.enabled"] = 1;
    reference.num["hydro.capture_topographic_v1"] = 0;
    reference.num["hydro.reach_geometry_v1"] = 0;
    if (config.get("watershed.structural_start",0)!=0) {
        // The direct bed consumes the two structural epochs' weathering,
        // discharge and sediment once. The legacy raster sculptor already
        // cuts single-receiver valleys and has no corresponding solid ledger.
        // Preserve island layout, stratigraphy, regional deformation and the
        // native coast while observing pre-incision rock at all three scales.
        reference.num["terrain.carve_rounds_main"]=0.;
        reference.num["terrain.carve_rounds_small"]=0.;
    }
    const bool growing_fold = options.watershed_formation_spinup && config.get("watershed.fold_growth_years", 0) > 0;
    Group initial = build_terrain(inp, pv, reference, options.res_m, options.threads, false, nullptr,
        growing_fold ? &regional_shift : nullptr, &output.group);
    if (initial.x0 != output.group.x0 || initial.y0 != output.group.y0 || initial.W != output.group.W ||
            initial.H != output.group.H || initial.island_id.v != output.group.island_id.v) {
        throw std::logic_error("watershed initial terrain must use the group's native shoreline");
    }
    finalize_islands(initial);
    const auto* column_shift = regional_shift.size() ? &regional_shift : nullptr;

    // 参考河网只引导网格加密。供水采用同一早期地形的原生气候账，
    // 河槽切深、洼地处理和台面校正后的高程不进入地貌初态。
    std::vector<uint8_t> supported(initial.islands.size());
    for (int row = 0; row + 1 < initial.H; ++row) {
        for (int col = 0; col + 1 < initial.W; ++col) {
            const int island = initial.island_id(row, col);
            if (island >= 0 && initial.island_id(row, col + 1) == island &&
                    initial.island_id(row + 1, col) == island && initial.island_id(row + 1, col + 1) == island) {
                supported[island] = 1;
            }
        }
    }
    if (options.watershed_rock_islands && !options.watershed_rock_islands->empty()) {
        std::vector<uint8_t> requested(supported.size());
        for (int island : *options.watershed_rock_islands) {
            if (island < 0 || static_cast<size_t>(island) >= supported.size() || !supported[island] || requested[island]) {
                throw std::invalid_argument("rock detail: requested islands must be distinct and have native land quads");
            }
            requested[island] = 1;
        }
        supported = std::move(requested);
    }
    {
        Config hydro = reference;
        hydro.num["surface.enabled"] = 0;
        hydro.num["watershed.enabled"] = 0;
        Group survey = initial;
        build_hydro(survey, pv, hydro, options.threads);
        initial.runoff = std::move(survey.runoff);
        initial.rain = std::move(survey.rain);
        initial.pet = std::move(survey.pet);
        initial.bfi = std::move(survey.bfi);
        // 原生水系调查使用最终褶皱的原地形。插值前拆开地面和层面共有的位移，避免各层三角化不同而改变岩厚。
        if (column_shift) {
            if (regional_shift.H != initial.H || regional_shift.W != initial.W) {
                throw std::logic_error("watershed fold displacement does not match the source raster");
            }
            for (size_t k = 0; k < regional_shift.size(); ++k) {
                if (initial.island_id.v[k] < 0) continue;
                const double dz = regional_shift.v[k];
                initial.height.v[k] -= dz;
                initial.strat_top.v[k] -= dz;
                initial.skel_top.v[k] -= dz;
            }
        }
        const auto survey_levels=watershed_survey_levels(initial,options.watershed_refinement,reference,&survey);
        for (int island = 0; island < static_cast<int>(supported.size()); ++island) {
            if (!supported[island]) continue;
            std::vector<double>* sampled = column_shift ? &mesh_shifts.emplace_back() : nullptr;
            output.watershed_initial.push_back(local_mesh(initial, survey, island, options.watershed_refinement, survey_levels, column_shift, sampled));
            if (!options.watershed_detail_refinement && options.watershed_replay && options.watershed_replay->refinement != 0) {
                water_targets.push_back(local_mesh(initial, survey, island, options.watershed_replay->refinement, {}, column_shift));
            }
        }
    }
    if (!options.watershed_rock_islands || output.watershed_initial.empty()) return;

    // 两份独立调查分别以母格距的一半、四分之一重建同岛早期岩土。
    // 数值格数上限按比例扩大，使两档调查覆盖同一尺度；缺失细格时拒绝拿粗格代替。
    const double native_spacing = initial.res_km * 1000.;
    const double source_limit = std::max({reference.get("grid_max"), double(initial.H), double(initial.W)});
    output.watershed_rock.resize(output.watershed_initial.size());
    for (size_t scale = 0; scale < 2; ++scale) {
        const double ratio = scale == 0 ? 2. : 4.;
        const double spacing = native_spacing / ratio;
        Config fine_config = reference;
        fine_config.num["grid_max"] = std::ceil(source_limit * ratio);
        fine_config.num["terrain.erosion_max_cells"] = fine_config.get("grid_max");
        const Group fine = build_terrain(inp, pv, fine_config, spacing, options.threads);
        if (std::abs(fine.res_km * 1000. - spacing) > 1e-9) {
            throw std::runtime_error("rock detail: independent survey was downsampled");
        }
        for (size_t i = 0; i < output.watershed_initial.size(); ++i) {
            output.watershed_rock[i][scale] = observe_early_rock(output.watershed_initial[i], initial, fine);
        }
    }
    if (options.watershed_detail_refinement > 0) detail_source = std::move(initial);
}

WeatherYear build_weather_year(const Group& group, const Config& config, int year) {
    Rng rng = part_rng(group.inp, "weather:" + std::to_string(year));
    return simulate_year(rng, group.clim, group.daily, group.wparams, group.inp.height_m, config,
                         group.islands[0].rim_j, group.inp.lapse_c_per_km);
}

LocalWaterForcing collect_watershed_weather(const Group& group, const Config& config, int years) {
    LocalWaterForcing forcing;
    forcing.climate_rain_mm = group.inp.precip * group.inp.precip_mm_ref;
    forcing.reference_height_m = group.inp.height_m;
    forcing.lapse_c_km = group.inp.lapse_c_per_km;
    forcing.reference_temp_c = group.daily.temp_c;
    forcing.rain_mm = group.weather.precip_mm;
    forcing.temp_c = group.weather.temp_c;
    if(config.get("watershed.lake_banks",0)!=0) {
        forcing.wind_from_deg=group.weather.wind_from_deg;
        forcing.wind_ms=group.weather.wind_ms;
    }
    extend_watershed_weather(forcing, group, config, size_t(years)*forcing.reference_temp_c.size());
    return forcing;
}

bool is_nested_refinement(int parent, int detail) {
    const int ratio = detail / parent;
    return ratio >= 2 && detail <= 64 && detail % parent == 0 && (ratio & (ratio - 1)) == 0;
}

Config growing_fold_config(const Config& config, const LocalMesh& mesh, std::vector<double> displacement) {
    Config result = config;
    if (!std::any_of(displacement.begin(), displacement.end(), [](double value) { return value != 0; })) return result;
    double volume = 0, area = 0;
    for (size_t k = 0; k < displacement.size(); ++k) {
        volume += displacement[k] * mesh.nodes[k].area;
        area += mesh.nodes[k].area;
    }
    // 相同抬升不改变岛内排水。去掉网格上的整体平移，只让实际层形随时间运动。
    for (double& value : displacement) value -= volume / area;
    result.vec["local.fold_displacement_m"] = std::move(displacement);
    result.num["local.fold_growth_years"] = config.get("watershed.fold_growth_years");
    return result;
}
}  // namespace

void attach_previous_weather_year(LocalWaterForcing& weather, const Group& group, const Config& config) {
    if (weather.reference_temp_c.empty() || weather.reference_temp_c != group.daily.temp_c ||
            group.year == std::numeric_limits<int>::min())
        throw std::invalid_argument("antecedent year needs the same watershed climate and a valid calendar year");
    auto previous = build_weather_year(group, config, group.year-1);
    if (previous.precip_mm.size() != weather.reference_temp_c.size() || previous.temp_c.size() != previous.precip_mm.size())
        throw std::logic_error("incomplete preceding weather year");
    weather.antecedent_rain_mm = std::move(previous.precip_mm);
    weather.antecedent_temp_c = std::move(previous.temp_c);
}

void extend_watershed_weather(LocalWaterForcing& forcing, const Group& group, const Config& config, size_t days) {
    const size_t year_days = forcing.reference_temp_c.size();
    if (!year_days || group.daily.temp_c != forcing.reference_temp_c || forcing.rain_mm.size() != forcing.temp_c.size() ||
            forcing.rain_mm.size() % year_days || days > size_t(std::numeric_limits<int>::max()))
        throw std::invalid_argument("watershed weather needs complete years from the same climate");
    while (forcing.rain_mm.size() < days) {
        const auto year = build_weather_year(group, config, group.year + int(forcing.rain_mm.size()/year_days));
        if (year.precip_mm.size()!=year_days || year.temp_c.size()!=year_days) throw std::logic_error("incomplete weather year");
        forcing.rain_mm.insert(forcing.rain_mm.end(), year.precip_mm.begin(), year.precip_mm.end());
        forcing.temp_c.insert(forcing.temp_c.end(), year.temp_c.begin(), year.temp_c.end());
        if(!forcing.wind_ms.empty()) {
            forcing.wind_ms.insert(forcing.wind_ms.end(),year.wind_ms.begin(),year.wind_ms.end());
            forcing.wind_from_deg.insert(forcing.wind_from_deg.end(),year.wind_from_deg.begin(),year.wind_from_deg.end());
        }
    }
}

std::vector<LodBlock> block_reduce_lods(const Group& g, const std::vector<double>& resolutions_m) {
    std::vector<int> factors;
    for (double res : resolutions_m) factors.push_back(std::max(1, int(pyround(res / (g.res_km * 1000.0), 0))));
    std::sort(factors.begin(), factors.end(), std::greater<int>());
    factors.erase(std::unique(factors.begin(), factors.end()), factors.end());
    std::vector<LodBlock> lods;
    for (int f : factors) lods.push_back(block_reduce(g, f));
    return lods;
}

GenerationOptions resolve_group_watershed(const Config& config, GenerationOptions request) {
    if (request.steps < 4 || request.watershed_refinement != 0 || !config.has("watershed.group_refinement")) return request;
    auto integer = [&](const char* key) {
        const double value = config.get(key);
        if (!(value >= 0 && value <= std::numeric_limits<int>::max() && value == std::floor(value))) {
            throw std::invalid_argument(std::string(key) + " requires a nonnegative integer");
        }
        return static_cast<int>(value);
    };
    request.watershed_refinement = integer("watershed.group_refinement");
    if (!request.watershed_refinement) return request;
    if (!request.watershed_detail_refinement) request.watershed_detail_refinement = integer("watershed.detail_refinement");
    if (!request.watershed_years) request.watershed_years = integer("watershed.weather_years");
    if (!request.watershed_formation_spinup) request.watershed_formation_spinup = integer("watershed.spinup_years");
    if (!request.watershed_rock_islands) request.watershed_rock_islands.emplace();
    return request;
}

WatershedReplayOptions watershed_moment(const Config& config, int day, double seconds) {
    WatershedReplayOptions replay;
    replay.day = day;
    replay.seconds = seconds;
    replay.max_step_seconds = config.get("local.max_water_step_s");
    replay.specific_yield = config.get("local.specific_yield");
    replay.ground_speed_m_s = config.get("local.ground_speed_m_s");
    replay.seep_m_day = config.list("local.seep_m_day");
    return replay;
}

static GeneratedGroup generate_resolved(const NodeInputs& inp, const PlanetView& pv, const Config& c,
                                         const GenerationOptions& options) {
    const int steps = options.steps;
    if (!options.lod_resolutions_m.empty() && steps < 2) throw std::invalid_argument("LOD requires the hydro stage");
    if (options.watershed_refinement != 0 && (options.watershed_refinement < 1 || options.watershed_refinement > 64 || steps < 2)) {
        throw std::invalid_argument("watershed initial terrain requires the hydro stage and a refinement from 1 to 64");
    }
    if (options.watershed_years < 0 || (options.watershed_years > 0 &&
            (options.watershed_refinement == 0 || steps < 4 ||
             options.year > std::numeric_limits<int>::max() - (options.watershed_years - 1)))) {
        throw std::invalid_argument("watershed weather requires initial terrain, the weather stage and a valid year range");
    }
    if (options.watershed_rock_islands && options.watershed_refinement == 0) {
        throw std::invalid_argument("rock detail requires a watershed initial mesh");
    }
    if (options.watershed_formation_spinup && (!options.watershed_rock_islands ||
            *options.watershed_formation_spinup < 0 || *options.watershed_formation_spinup >= options.watershed_years)) {
        throw std::invalid_argument("watershed formation requires independent rock surveys and weather beyond spinup");
    }
    const double growth_years = c.get("watershed.fold_growth_years", 0);
    if (options.watershed_formation_spinup && growth_years != 0 &&
            !(growth_years > 0 && growth_years < c.get("surface.window_yr"))) {
        throw std::invalid_argument("watershed fold growth requires a positive duration and time to erode the folded terrain");
    }
    if (options.watershed_replay && !options.watershed_formation_spinup) {
        throw std::invalid_argument("watershed replay requires a formed bed");
    }
    if (options.watershed_detail_refinement && (!options.watershed_formation_spinup ||
            (options.watershed_refinement & (options.watershed_refinement - 1)) ||
            !is_nested_refinement(options.watershed_refinement, options.watershed_detail_refinement))) {
        throw std::invalid_argument("watershed detail requires a formed bed and nested dyadic refinement");
    }
    if (options.watershed_replay && options.watershed_replay->refinement != 0 &&
            !is_nested_refinement(std::max(options.watershed_refinement, options.watershed_detail_refinement),
                                  options.watershed_replay->refinement)) {
        throw std::invalid_argument("watershed replay needs nested refinement of the formed terrain");
    }
    for (double res : options.lod_resolutions_m) {
        if (!std::isfinite(res) || res <= 0.0) throw std::invalid_argument("LOD resolution must be positive and finite");
    }

    GeneratedGroup result;
    result.group = build_terrain(inp, pv, c, options.res_m, options.threads);
    Group& g = result.group;
    finalize_islands(g);
    if (steps >= 2) {
        build_hydro(g, pv, c, options.threads);
        finalize_islands(g);
        if (!options.lod_resolutions_m.empty()) {
            result.lods = block_reduce_lods(g, options.lod_resolutions_m);
        }
        build_resources(g, c);
        detect_landforms(g, c);
    }
    std::vector<LocalMesh> water_targets;
    std::optional<Group> detail_source;
    GridD regional_shift;
    std::vector<std::vector<double>> mesh_shifts;
    if (options.watershed_refinement > 0) {
        prepare_watershed_initial(result, inp, pv, c, options, water_targets, detail_source, regional_shift, mesh_shifts);
    }
    if (steps >= 3) {
        const double t0 = now_s();
        g.clim = build_climate(g.inp, pv, c);
        g.daily = daily_curves(g.clim, g.inp);
        g.has_climate = true;
        g.sec_climate = now_s() - t0;
    }
    if (steps >= 4) {
        const double t0 = now_s();
        g.wparams = season_params(g.clim, c);
        g.weather = build_weather_year(g, c, options.year);
        g.year = options.year;
        g.has_weather = true;
        g.sec_climate += now_s() - t0;
    }
    if (options.watershed_years > 0) {
        result.watershed_weather = collect_watershed_weather(g, c, options.watershed_years);
    }
    if (options.watershed_formation_spinup) {
        const auto& weather = *result.watershed_weather;
        const size_t spinup_days = weather.reference_temp_c.size() * *options.watershed_formation_spinup;
        if (spinup_days > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("watershed formation spinup exceeds the supported day range");
        }
        result.watershed_beds.reserve(result.watershed_initial.size());
        for (size_t i = 0; i < result.watershed_initial.size(); ++i) {
            const auto& early = result.watershed_initial[i];
            const auto progress = [&](int refinement) -> std::function<void(int,double)> {
                if (!options.watershed_progress) return {};
                const auto report = [&,refinement](int, double years) {
                    options.watershed_progress(i,result.watershed_initial.size(),early.island,refinement,years);
                };
                report(0, 0.);
                return report;
            };
            const auto* column_shift = regional_shift.size() ? &regional_shift : nullptr;
            const Config config = column_shift ? growing_fold_config(c, early, std::move(mesh_shifts[i])) : c;
            std::vector<double> registered_rock;
            auto bed = form_watershed_bed(early, result.watershed_rock[i], config, weather, static_cast<int>(spinup_days),
                inp.seed, detail_source ? &registered_rock : nullptr, progress(options.watershed_refinement));
            if (detail_source) {
                const Group& source = *detail_source;
                const int detail = options.watershed_detail_refinement;
                auto levels = watershed_detail_levels(early, registered_rock, bed, source.H, source.W, detail);
                if (*std::max_element(levels.begin(), levels.end()) > options.watershed_refinement) {
                    std::vector<double> detailed_shift;
                    auto refined = local_mesh(source, source, early.island, detail, levels, column_shift,
                        column_shift ? &detailed_shift : nullptr);
                    apply_registered_rock(early, registered_rock, refined);
                    const Config refined_config = column_shift ? growing_fold_config(c, refined, std::move(detailed_shift)) : c;
                    bed.forming_config = local_forming_weather(refined, refined_config, weather, static_cast<int>(spinup_days));
                    bed.terrain = std::move(refined);
                    bed.solid = c.get("watershed.direct_formation",0) != 0 ?
                        direct_watershed_bed(bed.terrain,bed.forming_config,progress(detail)) :
                        local_evolve(bed.terrain, bed.forming_config, inp.seed, progress(detail));
                }
                if (options.watershed_replay && options.watershed_replay->refinement > 0) {
                    const int water_refinement = options.watershed_replay->refinement;
                    for (auto& level : levels) level *= water_refinement / detail;
                    water_targets.push_back(local_mesh(source, source, early.island, water_refinement, levels, column_shift));
                }
            }
            if (options.watershed_replay) {
                auto* target = water_targets.empty() ? nullptr : &water_targets[i];
                result.watershed_replays.push_back(replay_watershed(bed.terrain, bed.forming_config, weather,
                    *options.watershed_replay, target));
                if (target) *target = LocalMesh{};
            }
            if (options.receive_watershed_bed) {
                result.watershed_initial[i] = {};
                result.watershed_rock[i] = {};
                options.receive_watershed_bed(g,bed,weather);
            } else result.watershed_beds.push_back(std::move(bed));
        }
        detail_source.reset();
        if (options.receive_watershed_bed) { result.watershed_initial.clear(); result.watershed_rock.clear(); }
    }
    if (steps >= 5) build_settlements(g, pv, c);
    if (g.has_weather) build_rivernet(g, c);   // C3：河的数据（逐日径流指数读天气；有聚落时悬沙读已垦）
    return result;
}

Group generate(const NodeInputs& inp, const PlanetView& pv, const Config& c, int year, int steps, double res_m, int threads,
               const std::vector<double>& lod_resolutions, std::vector<LodBlock>* lods) {
    GenerationOptions options{year, steps, res_m, threads, {}};
    if (lods) {
        lods->clear();
        options.lod_resolutions_m = lod_resolutions;
    }
    GeneratedGroup result = generate(inp, pv, c, options);
    if (lods) *lods = std::move(result.lods);
    return std::move(result.group);
}

GeneratedGroup generate(const NodeInputs& inp, const PlanetView& pv, const Config& c, const GenerationOptions& request) {
    return generate_resolved(inp, pv, c, resolve_group_watershed(c, request));
}

Group generate_body_group(const NodeInputs& inp, const PlanetView& pv, const Config& cfg, int threads,
                          const ReceiveBody& receive) {
    if (!receive) throw std::invalid_argument("group needs an island body receiver");
    // 保留原生水域下的真实陆表分类，只绕过自动安排的另一套流域床面演化。
    GenerationOptions options;
    options.threads = std::max(1, threads);
    options.res_m = cfg.get("res_m", 100.0);
    Group group = generate_resolved(inp, pv, cfg, options).group;
    if (group.islands.empty()) throw std::runtime_error("empty island group");
    auto weather = collect_watershed_weather(group, cfg, 1);
    attach_previous_weather_year(weather, group, cfg);
    Group structural, survey;
    survey_body_group(group, pv, cfg, options.threads, structural, survey);
    if (structural.x0 != group.x0 || structural.y0 != group.y0 || structural.W != group.W ||
        structural.H != group.H || structural.island_id.v != group.island_id.v)
        throw std::runtime_error("body group did not retain native coast");
    // 生成只读同一份调查。按调用方的线程数限制峰值，回调按岛号串行，写盘顺序可复现。
    for (int i = 0; i < int(group.islands.size()); i += options.threads) {
        const int count = std::min(options.threads, int(group.islands.size()) - i);
        std::vector<IslandBody3D> batch(count);
        parallel_for(count, options.threads, [&](int j) {
            batch[j] = IslandBody3D::build_from_structural_group(structural, survey, cfg, i + j);
        });
        for (const auto& body : batch) receive(body, weather, group);
    }
    return group;
}

LodBlock block_reduce(const Group& g, int f) {
    LodBlock B;
    const int H = g.H, W = g.W;
    const int Hb = (H + f - 1) / f, Wb = (W + f - 1) / f;
    B.H = Hb;
    B.W = Wb;
    B.f = f;
    const size_t nb = static_cast<size_t>(Hb) * Wb, ff = static_cast<size_t>(f) * f;
    B.land.assign(nb, 0);
    B.water.assign(nb, 0);
    B.landcover.assign(nb, 0);
    B.height.assign(nb, 0.0f);
    B.peak.assign(nb, 0.0f);
    B.island.assign(nb, -1);
    int n_isl = 0;
    for (size_t k = 0; k < g.island_id.v.size(); ++k) n_isl = std::max(n_isl, g.island_id.v[k] + 1);
    const int ncls = std::max(1, n_isl);
    std::vector<float> hv(ff);
    std::vector<int> cnt_i(static_cast<size_t>(ncls)), cnt_c(12);
    for (int bi = 0; bi < Hb; ++bi)
        for (int bj = 0; bj < Wb; ++bj) {
            int64_t n_land = 0, n_water = 0;
            float peak = -std::numeric_limits<float>::infinity();
            std::fill(cnt_i.begin(), cnt_i.end(), 0);
            std::fill(cnt_c.begin(), cnt_c.end(), 0);
            size_t q = 0;
            for (int p = 0; p < f; ++p)
                for (int r = 0; r < f; ++r, ++q) {
                    const int i = bi * f + p, j = bj * f + r;
                    const bool in = i < H && j < W;
                    const int id = in ? g.island_id(i, j) : -1;
                    const bool land = id >= 0;
                    // nansum：NaN（非陆地、补的边）按 0 加
                    const float h32 = land ? static_cast<float>(g.height(i, j)) : std::numeric_limits<float>::quiet_NaN();
                    hv[q] = std::isnan(h32) ? 0.0f : h32;
                    if (land) {
                        ++n_land;
                        peak = std::max(peak, h32);
                        if (id < ncls) cnt_i[id]++;
                        const uint8_t lc = g.landcover(i, j);
                        if (lc < 12) cnt_c[lc]++;
                        if (lc == 10 || g.lake(i, j)) ++n_water;   // 地表是河（C1：宽过一格的河道格）或湖；窄河在岸上，不算水面
                    }
                }
            const size_t o = static_cast<size_t>(bi) * Wb + bj;
            B.land[o] = static_cast<uint8_t>(std::nearbyint(255.0 * static_cast<double>(n_land) / static_cast<double>(ff)));
            B.water[o] = static_cast<uint8_t>(std::nearbyint(255.0 * static_cast<double>(n_water) / static_cast<double>(ff)));
            if (n_land > 0) {
                const float s = np_sum_f32(hv.data(), ff);
                B.height[o] = static_cast<float>(static_cast<double>(s) / static_cast<double>(std::max<int64_t>(n_land, 1)));
                B.peak[o] = peak;
                int bk = 0;
                for (int k = 1; k < ncls; ++k)
                    if (cnt_i[k] > cnt_i[bk]) bk = k;
                B.island[o] = static_cast<int16_t>(bk);
                int bc = 0;
                for (int k = 1; k < 12; ++k)
                    if (cnt_c[k] > cnt_c[bc]) bc = k;
                B.landcover[o] = static_cast<uint8_t>(bc);
            } else {
                B.height[o] = std::numeric_limits<float>::quiet_NaN();
                B.peak[o] = std::numeric_limits<float>::quiet_NaN();
                B.island[o] = -1;
                B.landcover[o] = 255;      // Python 版 mode(...) 的 −1 转 uint8
            }
        }
    return B;
}

}  // namespace skyisle::island
