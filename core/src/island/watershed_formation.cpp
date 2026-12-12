#include "skyisle/island/watershed_formation.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

#include "skyisle/island/local_passages.hpp"

namespace skyisle::island {

WatershedBed form_watershed_bed(LocalMesh early, const std::array<EarlyRockObservation,2>& observations,
        const Config& config, const LocalWaterForcing& weather, int spinup_days, uint64_t seed,
        std::vector<double>* registered_rock, const std::function<void(int,double)>& progress) {
    if (registered_rock) {
        registered_rock->resize(early.nodes.size());
        for (size_t i = 0; i < early.nodes.size(); ++i) (*registered_rock)[i] = early.nodes[i].rock;
    }
    WatershedBed bed;
    bed.subgrid_rock = common_early_rock(early, observations[0].subgrid, observations[1].subgrid);
    std::vector<uint8_t> support(early.nodes.size());
    for(const auto& survey:observations) if(survey.native_support.size()!=support.size())
        throw std::invalid_argument("watershed formation needs registered coverage for both rock surveys");
    for(size_t i=0;i<support.size();++i)
        support[i]=observations[0].native_support[i] && observations[1].native_support[i];
    bed.exposed_rock = condition_exposed_source_rock(early, observations[0].native_band,
        observations[1].native_band, config.get("surface.h_star_m"), support);
    if (registered_rock) {
        for (size_t i = 0; i < early.nodes.size(); ++i) (*registered_rock)[i] = early.nodes[i].rock - (*registered_rock)[i];
    }
    bed.forming_config = local_forming_weather(early, config, weather, spinup_days);
    bed.terrain = std::move(early);
    bed.solid = config.get("watershed.direct_formation",0) != 0 ?
        direct_watershed_bed(bed.terrain,bed.forming_config,progress) :
        local_evolve(bed.terrain, bed.forming_config, seed, progress);
    return bed;
}

WatershedReplay prepare_watershed_replay(const LocalMesh& bed, const Config& forming_config,
        const WatershedReplayOptions& options, LocalMesh* finer_terrain) {
    auto passages = local_map_passages(bed, forming_config, options.specific_yield, options.ground_speed_m_s);
    if (finer_terrain) {
        const auto projection = local_project_terrain(bed, *finer_terrain);
        passages = local_project_passages(bed, *finer_terrain, projection, passages);
    }
    WatershedReplay result;
    if (forming_config.get("watershed.direct_formation",0)>=2)
        result.runoff_manning_n=forming_config.get("hydro.reach_manning_n");
    result.terrain = local_hydraulic_mesh(finer_terrain ? *finer_terrain : bed, passages.portal_nodes);
    result.passages = std::move(passages.pipes);
    return result;
}

WatershedReplay replay_watershed(const LocalMesh& bed, const Config& forming_config,
        const LocalWaterForcing& weather, const WatershedReplayOptions& options, LocalMesh* finer_terrain) {
    auto result = prepare_watershed_replay(bed, forming_config, options, finer_terrain);
    seek_watershed(result, forming_config, weather, options);
    return result;
}

bool seek_watershed(WatershedReplay& replay, const Config& forming_config, const LocalWaterForcing& weather,
        const WatershedReplayOptions& options, const std::function<void(int,double,double)>& progress, const std::atomic<bool>* cancel) {
    if (cancel && cancel->load(std::memory_order_relaxed)) return false;
    if (options.day < 0 || static_cast<size_t>(options.day) >= weather.rain_mm.size() ||
            !(options.seconds >= 0 && options.seconds < weather.day_seconds) ||
            !(options.max_step_seconds > 0 && std::isfinite(options.max_step_seconds))) {
        throw std::invalid_argument("watershed replay needs a valid source time and positive maximum step");
    }
    const auto& previous = replay.water;
    if (previous.moment_day == options.day && previous.moment_seconds == options.seconds) return true;
    LocalWaterForcing forcing;
    forcing.rain_mm = weather.rain_mm;
    forcing.temp_c = weather.temp_c;
    forcing.reference_temp_c = weather.reference_temp_c;
    forcing.antecedent_rain_mm = weather.antecedent_rain_mm;
    forcing.antecedent_temp_c = weather.antecedent_temp_c;
    forcing.climate_rain_mm = weather.climate_rain_mm;
    forcing.reference_height_m = weather.reference_height_m;
    forcing.lapse_c_km = weather.lapse_c_km;
    forcing.day_seconds = weather.day_seconds;
    forcing.moment_day = options.day;
    forcing.moment_seconds = options.seconds;
    forcing.end_at_moment = true;
    forcing.seep_m_day = options.seep_m_day;
    forcing.source_passages = true;
    forcing.resolve_surface = false;
    forcing.finite_pipes = replay.passages;
    if (previous.moment_day >= 0 && (previous.moment_day < options.day ||
            (previous.moment_day == options.day && previous.moment_seconds < options.seconds))) {
        if (previous.finite_pipes.size() != forcing.finite_pipes.size() || !(previous.moment_next_step_seconds > 0)) {
            throw std::invalid_argument("watershed replay cannot resume an incomplete hydraulic state");
        }
        forcing.start_day = previous.moment_day;
        forcing.start_seconds = previous.moment_seconds;
        forcing.initial_volumes = previous.moment_volume;
        forcing.initial_head_hi = previous.moment_stage;
        forcing.initial_head_lo = previous.moment_low;
        forcing.initial_active = previous.moment_active;
        forcing.initial_step_seconds = previous.moment_next_step_seconds;
        for (size_t i = 0; i < forcing.finite_pipes.size(); ++i) {
            const auto& stock = previous.finite_pipes[i];
            auto& pipe = forcing.finite_pipes[i];
            if (stock.order_index != static_cast<int>(i) || stock.inlet_node != pipe.inlet_node || stock.spring_node != pipe.spring_node) {
                throw std::invalid_argument("watershed replay checkpoint has different mapped passages");
            }
            pipe.initial_m3 = stock.final_m3;
            pipe.initial_patch_m3 = stock.final_patch_m3;
        }
    }
    auto next = local_water(replay.terrain, forcing, forming_config, {}, 0, options.max_step_seconds, progress, {}, cancel);
    if (cancel && cancel->load(std::memory_order_relaxed)) return false;
    if (next.moment_day != options.day || next.moment_seconds != options.seconds) {
        throw std::runtime_error("watershed replay did not reach the requested time");
    }
    replay.water = std::move(next);
    return true;
}

}
