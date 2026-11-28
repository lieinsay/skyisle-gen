#include "skyisle/island/watershed_formation.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

#include "skyisle/island/local_passages.hpp"

namespace skyisle::island {

WatershedBed form_watershed_bed(LocalMesh early, const std::array<EarlyRockObservation,2>& observations,
        const Config& config, const LocalWaterForcing& weather, int spinup_days, uint64_t seed,
        std::vector<double>* registered_rock) {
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
    bed.solid = local_evolve(bed.terrain, bed.forming_config, seed);
    return bed;
}

WatershedReplay replay_watershed(const LocalMesh& bed, const Config& forming_config,
        const LocalWaterForcing& weather, const WatershedReplayOptions& options, LocalMesh* finer_terrain) {
    if (options.day < 0 || static_cast<size_t>(options.day) >= weather.rain_mm.size() ||
            !(options.seconds >= 0 && options.seconds < weather.day_seconds) ||
            (options.day == 0 && options.seconds == 0) ||
            !(options.max_step_seconds > 0 && std::isfinite(options.max_step_seconds))) {
        throw std::invalid_argument("watershed replay needs a valid positive elapsed moment and maximum step");
    }
    auto passages = local_map_passages(bed, forming_config, options.specific_yield, options.ground_speed_m_s);
    if (finer_terrain) {
        const auto projection = local_project_terrain(bed, *finer_terrain);
        passages = local_project_passages(bed, *finer_terrain, projection, passages);
    }
    WatershedReplay result;
    result.terrain = local_hydraulic_mesh(finer_terrain ? *finer_terrain : bed, passages.portal_nodes);
    LocalWaterForcing forcing;
    forcing.rain_mm = weather.rain_mm;
    forcing.temp_c = weather.temp_c;
    forcing.reference_temp_c = weather.reference_temp_c;
    forcing.climate_rain_mm = weather.climate_rain_mm;
    forcing.reference_height_m = weather.reference_height_m;
    forcing.lapse_c_km = weather.lapse_c_km;
    forcing.day_seconds = weather.day_seconds;
    forcing.duration_seconds = options.day * forcing.day_seconds + options.seconds;
    forcing.moment_day = options.day;
    forcing.moment_seconds = options.seconds;
    forcing.seep_m_day = options.seep_m_day;
    forcing.source_passages = true;
    forcing.resolve_surface = false;
    forcing.finite_pipes = std::move(passages.pipes);
    result.water = local_water(result.terrain, forcing, forming_config, {}, 0, options.max_step_seconds);
    return result;
}

}
