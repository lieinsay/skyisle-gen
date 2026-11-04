#pragma once
#include "skyisle/island/lakes.hpp"
#include "skyisle/island/lake_storage.hpp"
namespace skyisle::island {
struct WatershedWeather {
    std::vector<double> rain_mm,temp_c,reference_temp_c;
    double climate_rain_mm=0,reference_height_m=0,lapse_c_km=0,day_seconds=86400;
    size_t evaluation_start_day=0;
};
struct WatershedSeason {
    LakeStorageNetwork storage;
    std::vector<int> source_ids;
    std::vector<int32_t> basin_at,outlets,station_cells;
    std::vector<int64_t> flow_receivers;
    std::vector<LakeStorageGeometry> geometry;
    std::vector<std::vector<std::array<int32_t,3>>> lake_triangles;
    std::vector<double> station_flow_m3s; // station-major, then day
    std::vector<double> surface_exit_m3;
    std::vector<double> underground_exit_m3;
    std::vector<double> mean_transfer_m3s; // Includes karst transfers; use basin_at to identify lake nodes.
    double surface_input_m3=0,shore_input_m3=0,residual_m3=0;
};
// All inputs are generator source data. Seepage is an explicit material
// scenario (m/day for each source basin), transferred out of the surface domain.
WatershedSeason watershed_season(const Group& source,const LakeSet& basins,
    const WatershedWeather& weather,const Config& config,const std::vector<int32_t>& stations,
    const std::vector<double>& seep_m_day,double initial_fill_fraction=0);
}
