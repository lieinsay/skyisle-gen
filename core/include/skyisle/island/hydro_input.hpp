#pragma once

#include "skyisle/island/island_body_3d.hpp"
#include <string_view>

namespace skyisle::island {

struct HydroIdentity {
    uint64_t seed;
    int64_t node;
    int32_t island;
    std::string island_sha1;
    int32_t start_day;
    double start_seconds;
};

// Only the existing ZWW file needs an inflate adapter. ZHY1 itself is uncompressed.
using WeatherInflate = std::function<std::vector<uint8_t>(const uint8_t*, size_t, size_t)>;
struct HydroSource {
    HydroIdentity id;
    std::string zib_sha256, weather_sha256;
    IslandBody3D body;
    LocalWaterForcing weather;
    HydroSource(HydroIdentity expected, std::string_view zib, std::string_view weather_file,
                const WeatherInflate& inflate);
};

// Row-major ZIB control mesh. Catchments [0,R) are reaches, [R,R+L) lakes,
// R+L drains straight to the rim. station is the receiving reach station or -1.
struct HydroCell {
    uint32_t grid;
    int32_t owner, station;
    float area_m2, elevation_m, slope_deg, runoff_ratio;
    uint8_t material, lake_surface;
};

struct HydroTransfer {
    int32_t from, from_station, to, to_station;
    int32_t cavity; // -1: entire surface flow. Otherwise a same-reach bypass.
    double x0, z0, x1, z1, fraction;
};

struct HydroDay {
    double rain_mm, temp_c;
    // mm/day at midnight, noon and the next midnight. Linear between knots.
    std::array<double,3> rate;
};

struct HydroParameters {
    double fast_days, slow_days, bfi, snow_c, melt_mm_c_day, lake_loss_m_day;
    double mean_runoff_mm, mean_rain_mm;
    std::array<double,SUB_MAT_COUNT> ksat_m_day;
};

struct HydroStores {
    // Snow over land, fast and slow per unit runoff ratio. Multiply the last
    // two by cell.runoff_ratio for local depths. Lake cells carry no land stock.
    double snow_mm, fast_mm, slow_mm;
};

struct HydroSupply {
    double rain_mm=0., melt_mm=0., rain_m3=0., fast_m3=0., base_m3=0., lake_rain_m3=0.;
    double runoff_m3() const { return fast_m3 + base_m3; }
    double supply_m3() const { return runoff_m3() + lake_rain_m3; }
};

struct HydroMoment {
    HydroStores stores;
    std::vector<double> lake_volume_m3, lake_stage_m, lake_outflow_m3s;
    // One amount per transfer, debited and credited together. Caves have
    // instantaneous transit in ZIB1, no separately withdrawable water stock.
    std::vector<double> transfer_m3s;
    double rain_mm_day=0., runoff_m3s=0., base_m3s=0., lake_rain_m3s=0., lake_loss_m3s=0.;
    double river_out_m3s=0., rim_out_m3s=0., unlinked_spill_m3s=0., lake_change_m3s=0.;
};

// Reference routing only. These terms exclude supply already accounted
// for by integrate(). Unlinked weirs do not have a downstream reach in ZIB.
struct HydroBudget {
    double river_m3=0., rim_m3=0., unlinked_spill_m3=0., lake_loss_m3=0.;
    double lake_storage_change_m3=0., snow_change_m3=0., groundwater_change_m3=0.;
    double land_loss_m3=0.;
};

struct HydroArea {
    double land_m2=0., effective_m2=0., lake_m2=0.;
    void add(const HydroCell& cell);
};

class HydroInput {
public:
    static constexpr uint32_t version=1;
    static constexpr double day_seconds=86400.;
    static constexpr int year_days=336;
    static HydroInput build(const HydroSource& source);
    static HydroInput decode(std::string_view archive, const HydroSource& source);
    std::vector<uint8_t> encode() const;

    // Absolute physical seconds since weather day 0. Intervals are half-open.
    // No cursor, no routing terms, no multiplication by the number of substeps.
    HydroSupply integrate(double t0, double t1) const;
    HydroSupply integrate_cell(size_t index, double t0, double t1) const;
    HydroSupply integrate_catchment(size_t owner, double t0, double t1) const;
    HydroMoment moment(int day, double seconds) const;
    HydroBudget year_budget(size_t year) const;
    const HydroMoment& initial() const { return initial_; }
    const auto& cells() const { return cells_; }
    const auto& days() const { return days_; }
    const auto& transfers() const { return transfers_; }
    const auto& areas() const { return areas_; }
    double reference_runoff_ratio() const;
    const auto& parameters() const { return params_; }
    const auto& area() const { return total_; }
    const auto& identity() const { return id_; }
    const auto& grid() const { return grid_; }
    int reaches() const { return reaches_; }
    int lakes() const { return int(lakes_.size()); }

    struct Grid { int32_t rows,cols; double x0_m,z0_m,spacing_m; };

private:
    friend struct HydroCodec;
    HydroInput() = default;
    static HydroInput layout(const HydroSource& source);
    void verify_cells(const IslandBody3D& body) const;
    HydroIdentity id_{};
    std::string zib_sha256_, weather_sha256_;
    Grid grid_{};
    HydroParameters params_{};
    int32_t reaches_=0;
    std::vector<HydroCell> cells_;
    std::vector<HydroDay> days_;
    std::vector<HydroTransfer> transfers_;
    HydroMoment initial_;

    // Derived once. Curves remain authoritative in the paired ZIB, never duplicated on disk.
    struct Lake {
        double floor_m,spill_m,outlet_width_m;
        std::array<double,9> level,volume,area;
        double stage(double v) const;
        double surface(double v) const;
        double outflow(double v) const;
    };
    struct Boundary { HydroStores stores; std::vector<double> volume; };
    std::vector<Lake> lakes_;
    std::vector<Boundary> starts_;
    std::vector<HydroArea> areas_;
    HydroArea total_;
    std::vector<int> order_, outgoing_, bypass_;
    std::vector<double> above_sink_m2_;

    void index(const HydroSource& source);
    HydroSupply interval(double t0, double t1, const HydroArea& area) const;
    void route(HydroMoment& m, double yield_ms, double rain_ms, double dt_s) const;
    void advance_lakes(HydroMoment& m, int day, double seconds, HydroBudget* budget=nullptr) const;
};

} // namespace skyisle::island
