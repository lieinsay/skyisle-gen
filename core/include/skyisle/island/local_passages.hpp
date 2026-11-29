#pragma once
#include "skyisle/island/local_watershed.hpp"

namespace skyisle::island {

// Undisturbed climate supply on the source mesh by actual weather day. The
// coefficients below are diagnostic scenarios for mapped openings.
std::vector<double> local_runoff_factors(const LocalMesh& mesh,const Config& cfg,
                                        const LocalWaterForcing& weather,
                                        std::vector<int>* node_bands=nullptr,
                                        std::vector<std::vector<double>>* daily_band_response=nullptr);
// 将实际逐日来水按流量分档，保留各档真实均值与频率，供长期地貌演化使用。
Config local_forming_weather(const LocalMesh& mesh, const Config& cfg, const LocalWaterForcing& weather,
                             int spinup_days);
struct LocalSupplySeries {
    std::vector<std::vector<double>> flow_m3s;
    std::vector<double> geometric_pond_m3,topographic_area_m2;
    std::vector<double> lake_in_m3,lake_land_runoff_m3;
    int lake_internal_conduits=0;
    double input_m3=0,exit_m3=0,final_pipe_m3=0,max_day_residual_m3=0;
    int graph_nodes=0;
};
LocalSupplySeries local_fast_supply(const LocalMesh&,const Config&,const LocalWaterForcing&,
                                   const std::vector<int>& gauges,const std::vector<int>& lake_nodes={},
                                   const std::vector<double>& lake_support_area={});

struct LocalPassageRouting {
    std::vector<int> destination;
    std::vector<int> cover_owner;
    std::vector<uint8_t> covered_inlet;
    std::vector<double> capacity_m3s, length_m, surface_m3yr, captured_m3yr, area_power;
    std::vector<std::vector<double>> surface_class_m3s;
    double input_m3yr=0,exit_m3yr=0,max_budget_difference_m3yr=0;
    int contacts=0,depressions=0;
    int bounded_bank_sections=0,unconfined_bank_sections=0;
    int unresolved_open_candidates=0;
};

class LocalBankSurvey {
public:
    explicit LocalBankSurvey(const LocalMesh& mesh);
    double elevation(double x,double z,const std::vector<double>& ground)const;
private:
    double ox=0,oz=0,spacing=0;int columns=0,rows=0;
    std::vector<int> nodes;
};
LocalPassageRouting local_route_passages(const LocalMesh& mesh,const LocalRoute& route,
    const std::vector<uint8_t>& lith,const std::vector<double>& ground,const Config& cfg,
    double reference_runoff_m_yr,const LocalBankSurvey* banks=nullptr,bool layout_only=false);
LocalPassageRouting local_route_passages(const LocalMesh& mesh, const Config& cfg,bool layout_only=false);

struct LocalMappedPassages {
    std::vector<LocalPipeSpec> pipes;
    std::vector<int> portal_nodes;
};
// 从已演化床面登记落水点、回泉、实际路径长度和覆土控制面积。
LocalMappedPassages local_map_passages(const LocalMesh& mesh, const Config& cfg,
                                      double specific_yield, double ground_speed_m_s);
// 将原生通路登记投影到同源细网格，逐条核对覆土面积与体积。
LocalMappedPassages local_project_passages(const LocalMesh& source, const LocalMesh& target,
        const LocalTerrainProjection& projection, const LocalMappedPassages& native_passages);

}
