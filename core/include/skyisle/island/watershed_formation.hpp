#pragma once

#include "skyisle/island/local_rock_detail.hpp"

namespace skyisle::island {

struct WatershedBed {
    LocalMesh terrain;
    LocalSolidLedger solid;
    RockDetailLedger subgrid_rock;
    RockDetailLedger exposed_rock;
    Config forming_config;
};

struct WatershedReplayOptions {
    int day = 0;
    double seconds = 0;
    double max_step_seconds = 3600;
    double specific_yield = 0;
    double ground_speed_m_s = 0;
    std::vector<double> seep_m_day;
    int refinement = 0;  // 0 直接使用床面；正数细化水力控制域。
};

struct WatershedReplay {
    LocalMesh terrain;  // 水力控制域使用同一物理床面
    LocalWaterResult water;
};

// 先从两档岩面保留共同支持的细起伏，再用先导演化后的自然洼地选择露岩校正位置。
WatershedBed form_watershed_bed(LocalMesh early, const std::array<EarlyRockObservation,2>& observations,
        const Config& config, const LocalWaterForcing& weather, int spinup_days, uint64_t seed,
        std::vector<double>* registered_rock = nullptr);

// 按已演化的河道及演化前后的溢流洼地选择同源细网。格距过渡至多相差一档。
std::vector<uint8_t> watershed_detail_levels(const LocalMesh& early, const WatershedBed& bed,
        int rows, int cols, int refinement);

// 从该生成请求的第一天起连续回放至指定实时时刻，地下水路从实际床面读取。
WatershedReplay replay_watershed(const LocalMesh& bed, const Config& forming_config,
        const LocalWaterForcing& weather, const WatershedReplayOptions& options, LocalMesh* finer_terrain = nullptr);

}
