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
    std::vector<LocalPipeSpec> passages;
    double runoff_manning_n = 0.; // Capacity-constrained slope reconstruction when the source profile requests it.
};

// Opt-in direct formation on registered rock. The input contacts describe the
// fully folded survey; transport is integrated over the two structural epochs.
LocalSolidLedger direct_watershed_bed(LocalMesh& mesh,const Config& config,
    const std::function<void(int,double)>& progress = {});
std::vector<uint8_t> watershed_survey_levels(const Group& source,int refinement,const Config& config,
    const Group* drainage=nullptr);

// 用两档同源岩面和原始覆土登记露岩，再用真实天气从这份岩土起算。
WatershedBed form_watershed_bed(LocalMesh early, const std::array<EarlyRockObservation,2>& observations,
        const Config& config, const LocalWaterForcing& weather, int spinup_days, uint64_t seed,
        std::vector<double>* registered_rock = nullptr, const std::function<void(int,double)>& progress = {});

// 按已演化的河道及演化前后的溢流洼地选择同源细网。格距过渡至多相差一档。
std::vector<uint8_t> watershed_detail_levels(const LocalMesh& early, const std::vector<double>& registered_rock,
        const WatershedBed& bed, int rows, int cols, int refinement);

// 从该生成请求的第一天起连续回放至指定实时时刻，地下水路从实际床面读取。
WatershedReplay prepare_watershed_replay(const LocalMesh& bed, const Config& forming_config,
        const WatershedReplayOptions& options, LocalMesh* finer_terrain = nullptr);
WatershedReplay replay_watershed(const LocalMesh& bed, const Config& forming_config,
        const LocalWaterForcing& weather, const WatershedReplayOptions& options, LocalMesh* finer_terrain = nullptr);

// 同一床面、天气和通道。后续时刻从上次接受的地表及地下库存起算，较早时刻从原始天气首日回放。
// 可选停止标志只允许从 false 变为 true。取消时返回 false，原检查点保持不变。
bool seek_watershed(WatershedReplay& replay, const Config& forming_config, const LocalWaterForcing& weather,
        const WatershedReplayOptions& options, const std::function<void(int,double,double)>& progress = {},
        const std::atomic<bool>* cancel = nullptr);

}
