// 整群生成（island.generate 的算法部分）与粗版降采样（lod._block_reduce）。写产物（npz / json / png / 预览图）在前端。
#pragma once

#include <functional>
#include <optional>

#include "skyisle/island/types.hpp"
#include "skyisle/island/watershed_formation.hpp"

namespace skyisle::island {

// 粗版：按 f × f 块降采样（右 / 下边补虚空到 f 的整数倍）
struct LodBlock {
    int H = 0, W = 0, f = 1;
    std::vector<uint8_t> land, landcover, water;   // 陆地占比 0–255、众数地表类、河湖占比 0–255
    std::vector<float> height, peak;               // 块内陆地平均高 / 最高（无陆地 NaN）
    std::vector<int16_t> island;                   // 块内陆地最多的岛号（−1 = 虚空）
};
LodBlock block_reduce(const Group& g, int f);

// 按米给出正的有限格距，取整为原生格距的倍数，去重并从粗到细返回。
std::vector<LodBlock> block_reduce_lods(const Group& g, const std::vector<double>& resolutions_m);

struct GenerationOptions {
    int year = 0;         // 该世界历法的年份，决定逐日天气随机流
    int steps = 5;        // 1 地形，2 加水系与资源，3 加四季与逐日曲线，4 加逐日天气，5 加聚落
    double res_m = 0.0;   // 原生格距（m），0 取配置值 island.res_m
    int threads = 1;
    std::vector<double> lod_resolutions_m;
    int watershed_refinement = 0;  // 0 为普通生成。正数额外生成待演化的流域初态。
    int watershed_years = 0;  // 从 year 起为流域提供逐年的原生天气。0 为只生成初态。
    std::optional<std::vector<int>> watershed_rock_islands;  // 请求独立两档岩面。空数组覆盖所有可构网的岛。
    std::optional<int> watershed_formation_spinup;  // 生成演化床面，丢弃供水统计开始前的整年数。
    std::optional<WatershedReplayOptions> watershed_replay;
    int watershed_detail_refinement = 0;  // 0 保留先导网格。正数在形成的河道和洼地细网重演地貌。
    // 打包时逐岛接收成熟地貌，释放已使用的调查网。无接收者时仍保留全部诊断结果。
    std::function<void(const Group&, const WatershedBed&, const LocalWaterForcing&)> receive_watershed_bed;
    // 顺序号、总岛数、原生岛号、加密倍数和已演化年数，回调抛出异常时结束本次生成。
    std::function<void(size_t,size_t,int,int,double)> watershed_progress;
};

struct GeneratedGroup {
    Group group;
    std::vector<LodBlock> lods;  // 原生水系完成时采样，早于资源与聚落对地表的改动
    std::vector<LocalMesh> watershed_initial;  // 各个有原生陆地四边形的岛按岛号排列
    std::optional<LocalWaterForcing> watershed_weather;
    std::vector<std::array<EarlyRockObservation,2>> watershed_rock;  // 与 watershed_initial 按下标对应
    std::vector<WatershedBed> watershed_beds;
    std::vector<WatershedReplay> watershed_replays;
};

// 有整群精细地貌配置时，从配置取样本尺度与天气窗口。显式初态请求仍可单独核对早期地貌。
GenerationOptions resolve_group_watershed(const Config& config, GenerationOptions request);
WatershedReplayOptions watershed_moment(const Config& config, int day, double seconds);
// 从同一群的四季曲线和按年随机流追加整年天气，已有历史逐值保留。
void extend_watershed_weather(LocalWaterForcing& weather, const Group& group, const Config& config, size_t days);
void attach_previous_weather_year(LocalWaterForcing& weather, const Group& group, const Config& config);

[[nodiscard]] GeneratedGroup generate(const NodeInputs& inp, const PlanetView& pv, const Config& c, const GenerationOptions& options);

// 兼容以位置参数和可选输出参数调用的 C++ 工具。
Group generate(const NodeInputs& inp, const PlanetView& pv, const Config& c, int year = 0, int steps = 5, double res_m = 0.0, int threads = 1,
               const std::vector<double>& lod_resolutions = {}, std::vector<LodBlock>* lods = nullptr);

}  // namespace skyisle::island
