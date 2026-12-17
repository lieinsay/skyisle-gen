// 整岛三维连续底子（方案 A，2026-12-09）：
//   1. 从未刻方格谷的原始构造基底出发，用 C2 双三次 B 样条与非正交构造层理建立连续三维地质体；
//   2. 按「原始构造地形 → 降雨汇流 → 水流冲淤成槽与泥沙筛洼」的正向因果演化连续河谷、深潭-浅滩与成因湖盆；
//   3. 同步建立连续潜水面与符合空岛层序的天然三维地下空间（石灰岩溶洞与暗河、断层裂隙矿脉、深部浮石骨架空腔）；
//   4. 支持空间分块（256 m 块）按需生成顺应河岸/湖岸/硬岩山崖折线的非规则贴线三角网（Constrained Delaunay）与共享顶点连续水位场；
//   5. 提供紧凑无损归档 ZIB1 编解码，兼顾极小基础包体积与游戏瞬移毫秒级分块求值。
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "skyisle/config.hpp"
#include "skyisle/island/local_watershed.hpp"
#include "skyisle/island/strat.hpp"
#include "skyisle/island/types.hpp"

namespace skyisle::island {

// 三维岛体材料分类（服务地貌成因与后续真三维挖掘力学）
enum SubsurfaceMat : uint8_t {
    SUB_AIR = 0,            // 岛体外部或地表以上空气
    SUB_ALLUVIUM = 1,       // 河湖冲积砂砾/粉砂层（松散无黏聚力，休止角 ~32°，无支护易坍塌）
    SUB_REGOLITH = 2,       // 风化残积/坡积碎石黏土层（弱黏聚力，休止角 ~27°，大跨度易塌）
    SUB_TALUS = 3,          // 陡崖坡脚崩积角砾倒石堆（松散块石，休止角 ~36°）
    SUB_LIMESTONE = 4,      // 硬海相石灰岩层（高抗拉强度 ~8 MPa，可自承洞顶，发育岩溶）
    SUB_MARL = 5,           // 软泥灰岩隔水互层（抗拉强度 ~2.5 MPa，隔水底板）
    SUB_GABBRO = 6,         // 坚硬辉长岩基底（抗拉强度 ~16 MPa，陡倾节理成硬棱山崖）
    SUB_SERPENTINITE = 7,   // 深部变质蛇纹岩（抗拉强度 ~6 MPa）
    SUB_ORE_VEIN = 8,       // 顺构造断层穿插的热液富集金属矿脉带
    SUB_PUMICE = 9,         // 空岛底层闭孔浮石核心骨架（轻质多孔，托举岛体）
    SUB_CAVE_AIR = 10,      // 天然地下空腔（岩溶溶洞大厅 / 断层裂隙腔 / 浮石巨洞）空气部分
    SUB_CAVE_WATER = 11,    // 地下暗河或饱水溶洞水体
    SUB_MAT_COUNT = 12
};

const char* subsurface_mat_name(uint8_t mat);
double subsurface_mat_ksat_m_day(uint8_t mat);

// 任意三维坐标 (x, y, z) 的地质与挖掘力学点查结果
struct GeologyPoint3D {
    uint8_t mat = SUB_AIR;
    bool inside_island = false;
    bool saturated = false;       // 是否处于潜水面或暗河水面以下
    double ground_y = 0.0;        // 该平面位置的地表高程（m）
    double rock_y = 0.0;          // 基岩顶面高程（m）
    double water_table_y = 0.0;   // 潜水面高程（m）
    double bottom_y = 0.0;        // 岛底浮石龙骨外壳高程（m）
    double pore_head_m = 0.0;     // 地下水压力水头（m，饱水带 > 0）
    double tensile_mpa = 0.0;     // 岩石抗拉强度（MPa；松散层为 0）
    double repose_deg = 0.0;      // 松散层天然休止角（度；无支护挖掘坍塌角）
    double ksat_m_day = 0.0;      // 饱和渗透系数 K_sat（m/day；衔接雨洼下渗与筑坝/挖渠防渗）
    int cavity_id = -1;           // 所在天然地下空间编号（不在空腔内为 -1）
};

// 地表连续场的单点求值结果
struct ContinuousSurfaceSample {
    bool land = false;
    double coast_dist_m = -1000.0;
    double ground_y = 0.0;
    double rock_y = 0.0;
    double soil_m = 0.0;
    double alluvium_m = 0.0;
    double talus_m = 0.0;
    double strat_top_y = 0.0;
    double skel_top_y = 0.0;
    double water_table_y = 0.0;
    double bottom_y = 0.0;
    double nx = 0.0, ny = 1.0, nz = 0.0;  // 连续曲面解析单位法线
    double slope_deg = 0.0;
    double macro_slope_deg = 0.0;         // 去微节理高频起伏后的成因宏观坡度（保证地貌分区连片不碎）
    double ridge_convex_m = 0.0;          // 240m 尺度正地形山脊凸起高差（m；>0 为凸起山梁，<0 为凹陷盆底）
    double chan_valley_w = 0.0;           // 连续河道/漫滩过渡权重（>=1 为河槽内，0.32..1 为冲积漫滩，0 为谷外）
    double lake_basin_w = 0.0;            // 连续湖盆底床过渡权重（>=1 为常水湖盆内，0..1 为近岸滩地）
    uint8_t bedrock_lith = LI_VOID;
    uint8_t surface_mat = SUB_AIR;
    uint8_t zone = 0;                     // 0 普通坡地 / 1 河槽 / 2 漫滩 / 3 湖盆 / 4 露岩陡崖 / 5 洞口
    int reach_id = -1;
    double reach_s_m = 0.0;
    double reach_n_m = 0.0;
    double river_cut_m = 0.0;            // 仅计连续河槽相对同点母地形的下切，不含洞口
    int lake_id = -1;
    double original_rock_y = 0.;        // 河槽及洞口切削前的结构基岩
};

// 正向水沙冲淤形成的连续河段断面站
struct RiverStation {
    double s_m = 0.0;             // 自该段起点的弧长（m）
    double x = 0.0, z = 0.0;      // 河槽中心线世界坐标（m）
    double tx = 1.0, tz = 0.0;    // 顺流单位切向量
    double curvature = 0.0;       // 有符号平面曲率（1/m；左弯正、右弯负）
    double area_km2 = 0.0;        // 上游汇水面积（km²）
    double q_mean_m3s = 0.0;      // 年均流量（m³/s）
    double q_bf_m3s = 0.0;        // 成槽平岸流量（m³/s）
    double slope = 0.002;         // 均衡河床比降
    double z_orig = 0.0;          // 冲刷前连续构造地面高程（m）
    double z_thalweg = 0.0;       // 冲淤平衡最深泓底高程（m）
    double z_rock_bed = 0.0;      // 河床下伏基岩高程（m）
    double z_sill = 0.0;          // 下游天然浅滩托水槛高程（m，决定枯水蓄水底界）
    double w_bf_m = 4.0;          // 平岸河槽顶宽（m）
    double d_bf_m = 0.6;          // 平岸平均槽深（m）
    double d_max_m = 0.8;         // 平岸最深处槽深（m；弯道凹岸/硬岩束窄处加深）
    double w_fp_m = 12.0;         // 河谷冲积漫滩全宽（m）
    double asymmetry = 0.0;       // 深泓横向偏心率（[-0.55, 0.55]，弯道偏向外侧凹岸）
    double d50_mm = 20.0;         // 床沙中值粒径（mm）
    uint8_t lith = LI_LIME;       // 河床/岸脚基岩类别
    bool hard_left = false;       // 左岸是否切露硬岩陡岸
    bool hard_right = false;      // 右岸是否切露硬岩陡岸
};

struct ContinuousReach {
    int id = 0;
    int order = 1;                // Strahler 河序
    bool is_main_stem = false;    // 是否属于本岛主河干流
    bool is_ephemeral = false;    // 是否为上游暴雨临时山溪（平时干沟无水，仅大雨/强融雪超渗时起流）
    int down_reach = -1;          // 汇入的下游河段（-1 表示直通岛缘、湖盆或落水洞）
    int down_station = -1;        // 汇入下游河段的断面下标
    int into_lake = -1;           // 汇入的湖盆编号（-1 为无）
    int from_lake = -1;           // 若为湖盆溢口出流河段，记录源湖编号
    int into_cavity = -1;         // 若没入岩溶落水洞，记录地下溶洞编号
    int from_cavity = -1;         // 若由岩溶大泉补给，记录地下溶洞编号
    // v4 的同河段旁路。返泉站从本站起恢复全量，两个下标均以原断面为准。
    int sink_station = -1, spring_station = -1;
    double length_m = 0.0;
    std::vector<RiverStation> stations;

    bool exits_island() const {
        // 同河返泉只分走两站之间的水，末站仍向岛外排水。
        return down_reach < 0 && into_lake < 0 && !stations.empty() &&
            (into_cavity < 0 || (from_cavity == into_cavity && sink_station >= 0 &&
             spring_station > sink_station && size_t(spring_station) < stations.size()));
    }
};

struct ContinuousLake {
    static constexpr double high_stage_fraction = 1.5;
    static constexpr double basin_step_m = 16.0;
    static constexpr uint32_t basin_archive_tag = 0x314d424c; // LBM1
    static constexpr uint32_t lake_cache_archive_tag = 0x324d424c; // LBM2，旧浮点缓存
    static constexpr uint32_t packed_lake_cache_archive_tag = 0x334d424c; // LBM3
    static constexpr uint32_t solution_cache_tag = 0x344d424c; // LBM4，同布局，含水下溶蚀的实床
    static constexpr double access_archive_scale = 2000.0;
    static constexpr uint64_t max_grid_cells = 500'000;
    static bool valid_grid_dimensions(uint32_t rows, uint32_t cols) {
        return (rows == 0) == (cols == 0) && uint64_t(rows) * cols <= max_grid_cells;
    }
    int id = 0;
    double cx = 0.0, cz = 0.0;                    // 盆心世界坐标（m）
    double west = 0.0, east = 0.0, north = 0.0, south = 0.0;
    double floor_m = 0.0;                         // 淤积后湖床最低点高程（m）
    double spill_m = 0.0;                         // 天然鞍部溢口高程（m）
    double outlet_x = 0.0, outlet_z = 0.0;        // 溢口世界坐标（m）
    double outlet_width_m = 8.0;                  // 溢口有效宽顶堰宽（m）
    double direct_area_km2 = 0.0;                 // 直接陆面集水面积（km²）
    double total_area_km2 = 0.0;                  // 含入湖支流的总集水面积（km²）
    double mean_inflow_m3s = 0.0;                 // 年均入湖总流量（m³/s）
    double max_area_m2 = 0.0;                     // 溢口水位下的湖面面积（m²）
    double max_volume_m3 = 0.0;                   // 溢口水位下的最大蓄水库容（m³）
    int out_reach = -1;                           // 溢口下游承接河段编号
    double outlet_crest_s_m = 0.0;                // 控制槛弧长，读取或构建空间索引时重建
    std::array<double, 9> level_curve_m{};        // 分段水位表（floor → spill + 1.5m）
    std::array<double, 9> area_curve_m2{};        // 对应水面面积
    std::array<double, 9> vol_curve_m3{};         // 对应库容体积
    double natural_flood_ceiling_m() const {
        const double high = level_curve_m.back();
        return std::max(high + 0.65, high + (high_stage_fraction - 1.0) * (high - level_curve_m[7]));
    }
    std::vector<std::array<double, 2>> core_pts;  // 盆内深水骨架种子点（支持任意非凸弯曲/分叉湖盆连通水深求交）
    std::vector<std::array<double, 2>> core_access_m;  // 实床鞍高与含泄流损失的水头，运行时重建
    struct BasinGrid {
        double west = 0.0, north = 0.0;
        int rows = 0, cols = 0;
        std::vector<uint8_t> exterior; // 汇水拓扑给出的湖盆外侧
        double step = basin_step_m;
    } basin;
    struct AccessField {
        double west = 0, north = 0, step = 0;
        int rows = 0, cols = 0;
        std::vector<float> head;
        std::vector<float> spill_loss;
    } access;
    std::vector<std::array<double, 2>> shoreline; // 主闭合岸线环（供摘要与总览兼容）
    std::vector<std::vector<std::array<double, 2>>> shore_loops; // 溢口等高线非凸光滑岸线环集合（含湖湾与湖心岛岸线）
};

// 供地表材质复用既有的湖盆可达水头和越槛损失。精确水面和交互仍由
// evaluate_continuous_water 按实际床面与阻水脊求解。
namespace lake_storage {
double sample_lake_access(const ContinuousLake& lake, double x, double z);
double sample_lake_spill_loss(const ContinuousLake& lake, double x, double z);
double lake_surface_stage(double stage, double ground, double head, double crest);
}  // namespace lake_storage

// 天然地下三维空间骨架（溶洞/暗河、断层矿脉裂隙、浮石骨架巨洞）
struct SubsurfaceNode {
    double x = 0.0, y = 0.0, z = 0.0;  // 腔体中心三维世界坐标（m）
    double rx_m = 2.0;                 // 水平半宽（m）
    double ry_m = 2.0;                 // 垂直半高（m）
    double water_depth_m = 0.0;        // 腔底地下暗河或积水深度（m）
};

struct SubsurfaceCavity {
    int id = 0;
    uint8_t kind = 0;                  // 0 石灰岩溶洞与暗河 / 1 断层裂隙与富矿囊 / 2 浮石骨架巨型空腔
    bool open_inlet = false;           // 上端是否在地表成落水洞口
    bool open_outlet = false;          // 下端是否在地表/崖壁成返泉洞口或穿山天窗
    double flow_mean_m3s = 0.0;        // 地下暗河年均过流量（m³/s）
    double strike_deg = 0.0;           // 主走向方位角（度）
    double dip_deg = 70.0;             // 断层/裂隙倾角（度，kind==1 用）
    std::vector<SubsurfaceNode> nodes;
    std::vector<std::vector<SubsurfaceNode>> branches; // 第一节点与干路交汇，末端尖灭
    template<class F> void each_path(F&& visit) const {
        visit(nodes);
        for (const auto& path : branches) visit(path);
    }
};

// 硬岩山崖/岩脊特征折线（供贴线网格对齐与硬边法线断开）
struct HardBreakline {
    uint8_t kind = 0;                  // 0 硬岩崖顶线 / 1 硬岩崖脚线 / 2 裸岩尖锐山脊线
    std::vector<std::array<double, 3>> pts; // (x, y, z)
};

// 动态人工水工节点覆写预留（大坝抬堰蓄水、水闸控流、抽水器守恒源汇；天然状态为空，防止后续动态水玩法引发底层大改）
struct HydraulicNodeOverride {
    int reach_id = -1;
    int station_id = -1;
    int lake_id = -1;
    double crest_elev_m = -1e9;        // 人工坝顶/闸槛高程（> -1e8 时生效，抬高上游蓄水位）
    double gate_width_m = -1.0;        // 闸门过流净宽（m；0 表示关闸截流，<0 表示自由溢流）
    double source_sink_m3s = 0.0;      // 抽水器/输水渠守恒源汇流量（m³/s；+Q 注入，-Q 抽排）
};

// 指定历日时刻的全岛水情瞬时解（毫秒级求算）
struct WaterMomentState {
    int day = 0;
    double seconds = 0.0;
    // Raw calendar storage and flux, before the display factors are bounded.
    double snow_mm = 0., fast_mm = 0., slow_mm = 0.;
    double runoff_mm_day = 0., baseflow_mm_day = 0.;
    double runoff_factor = 1.0;        // 当刻快流+融雪+基流综合产流倍率（相对年均）
    double baseflow_factor = 1.0;      // 当刻慢速地下水/岩溶返泉倍率
    double topsoil_saturation = 0.0;   // 当刻全岛表土孔隙含水饱和度 [0, 1]（供游戏地形 Shader 渲染平地浅雨洼与坡面湿润）
    double total_outflow_m3s = 0.0;    // 全岛地表+泉口总出流（m³/s）
    double total_surface_water_m3 = 0.0;

    std::vector<double> lake_stage_m;
    std::vector<double> lake_volume_m3;
    std::vector<double> lake_area_m2;
    std::vector<double> lake_outflow_m3s;

    // 与 reaches[r].stations[i] 一一对应
    std::vector<std::vector<double>> reach_flow_m3s;
    std::vector<std::vector<double>> reach_stage_m;
    std::vector<std::vector<double>> reach_max_depth_m;
    std::vector<std::vector<double>> reach_wet_width_m;
    std::vector<std::vector<double>> reach_velocity_ms;

    // 只有人工控制槛抬高水面时才分配，与河站一一对应。
    std::vector<std::vector<double>> reach_overbank_extra_m;
    struct DamControl {
        int reach_id;
        int station_id;
        bool blocks_downstream;
    };
    std::vector<DamControl> dam_controls;
    std::vector<std::vector<int>> reach_dam_influence;
    double max_overbank_extra_m = 0.0;

    std::vector<double> cavity_flow_m3s;
};

// 方案 A 非规则贴线三角网（单块 256m×256m 或指定观察窗口输出）
struct ChunkSurfaceMesh {
    double west = 0.0, east = 0.0, north = 0.0, south = 0.0;
    double build_ms = 0.0;             // 本次建网与水位求交实测耗时（毫秒）

    std::vector<double> xyz;           // [N * 3] 顶点 (x, y, z)
    std::vector<double> rock_y;        // [N] 基岩顶面高程
    std::vector<double> soil_m;        // [N] 松散覆土/冲积层总厚
    std::vector<double> water_stage_m; // [N] 共享顶点连续水位场 η
    std::vector<double> signed_depth_m;// [N] 带符号水深 d = η - y（跨共边严格连续，零等值线即平滑水边）
    std::vector<double> water_table_y; // [N] 潜水面高程
    std::vector<float> normals;        // [N * 3] 连续地形单位法线
    std::vector<uint8_t> lith;         // [N] 下伏基岩岩性
    std::vector<uint8_t> mat;          // [N] 表层材料 SubsurfaceMat
    std::vector<uint8_t> hard_vertex;  // [N] 是否处于硬岩折棱上

    std::vector<int32_t> triangles;    // [M * 3] 顶点下标 (a, b, c)
    std::vector<float> face_normals;   // [M * 3] 三角面几何法线（硬岩山崖折面直接使用此法线立住真棱角）
    std::vector<uint8_t> hard_face;    // [M] 1 = 裸露硬岩陡折面（法线不跨棱抹圆），0 = 软土圆顺曲面
    std::vector<uint8_t> face_zone;    // [M] 地貌分区标签
    std::vector<std::array<int32_t, 2>> constrained_edges; // 嵌入的河岸/湖岸/山崖特征边
};

// 全岛千米级高清鸟瞰栅格采样输出（直接评估连续地质场与水网亚像素覆盖，避免大跨度粗三角失真）
struct OverviewRaster {
    int width = 0, height = 0;
    double eval_ms = 0.0;
    std::vector<uint8_t> land;         // [H * W]
    std::vector<float> ground_y;       // [H * W]
    std::vector<float> soil_m;         // [H * W]
    std::vector<float> normals;        // [H * W * 3]
    std::vector<uint8_t> hard_mask;    // [H * W]
    std::vector<float> water_depth;    // [H * W]（干地 <= 0，河道含抗锯齿亚像素水深）
    std::vector<float> water_cov;      // [H * W] 水体像素覆盖度 [0, 1]
};

// 地下三维地质剖面仪输出（沿任意线段 (x0,z0) -> (x1,z1) 竖直切开整座岛体）
struct GeologicalCrossSection {
    double x0 = 0.0, z0 = 0.0, x1 = 0.0, z1 = 0.0;
    double length_m = 0.0;
    double y_min = 0.0, y_max = 0.0;
    int nx = 0, ny = 0;
    double eval_ms = 0.0;

    std::vector<double> dist_m;        // [nx] 沿剖面水平距离（m）
    std::vector<double> ground_y;      // [nx] 地表高程
    std::vector<double> rock_y;        // [nx] 基岩顶面（以上为易坍塌松土/砂砾层）
    std::vector<double> sed_base_y;    // [nx] 海相沉积盖层底面（石灰岩/泥灰岩 → 辉长岩界）
    std::vector<double> gabbro_base_y; // [nx] 辉长岩底面（辉长岩 → 蛇纹岩界）
    std::vector<double> skel_top_y;    // [nx] 浮石核心骨架顶面
    std::vector<double> bottom_y;      // [nx] 岛底倒锥外壳高程
    std::vector<double> water_table_y; // [nx] 连续潜水面高程
    std::vector<double> surface_water_y;// [nx] 当刻地表河湖水面高程（干地为 NaN）

    std::vector<uint8_t> mat_grid;     // [ny * nx] 从 y_min 到 y_max 的二维剖面材料矩阵（含切穿的溶洞/暗河/矿脉）
    std::vector<uint8_t> sat_grid;     // [ny * nx] 地下水饱水状态矩阵
};

// MC 式局部三维实心方块地质体素探区输出（直供 WebGL 2 TEXTURE_3D 体素 DDA 与分层剥离/岩层过滤/挖掘坍塌检视）
struct VoxelGeologyVolume {
    double x0 = 0.0, y0 = 0.0, z0 = 0.0;  // 体素盒最小角世界坐标（m）
    double voxel_m = 4.0;                 // 单个立方体方块边长（m）
    int nx = 0, ny = 0, nz = 0;           // 三维体素网格分辨率
    double surface_min_y = 0.0, surface_max_y = 0.0;
    double eval_ms = 0.0;
    std::vector<uint8_t> rg_vol;          // [nz * ny * nx * 2] 交错 (mat_u8, flags_u8: bit0=饱水, bit1=自然空腔壁邻接)
    std::array<uint32_t, SUB_MAT_COUNT> mat_counts{};
};

// 主河深水段定量核验摘要
struct DeepReachMetric {
    int reach_id = -1;
    double threshold_m = 3.0;          // 深水门槛（如 3.0 m）
    double max_continuous_len_m = 0.0; // 最长一段连续水深 >= threshold_m 的河道弧长（m）
    double mid_wet_width_m = 0.0;      // 该深水段中点的水面宽度（m）
    double peak_depth_m = 0.0;         // 该深水段最大水深（m）
    double inflow_m3s = 0.0;           // 深水段上端实测流量（m³/s）
    double outflow_m3s = 0.0;          // 深水段下端实测流量（m³/s）
    double center_x = 0.0, center_z = 0.0;
};

// 地表成因地貌九分类（服务「岛屿地形与地下 3D 透视」分类审核）
enum SurfaceLandformClass : uint8_t {
    LF_COASTAL_RIM = 0,        // 海岸与临空岛缘过渡带
    LF_BARE_CLIFF = 1,         // 裸岩陡崖与硬棱岩壁（坡度 >= 26.5° 且薄土，启用几何硬法线）
    LF_ROCK_RIDGE = 2,         // 裸岩山脊、峰岭与层阶岩台
    LF_TALUS_SLOPE = 3,        // 崖脚崩积倒石堆（粗角砾，休止角 ~36°）
    LF_REGOLITH_SLOPE = 4,     // 风化残积覆土丘陵与山坡（坡度 >= 7.5°，休止角 ~27.5°）
    LF_GENTLE_PLATEAU = 5,     // 连绵缓坡、山间平坝与构造台地（坡度 < 7.5°）
    LF_ALLUVIAL_VALLEY = 6,    // 冲积河谷与漫滩阶地（砂砾粉砂，休止角 ~32°）
    LF_CHANNEL_BED = 7,        // 连续河槽床面（含弯道凹岸深潭与砾石浅滩槛）
    LF_LAKE_BASIN = 8,         // 成因湖盆与汇水洼地底床
    LF_CLASS_COUNT = 9
};

struct BodyCatchmentInfo {
    uint32_t id = 0;                   // 1..M
    uint32_t outlet_node = 0;          // 整岛网格顶点下标
    int channel_rank = 0;              // 按面积排序的有河流域编号（1, 2, ...；无河坡面为 0）
    bool major_scale = false;          // 是否属于主河流域（Strahler >= 3 且达主河面积档）
    int stream_order = 0;              // 出口最高 Strahler 河序
    int headwaters = 0;                // 源头支流数
    double longest_channel_m = 0.0;    // 最长连续调查河路（m）
    double area_m2 = 0.0;              // 汇水陆地水平面积（m²）
    int tree_id = -1;                  // 对应的连续河网树编号（无河坡面为 -1）
};

struct LandformHotspot {
    uint8_t landform = 0;              // SurfaceLandformClass
    double x = 0.0, y = 0.0, z = 0.0;  // 代表性观测中心世界坐标（m）
    double span_m = 420.0;             // 建议观察跨度（m）
    double metric_value = 0.0;         // 代表性指标（如崖面坡度、深槽深度、漫滩宽度、台地连片面积）
};

struct SubsurfaceCavitySummary {
    int id = 0;
    uint8_t kind = 0;                  // 0 石灰岩溶洞与暗河 / 1 断层热液矿脉 / 2 浮石骨架巨洞
    bool open_inlet = false;
    bool open_outlet = false;
    double length_m = 0.0;
    double max_span_m = 0.0;
    double vertical_extent_m = 0.0;
    int branch_count = 0;
    double min_y = 0.0, max_y = 0.0;
    double mean_burial_m = 0.0;        // 平均埋深（距地表米数）
    double flow_mean_m3s = 0.0;
    double water_volume_m3 = 0.0;
    std::array<double, 3> center{};
    std::array<double, 3> inlet{};
    std::array<double, 3> outlet{};
};

// 整岛无缝三维连续网格与地下实体底座（跨历日共享同一份顶点、分块索引、流域归属、地貌分类与地下三维网格）
struct WholeIslandBase3D {
    double build_ms = 0.0;
    std::array<double, 3> origin{};
    std::array<double, 3> surface_low{}, surface_high{};
    std::array<double, 3> full_low{}, full_high{}; // 含空岛浮石底壳的完整三维包围盒

    // 1. 地表无缝非规则贴线三角网（按 16×16 空间瓦片排序，共 N 个顶点、T 个三角形）
    uint32_t vertex_count = 0;
    uint32_t triangle_count = 0;
    std::vector<double> xyz;               // [N * 3] 世界双精度坐标 (x, ground_y, z)
    std::vector<float> rel_xyz_f32;        // [N * 3] 相对 origin 的 float32 坐标（直供 WebGL）
    std::vector<float> soil_wt_f32;        // [N * 2] (soil_m, ground_y - water_table_y)
    std::vector<float> normals_f32;        // [N * 3] C2 连续解析单位法线
    std::vector<float> vertex_blend_f32;   // [N * 4] (macro_slope_deg, coast_dist_m, chan_valley_w, lake_or_neg_talus_w) 连续成因过渡场
    std::vector<uint32_t> vertex_meta;     // [N] bits 0..3: 地貌类, 4..7: 表层材料, 8..11: 下伏基岩, 12: 硬棱标记, 13..24: 流域号
    std::vector<uint32_t> vertex_catchment;// [N] 1..M 流域编号（直供 water.html）

    std::vector<uint32_t> triangles;       // [T * 3] 顶点索引（已按 256 个地理瓦片分块连续排列）
    std::vector<uint8_t> tri_landform;     // [T] 三角面主地貌分类 0..8
    std::vector<uint8_t> tri_hard_face;    // [T] 是否为 >= 26.5° 硬岩陡崖折角面
    std::array<uint32_t, 257> chunk_tri_offsets{}; // 16×16 瓦片的起始三角形下标
    std::array<std::array<double, 3>, 256> chunk_min{}, chunk_max{};

    std::vector<uint32_t> coast_edges;     // [E_coast * 2] 精确贴合 coast_dist == 0 的闭合外海岸边
    std::vector<uint32_t> channel_edges;   // [E_chan * 2] 共用床面顶点的连续河道中心线边
    std::vector<int32_t> channel_edge_reach;   // [E_chan] 所属河段编号
    std::vector<int32_t> channel_edge_station; // [E_chan] 所属断面下标

    std::vector<BodyCatchmentInfo> catchments;
    std::array<double, LF_CLASS_COUNT> landform_area_m2{};
    std::array<uint32_t, LF_CLASS_COUNT> landform_tri_count{};
    std::array<double, SUB_MAT_COUNT> surface_mat_area_m2{};
    std::array<double, SUB_MAT_COUNT> bedrock_mat_area_m2{};
    uint32_t hard_cliff_tri_count = 0;
    double hard_cliff_area_m2 = 0.0;
    std::vector<LandformHotspot> hotspots;

    // 2. 空岛临空断崖壁 + 倒锥浮石底壳三维闭合网格（与地表 coast_edges 逐顶点无缝缝合）
    std::vector<float> bottom_rel_xyz_f32; // [Nb * 3]
    std::vector<float> bottom_normals_f32; // [Nb * 3]
    std::vector<uint8_t> bottom_mat_u8;    // [Nb] SubsurfaceMat
    std::vector<uint32_t> bottom_tris;     // [Tb * 3]

    // 3. 天然三维地下空间网格（溶洞廊道、地下暗河水面、倾斜断层矿脉片、深部浮石空腔）
    std::vector<float> cavity_rel_xyz_f32; // [Nc * 3]
    std::vector<float> cavity_normals_f32; // [Nc * 3]
    std::vector<uint32_t> cavity_meta_u32; // [Nc] bits 0..15: cavity_id, 16..19: kind, 20: is_underground_water
    std::vector<uint32_t> cavity_tris;     // [Tc * 3]
    std::vector<SubsurfaceCavitySummary> cavity_summaries;

    // 4. 三维连续地下潜水面网格与硬岩折线线框
    std::vector<float> wt_rel_xyz_f32;     // [Nw * 3]
    std::vector<float> wt_normals_f32;     // [Nw * 3]
    std::vector<uint32_t> wt_tris;         // [Tw * 3]
    std::vector<float> breakline_rel_xyz_f32; // [E_brk * 2 * 3] GL_LINES 端点相对坐标

    // 4B. 整岛五层实心三维地质层体网格（服务「整岛三维地层逐层剥离 + 垂直爆炸全貌」，顶底闭合 + 外缘海岸侧壁封口）
    uint32_t strata_vertex_count = 0;
    uint32_t strata_tri_count = 0;
    uint32_t strata_rim_edge_count = 0;
    std::vector<float> strata_xz_f32;      // [Ns * 2] (rel_x, rel_z)
    std::vector<float> strata_y_f32;       // [Ns * 6] 相对 origin[1] 的 (H0_ground, H1_rock, H2_sed_base, H3_gab_base, H4_skel_top, H5_bottom)
    std::vector<float> strata_aux_f32;     // [Ns * 2] 相对 origin[1] 的 (strat_top_y, water_table_y)
    std::vector<uint32_t> strata_mat_u32;  // [Ns] bits 0..7: 表土材料, bits 8..15: 沉积顶材料
    std::vector<uint32_t> strata_tris;     // [Ts * 3] 陆地内部三角形索引 (CCW 朝上)
    std::vector<uint32_t> strata_rim_edges;// [Es * 2] 闭合外缘海岸有向边对 (u -> v)
    std::array<double, 5> strata_mean_thick_m{};
    std::array<double, 5> strata_max_thick_m{};
    std::array<double, 5> strata_volume_km3{};

    // 5. 预缓存各顶点的河段/湖盆投影参数，使任意历日水情切换无需重跑地表样条差分（~200ms 极速换日）
    struct CachedVertexHydro {
        int32_t reach_id = -1;
        int32_t lake_id = -1;
        float reach_s_m = 0.0f;
        float reach_n_m = 0.0f;
        float alluvium_m = 0.0f;
        float slope_deg = 0.0f;
        float coast_dist_m = 0.0f;
        uint8_t zone = 0;
    };
    std::vector<CachedVertexHydro> vertex_hydro;
};

// 指定历日时刻在 WholeIslandBase3D 上的三维水系视图帧（直接对接官方 water.html VIEW_FORMAT = 8）
struct WholeWaterFrame3D {
    double eval_ms = 0.0;
    uint32_t cell_count = 0;
    uint32_t water_vertices = 0;           // 湿三角形数 * 3
    uint32_t split_shores = 0;
    int lake_count = 0;                    // 面积 >= 8 公顷的湖盆数
    int small_basin_count = 0;             // 面积 < 8 公顷的小型洼地蓄水数

    // 与官方 surface.gz 逐字节同构的湿面记录：[water_vertices] 项 (vertex_u32, depth_f32, meta_u32) + [split_shores * 3] 项 float32
    std::vector<uint8_t> surface_payload;
    // 与官方 cells.bin 逐字节同构：[cell_count] 项 <dddI (volume_m3, inflow_m3s, outflow_m3s, incoming_faces)
    std::vector<uint8_t> cells_payload;
    // 与官方 bodies.bin 逐字节同构：[num_bodies * 5] 项 float64 (id, area_m2, volume_m3, spill_m, bottom_m)
    std::vector<double> bodies_f64;

    std::array<uint32_t, 256> chunk_water_offset{};
    std::array<uint32_t, 256> chunk_water_count{};
    std::array<double, 256> chunk_max_y{};

    std::vector<int> catchment_flowing_edges;
    std::vector<double> catchment_wet_area_m2;
    double river_area_gt_1cm_m2 = 0.0;
    double river_area_gt_1m_m2 = 0.0;
    double river_area_gt_3m_m2 = 0.0;

    struct PipePassageRecord {
        int id = 0;
        uint32_t inlet_node = 0;
        uint32_t spring_node = 0;
        std::array<double, 3> inlet{};
        std::array<double, 3> spring{};
        uint32_t inlet_cell = 0;
        uint32_t spring_cell = 0;
        double length_m = 0.0;
        double side_m = 0.0;
        bool covered = false;
        double stock_m3 = 0.0;
        double return_m3s = 0.0;
        std::vector<uint32_t> before_cells;
        std::vector<std::array<double, 5>> before_crossings;
        std::vector<uint32_t> after_cells;
        std::vector<std::array<double, 5>> after_crossings;
    };
    std::vector<PipePassageRecord> pipes;
};

class IslandWaterCalendar;

struct IslandBodyPages;
struct ZibPageStats {
    size_t index_bytes=0, read_bytes=0, grid_count=0, lake_count=0, grid_reads=0, lake_reads=0;
};

// 岸线复核用的实际供水断面。地表最近河段可为空，也可能是交汇处的另一支。
struct WaterSection {
    int reach = -1;
    double along_m = 0., lateral_m = 0., stage_m = 0.;
};

class IslandBody3D {
public:
    static constexpr double CHUNK_SIZE_M = 256.0;
    // ZIB1 v3 与 v2 共用压缩布局，按版本选择连续场；旧档不改变床面。
    bool solution_bed = false;
    bool alluvial_banks = false;
    bool subsurface_network = false; // ZIB1 v4，仅独立样板显式开启

    uint64_t seed = 42;
    int64_t node_id = 6068;
    int island_id = 1;

    // 100 m 母控制网参数（仅覆盖本岛有效包围盒，用于 C2 三次 B 样条快速求值）
    int rows = 0, cols = 0;
    double x0_m = 0.0, z0_m = 0.0, spacing_m = 100.0;
    double rim_m = 0.0, cliff_m = 60.0, max_shore_m = 10000.0, peak_m = 0.0;
    double plate_axis_rad = 0.0, island_age = 0.35;
    StratRec strat;

    // C2 样条控制场（尺寸均为 rows * cols）
    std::vector<float> ctrl_coast_m;      // 连续亚格岸距控制值
    std::vector<float> ctrl_rock_m;       // 宏观演化后基岩面控制值（未叠局部河槽细部）
    std::vector<float> ctrl_soil_m;       // 宏观风化残积/坡积/淤平冲积松土厚控制值
    std::vector<float> ctrl_alluvium_m;   // 其中冲积砂砾份额厚度
    std::vector<float> ctrl_strat_top_m;  // 三维褶皱构造地层顶面控制值
    std::vector<float> ctrl_skel_top_m;   // 浮石核心骨架顶面控制值
    std::vector<float> ctrl_wt_m;         // 稳态潜水面控制值
    std::vector<float> ctrl_runoff_mm;    // 局地年径流深（mm/yr）

    // 成因水系、地下空间与硬岩折线骨架
    std::vector<ContinuousReach> reaches;
    std::vector<ContinuousLake> lakes;
    std::vector<SubsurfaceCavity> cavities;
    std::vector<HardBreakline> breaklines;

    // 气候与产流记忆基线（供任意历日毫秒级求算水情）
    double mean_rain_mm = 1200.0;
    double mean_runoff_mm = 500.0;
    double ref_height_m = 1500.0;
    double lapse_c_km = 6.0;
    double build_seconds = 0.0;

    // 256m 空间分块快速索引（瞬移落点只查命中的块，不扫全岛）
    struct SpatialBucket {
        std::vector<int32_t> reach_segs;  // (reach_id << 16) | station_idx
        std::vector<int32_t> lake_ids;
        std::vector<uint64_t> lake_cores;  // 高 32 位湖号，低 32 位种子下标
        std::vector<int32_t> cavity_ids;
        std::vector<int32_t> break_segs;  // (breakline_id << 16) | pt_idx
    };
    int bucket_cols = 0, bucket_rows = 0;
    std::vector<SpatialBucket> buckets;

    IslandBody3D() = default;

    // 从行星与岛群输入正向构建整座三维岛体
    static IslandBody3D build_from_planet(const NodeInputs& inp, const PlanetView& pv, const Config& cfg,
                                          int target_island = 1, int threads = 4);

    // 同一弧长处的深泓、左右岸脚、左右岸肩，顺序为正法向、负法向。
    using BankLines=std::array<std::array<double,2>,5>;
    struct BankProfile {
        BankLines lines{};
        // 陡坎两端及上下坡折，或点坝上部缓坡转折。未发育的断面不加线。
        std::array<BankLines,2> slopes{};
        std::array<int,2> count{};
    };
    BankProfile bank_profile(int reach, double s) const;
    BankLines bank_lines(int reach, double s) const {return bank_profile(reach,s).lines;}

    // 从已有未刻谷原始构造栅格构建（便于单测与快速迭代）
    static IslandBody3D build_from_structural_group(const Group& structural_group, const Group& hydro_survey,
                                                    const Config& cfg, int target_island = 1);

    void rebuild_spatial_index(bool keep_lake_cache = false);

    // 紧凑无损二进制包 ZIB1 序列化与反序列化（边界解析校验魔数、版本、尺寸与 CRC32）
    std::vector<uint8_t> serialize_zib1(bool paged=false) const;
    // 游戏传入可并发的只读范围读取器。v5 只先读索引，原四版保持整包读法。
    using ArchiveRead = std::function<std::vector<uint8_t>(size_t offset, size_t bytes)>;
    using ArchiveCheck = std::function<void(const std::vector<uint8_t>&,uint32_t version)>;
    static IslandBody3D open_zib1(size_t length, ArchiveRead read, const ArchiveCheck& check={});
    ZibPageStats page_stats() const;
    const ContinuousLake& spatial_lake(size_t id) const;
    // Optional consumer validation runs on the checked, decompressed records before parsing.
    static IslandBody3D deserialize_zib1(const uint8_t* data, size_t size,
        const std::function<void(const std::vector<uint8_t>&)>& validate_payload = {});

    // 任意平面/三维坐标微秒级连续采样
    ContinuousSurfaceSample sample_surface(double x, double z) const;
    ContinuousSurfaceSample sample_hydraulic_surface(double x, double z) const;
    // 只保证陆域、岸距、床高、底壳和法线。岸滩材质与水文查询必须使用完整样本。
    ContinuousSurfaceSample sample_collision_surface(double x, double z) const;
    GeologyPoint3D sample_geology_3d(double x, double y, double z, const WaterMomentState* water = nullptr) const;

    // 毫秒级多历日水情求解与主河深水段统计（支持可选动态人工水工节点覆写）
    WaterMomentState solve_water_moment(const LocalWaterForcing& weather, int day, double seconds = 27000.0,
                                        const std::vector<HydraulicNodeOverride>* overrides = nullptr) const;
    std::vector<DeepReachMetric> measure_deep_reaches(const WaterMomentState& water, double depth_threshold_m = 3.0) const;

    // 共享顶点连续水位求值（含横断面分水干脊阻隔校验，返回 {stage_m, signed_depth_m}）
    std::pair<double, double> evaluate_continuous_water(double x, double z, const ContinuousSurfaceSample& surf,
                                                        const WaterMomentState& water, int32_t* wet_lake = nullptr,
                                                        double query_bed_y = std::numeric_limits<double>::quiet_NaN(),
                                                        bool material_only = false, int* flooded_lakes = nullptr,
                                                        double* throat_river_w = nullptr,
                                                        WaterSection* section = nullptr) const;

    // 方案 A 非规则贴线三角网生成（支持 256m×256m 瞬移单块或任意观察窗口）
    ChunkSurfaceMesh build_chunk_mesh(int chunk_x, int chunk_z, const WaterMomentState* water = nullptr,
                                      double detail_scale = 1.0) const;
    ChunkSurfaceMesh build_window_mesh(double west, double north, double east, double south,
                                       const WaterMomentState* water = nullptr, double detail_scale = 1.0) const;

    // 交互式三维地质剖面仪采样、MC 式三维实心方块地质体素采样与全岛高清鸟瞰采样
    GeologicalCrossSection sample_cross_section(double x0, double z0, double x1, double z1,
                                                int nx = 320, int ny = 180,
                                                const WaterMomentState* water = nullptr,
                                                double y_min = 0., double y_max = 0.) const;
    VoxelGeologyVolume sample_voxel_geology(double center_x, double center_z,
                                            double span_xz_m = 256.0, double voxel_m = 4.0,
                                            int max_ny = 112, int threads = 8) const;
    OverviewRaster sample_overview_raster(double west, double north, double east, double south,
                                          int width, int height,
                                          const WaterMomentState* water = nullptr) const;

    // 构建整岛无缝三维贴线网格、地貌九分类、流域分区与地下三维实体底座（供水系 3D 透视与地形地下 3D 透视共用）
    // 顺序与地下网格标为水的顶点一致。每对数据为一个主洞断面的左右水边。
    std::vector<std::array<double,6>> stream_edges(const WaterMomentState& water) const;
    WholeIslandBase3D build_whole_island_base(int threads = 8, double tile_size_m = 512.0) const;

    // 在整岛三维底座上求值指定时刻的三维水面、湿边裁剪、水账控制体与岩溶暗河通路（直供 water.html VIEW_FORMAT = 8）
    WholeWaterFrame3D evaluate_water_view_frame(const WholeIslandBase3D& base, const WaterMomentState& water,
                                                double rain_today_mm = 0.0) const;

private:
    std::shared_ptr<IslandBodyPages> pages;
    static IslandBody3D decode_records(const std::vector<uint8_t>& payload,uint32_t version,
                                       std::shared_ptr<IslandBodyPages> storage);
    friend class IslandWaterCalendar;
    WaterMomentState solve_calendar_day(const LocalWaterForcing& weather, int day, double seconds,
        const std::vector<HydraulicNodeOverride>* overrides, IslandWaterCalendar* calendar) const;
    enum class SurfaceDetail { bed, hydraulic, full, collision };
    ContinuousSurfaceSample sample_surface_impl(double x, double z, SurfaceDetail detail) const;
    GeologyPoint3D geology_in_column(double x, double y, double z, const ContinuousSurfaceSample& surf,
                                     const WaterMomentState* water) const;
    double lake_path_ridge(const ContinuousLake& lake, const SpatialBucket& bucket, double x, double z,
                          double* terrain_crest = nullptr,
                          double endpoint_bed = std::numeric_limits<double>::quiet_NaN(),
                          double water_stage = std::numeric_limits<double>::infinity(),
                          bool prefer_nearest = false) const;
};

// 只保存天然日界库存。每个日界独立于查询顺序、当日时刻、玩家地形和水工覆写。
// 调用方持有只读岛体，寿命须覆盖此日历。每份日历固定一段有明确起点的天气。
class IslandWaterCalendar {
public:
    IslandWaterCalendar(const IslandBody3D& body, LocalWaterForcing weather, int first_day = 0);
    WaterMomentState solve(int day, double seconds,
                           const std::vector<HydraulicNodeOverride>* overrides = nullptr);
    size_t indexed_days() const;
private:
    friend class IslandBody3D;
    struct Midnight {
        double snow, fast, slow, runoff, baseflow;
        std::vector<double> lakes;
    };
    const IslandBody3D& body_;
    const LocalWaterForcing weather_;
    const int first_day_;
    mutable std::mutex mutex_;
    std::vector<Midnight> starts_;
};

}  // namespace skyisle::island
