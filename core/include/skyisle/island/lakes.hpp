// 洼地湖塘的年均水量平衡（Zhouzhu 复核稿 W1a，docs/DISCUSS-RIVERS-WATER-REVIEW.md 8.1；总纲 4.7 的 V(z) Fill–Spill–Merge 的第一步）：
// - 在最终高程上按岛做无坡度增量的优先洪泛填洼，填平面高过地面的格按「同一填平面的 8 连通片」分成洼地，每片的填平面就是溢口高程；
// - 每片按格高排序得到水位—面积—库容关系：面积在相邻两格的高程之间线性内插（最低格 0、溢口 = 全部格），库容是面积对水位的积分；
// - 来水 = 直接汇进来的陆面径流（g.runoff，Budyko，沿既有 D8 路由 g.recv 第一个碰到的洼地算它的）+ 上游洼地溢出的水；
//   洼地内淹了的格换成 湖面降水 − 开水面蒸发（开水面蒸发暂以同格 Thornthwaite 潜在蒸散 g.pet 近似），没淹的格仍按陆面径流；
// - 水位从空开始涨，净来水降到零处停（闭流，蒸发 = 来水）；涨到溢口还有余就是满溢，余水沿路由交给下一个洼地；没有来水的是干洼。
// 不算：地下渗漏、季节涨落（只有年均）、河与湖的水位衔接、旧链配额湖（地表码 11，湖底已被抬平，不在这里）。
// 洼地多深受旧链「填洼抬升」限制（hydro.pit_keep_m），不是成因结论。只读 g，不改任何场；结果交给导出（Zhouzhu 的 lakes.tsv）。
#pragma once

#include <cstdint>
#include <vector>

#include "skyisle/island/types.hpp"

namespace skyisle::island {

enum LakeStatus : int {
    LAKE_DRY = 0,     // 没有来水
    LAKE_CLOSED = 1,  // 闭流：水位低于溢口，湖面蒸发 = 来水
    LAKE_FULL = 2,    // 满溢：水位 = 溢口，余水外排
};

struct LakeRec {
    int id = 0;          // 0 起，按光栅序首次出现
    int island = -1;
    int status = LAKE_DRY;
    int down = -1;       // 溢出的水进哪个洼地（−1 = 路由上再没有洼地：顺流出岛或进河）
    int channel_cells = 0;   // 与河道 / 溪涧格（g.river、g.stream、g.width_m > 0）重叠的格数：> 0 的多是河槽在格上的起伏，水位归河（W2 再衔接）
    double spill_z = 0, bottom_z = 0, level_z = 0;      // 溢口、最低格、年均水位（m，同 g.height）
    double area_full_m2 = 0, volume_full_m3 = 0;        // 蓄满到溢口
    double area_m2 = 0, volume_m3 = 0;                  // 年均水位下
    double catchment_km2 = 0;                           // 直接汇进来的集水（含洼地本身，不含上游洼地的集水）
    // 年水账（m³/年）：q_catch + q_up + q_shore + p_lake − e_lake − q_out = 0
    double q_catch = 0;  // 洼地外直接汇进来的陆面径流
    double q_up = 0;     // 上游洼地溢出来的
    double q_shore = 0;  // 洼地内没淹的格的陆面径流
    double p_lake = 0;   // 湖面降水
    double e_lake = 0;   // 湖面蒸发
    double q_out = 0;    // 溢出
    std::vector<int32_t> cells;   // 群栅格格号（光栅序）
};

struct LakeSet {
    std::vector<LakeRec> lakes;
    int cycles_cut = 0;  // 洼地之间的溢流路由成环、按编号断开的条数（应为 0）
};

// 要 g.height / island_id / rain / runoff / pet / recv_i / recv_j（水系之后）
LakeSet lake_balance(const Group& g);

// -1: surface route, -2: underground exit, otherwise the spring cell.
std::vector<int64_t> karst_routes(const std::vector<int64_t>& recv,
                                  const std::vector<int32_t>& downstream,
                                  const std::vector<uint8_t>& sinks);

struct AnnualWater {
    LakeSet basins;
    std::vector<double> flow, sunk;  // m³/yr at surface cells and underground links
    std::vector<int32_t> basin_at;   // geometric basin, -1 outside
    std::vector<int32_t> outlet;     // basin control cell, indexed by basin id
    double residual_m3_yr = 0;
    double runoff_adjustment_m3_yr = 0; // Net lake precipitation, evaporation and displaced land runoff.
};

AnnualWater route_annual_water(const GridD& height, const Mask& land, const GridD& runoff,
                              const GridD& rain, const GridD& pet, double cell_m2, double tolerance_m,
                              const std::vector<int64_t>& recv, const std::vector<int64_t>& underground,
                              const std::vector<int32_t>& downstream);

}  // namespace skyisle::island
