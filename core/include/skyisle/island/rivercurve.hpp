// 河道中心线的亚格表示（Zhouzhu 复核稿 8.3）：g.rnet 的点是 D8 的格心，连起来只有 45° 倍数的折线；格以内河在哪，D8 不给信息。
// 这里在「数据允许的范围」里取一条最光滑的线交给导出，不改任何场、不改河网：
// - 每段（连同末点到汇入点那一步）按约 1/4 格细分成顶点，求 λ·Σ|二阶差分|² + Σ|顶点 − 原折线上的位置|² 最小（Whittaker 平滑）：
//   平滑尺度 ℓ = 一格（λ = (ℓ / 步长)⁴），短于两三格的锯齿与直角被抹掉，公里级的弯照旧；
// - 硬约束：每个顶点离它在原折线上的位置不超过 r = min(半格, 左谷底宽, 右谷底宽)（谷底宽 = 平岸河岸外到谷坡脚，rnet.fp_l / fp_r），
//   所以河槽始终落在生成器压平的谷底里；谷底窄的峡谷、溪涧 r 小，几乎不动；
// - 源头、出口（崖边 / 湖 / 没入地里）不动；支流末点接在干流平滑后的那一点上（段号小的先算）。
// 不加曲流、不改流程长度以外的任何量；左右谷底宽按横移量折算，谷底边在原地不动。
#pragma once

#include <cstdint>
#include <vector>

#include "skyisle/island/types.hpp"

namespace skyisle::island {

struct RiverCurves {
    // 每点（同 g.rnet.cell 的下标）在平滑中心线上的位置：群栅格的行、列（格心 = 整数 + 0.5，同 LinePt）
    std::vector<double> row, col;
    // 按横移量折算后的左右谷底宽（m）：中心线往左挪 δ，左边少 δ、右边多 δ
    std::vector<float> fp_l, fp_r;
    // 点 k 之后、下一点之前的弯点是 [bend_start[k], bend_start[k + 1])；段末点之后的弯点通到汇入点（没有下游段的没有）
    std::vector<int32_t> bend_start;
    std::vector<double> bend_row, bend_col;
};

// 要 g.rnet（build_rivernet 之后）
RiverCurves river_curves(const Group& g);

}  // namespace skyisle::island
