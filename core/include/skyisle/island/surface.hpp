// 近期地表过程窗口（Zhouzhu 复核稿 8.4 第 1 步，docs/PLAN-SURFACE.md）：在旧成因给出的大尺度地面上按地球速率演化 window_yr 年。
// - 基岩 R + 松散层 H（体积厚，含孔隙）：SPACE 类河流侵蚀与沉积（Shobe et al. 2017）——覆盖效应 exp(−H/H*)、沉积 V·Qs/Q、
//   按岩性的基岩可蚀性、细颗粒随水出岛；每步先下游后上游隐式解高程、再先上游后下游按实际变化重算泥沙通量（质量按此记账，严格守恒）；
// - 洼地只作虚拟连通（优先泛洪 + 极小坡降定流向），不写回地面；进洼地的床沙按剩余库容截留、在洼地里从低处往上淤平，余量过溢口；
//   湖进出水按年水账判断满溢 / 闭流（闭流的不往下游给水）；
// - 风化成土（土层生成函数 P0·exp(−H/h0)，化学亏损随水出岛；石灰岩按溶蚀、只留不溶残余）与随土厚的非线性蠕移；
// - 岩体崩塌（HyLands，Campforts et al. 2020）：Culmann 临界坡高给发生概率，滑程按 Scheidegger 1973，堵河的按 DBI 判溃口；
// - 浮石骨架的物性属世界设定（X2），窗口里不动它，碰到的格数记账。
// 只改一座岛的切片（掩膜外不动）；参数在 [island.surface]，enabled = false 时不调用（旧链逐位不变）。
#pragma once

#include <cstdint>
#include <vector>

#include "skyisle/config.hpp"
#include "skyisle/grid.hpp"
#include "skyisle/rng.hpp"
#include "skyisle/island/strat.hpp"
#include "skyisle/island/types.hpp"

namespace skyisle::island {

struct SurfaceIn {
    const GridD* h = nullptr;          // 地面（m），掩膜外 NaN
    const Mask* mk = nullptr;
    const GridD* runoff_mm = nullptr;  // 年径流深（mm）
    const GridD* rain_mm = nullptr;    // 年降水（mm）：湖面
    const GridD* pet_mm = nullptr;     // 潜在蒸散（mm/年）：湖面蒸发近似
    const GridD* loose0 = nullptr;     // 初始松散层厚（m），可空 = 0
    const GridD* top = nullptr;        // 构造顶面 / 骨架顶面（同 h 口径），可空 = 一律辉长岩
    const GridD* skel = nullptr;
    const StratRec* rec = nullptr;
    double res_m = 100.0;
    double rim = 0.0;                  // 岸缘：出岛格的侵蚀基准面
};

struct SurfaceOut {
    GridD h;       // 窗口后的地面
    GridD loose;   // 窗口后的松散层厚（m）
    GridD slide;   // 其中崩塌堆积的厚度（m）
    GridD bed_flux; // 最后接受步的床沙通量，岩石当量 m³/年，坡面更新前
    GridD fluvial_cut; // 样板：同一窗口累计河流基岩剥蚀厚度，供亚格断面体积闭合
    SurfaceLedger led;
};

SurfaceOut surface_window(Rng& rng, const SurfaceIn& in, const Config& c);

}  // namespace skyisle::island
