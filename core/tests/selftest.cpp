// C++ 自检（ctest）：随机流对 numpy 的参考值、栅格公共件的小例子。不依赖 Python。
// 参考值来自 numpy 2.x：np.random.PCG64(np.random.SeedSequence([42, 21, zlib.crc32(b"island:2051:layout")])).random_raw(3) 等。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "skyisle/flow.hpp"
#include "skyisle/grid.hpp"
#include "skyisle/island/coast.hpp"
#include "skyisle/island/lakes.hpp"
#include "skyisle/island/landforms.hpp"
#include "skyisle/island/channel_evolution.hpp"
#include "skyisle/island/lake_storage.hpp"
#include "skyisle/island/lake_shore.hpp"
#include "skyisle/island/structural_basins.hpp"
#include "skyisle/island/watershed_season.hpp"
#include "skyisle/island/watershed_formation.hpp"
#include "skyisle/island/island_body_3d.hpp"
#include "skyisle/island/hydro_input.hpp"
#include "skyisle/island/channel_shape.hpp"
#include "skyisle/island/layout.hpp"
#include "skyisle/island/territory.hpp"
#include "skyisle/island/river.hpp"
#include "skyisle/island/rivercurve.hpp"
#include "skyisle/island/surface.hpp"
#include "skyisle/island/lakes.hpp"
#include "skyisle/rng.hpp"
#include "skyisle/town/contour.hpp"
#include "skyisle/town/geom.hpp"
#include "skyisle/town/network.hpp"
#include "skyisle/town/orient.hpp"
#include "skyisle/town/raster.hpp"
#include "skyisle/town/site.hpp"
#include "../src/island/valley_profile.hpp"
#include "../src/island/layout_footprint.hpp"
#include "../src/island/territory_capacity.hpp"
#include "../src/island/submerged_deposition.hpp"
#include "../src/island/wet_triangle.hpp"
#include "../src/island/inlet_delta.hpp"
#include "../src/island/reach_base_history.hpp"
#include "../src/island/shore_recharge.hpp"
#include "../src/island/bed_channel_routes.hpp"
#include "../src/island/island_body_river.hpp"

using namespace skyisle;

#define REF_RAW0 4869714485165228175ULL
#define REF_RAW1 11149298506873232026ULL
#define REF_RAW2 14528220131426250776ULL
#define REF_NORMAL0 0x1.7787311499fd8p-3
#define REF_INT1 6
#define REF_BETA2 0x1.250d91b12be7bp-2

static int fails = 0;
#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);      \
            ++fails;                                                         \
        }                                                                    \
    } while (0)

int main() try {
    {
        using namespace island;
        LocalMesh mesh;mesh.nodes.resize(7);
        const std::vector<double> z={0.,2.,5.,1.,2.,3.,4.};
        mesh.offsets.push_back(0);
        for(int k=0;k<7;++k){
            mesh.nodes[k].x=k;mesh.nodes[k].area=1.;mesh.nodes[k].boundary=k==0;
            if(k>0){mesh.adjacent.push_back(k-1);mesh.edge_index.push_back(k-1);}
            if(k<6){mesh.adjacent.push_back(k+1);mesh.edge_index.push_back(k);mesh.edges.push_back({k,k+1,1,1});}
            mesh.offsets.push_back(int(mesh.adjacent.size()));
        }
        const auto flow=bed_channel_routes(mesh,z);
        CHECK(flow.drainage.receiver[3]==2 && flow.drainage.receiver[2]==1 && flow.pool_reach[3]);
        CHECK(flow.contributing_m2[0]==7 && flow.contributing_m2[1]==6 && flow.contributing_m2[3]==4);
        std::vector<int> position(7);
        for(int k=0;k<7;++k) position[flow.drainage.order[k]]=k;
        for(int k=1;k<7;++k) CHECK(position[flow.drainage.receiver[k]]<position[k]);
    }
    {
        using namespace island;
        LocalMesh mesh;
        mesh.nodes.resize(5);
        for (auto& n:mesh.nodes) n.area=1.;
        mesh.nodes[0].area=2.;
        mesh.edges={{0,1,1.,1.},{1,2,1.,1.},{2,3,1.,1.},{3,4,1.,1.}};
        // New load at the lower station would block the old descent. Only
        // this connected wet pair shares it, at their common fill fraction.
        std::vector<double> load={0.,4.5,0.,.5,1.};
        const double moved=place_backwater_load(mesh,{1,1,0,1,1},{6,6,9,6,7},{2,0,9,1,0},load);
        CHECK(moved>0 && std::abs(2.*load[0]+load[1]-4.5)<1e-12);
        CHECK(2.+load[0]>load[1] && std::abs(load[0]/4.-load[1]/6.)<1e-14);
        CHECK(load[2]==0 && load[3]==.5 && load[4]==1.);
        std::vector<double> supported={.2,.1,0,.5,.1},old=supported;
        CHECK(place_backwater_load(mesh,{1,1,0,1,1},{6,6,9,6,7},{2,0,9,1,0},supported)==0 && supported==old);
    }
    {
        island::Group group;group.H=group.W=10;group.res_km=.1;group.x0=group.y0=0.;
        Config config;
        CHECK(island::watershed_survey_levels(group,4,config).empty());
        config.vec["watershed.survey_windows_m"]={395.,395.,405.,405.};
        auto levels=island::watershed_survey_levels(group,4,config);
        CHECK(levels.size()==81 && levels[3*9+3]==4 && levels[4*9+4]==2 && levels[0]==1);
        config.vec["watershed.survey_windows_m"]={395.,405.,390.,390.};
        bool rejected=false;
        try { island::watershed_survey_levels(group,4,config); } catch(const std::invalid_argument&) {rejected=true;}
        CHECK(rejected);
    }
    {
        using namespace island;
        LocalMesh mesh;
        mesh.nodes.resize(3);
        mesh.triangles={{0,1,2,0,3.}};
        for(auto& v:mesh.nodes)v.area=1.;
        const std::vector<double> bare(3);
        // The incoming stream tube occupies part of a bed face. Even when
        // only its first station receives sediment, the settled mass has area.
        SubmergedDeposition flat(mesh,{1,1,1},{2,2,2},bare);
        const auto mapped=flat.bed_increment(bare,{.6,0,0});
        const auto& settled=mapped.thickness;
        CHECK(std::abs(settled[0]-.3)<1e-12 && std::abs(settled[1]-.15)<1e-12 && std::abs(settled[2]-.15)<1e-12);
        CHECK(std::abs(mapped.net_bulk_m3[0]+.3)<1e-12 && std::abs(mapped.net_bulk_m3[1]-.15)<1e-12);
        SubmergedDeposition shore(mesh,{1,1,0},{3,3,8},{0,2,8});
        const double left=shore.depth(0),right=shore.depth(1);
        CHECK(left<3 && right>1 && std::abs(left+right-4)<1e-12);
        const auto full=shore.bed_increment(bare,{left,right,0}).thickness;
        CHECK(std::abs(full[0]-3)<1e-12 && std::abs(full[1]-1)<1e-12 && full[2]==0);
        const auto partial=shore.bed_increment(bare,{left,0,0}).thickness;
        CHECK(partial[1]>0 && partial[1]<1 && partial[2]==0 && std::abs(partial[0]+partial[1]-left)<1e-12);
        CHECK(shore.bed_increment(bare,bare).thickness==bare);
        // Each pool has water, but the higher bed end is above the lower pool.
        SubmergedDeposition divide(mesh,{1,1,0},{1,4,8},{0,3,8});
        const auto separate=divide.bed_increment(bare,{.7,0,0}).thickness;
        CHECK(separate[0]==.7 && separate[1]==0 && separate[2]==0);
    }
    {
        // 两个大集水区、两个小集水区；各有一棵三级分支树和一条无支流的小河。
        using namespace island;
        LocalMesh mesh; LocalRoute routes;
        const std::vector<double> areas={100.,90.,10.,9.};
        for (size_t g=0;g<areas.size();++g) {
            const int first=int(mesh.nodes.size());
            const std::vector<int> receiver=g%2 ? std::vector<int>{-1,0} : std::vector<int>{-1,0,1,1,2,2,3,3};
            for (int i=0;i<int(receiver.size());++i) {
                LocalNode node; node.x=double(first+i); node.area=areas[g]/receiver.size(); node.boundary=i==0;
                mesh.nodes.push_back(node);
                routes.order.push_back(first+i);
                routes.receiver.push_back(i ? first+receiver[i] : -1);
            }
        }
        auto survey=delineate_local_catchments(mesh,routes);
        rank_catchment_channels(mesh,routes,std::vector<double>(mesh.nodes.size(),1.),.5,survey);
        CHECK(survey.regions[0].stream_order==3 && survey.regions[0].headwaters==4 && survey.regions[0].major_scale);
        CHECK(survey.regions[0].longest_channel_m==7.);
        CHECK(survey.regions[1].stream_order==1 && !survey.regions[1].major_scale);
        CHECK(survey.regions[2].stream_order==3 && !survey.regions[2].major_scale);
        CHECK(survey.regions[3].channel_rank==4 && !survey.regions[3].major_scale);
    }
    {
        using namespace island;
        LocalMesh mesh;
        mesh.nodes.resize(3); mesh.triangles={{0,1,2,0,.5}};
        LocalCatchments survey; survey.vertex_id={1,2,3}; survey.regions.resize(3);
        WaterBedFace f; f.v[0].stage=1.; f.v[1].stage=f.v[2].stage=-1.;
        measure_catchment_wet_area(mesh,{f},survey);
        CHECK(std::abs(survey.regions[0].wet_area_m2-.125)<1e-12);
        CHECK(survey.regions[1].wet_area_m2==0. && survey.regions[2].wet_area_m2==0.);
    }
    {
        using namespace island;
        LocalMesh m;
        m.nodes.resize(4); m.cells.resize(1);
        m.triangles={{0,1,2,0,1.},{3,2,1,0,1.}};
        m.cells[0].triangles={0,1};
        m.faces.push_back({0,-1,0,1,1.,1.});
        std::vector<WaterBedFace> f(2);
        for (auto& face:f) for (auto& v:face.v) v.stage=1.;
        const std::vector<DrainagePoint> channel={{0.,0.,1.,0,{1,-1}}};
        mark_local_channel_flow(m,{{0.,0.,1.,0,{3,-1}}},{1.},f);
        CHECK(!f[0].channel_flow && !f[1].channel_flow); // 只有一个湿角接触另一条河路
        auto mark=[&]{mark_local_channel_flow(m,channel,{1.},f);};
        mark(); CHECK(f[0].channel_flow && f[1].channel_flow);
        f[0].v[2].stage=-1.; f[1].v[2].stage=-1.;
        mark(); CHECK(f[0].channel_flow && !f[1].channel_flow); // 共享边只在零水深的中点相遇
        f[0].v[2].stage=1.; f[1].v[2].stage=1.;
        f[1].retained_spill=1.;
        mark(); CHECK(!f[1].channel_flow); // 仅在湖口以下相接
        f[1].retained_spill=-INFINITY;
        f[1].kind=3;
        mark(); CHECK(!f[1].channel_flow); // 独立的坡面薄水
        f[1].kind=1;
        mark_local_channel_flow(m,channel,{0.},f); CHECK(!f[0].channel_flow && !f[1].channel_flow);
        m.cells.resize(2); m.cells[0].triangles={0}; m.cells[1].triangles={1}; m.triangles[1].cell=1;
        m.faces={{0,1,1,2,1.,1.}};
        LocalCatchments survey; survey.regions.resize(2); survey.vertex_id={1,1,2,2};
        const std::vector<DrainagePoint> anchors={{0.,0.,1.,0,{1,-1}},{0.,0.,1.,3,{1,-1}}};
        mark_local_channel_flow(m,anchors,{1.},f,&survey);
        CHECK(survey.regions[0].flowing_edges==1 && survey.regions[1].flowing_edges==1);
        f[0].v[2].stage=f[1].v[1].stage=-1.;
        mark_local_channel_flow(m,anchors,{1.},f,&survey);
        CHECK(survey.regions[0].flowing_edges==1 && survey.regions[1].flowing_edges==0);
        f[1].kind=2;
        mark_local_channel_flow(m,anchors,{1.},f,&survey);
        CHECK(survey.regions[0].flowing_edges==0 && survey.regions[1].flowing_edges==0);
    }
    {
        // 从原生 chart 内的点直接验球面共同边，而非断言近似公式本身。
        const double R=6377.8,gap=3.;
        for(double d:{10.,1000.,PI*R-30.})for(double t:{4.,30.,d*.3,d-30.})for(double B:{50.,200.}) {
            const double b=island::detail::spherical_bound(t,d,gap,R,B);
            const double alpha=std::clamp((t-d*.5)/R,-PI*.5+gap*.5/R,PI*.5-gap*.5/R);
            for(int ix=-20;ix<=20;++ix)for(int iy=-20;iy<=20;++iy) {
                const double x=B*ix/20.,y=B*iy/20.,r=std::hypot(x,y);
                if(r>B||x>b)continue;
                const double dot=-std::sin(d/(2*R))*std::cos(r/R)
                    +std::cos(d/(2*R))*(r>0?x/r:0.)*std::sin(r/R);
                CHECK(dot<=std::sin(alpha-gap/(2*R))+1e-12);
            }
        }
        // 远方近对跖面在整个B域之外；不能被sec(B/R)误造出反向活跃面。
        CHECK(island::detail::spherical_bound(PI*R-30.,PI*R-30.,gap,R,50.)>50.);
    }
    {
        // 随机候选全在范围外时，不能把“最少越界”的位置当作合法输出。
        Config c;
        c.num={{"layout.gap_min_km",.3},{"layout.gap_max_km",10},{"layout.arc_elongation",1},
               {"layout.divergent_spread",1},{"layout.main_gravity",3},{"layout.place_attempts",1}};
        std::vector<std::vector<double>> profiles(2,std::vector<double>(72,1));
        std::vector<island::Limit> lim={{1,10,1,0,4},{2,10,-1,0,4},{3,10,0,1,4},{4,10,0,-1,4}};
        std::vector<std::vector<double>> support(2,std::vector<double>(4,1));
        island::TerritoryPlace t;t.lim=&lim;t.support=&support;
        Rng rng=entity_rng(42,21,"layout:bounded-fallback");
        auto ctr=island::place_islands(rng,profiles,{3,1},0,0,island::CONVERGENT,c,&t);
        CHECK(island::violation(ctr[1][0],ctr[1][1],support[1],lim)<=1e-9);
        CHECK(std::hypot(ctr[1][0],ctr[1][1])>=2.3);
        // 格心斜邻并不代表岸线有300m空隙；包络还包含亚格岸线及贴图取整。
        island::Shape s;s.mask=Mask(1,1,1);s.xs={0};
        island::detail::LayoutFootprint f(s,{0,0},.1);
        CHECK(!f.separated(f,.1,.1,.3));
        CHECK(!f.separated(f,.5,.5,.3));
        CHECK(f.separated(f,.52,.52,.3));
        island::Shape big;big.mask=Mask(5,5,1);big.xs={-.2,-.1,0,.1,.2};
        island::detail::LayoutFootprint outer(big,{0,0},.1);
        CHECK(!f.separated(outer,0,0,.3));
        CHECK(f.separated(outer,1,0,.3));
    }
    CHECK(crc32("island:2051:layout") == 4019611777u);
    {
        Rng r = entity_rng(42, 21, "island:2051:layout");
        const uint64_t ref[3] = {REF_RAW0, REF_RAW1, REF_RAW2};
        for (uint64_t x : ref) CHECK(r.raw() == x);
    }
    {
        Rng r = entity_rng(42, 21, "island:2051:layout");
        CHECK(r.standard_normal() == REF_NORMAL0);
        CHECK(r.integers(0, 10) == REF_INT1);
        CHECK(r.beta(1.3, 2.2) == REF_BETA2);
    }
    {
        // 一个 5×5 的小盆：优先泛洪后中心被填到边缘 + eps 以上，D8 每格有下游或是出口
        GridD h(5, 5, 10.0);
        Mask m(5, 5, 1);
        h(2, 2) = 1.0;
        GridD f = priority_fill(h, m, 1e-3);
        CHECK(f(2, 2) > 10.0 && f(2, 2) < 10.01);
        FlowDir d = d8(f, m, 100.0);
        int outlets = 0;
        for (size_t k = 0; k < d.to_void.size(); ++k) outlets += d.to_void[k];
        CHECK(outlets == 16);
        CHECK(d.ri[2 * 5 + 2] >= 0);
        GridD A = accumulate(m, d);
        double tot = 0;
        for (int k = 0; k < 25; ++k)
            if (d.ri[k] < 0) tot += A.v[k];
        CHECK(tot == 25.0);
    }
    CHECK(pyround(2.675, 2) == 2.67);   // 二进制 2.675 = 2.67499999…
    CHECK(pyround(0.125, 2) == 0.12);   // 恰为一半：逢半取偶
    {
        // 聚落营建器（PLAN-TOWN）的基础件
        using namespace skyisle::town;
        // 有向矩形：正北朝向、面阔 10 进深 6 的两块，中心相距 11 m 不相交，加 2 m 间距就相交；转 45° 仍包含中心
        const Obb a{{0.0, 0.0}, 0.0, 5.0, 3.0}, b{{11.0, 0.0}, 0.0, 5.0, 3.0};
        CHECK(!overlap(a, b));
        CHECK(overlap(a, b, 2.0));
        CHECK(contains(Obb{{0.0, 0.0}, PI / 4, 5.0, 3.0}, {0.0, 0.0}));
        CHECK(std::fabs(bearing_of(bearing_vec(1.0)) - 1.0) < 1e-12);
        CHECK(std::fabs(angle_diff(0.1, 2 * PI - 0.1) - 0.2) < 1e-12);
        // 精确欧氏距离与最近种子：与暴力法逐格相同
        Mask seed(9, 11, 0);
        seed(2, 3) = 1, seed(7, 9) = 1, seed(0, 10) = 1;
        GridF d;
        Grid<int32_t> src;
        edt(seed, d, &src);
        for (int i = 0; i < 9; ++i)
            for (int j = 0; j < 11; ++j) {
                double best = 1e9;
                for (int p = 0; p < 9; ++p)
                    for (int q = 0; q < 11; ++q)
                        if (seed(p, q)) best = std::min(best, std::hypot(double(i - p), double(j - q)));
                CHECK(std::fabs(d(i, j) - best) < 1e-5);
                const int k = src(i, j), p = k / 11, q = k % 11;
                CHECK(seed(p, q) && std::fabs(std::hypot(double(i - p), double(j - q)) - best) < 1e-5);
            }
        // 哈希噪声只看坐标与种子
        CHECK(value_noise(7, 12.3, -4.5) == value_noise(7, 12.3, -4.5));
        CHECK(fbm(7, 1000.0, 2000.0, 40.0, 3) != fbm(8, 1000.0, 2000.0, 40.0, 3));
        CHECK(std::fabs(value_noise(7, 3.0, 4.0) - hash_unit(7, 3, 4)) < 1e-12);   // 格点上取格点值
        // Chaikin 保首尾、属性随之插值；折线距离
        std::vector<V2> L = {{0.0, 0.0}, {10.0, 0.0}, {10.0, 10.0}};
        std::vector<std::vector<double>> at = {{0.0}, {1.0}, {2.0}};
        chaikin(L, &at, 2);
        CHECK(L.front().x == 0.0 && L.back().y == 10.0 && at.back()[0] == 2.0 && L.size() == at.size());
        CHECK(std::fabs(dist_point_polyline({5.0, 3.0}, {{0.0, 0.0}, {10.0, 0.0}}) - 3.0) < 1e-12);
    }
    {
        // 朝向规则链：朝阳（权 3，容差 15°）为主、顺街成排（权 1，容差 4°，模 90°）为辅
        using namespace skyisle::town;
        const double D = PI / 180.0;
        const std::vector<OrientRule> rules = {{"sun", 3.0, 15 * D, 0.0}, {"align_street", 1.0, 4 * D, 0.0}};
        OrientCtx c;
        c.sun = PI;
        c.street_dir = PI / 2 + 10 * D;   // 街偏 10°：朝阳容差里就能顺街，两条都满足
        double f = solve_facing(rules, c, 0.0, NaN);
        CHECK(angle_diff(f, PI) <= 15 * D + 1e-9);
        CHECK(rule_deviation(rules[1], c, f) <= 4 * D + 1e-6);
        c.street_dir = PI / 2 + 40 * D;   // 街偏 40°：顺不了街；容差外是软的，朝阳让出几度但不丢
        f = solve_facing(rules, c, 0.0, NaN);
        CHECK(angle_diff(f, PI) < 22 * D && rule_deviation(rules[1], c, f) > 4 * D);
        c.sun = 0.0, c.street_dir = NaN;  // 南半球朝北；没有街的语境，顺街那条跳过
        CHECK(angle_diff(solve_facing(rules, c, 0.0, NaN), 0.0) < 1e-9);
        c.street_dir = 0.3;               // 山墙朝街模 180°：反过来也算顺
        CHECK(std::fabs(rule_deviation(OrientRule{"gable_street", 1.0, 0.0, 0.0}, c, 0.3 + PI)) < 1e-9);
        CHECK(solve_facing({OrientRule{"water", 1.0, 0.0, 0.0}}, OrientCtx{}, 0.0, 1.25) == 1.25);   // 规则都没目标：回退
    }
    {
        // 寻路：60 × 40 格平地，x = 30 一堵南北墙只在行 17–22 留 6 m 的口；路从口里过、离墙 ≥ 间距；间距比口的一半还大就不过；湖不架桥、窄河架桥
        using namespace skyisle::town;
        const int H = 40, W = 60;
        Site s;
        s.res_m = 1.0, s.H = H, s.W = W, s.x0 = 0.0, s.y0 = 40.0;
        s.height = GridF(H, W, 100.0f), s.water_level = GridF(H, W, std::nanf("")), s.water = Grid<uint8_t>(H, W, WATER_NONE);
        s.sky = Mask(H, W, 0), s.edge = Mask(H, W, 0), s.farmland = Mask(H, W, 0), s.flood = Mask(H, W, 0);
        s.landcover = Grid<uint8_t>(H, W, 0), s.island = Grid<int16_t>(H, W, 0), s.water_dist_m = GridF(H, W, 1e6f);
        Mask blocked(H, W, 0), road(H, W, 0), goal(H, W, 0);
        for (int i = 0; i < H; ++i) {
            if (i < 17 || i > 22) blocked(i, 30) = 1;
            goal(i, 55) = 1;
        }
        PathParams pp;
        pp.clearance_m = 1.5;
        std::vector<V2> out;
        CHECK(find_path(s, blocked, road, goal, pp, s.center(20, 5), out));
        bool through = false;
        double dmin = 1e9;
        for (size_t k = 0; k + 1 < out.size(); ++k) {
            if ((out[k].x - 30.5) * (out[k + 1].x - 30.5) <= 0.0) through = through || (out[k].y > 17.0 && out[k].y < 23.0);
            for (int i = 0; i < H; ++i)
                if (blocked(i, 30)) dmin = std::min(dmin, dist_point_segment(s.center(i, 30), out[k], out[k + 1]));
        }
        CHECK(through && out.back().x > 54.0 && out.back().x < 57.0);
        CHECK(dmin >= 1.5 - 0.9);   // 格心量的间距，平滑后差不过一格
        pp.clearance_m = 3.0;       // 口的中线离两头的墙格 3 格：刚好过
        CHECK(find_path(s, blocked, road, goal, pp, s.center(20, 5), out));
        pp.clearance_m = 3.5;
        CHECK(!find_path(s, blocked, road, goal, pp, s.center(20, 5), out));
        pp.clearance_m = 0.0;
        for (int i = 0; i < H; ++i)
            for (int j = 40; j < 43; ++j) s.water(i, j) = WATER_RIVER, s.water_level(i, j) = 98.0f, s.height(i, j) = 96.5f;
        CHECK(find_path(s, blocked, road, goal, pp, s.center(20, 5), out));   // 3 m 宽、岸高出水面 2 m 的河：架桥
        pp.bridge_max_m = 2.0;
        CHECK(!find_path(s, blocked, road, goal, pp, s.center(20, 5), out));  // 比能架的宽：不过
        pp.bridge_max_m = 24.0;
        for (int i = 0; i < H; ++i)
            for (int j = 40; j < 43; ++j) s.water(i, j) = WATER_LAKE;
        CHECK(!find_path(s, blocked, road, goal, pp, s.center(20, 5), out));  // 湖：不过
    }
    {
        // 等值线（等高线算子的台线、環濠的外廓用它）：锥面 g = 到 (30, 20) 的距离，= 10 的线是闭合的圆；斜面 g = x 的线是直的、不闭合；NaN 格断开
        using namespace skyisle::town;
        const int H = 40, W = 60;
        Site s;
        s.res_m = 1.0, s.H = H, s.W = W, s.x0 = 0.0, s.y0 = 40.0;
        GridF cone(H, W, 0.0f), ramp(H, W, 0.0f);
        const V2 c0{30.0, 20.0};
        for (int i = 0; i < H; ++i)
            for (int j = 0; j < W; ++j) cone(i, j) = static_cast<float>(len(s.center(i, j) - c0)), ramp(i, j) = static_cast<float>(s.center(i, j).x);
        auto L = iso_lines(s, cone, 10.0, 1, c0, 100.0);
        CHECK(L.size() == 1 && L[0].size() > 20);
        if (L.size() == 1) {
            CHECK(len(L[0].front() - L[0].back()) < 1e-9);   // 闭合
            double e = 0.0;
            for (const V2& p : L[0]) e = std::max(e, std::fabs(len(p - c0) - 10.0));
            CHECK(e < 0.3);
        }
        L = iso_lines(s, ramp, 20.5, 1, c0, 100.0);
        CHECK(L.size() == 1 && L[0].size() >= 30 && len(L[0].front() - L[0].back()) > 30.0);
        if (!L.empty()) {
            double e = 0.0;
            for (const V2& p : L[0]) e = std::max(e, std::fabs(p.x - 20.5));
            CHECK(e < 1e-6);
        }
        for (int j = 0; j < W; ++j) ramp(20, j) = std::nanf("");   // 横着一行 NaN：竖线断成两段
        CHECK(iso_lines(s, ramp, 20.5, 1, c0, 100.0).size() == 2);
        CHECK(iso_lines(s, cone, 10.0, 1, c0, 5.0).empty());      // 半径外不看
    }
    {
        // 非正方形格网与偏离对角线的岸线，防止行列互换被对称图形掩盖。
        GridD phi(5, 9, 0.0);
        for (int axis = 0; axis < 2; ++axis) {
            for (int i = 0; i < phi.H; ++i)
                for (int j = 0; j < phi.W; ++j)
                    phi(i, j) = (axis == 0 ? j - 5.25 : i - 1.75);
            const auto distance = island::coast_distance(phi, 20.0);
            for (size_t k = 0; k < phi.size(); ++k)
                CHECK(std::fabs(distance.v[k] - phi.v[k] * 20.0) < 1e-9);
        }
    }
    {
        // 河谷距离必须是欧氏几何：等半径(5,0)/(3,4)相同，45°直河到侧格的距离为1/sqrt(2)格。
        using namespace skyisle::island::detail;
        ValleyPoint p{0,0,1000,1,4,2,1,INF,1};
        ValleyProfiles point({{p,p}},100);
        CHECK(std::fabs(point.sample(5,0).height-point.sample(3,4).height)<1e-10);
        CHECK(std::fabs(point.sample(3,4).distance-500)<1e-10);
        ValleyPoint end=p;end.row=20;end.col=20;
        ValleyProfiles diagonal({{p,end}},100);
        auto side=diagonal.sample(9,10);
        CHECK(std::fabs(side.distance-100/SQRT2)<1e-10);
        CHECK(std::fabs(side.height-(1001+100/SQRT2-2))<1e-10);
        // 投影到端点后是圆帽；没有假造端点以外的河床。
        CHECK(std::fabs(diagonal.sample(23,24).distance-500)<1e-10);
        CHECK(diagonal.sample(20,20).height==1001);
        // L弯纵坡与不同谷底宽：最近段在内弯等距线上换边，亚格位移不允许切换成一道高差墙。
        ValleyPoint upstream{-10,0,1100,1,2,10,.6,INF,1};
        ValleyPoint join{0,0,1000,1,10,50,.6,INF,1};
        ValleyPoint downstream{0,10,900,1,30,150,.6,INF,1};
        ValleyProfiles bend({{upstream,join},{join,downstream}},100);
        const auto a=bend.sample(-4-1e-6,4), b=bend.sample(-4+1e-6,4);
        CHECK(std::fabs(a.height-b.height)<.002);
        CHECK(std::fabs(a.width-b.width)<.001);
        CHECK(std::fabs(bend.sample(-5,0).bed-1050)<1e-10);
        CHECK(bend.sample(0,0).bed==1000 && bend.sample(0,0).width==10);
        // 邻段低面不能把对应源的岸刻到平岸水面以下；max 下界保持亚格连续。
        GridD source_surface(3,3,811.6238055268682);
        CHECK(bank_bounded_valley_height(source_surface,1,1,824.15,810.71)==source_surface(1,1));
        CHECK(bank_bounded_valley_height(source_surface,1,1,814.77,814.77)==814.77);
        CHECK(bank_bounded_valley_height(source_surface,1,1,800,790)==800);
        source_surface(0,0)=NaN;
        CHECK(std::fabs(bank_bounded_valley_height(source_surface,1-1e-6,1,824.15,810.71)-bank_bounded_valley_height(source_surface,1+1e-6,1,824.15,810.71))<1e-9);
        GridD absent(3,3,NaN);CHECK(bank_bounded_valley_height(absent,1,1,824.15,810.71)==810.71);
        GridD bend_surface(3,3,1101);
        const double bend_a=bank_bounded_valley_height(bend_surface,1-1e-6,1,2000,bend.sample(-1-1e-6,1).height);
        const double bend_b=bank_bounded_valley_height(bend_surface,1+1e-6,1,2000,bend.sample(-1+1e-6,1).height);
        CHECK(bend_a>=1101 && bend_b>=1101 && std::fabs(bend_a-bend_b)<.002);
        // 候选距离刚进入/退出一个格的混合支撑时，其权重必须从0连续增减。
        ValleyPoint high{0,0,1200,1,4,2,1,INF,1}, low=high;low.col=10;low.bed=900;
        ValleyProfiles neighbors({{high,high},{low,low}},100);
        const double edge=(10-SQRT2)/2;
        CHECK(std::fabs(neighbors.sample(0,edge-1e-6).height-neighbors.sample(0,edge+1e-6).height)<.002);
        // 溪涧300m作用范围的末端以最后一个源格退回原面，半径外不切、不抬。
        p.radius=3;p.level=0;
        ValleyProfiles stream({{p,p}},100);
        auto final_height=[&](double d) {auto s=stream.sample(0,d);return s.present?std::min(2000.,2000+s.fade*(s.height-2000)):2000.;};
        CHECK(std::fabs(final_height(3-1e-6)-final_height(3+1e-6))<1e-7);
        CHECK(final_height(3.1)==2000 && stream.sample(0,0).height==1001);
        // 非正方网/多个源段的BVH距离逐点对暴力几何，并保持相同常数剖面。
        std::vector<ValleySegment> isolated;
        for(int i=0;i<17;++i) {auto s=p;s.row=(i*7)%19;s.col=(i*11)%23;s.radius=INF;isolated.push_back({s,s});}
        ValleyProfiles tree(isolated,37);
        for(int i=0;i<19;++i) for(int j=0;j<23;++j) {
            double best=INF;for(const auto& s:isolated) best=std::min(best,std::hypot(i-s.a.row,j-s.a.col));
            auto got=tree.sample(i,j);
            CHECK(std::fabs(got.distance-37*best)<1e-10);
            CHECK(std::fabs(got.height-(1001+std::max(0.,37*best-2)))<1e-8);
        }
    }
    {
        using namespace skyisle::island::detail;
        // 格方块 clearance 对照暴力几何，包括湖/虚空及网格外；不是距离格心。
        Mask work(19,23,1);
        for(int i=0;i<19;++i)for(int j=0;j<23;++j)if((i*11+j*7)%17==0)work(i,j)=0;
        ValleyDomain domain(work);
        for(int i=1;i<18;++i)for(int j=1;j<22;++j)if(work(i,j)) {
            const double r=i+.13,c=j-.09;
            double expected=std::min({r+.5,18.5-r,c+.5,22.5-c});
            for(int a=0;a<19;++a)for(int b=0;b<23;++b)if(!work(a,b))
                expected=std::min(expected,std::hypot(std::max(std::fabs(r-a)-.5,0.0),std::max(std::fabs(c-b)-.5,0.0)));
            CHECK(std::fabs(domain.clearance(r,c)-expected)<1e-10);
        }
        // 支撑圆两条界面及原生格线两侧：旧标量场双线性后，新旧混合为 C0。
        Mask stripe(41,41,1);for(int i=0;i<41;++i)stripe(i,0)=0;
        ValleyDomain coast(stripe);GridD legacy(41,41);
        for(int i=0;i<41;++i)for(int j=0;j<41;++j)legacy(i,j)=2000+5*i+3*j;
        auto sample=[&](double c){const double d=10-c;return guarded_valley_height(coast,legacy,20,c,d,1001+100*d);};
        for(double c:{(10.5+SQRT2)/2,(11.5+SQRT2)/2,6.0})
            CHECK(std::fabs(sample(c-1e-6)-sample(c+1e-6))<.002);
        CHECK(coast.weight(20,5,5)==0 && coast.weight(20,8,2)==1);
        CHECK(valley_bilinear(legacy,20,6)==legacy(20,6));
        // 无障碍45度直河保持原欧氏剖面，guard不能重新引入倒角距离。
        ValleyPoint a{10,10,1000,1,4,2,1,INF,1},b=a;b.row=30;b.col=30;
        ValleyProfiles diagonal({{a,b}},100);ValleyDomain open(Mask(41,41,1));
        const auto side=diagonal.sample(19,20);
        CHECK(open.weight(19,20,side.distance/100)==1);
        CHECK(std::fabs(guarded_valley_height(open,legacy,19,20,side.distance/100,side.height)-(1001+100/SQRT2-2))<1e-10);
        // 同岛凹岸与湖洞：旧 masked 路径选右源；欧氏近左源隔障碍，不能新切801m。
        for(int kind=0;kind<2;++kind) {
            const int H=13,W=13;GridD h(H,W,2000),area(H,W,1);
            Mask land(H,W,1),lake(H,W,0);Grid<uint8_t> river(H,W,0),stream(H,W,0);
            for(int i=0;i<11;++i) {if(kind==0){land(i,6)=0;h(i,6)=NaN;}else lake(i,6)=1;}
            h(2,5)=1001;h(2,11)=1701;river(2,5)=river(2,11)=1;
            std::vector<int64_t> recv(H*W,-1);Config c;
            c.num={{"hydro.width_a",4},{"hydro.width_b",0},{"hydro.depth_c",1},{"hydro.depth_f",0},
                {"hydro.bf_ratio_channel",1},{"hydro.incise_m",0},{"hydro.stream_incise_m",0},{"hydro.notch_m",0},
                {"hydro.min_grade",0},{"hydro.stream_grade_max",.12},{"hydro.valley_slope_len_m",500},
                {"hydro.gorge_deg",45},{"hydro.valley_side_open_deg",15},{"hydro.valley_floor_k_m",0},
                {"hydro.valley_floor_exp",.4},{"hydro.valley_floor_max_m",3000},{"hydro.confine_gorge_ratio",2},
                {"hydro.confine_open_ratio",8},{"hydro.valley_slope_ref",.02},{"hydro.valley_slope_exp",2},
                {"hydro.stream_valley_cells",3},{"hydro.valley_max_km",2}};
            const auto got=island::carve_channels(h,h,land,lake,recv,area,river,stream,1000,1,0,-300,100,31536000,c,true);
            CHECK(got.h_new(2,7)==2000 && got.h_new(2,5)==1001 && got.h_new(2,11)==1701);
            // 溪涧汇入常年河时，段的 max(level) 不能扩散成新的 river 源格。
            river(2,5)=0;stream(2,10)=1;h(2,10)=1801;recv[2*W+10]=2*W+11;
            const auto join=island::carve_channels(h,h,land,lake,recv,area,river,stream,1000,1,0,-300,100,31536000,c,true);
            CHECK(join.lvl(2,10)==0 && join.lvl(2,11)==1);
            CHECK(join.width(2,10)==4 && join.depth(2,10)==1);
            CHECK(join.bed(2,10)==1712 && join.h_new(2,10)==1713);
            CHECK(join.width(2,11)==4 && join.depth(2,11)==1 && join.bed(2,11)==1700);
        }
    }
    {
        // 两支流汇合、磨细及湖泊截留都不能丢失泥沙；零来源不能凭空改变几何。
        GridD h(1,5), q(1,5);h.v={40,45,30,20,10};q.v={1,2,3,4,5};
        Mask land(1,5,1), lake(1,5,0);lake.v[3]=1;
        Grid<uint8_t> lith(1,5,3);
        std::vector<int64_t> recv={2,2,3,4,-1};
        island::Channels ref;
        ref.width=GridD(1,5,20);ref.depth=GridD(1,5,1);
        ref.floor_w=GridD(1,5,400);ref.slope=GridD(1,5,.005);
        Config c;
        auto geom=island::reach_geometry(h,land,lake,recv,q,lith,ref,100,31536000,c);
        double source=0,deposited=0;
        for (size_t k=0;k<5;++k) {source+=geom.source.v[k];deposited+=geom.deposit.v[k];CHECK(geom.flux.v[k]>=0);}
        CHECK(source>0 && geom.deposit.v[3]>0);
        CHECK(std::fabs(source-deposited-geom.flux.v[4])<1e-8*source);
        CHECK(geom.grain.v[2]>0 && geom.depth.v[2]>0 && std::isfinite(geom.width.v[2]));
        c.num["hydro.reach_source_mm_y"]=0;
        auto dry=island::reach_geometry(h,land,lake,recv,q,lith,ref,100,31536000,c);
        CHECK(dry.width.v==ref.width.v && dry.depth.v==ref.depth.v);
        CHECK(q.v[2]==3);
    }
    {
        // 洼地水账（lake_balance）：9×9，外圈虚空；中间 3×3 低于一圈 10 m 的岸，岸外的格全路由进洼地。
        // 蒸发大于湖面降水 + 来水 → 闭流且账平；蒸发小 → 满溢、余水外排；没有径流 → 干洼。
        auto make = [](double runoff_mm, double rain_mm, double pet_mm) {
            island::Group g;
            g.H = g.W = 9;
            g.res_km = 0.1;
            g.height = GridD(9, 9, 10.0);
            g.island_id = Grid<int16_t>(9, 9, -1);
            g.rain = GridD(9, 9, 0.0);
            g.runoff = GridD(9, 9, 0.0);
            g.pet = GridD(9, 9, 0.0);
            g.recv_i = GridI(9, 9, -1);
            g.recv_j = GridI(9, 9, -1);
            g.acc_km2 = GridD(9, 9, 0.0);
            for (int i = 1; i < 8; ++i)
                for (int j = 1; j < 8; ++j) {
                    g.island_id(i, j) = 0;
                    g.rain(i, j) = rain_mm;
                    g.runoff(i, j) = runoff_mm;
                    g.pet(i, j) = pet_mm;
                    g.recv_i(i, j) = i + (i < 4) - (i > 4);
                    g.recv_j(i, j) = j + (j < 4) - (j > 4);
                }
            const double bowl[3][3] = {{9.0, 8.6, 9.2}, {8.4, 8.0, 8.8}, {9.1, 8.5, 9.4}};
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) g.height(3 + i, 3 + j) = bowl[i][j];
            g.recv_i(4, 4) = 4;
            g.recv_j(4, 4) = 0;   // 洼底顺路由往西出岛
            g.acc_km2(4, 4) = 1.0;
            return g;
        };
        auto ledger = [](const island::LakeRec& L) { return L.q_catch + L.q_up + L.q_shore + L.p_lake - L.e_lake - L.q_out; };
        const island::LakeSet closed = island::lake_balance(make(100.0, 500.0, 1200.0));
        CHECK(closed.lakes.size() == 1 && closed.cycles_cut == 0);
        const island::LakeRec& c0 = closed.lakes[0];
        CHECK(c0.status == island::LAKE_CLOSED && c0.cells.size() == 9 && c0.spill_z == 10.0 && c0.bottom_z == 8.0);
        CHECK(c0.level_z > 8.0 && c0.level_z < 10.0 && c0.q_out == 0.0);
        CHECK(std::fabs(c0.q_catch - 40 * 0.1 * 10000.0) < 1e-6 && std::fabs(c0.catchment_km2 - 0.49) < 1e-12);
        CHECK(std::fabs(ledger(c0)) < 1e-6 && c0.area_m2 < c0.area_full_m2 && c0.volume_m3 < c0.volume_full_m3);
        // 蓄满：9 格的库容 = Σ（溢口 − 格高 − 半段）按段积分
        CHECK(std::fabs(c0.volume_full_m3 - 10000.0 * (9 * 10.0 - (8.0 + 8.4 + 8.5 + 8.6 + 8.8 + 9.0 + 9.1 + 9.2 + 9.4) - 0.5 * (10.0 - 8.0))) < 1e-6);
        const island::LakeRec full = island::lake_balance(make(100.0, 500.0, 300.0)).lakes[0];
        CHECK(full.status == island::LAKE_FULL && full.level_z == 10.0 && full.q_out > 0.0 && std::fabs(ledger(full)) < 1e-6);
        CHECK(std::fabs(full.area_m2 - full.area_full_m2) < 1e-9 && std::fabs(full.volume_m3 - full.volume_full_m3) < 1e-6);
        const island::LakeRec dry = island::lake_balance(make(0.0, 500.0, 1200.0)).lakes[0];
        CHECK(dry.status == island::LAKE_DRY && dry.area_m2 == 0.0 && dry.volume_m3 == 0.0 && dry.q_out == 0.0);
    }
    {
        // 河道中心线（river_curves）：直角弯磨圆且不出约束圆、谷底宽 0 的照原折线、阶梯拉直、支流接到干流平滑后的点。
        auto make = [](const std::vector<std::vector<std::pair<int, int>>>& segs, const std::vector<std::pair<int, int>>& joins, float fp) {
            island::Group g;
            g.H = g.W = 40;
            g.res_km = 0.1;
            for (size_t s = 0; s < segs.size(); ++s) {
                island::RiverNet::Seg sg;
                sg.start = static_cast<int>(g.rnet.cell.size());
                sg.n = static_cast<int>(segs[s].size());
                sg.down = joins[s].first;
                sg.join = joins[s].second;
                for (const auto& rc : segs[s]) g.rnet.cell.push_back(rc.first * 40 + rc.second);
                g.rnet.segs.push_back(sg);
            }
            g.rnet.fp_l.assign(g.rnet.cell.size(), fp);
            g.rnet.fp_r.assign(g.rnet.cell.size(), fp);
            return g;
        };
        // 一条线上所有顶点（锚点 + 弯点）的最大转角（度）
        auto max_turn = [](const island::RiverCurves& c, size_t a, size_t b) {
            std::vector<std::pair<double, double>> p;
            for (size_t k = a; k < b; ++k) {
                p.push_back({c.row[k], c.col[k]});
                if (k + 1 < b)
                    for (int32_t q = c.bend_start[k]; q < c.bend_start[k + 1]; ++q) p.push_back({c.bend_row[q], c.bend_col[q]});
            }
            double worst = 0.0;
            for (size_t i = 1; i + 1 < p.size(); ++i) {
                const double a1 = std::atan2(p[i].first - p[i - 1].first, p[i].second - p[i - 1].second);
                const double a2 = std::atan2(p[i + 1].first - p[i].first, p[i + 1].second - p[i].second);
                double d = std::fabs(a2 - a1);
                if (d > PI) d = 2 * PI - d;
                worst = std::max(worst, d * 180.0 / PI);
            }
            return worst;
        };
        std::vector<std::pair<int, int>> bend;   // 沿第 5 行往东 2 → 12 列，再沿第 12 列往南 6 → 16 行
        for (int j = 2; j <= 12; ++j) bend.push_back({5, j});
        for (int i = 6; i <= 16; ++i) bend.push_back({i, 12});
        const island::Group g1 = make({bend}, {{-1, -1}}, 100.f);
        const island::RiverCurves c1 = island::river_curves(g1);
        const size_t corner = 10;
        CHECK(c1.row[0] == 5.5 && c1.col[0] == 2.5 && c1.row[21] == 16.5 && c1.col[21] == 12.5);   // 源头、出口不动
        CHECK(c1.row[corner] > 5.55 && c1.col[corner] < 12.45);                                      // 拐角往里收
        double worst_off = 0.0;
        for (size_t k = 0; k < bend.size(); ++k)
            worst_off = std::max(worst_off, std::hypot(c1.row[k] - (bend[k].first + 0.5), c1.col[k] - (bend[k].second + 0.5)));
        CHECK(worst_off <= 0.5 + 1e-12);                                                             // 不出半格
        CHECK(max_turn(c1, 0, bend.size()) < 30.0);                                                  // 90° 摊成一串小转角
        CHECK(std::fabs((c1.fp_l[corner] + c1.fp_r[corner]) - 200.f) < 1e-3 && c1.fp_l[corner] > c1.fp_r[corner]);   // 往右（顺流看，西南）挪：右边的谷底让给左边
        const island::RiverCurves c0 = island::river_curves(make({bend}, {{-1, -1}}, 0.f));          // 谷底宽 0：照原折线
        bool same = c0.bend_row.empty();   // 原折线每一步都是直的，弯点全被抽掉
        for (size_t k = 0; k < bend.size(); ++k) same = same && c0.row[k] == bend[k].first + 0.5 && c0.col[k] == bend[k].second + 0.5;
        CHECK(same && max_turn(c0, 0, bend.size()) > 89.0);
        // 只有一侧有谷底：弯里（顺流看右手）有就照样磨圆；弯里没有就不往弯里挪（左边的谷底宽不增）
        auto one_side = [&](float l, float r) {
            island::Group g = make({bend}, {{-1, -1}}, 0.f);
            g.rnet.fp_l.assign(g.rnet.cell.size(), l);
            g.rnet.fp_r.assign(g.rnet.cell.size(), r);
            return island::river_curves(g);
        };
        const island::RiverCurves cin = one_side(0.f, 100.f), cout = one_side(100.f, 0.f);
        CHECK(cin.row[corner] > 5.55 && cin.col[corner] < 12.45 && max_turn(cin, 0, bend.size()) < 35.0);
        bool inward = false;
        for (size_t k = 0; k < bend.size(); ++k) inward = inward || cout.fp_l[k] > 100.5f;
        CHECK(!inward);
        std::vector<std::pair<int, int>> stair;   // 东、东南交替：格心折线绕着它的中线 r = c/2 − 1/4 两边各差 0.22 格
        for (int j = 0; j <= 24; ++j) stair.push_back({5 + j / 2, 2 + j});
        const island::RiverCurves cs = island::river_curves(make({stair}, {{-1, -1}}, 100.f));
        double raw = 0.0, fit = 0.0;
        for (size_t k = 6; k + 6 < stair.size(); ++k) {   // 两端各让 6 格（端点钉在格心）
            auto off = [&](double r, double c) { return std::fabs((r - 5.5) - (c - 2.5) * 0.5 + 0.25) / std::hypot(1.0, 0.5); };
            raw = std::max(raw, off(stair[k].first + 0.5, stair[k].second + 0.5));
            fit = std::max(fit, off(cs.row[k], cs.col[k]));
        }
        CHECK(raw > 0.2 && fit < 0.05);
        // 支流：沿第 7 列从第 12 行往北到第 6 行，汇入干流的 (5, 7)（干流第 5 个点）
        std::vector<std::pair<int, int>> trib;
        for (int i = 12; i >= 6; --i) trib.push_back({i, 7});
        const island::RiverCurves ct = island::river_curves(make({bend, trib}, {{-1, -1}, {0, 5}}, 100.f));
        const size_t last = bend.size() + trib.size() - 1;
        // 支流导出的最后一个顶点（末点之后有弯点就是最后一个弯点）离汇入点（干流第 5 个点平滑后的位置）不出一步半
        double tr = ct.row[last], tc = ct.col[last];
        if (ct.bend_start[last + 1] > ct.bend_start[last]) {
            tr = ct.bend_row[ct.bend_start[last + 1] - 1];
            tc = ct.bend_col[ct.bend_start[last + 1] - 1];
        }
        CHECK(std::hypot(tr - ct.row[5], tc - ct.col[5]) <= 1.5 + 1e-9);   // 一步加上干流那一点至多半格的横移
        // 弯点抽稀：直河一个弯点也不留，直角弯磨圆后照样留着
        std::vector<std::pair<int, int>> line;
        for (int j = 2; j <= 20; ++j) line.push_back({8, j});
        CHECK(island::river_curves(make({line}, {{-1, -1}}, 100.f)).bend_row.empty() && !c1.bend_row.empty());
        const island::RiverCurves again = island::river_curves(make({bend, trib}, {{-1, -1}, {0, 5}}, 100.f));
        CHECK(again.row == ct.row && again.col == ct.col && again.bend_row == ct.bend_row && again.bend_col == ct.bend_col);
    }
    {
        // 近期地表过程窗口（surface.cpp）：n × n 的陆地块，外圈一格虚空（块边的格一律出岛）
        const int n = 30, M = n + 2;
        const size_t NN = static_cast<size_t>(M) * M;
        Mask mk(M, M, 0);
        for (int i = 1; i <= n; ++i)
            for (int j = 1; j <= n; ++j) mk(i, j) = 1;
        auto cfg = [](double win, double dt) {
            Config c;
            c.num = {{"surface.enabled", 1}, {"surface.window_yr", win}, {"surface.dt_yr", dt}, {"surface.spl_m", 0.5}, {"surface.k_ref", 2e-6}, {"surface.tensile_ref_mpa", 15.0},
                     {"surface.k_sed_ratio", 2.0}, {"surface.h_star_m", 0.1}, {"surface.deposit_g", 1.0}, {"surface.trap_coef", 0.05}, {"surface.porosity", 0.35},
                     {"surface.soil_p0_m_yr", 1e-4}, {"surface.soil_h0_m", 0.5}, {"surface.creep_d_m2_yr", 0.01}, {"surface.creep_sc", 1.25},
                     {"surface.creep_h_m", 0.5}, {"surface.creep_smax", 0.9}, {"surface.lime_c_kg_m3", 0.1}, {"surface.lime_residue", 0.05},
                     {"surface.rho_rock", 2700}, {"surface.lake_tol_m", 1e-3}, {"surface.route_eps_m", 1e-6}, {"surface.gs_iters", 48}, {"surface.gs_tol_m", 1e-4},
                     {"surface.slide_return_yr", 0.0}, {"surface.slide_cohesion_kpa", 15.0}, {"surface.slide_friction_deg", 38.0}, {"surface.slide_max_km2", 2.0},
                     {"surface.runout_a", 0.624}, {"surface.runout_b", 0.157}, {"surface.dbi_unstable", 3.08}, {"surface.breach_frac", 0.5}};
            c.vec = {{"surface.tensile_mpa", {8.0, 2.0, 15.0, 10.0, 10.0}}, {"surface.fines", {0.3, 0.7, 0.2, 0.5, 0.2}}, {"surface.weather_cdf", {0.9, 0.5, 0.3, 0.3, 0.3}}};
            return c;
        };
        GridD ro(M, M, 600.0), ra(M, M, 1200.0), pe(M, M, 700.0);
        // 坡向 −x 的斜面（比降 3%），中间偏下游挖一个碗：上游的水沙都进碗、满了从下游的碗沿出去
        GridD h(M, M, NaN);
        for (int i = 1; i <= n; ++i)
            for (int j = 1; j <= n; ++j) {
                const double r2 = (i - 15.5) * (i - 15.5) + (j - 10.0) * (j - 10.0);
                h(i, j) = 100.0 + 3.0 * j - 30.0 * std::exp(-r2 / 8.0) + 0.3 * std::sin(1.7 * i) * std::cos(1.3 * j);
            }
        auto run = [&](const Config& c, const GridD& hin) {
            island::SurfaceIn si;
            si.h = &hin;
            si.mk = &mk;
            si.runoff_mm = &ro;
            si.rain_mm = &ra;
            si.pet_mm = &pe;
            si.res_m = 100.0;
            si.rim = 100.0;
            Rng rr = entity_rng(42, 21, "surface:test");
            return island::surface_window(rr, si, c);
        };
        auto closure = [](const island::SurfaceLedger& L) {
            const double in = L.rock_fluvial + L.rock_weather + L.rock_slide;
            const double outs = L.dissolved + L.fines_out + L.bed_out + (L.store1 - L.store0);
            return std::fabs(in - outs) / std::max(1.0, in);
        };
        const Config c1 = cfg(20000.0, 500.0);
        const island::SurfaceOut o1 = run(c1, h);
        // 质量账闭合（固体按岩石当量）：基岩搬走的 = 溶解 + 冲泻质 + 床沙出岛 + 松散层库存的增量
        CHECK(closure(o1.led) < 1e-9);
        double st = 0;
        for (size_t k = 0; k < NN; ++k)
            if (mk.v[k]) st += o1.loose.v[k] * 1e4 * (1 - 0.35);
        CHECK(std::fabs(st - o1.led.store1) < 1e-6 * std::max(1.0, st));
        // 碗截住了上游来的床沙：截留 > 0，碗变浅但不淤过原来的溢口
        const GridD pf0 = priority_fill(h, mk, 0.0);
        double v0 = 0, v1 = 0;
        const GridD pf1 = priority_fill(o1.h, mk, 0.0);
        for (size_t k = 0; k < NN; ++k)
            if (mk.v[k]) {
                v0 += pf0.v[k] - h.v[k];
                v1 += pf1.v[k] - o1.h.v[k];
            }
        CHECK(o1.led.lake_trap > 0.0);
        CHECK(v1 < v0 && v1 >= 0.0);   // 两万年里上游的沙足够把碗淤满
        CHECK(o1.h(16, 10) > h(16, 10) && o1.h(16, 10) <= pf0(16, 10) + 1e-9);
        // 松散层处处非负；坡上的基岩被切低（出岛的、冲走的都来自那里）
        bool nonneg = true;
        for (size_t k = 0; k < NN; ++k)
            if (mk.v[k]) nonneg = nonneg && o1.loose.v[k] >= 0.0;
        CHECK(nonneg && o1.led.rock_fluvial > 0.0 && o1.led.bed_out > 0.0);
        // 同样的输入同样的结果
        const island::SurfaceOut o1b = run(c1, h);
        bool same = true;
        for (size_t k = 0; k < NN; ++k)
            if (mk.v[k]) same = same && o1b.h.v[k] == o1.h.v[k] && o1b.loose.v[k] == o1.loose.v[k];
        CHECK(same);
        // 时间步收敛：步长减半，地面的变化量差在一成以内
        const island::SurfaceOut o2 = run(cfg(20000.0, 250.0), h);
        double dsum = 0, ddiff = 0;
        for (size_t k = 0; k < NN; ++k)
            if (mk.v[k]) {
                dsum += std::fabs(o2.h.v[k] - h.v[k]);
                ddiff += std::fabs(o2.h.v[k] - o1.h.v[k]);
            }
        CHECK(dsum > 0.0 && ddiff / dsum < 0.1);
        CHECK(closure(o2.led) < 1e-9);
        // 只有风化：平台上的土厚 = h0·ln(1 + κ·P0·t / h0)，κ = (1 − 亏损) / (1 − 孔隙率)（辉长岩）
        Config cw = cfg(10000.0, 1000.0);
        cw.num["surface.k_ref"] = 0.0;
        cw.num["surface.creep_d_m2_yr"] = 0.0;
        GridD flat(M, M, NaN);
        for (int i = 1; i <= n; ++i)
            for (int j = 1; j <= n; ++j) flat(i, j) = 500.0;
        const island::SurfaceOut ow = run(cw, flat);
        const double kap = (1 - 0.3) / (1 - 0.35);
        CHECK(std::fabs(ow.loose(10, 10) - 0.5 * std::log(1 + kap * 1e-4 * 10000.0 / 0.5)) < 1e-9);
        CHECK(closure(ow.led) < 1e-9);
        // 只有蠕移：松散层的堆摊开，总量不变、最高处变低
        Config cc = cfg(5000.0, 500.0);
        cc.num["surface.k_ref"] = 0.0;
        cc.num["surface.soil_p0_m_yr"] = 0.0;
        GridD mound(M, M, NaN), l0(M, M, 0.0);
        for (int i = 1; i <= n; ++i)
            for (int j = 1; j <= n; ++j) {
                l0(i, j) = 20.0 * std::exp(-((i - 15.5) * (i - 15.5) + (j - 15.5) * (j - 15.5)) / 18.0);
                mound(i, j) = 500.0 + l0(i, j);
            }
        island::SurfaceIn sm;
        sm.h = &mound;
        sm.mk = &mk;
        sm.runoff_mm = &ro;
        sm.rain_mm = &ra;
        sm.pet_mm = &pe;
        sm.loose0 = &l0;
        sm.res_m = 100.0;
        sm.rim = 100.0;
        Rng rm = entity_rng(42, 21, "surface:test");
        const island::SurfaceOut om = island::surface_window(rm, sm, cc);
        CHECK(std::fabs(om.led.store1 - om.led.store0) < 1e-6 * om.led.store0 && om.loose(15, 15) < l0(15, 15));
        // 干的碗（蒸发远大于来水）闭流：碗里的水不往下游给
        GridD ro2(M, M, 5.0), pe2(M, M, 2000.0), ra2(M, M, 100.0);
        island::SurfaceIn sd;
        sd.h = &h;
        sd.mk = &mk;
        sd.runoff_mm = &ro2;
        sd.rain_mm = &ra2;
        sd.pet_mm = &pe2;
        sd.res_m = 100.0;
        sd.rim = 100.0;
        Rng rd = entity_rng(42, 21, "surface:test");
        CHECK(island::surface_window(rd, sd, cfg(1000.0, 500.0)).led.closed_basins >= 1 && o1.led.closed_basins == 0);
        // 崩塌：缓坡中间一道 250 m 高的崖（一格内，约 68°）——崩了、账照样闭合、崖脚以下有堆积、崖变缓
        Config cs = cfg(5000.0, 500.0);
        cs.num["surface.slide_return_yr"] = 1000.0;
        GridD cliff(M, M, NaN);
        for (int i = 1; i <= n; ++i)
            for (int j = 1; j <= n; ++j) cliff(i, j) = 100.0 + 0.5 * j + (j > 15 ? 250.0 : 0.0);
        const island::SurfaceOut ocs = run(cs, cliff);
        double dep = 0;
        for (int i = 1; i <= n; ++i)
            for (int j = 1; j <= 15; ++j) dep += ocs.slide(i, j);
        double steep = 0;
        for (int i = 2; i < n; ++i) steep = std::max(steep, ocs.h(i, 16) - ocs.h(i, 15));
        CHECK(ocs.led.init_cut > 0.0);   // 一格 250 m 的崖 Hs ≫ Hc：窗口前先按必崩削掉
        CHECK(ocs.led.slides > 0 && ocs.led.rock_slide > 0.0 && dep > 0.0);
        CHECK(closure(ocs.led) < 1e-9);
        CHECK(steep < 250.0);
        // 岩溶：坡向 −x 的斜面，中间 j = 6…15 一条石灰岩带（层面下 15 m，石灰岩 / 泥灰岩各 30 m 一层），上下游是泥灰岩。
        // 带上的地表水全部漏下、在下游第一格泥灰岩（j = 5）出泉；两侧边上的格直接出岛，漏下的从崖壁离岛
        island::StratRec ks;
        ks.on = true;
        ks.t_sed = 1000.0;
        ks.t_gab = 100.0;
        ks.bed_lime = 30.0;
        ks.bed_marl = 30.0;
        ks.scale = 1.0;
        GridD plane(M, M, NaN), ktop(M, M, NaN), kskel(M, M, -1e9);
        for (int i = 1; i <= n; ++i)
            for (int j = 1; j <= n; ++j) {
                plane(i, j) = 100.0 + 3.0 * j;
                ktop(i, j) = plane(i, j) + (j >= 6 && j <= 15 ? 15.0 : 45.0);
            }
        auto runk = [&](double pass, double kref) {
            Config ck = cfg(5000.0, 500.0);
            ck.num["surface.k_ref"] = kref;
            ck.num["surface.karst"] = 1.0;
            ck.num["surface.karst_bed_pass"] = pass;
            island::SurfaceIn sk;
            sk.h = &plane;
            sk.mk = &mk;
            sk.runoff_mm = &ro;
            sk.rain_mm = &ra;
            sk.pet_mm = &pe;
            sk.top = &ktop;
            sk.skel = &kskel;
            sk.rec = &ks;
            sk.res_m = 100.0;
            sk.rim = 100.0;
            Rng rk = entity_rng(42, 21, "surface:test");
            return island::surface_window(rk, sk, ck);
        };
        // 几乎不冲（岩层分界不挪）：落水 300 格、28 行各在 j = 5 出泉、两侧边上 2 × 10 格的产流从崖壁离岛
        const island::SurfaceOut okq = runk(0.5, 1e-9);
        CHECK(okq.led.karst_cells == 300 && okq.led.karst_springs == 28);
        CHECK(std::fabs(okq.led.karst_cliff - 20 * 600.0 * 0.001 * 1e4) < 1e-6);
        CHECK(closure(okq.led) < 1e-9);
        // 正常冲刷下的床沙去处（冲得动之后泥灰岩切进下一层石灰岩、落水格会多几格，不再数格）
        const island::SurfaceOut ok0 = runk(0.0, 2e-6), ok1 = runk(1.0, 2e-6);
        CHECK(closure(ok0.led) < 1e-9 && closure(ok1.led) < 1e-9);
        // 床沙：karst_pass = 0 全沉在落水的那一列（j = 15），= 1 全进溶洞、那一列不淤
        double dep0 = 0, dep1 = 0;
        for (int i = 2; i < n; ++i) {
            dep0 += ok0.loose(i, 15);
            dep1 += ok1.loose(i, 15);
        }
        CHECK(dep0 > dep1);
        // 落水格沉的沙最多填到送沙来的那一格那么高（再多的随洪水到泉口）；与送沙格一起解，不来回拉锯。
        // 送沙格在上游一列的三格里（边上那几行的正上游格流去崖外、被冲低了，不一定是它）
        double over = -1e9;
        for (int i = 2; i < n; ++i)
            over = std::max(over, ok0.h(i, 15) - std::max({ok0.h(i - 1, 16), ok0.h(i, 16), ok0.h(i + 1, 16)}));
        CHECK(over <= 1e-9);
        CHECK(ok0.led.max_gs_dz_m < 0.05);
    }
    {
        // The spring supplies the first basin. Its surplus crosses a dry
        // saddle into the second basin, while a separate sink exits the island.
        const int w = 9;
        Mask land(5, w, 1);
        GridD h(5, w, 20.0), runoff(5, w, 0.0), rain(5, w, 0.0), pet(5, w, 1.0);
        const int sink = 2 * w + 1, a = sink + 1, b = a + 2;
        h.v[a] = h.v[b] = h.v[b + 4] = 0;
        h.v[a + 1] = 4;
        h.v[b + 1] = 2;
        h.v[b + 2] = h.v[b + 3] = 1;
        runoff.v[sink] = 4;
        runoff.v[b] = 1.5;
        runoff.v[0] = 2;
        std::vector<int64_t> recv(h.size(), -2);
        for (int k = sink; k < b + 4; ++k) recv[k] = k + 1;
        const auto order = downstream_first(recv, land);
        std::vector<uint8_t> sinks(h.size(), 0);
        sinks[sink] = sinks[0] = 1;
        const auto underground = island::karst_routes(recv, order, sinks);
        const auto full = island::route_annual_water(h, land, runoff, rain, pet, 1e4, 1e-3, recv, underground, order);
        CHECK(full.basins.lakes.size() == 2);
        CHECK(full.basin_at[a] >= 0 && full.basin_at[b] >= 0);
        CHECK(std::fabs(full.sunk[sink] - 40) < 1e-9 && std::fabs(full.sunk[0] - 20) < 1e-9);
        CHECK(std::fabs(full.flow[a + 1] - 30) < 1e-9 && std::fabs(full.flow[b + 4] - 20) < 1e-9);
        // The flooded second cell replaces its land runoff with lake rain and evaporation.
        CHECK(std::fabs(full.runoff_adjustment_m3_yr + 35) < 1e-9);
        pet.v[b] = 1000.0;
        runoff.v[b + 2] = 1; // Independent runoff below the outlet of the closed basin.
        const auto closed = island::route_annual_water(h, land, runoff, rain, pet, 1e4, 1e-3, recv, underground, order);
        CHECK(closed.flow[b + 1] == 0 && std::fabs(closed.flow[b + 4] - 10) < 1e-9);
        CHECK(std::fabs(closed.residual_m3_yr) < 1e-9);
        runoff.v[sink] = runoff.v[b] = 0;
        const auto dry = island::route_annual_water(h, land, runoff, rain, pet, 1e4, 1e-3, recv, underground, order);
        CHECK(std::all_of(dry.basins.lakes.begin(), dry.basins.lakes.end(),
                          [](const island::LakeRec& lake) { return lake.status == island::LAKE_DRY; }));
    }
    {
        std::vector<island::ChannelSection> s;
        for (int k = 0; k < 12; ++k) {
            const double z = 10 - .02 * k;
            s.push_back({20.0*k, z, z-.2, 5, z+1, 2, 5, .005});
        }
        const auto flow = island::channel_profile(s, .035);
        CHECK(flow.first == 0);
        const auto r = island::evolve_channel(s, .035, .35, .001, 1000, 50);
        CHECK(r.status == "complete" && std::fabs(r.elapsed_seconds-1000) < 1e-8);
        CHECK(std::fabs(r.residual_m3) < 1e-8);
        for (const auto& x : r.sections) CHECK(x.bed >= x.rock - 1e-12);
        const auto filled = island::evolve_channel(s, .035, .35, 100, 1000, 50);
        CHECK(filled.status == "bank_deposition_requires_lateral_geometry"
              || filled.status == "unsupported_flow_transition");
        CHECK(filled.elapsed_seconds < 1000);
        CHECK(std::fabs(filled.residual_m3) < 1e-7);
        for (const auto& x : filled.sections) CHECK(x.bed <= x.bank_top);
        for (auto& x : s) x.rock = x.bed;
        const auto rock = island::evolve_channel(s, .035, .35, 0, 1000, 50);
        CHECK(rock.status == "complete" && rock.export_m3 == 0);
        for (size_t k = 0; k < s.size(); ++k) CHECK(rock.sections[k].bed == s[k].bed);
        const island::AbrasionMaterial material{5e10,7e6,3.3e6};
        const double wear=island::saltation_abrasion(54,.06,.0004,.001,material);
        CHECK(wear>0 && wear<1e-6);
        CHECK(island::saltation_abrasion(54,.06,0,.001,material)==0);
        CHECK(island::saltation_abrasion(54,.06,.001,.001,material)==0);
        CHECK(island::saltation_abrasion(1,.06,.0004,.001,material)==0);
        CHECK(island::saltation_abrasion(1e5,.06,.0004,.001,material)==0);
        auto weaker=material; weaker.tensile_pa*=.5;
        CHECK(std::fabs(island::saltation_abrasion(54,.06,.0004,.001,weaker)/wear-4)<1e-12);
        const double fall=island::grain_fall_velocity(.001);
        CHECK(fall>.1 && fall<.15); // Natural 1 mm grain in water.
        island::JointBlock block;
        CHECK(!island::plucking_check(100,1,0,block).supported);
        block.geometry_known=true; block.length=block.width=block.height=.01;
        block.protrusion=.005; block.friction_deg=30;
        auto force=island::plucking_check(100,1,0,block);
        CHECK(force.supported && force.lifting && !force.sliding);
        block.sidewall_shear_pa=1e6;
        force=island::plucking_check(100,1,0,block);
        CHECK(force.supported && !force.lifting && !force.sliding);
        CHECK(!island::plucking_check(100,.005,0,block).supported);
        island::StratRec layers;
        layers.on=true; layers.scale=2; layers.t_cap=5; layers.t_sed=30;
        layers.t_gab=20; layers.bed_lime=3; layers.bed_marl=2;
        CHECK(island::next_rock_boundary(100,100,0,layers)==90);
        CHECK(std::fabs(island::next_rock_boundary(90,100,0,layers)-84)<1e-12);
        CHECK(std::fabs(island::next_rock_boundary(84,100,0,layers)-80)<1e-12);
        CHECK(island::next_rock_boundary(40,100,0,layers)==0);
        std::vector<island::RockSection> materials(s.size());
        for(size_t k=0;k<s.size();++k) {
            auto& a=materials[k]; a.abrasion={5e10,2e6,3.3e6};
            a.minimum_rock_z=s[k].rock-5; a.max_top_width=100;
            a.bank_coarse_fraction=.5; a.relax_banks=true;
        }
        const auto worn=island::evolve_channel(s,.035,.35,.00001,10000,100,materials);
        CHECK(worn.status=="complete" && worn.abrasion_m3>0 && worn.bank_eroded_m3>0);
        CHECK(worn.plucked_m3==0 && worn.missing_joints==10);
        CHECK(std::fabs(worn.residual_m3)<1e-8);
        CHECK(worn.fines_export_m3>worn.abrasion_m3);
        bool retreat=false;
        for(size_t k=1;k+1<s.size();++k) {
            const auto& a=s[k]; const auto& b=worn.sections[k];
            retreat|=b.width+2*b.side_slope*(b.bank_top-b.bed)
                     >a.width+2*a.side_slope*(a.bank_top-a.bed)+1e-10;
            CHECK(b.rock>=materials[k].minimum_rock_z && b.bed>=b.rock);
        }
        CHECK(retreat);
        // Unverified block export must stop without accepting the failed step.
        for(auto& a:materials) {
            a.joints.geometry_known=true; a.joints.length=a.joints.width=a.joints.height=.002;
            a.joints.protrusion=.001; a.joints.friction_deg=30;
            a.joints.available_depth=.002;
        }
        const auto blocked=island::evolve_channel(s,.035,.35,.00001,10000,100,materials);
        CHECK(blocked.status=="plucking_requires_block_clearance" && blocked.steps==0);
        CHECK(blocked.abrasion_m3==0 && blocked.bank_eroded_m3==0 && blocked.residual_m3==0);
        for(auto& a:materials) { a.joints.export_verified=true; a.joints.clearance_seconds=1000; }
        const auto plucked=island::evolve_channel(s,.035,.35,.00001,10000,100,materials);
        CHECK(plucked.plucked_m3>0 && plucked.missing_joints==0);
        CHECK(std::fabs(plucked.residual_m3)<1e-8);
        auto bad = s;
        bad[2].station = bad[1].station;
        bool rejected = false;
        try { island::channel_profile(bad,.035); } catch (const std::invalid_argument&) { rejected = true; }
        CHECK(rejected);
        std::vector<island::ChannelSection> lake;
        std::vector<double> initial;
        for (int k=0;k<12;++k) {
            const double bed=2+.1*std::sin(k);
            lake.push_back({2.0*k,bed,bed,5+.05*k,10,.4,0,.005});
            initial.push_back(5-bed);
        }
        const auto resting=island::channel_flow(lake,.035,initial,1000,1e-8,initial.back());
        CHECK(resting.status=="steady");
        for(size_t k=0;k<initial.size();++k) CHECK(std::fabs(resting.depth[k]-initial[k])<1e-9);
        CHECK(std::fabs(resting.residual_m3)<1e-8);
        const double area=5, radius=5.0/7, uniform_q=area*std::pow(radius,2.0/3)*std::sqrt(.001)/.035;
        lake.clear(); initial.assign(12,1);
        for(int k=0;k<12;++k) {
            const double bed=10-.002*k;
            lake.push_back({2.0*k,bed,bed,5,bed+2,0,uniform_q,.005});
        }
        const auto uniform=island::channel_flow(lake,.035,initial,10000,1e-7,1);
        CHECK(uniform.status=="steady");
        CHECK(std::fabs(uniform.residual_m3)<1e-6);
        for(double d:uniform.depth) CHECK(std::fabs(d-1)<.01);
        // Short dry-bed dam-break check. At the former dam location the
        // frictionless Ritter solution has depth 4/9 of the initial depth.
        lake.clear(); initial.clear();
        for(int k=0;k<=500;++k) {
            lake.push_back({.2*k,0,0,1,2,0,0,.005});
            initial.push_back(k<250 ? 1.0 : 1e-6);
        }
        const auto wave=island::channel_flow(lake,1e-9,initial,1,1e-9);
        CHECK(std::fabs(wave.depth[250]-4.0/9)<.05);
        CHECK(std::fabs(wave.residual_m3)<1e-7);
    }
    {
        island::LakeStorageGeometry lake{{0},100,1,1,-1};
        island::LakeStorageForcing f;
        f.inflow_m3.assign(20,100);f.rain_m.assign(20,0);f.pet_m.assign(20,0);
        f.land_runoff_m.assign(20,0);f.seep_m.assign(20,0);
        const auto filled=island::lake_storage_network({lake},{f},{0},86400);
        CHECK(std::fabs(filled.residual_m3)<1e-8);
        const double head=std::pow(100/(86400*std::sqrt(9.81)*std::pow(2.0/3,1.5)),2.0/3);
        CHECK(std::fabs(filled.lakes[0].level_z.back()-(1+head))<1e-8);
        CHECK(filled.lakes[0].volume_m3.front()>0 && filled.lakes[0].outlet_m3>0);
        auto second=lake;lake.down=1;
        auto dry=f;std::fill(dry.inflow_m3.begin(),dry.inflow_m3.end(),0);
        const auto chain=island::lake_storage_network({lake,second},{f,dry},{0,0},86400);
        CHECK(std::fabs(chain.residual_m3)<1e-8);
        CHECK(std::fabs(chain.lakes[0].outlet_m3-chain.lakes[1].inflow_m3)<1e-8);
        lake.down=-1;
        std::fill(dry.seep_m.begin(),dry.seep_m.end(),.1);
        const auto drained=island::lake_storage_network({lake},{dry},{50},86400);
        CHECK(std::fabs(drained.residual_m3)<1e-8);
        CHECK(drained.lakes[0].final_m3<1 && drained.lakes[0].final_m3>=0);
        std::fill(dry.rain_m.begin(),dry.rain_m.end(),.05);
        std::fill(dry.land_runoff_m.begin(),dry.land_runoff_m.end(),.01);
        const auto storm=island::lake_storage_network({lake},{dry},{0},86400);
        CHECK(std::fabs(storm.residual_m3)<1e-8 && storm.lakes[0].final_m3>0);
        bool cycle=false;lake.down=1;second.down=0;
        try {island::lake_storage_network({lake,second},{f,f},{0,0},86400);}
        catch(const std::invalid_argument&) {cycle=true;}
        CHECK(cycle);
    }
    {
        CHECK(island::dome_extension(10000,0)==0);
        CHECK(island::dome_extension(10000,2000)>island::dome_extension(10000,1000));
        island::Shape shape;shape.mask=Mask(21,21,1);
        for(int j=0;j<21;++j) shape.xs.push_back((j-10)*.5);
        island::Sculpt terrain;terrain.h=GridD(21,21,100);
        terrain.top=GridD(21,21,200);terrain.skel=GridD(21,21,-100);
        terrain.strat.on=true;terrain.strat.t_sed=500;terrain.strat.t_gab=1000;
        Rng rng=entity_rng(42,21,"structure-test");
        island::distributed_extension(terrain,shape,rng,6000,2000,38);
        double mean=0;
        for(size_t k=0;k<terrain.h.size();++k) {
            mean+=terrain.h.v[k]-100;
            CHECK(std::fabs(terrain.top.v[k]-terrain.h.v[k]-100)<1e-10);
            CHECK(std::fabs(terrain.h.v[k]-terrain.skel.v[k]-200)<1e-10);
        }
        CHECK(std::fabs(mean)<1e-8);
        auto linked=terrain;
        auto no_relief=terrain;
        Rng linked_rng=entity_rng(42,21,"structure-test");
        Rng other_rng=linked_rng;
        auto record=island::distributed_extension(linked,shape,linked_rng,6000,2000,38,true);
        island::distributed_extension(no_relief,shape,other_rng,6000,0,38,true);
        CHECK(record.kind=="linked_extension_prior");
        double signed_change=0,largest_change=0;
        for(size_t k=0;k<linked.h.size();++k) {
            const double difference=linked.h.v[k]-terrain.h.v[k];
            signed_change+=difference;
            largest_change=std::max(largest_change,std::fabs(difference));
            CHECK(std::fabs(linked.top.v[k]-linked.h.v[k]-100)<1e-10);
            CHECK(std::fabs(linked.h.v[k]-linked.skel.v[k]-200)<1e-10);
            CHECK(no_relief.h.v[k]==terrain.h.v[k]);
        }
        CHECK(std::fabs(signed_change)<1e-8 && largest_change>0);
        auto folded=terrain;
        shape.mask(0,0)=0;
        island::fold_regional_cover(folded.h,folded.top,folded.skel,shape,0,0,100,3,false);
        double fold_sum=0;
        for(int i=0;i<21;++i)for(int j=0;j<21;++j) {
            const double change=folded.h(i,j)-terrain.h(i,j);
            fold_sum+=change;
            CHECK(std::fabs((folded.skel(i,j)-terrain.skel(i,j))-change)<1e-10);
            CHECK(std::fabs((folded.top(i,j)-terrain.top(i,j))-change)<1e-10);
            if(i>0)CHECK(std::fabs(change-(folded.h(i,0)-terrain.h(i,0)))<1e-10);
        }
        CHECK(folded.h(0,0)==terrain.h(0,0) && std::fabs(fold_sum)<1e-8);
        CHECK(std::fabs((folded.h(10,5)-terrain.h(10,5))-(folded.h(13,5)-terrain.h(13,5)))>190);
        auto bounded=terrain;
        shape.mask(0,0)=1;
        island::fold_regional_cover(bounded.h,bounded.top,bounded.skel,shape,0,0,100,3);
        auto range=[](const GridD& g){auto r=std::minmax_element(g.v.begin(),g.v.end());return *r.second-*r.first;};
        CHECK(std::fabs(range(bounded.h)-range(terrain.h))<1e-8);
        GridD marked(21,21),marker(21,21),base(21,21,0);
        for(int i=0;i<21;++i)for(int j=0;j<21;++j) {
            const double wave=std::cos(2*PI*shape.Y(i,j)/3.+.7);
            marked(i,j)=200.+50.*wave+j;
            marker(i,j)=500.+80.*wave+2.*i;
        }
        const auto original=marked;
        island::fold_regional_cover(marked,marker,base,shape,0,2.,50,3.,true,true);
        for(size_t k=0;k<marked.size();++k)CHECK(std::fabs(marked.v[k]-original.v[k])<1e-8);

        // An island-wide harmonic fit can be nonzero even when its two along-strike
        // regions record opposite phases. Only a transferable marker can drive a fold.
        for(bool coherent : {false, true}) {
            for(int i=0;i<21;++i)for(int j=0;j<21;++j) {
                const double wave=std::cos(2*PI*shape.Y(i,j)/3.+.7);
                marked(i,j)=200.+2.*i+j;
                marker(i,j)=500.+2.*i+(coherent || j<10 ? 80. : -60.)*wave;
                base(i,j)=20.+i;
            }
            const auto start=marked,contact=marker,basement=base;
            island::fold_regional_cover(marked,marker,base,shape,0,2.,50,3.,false,true);
            double peak_change=0;
            for(size_t k=0;k<marked.size();++k) {
                const double dz=marked.v[k]-start.v[k];
                CHECK(std::abs(marker.v[k]-contact.v[k]-dz)<1e-8);
                CHECK(std::abs(base.v[k]-basement.v[k]-dz)<1e-8);
                peak_change=std::max(peak_change,std::abs(dz));
            }
            CHECK(coherent ? peak_change>40. : peak_change<1e-8);
        }
    }
    {
        island::LocalMesh slope;
        slope.nodes.resize(9);
        for (int i=0;i<9;++i) {
            auto& v=slope.nodes[i];v.x=i;v.area=i==4?2.:1.;v.boundary=i==0||i==8;
            slope.offsets.push_back(int(slope.adjacent.size()));
            if (i) { slope.adjacent.push_back(i-1);slope.edge_index.push_back(i-1); }
            if (i<8) { slope.adjacent.push_back(i+1);slope.edge_index.push_back(i);slope.edges.push_back({i,i+1,1.,1.}); }
        }
        slope.offsets.push_back(int(slope.adjacent.size()));
        slope.nodes[4].soil=1.;
        island::LocalSolidLedger ledger;
        ledger.direct_alluvium_m.assign(9,0.);ledger.direct_alluvium_m[4]=1.;
        skyisle::Config material;
        material.num={{"surface.creep_d_m2_yr",.0032},{"surface.creep_sc",1.25},{"surface.creep_smax",.9},
                      {"surface.creep_h_m",.5},{"surface.lake_tol_m",.001}};
        auto pond=slope;pond.nodes[0].rock=pond.nodes[8].rock=2.;
        island::LocalSolidLedger pond_ledger;
        island::transport_hillslope_soil(pond,material,500.,pond_ledger);
        CHECK(pond.nodes[4].soil==1. && pond_ledger.creep_solid_transfer_m3==0.);
        island::transport_hillslope_soil(slope,material,500.,ledger);
        double volume=0.;
        for (int i=0;i<9;++i) {
            CHECK(slope.nodes[i].rock==0. && slope.nodes[i].soil>=0.);
            CHECK(std::abs(slope.nodes[i].soil-slope.nodes[8-i].soil)<1e-12);
            volume+=slope.nodes[i].area*slope.nodes[i].soil;
        }
        CHECK(std::abs(volume-2.)<1e-12 && slope.nodes[3].soil>0. && slope.nodes[4].soil<1.);
        CHECK(ledger.creep_substeps>1 && ledger.creep_solid_transfer_m3>0. && ledger.labeled_solid_removed_m3>0.);
        for (auto& v:slope.nodes) v.soil=0.;
        slope.nodes[4].rock=3.;slope.nodes[4].area=13.020833333333334;slope.nodes[3].area=26.041666666666664;
        slope.nodes[4].soil=5.*std::numeric_limits<double>::denorm_min();
        material.num["surface.slide_friction_deg"]=38.;material.num["surface.gs_tol_m"]=.001;
        island::local_relax_loose(slope,material,ledger);
        CHECK(slope.nodes[4].soil==0. && slope.nodes[3].soil>0.);
    }
    {
        island::Group source;
        source.H = source.W = 9;
        source.res_km = .1;
        source.islands.resize(1);
        source.island_id = Grid<int16_t>(9,9,0);
        source.height = GridD(9,9,110.);
        source.strat_top = GridD(9,9,200.);
        source.skel_top = GridD(9,9,0.);
        source.runoff = GridD(9,9,0.);
        for (int row = 2; row <= 6; ++row) {
            for (int col = 2; col <= 6; ++col) source.height(row,col) = 100.;
        }
        const auto early = island::local_mesh(source, source, 0, 1);
        {
            // A closed limestone floor below the rim cannot be incised by the
            // dry stream operator. Isolate renewal of the chemical water supply.
            Config c;
            c.num={{"surface.window_yr",10.},{"surface.porosity",.3},{"surface.k_ref",1e-8},
                   {"surface.tensile_ref_mpa",15.},{"surface.k_sed_ratio",1.},{"surface.soil_h0_m",.5},
                   {"surface.soil_p0_m_yr",0.},{"surface.lime_c_kg_m3",.15},{"surface.rho_rock",2700.},
                   {"surface.lime_residue",0.},{"surface.deposit_g",0.},{"surface.h_star_m",.1},
                   {"surface.lake_tol_m",.001},{"surface.spl_m",.5},{"hydro.stream_min_km2",1.},
                   {"hydro.reach_manning_n",.035},{"local.passage_side_m",0.},{"local.passage_manning_n",.035},
                   {"local.seconds_per_year",336.*86400.},{"local.forming_days_per_year",336.},
                   {"watershed.shore_weathering",1.},{"watershed.recharge_weathering",1.}};
            c.vec={{"surface.fines",{0,0,0,0,0}},{"surface.tensile_mpa",{0,0,0,0,0}},
                   {"surface.weather_cdf",{1,1,1,1,1}},{"hydro.reach_lith_grain_mm",{50,50,50,50,50}},
                   {"local.forming_flow_factors",{1}},{"local.forming_flow_weights",{1}}};
            for(double seep: {0.,.0005,.5}) {
                auto bowl=early;
                bowl.strat.on=true;bowl.strat.t_cap=1000.;bowl.strat.scale=1.;
                for(auto& n:bowl.nodes)n.runoff_mm=1000.;
                c.vec["local.seep_m_day"]={0.,seep,0.,0.,0.,0.};
                const auto ledger=island::direct_watershed_bed(bowl,c,{});
                double cx=0.,cz=0.;
                for(const auto& v:bowl.nodes){cx+=v.x;cz+=v.z;}
                cx/=bowl.nodes.size();cz/=bowl.nodes.size();
                auto center=std::min_element(bowl.nodes.begin(),bowl.nodes.end(),[&](const auto& a,const auto& b){
                    return std::hypot(a.x-cx,a.z-cz)<std::hypot(b.x-cx,b.z-cz);
                });
                // No fresh carbonate recharge at this submerged interior
                // footprint, even with high permeability.
                CHECK(std::abs(center->rock-100.)<1e-8);
                CHECK(seep>0. || ledger.submerged_lime_recharge_m3==0.);
                CHECK(std::abs(ledger.submerged_lime_dissolved_m3-ledger.submerged_lime_recharge_m3*.15/2700.)<1e-8);
            }
            // A coupled interval must spend its geological years only once.
            // Compare the entire bed to two independent consecutive half periods.
            auto coupled=early;
            for(auto& v:coupled.nodes){v.soil=std::max(0.,(v.rock-100.)*.1);v.runoff_mm=1000.;}
            auto halves=coupled;
            c.num["watershed.direct_creep"]=1.;
            c.num["surface.creep_d_m2_yr"]=.0032;c.num["surface.creep_sc"]=1.25;
            c.num["surface.creep_smax"]=.9;c.num["surface.creep_h_m"]=.5;
            c.num["watershed.coupled_transport"]=1.;c.num["watershed.transport_intervals"]=2.;
            const auto combined=island::direct_watershed_bed(coupled,c,{});
            c.num["surface.window_yr"]=5.;c.num["watershed.transport_intervals"]=1.;
            const auto first=island::direct_watershed_bed(halves,c,{});
            const auto last=island::direct_watershed_bed(halves,c,{});
            CHECK(combined.years==first.years+last.years && combined.creep_solid_transfer_m3>0.);
            CHECK(std::abs(combined.creep_solid_transfer_m3-first.creep_solid_transfer_m3-last.creep_solid_transfer_m3)<1e-7);
            for(size_t i=0;i<coupled.nodes.size();++i) {
                CHECK(std::abs(coupled.nodes[i].rock-halves.nodes[i].rock)<1e-9);
                CHECK(std::abs(coupled.nodes[i].soil-halves.nodes[i].soil)<1e-9);
            }
            island::LocalMesh strip;strip.source_res=100.;strip.nodes.resize(3);
            strip.offsets={0,1,3,4};strip.adjacent={1,0,2,1};
            for(int i=0;i<3;++i){auto& v=strip.nodes[i];v.area=1.;v.x=50.*i;v.runoff_mm=1000.;}
            auto survey=[&](std::vector<int> rock,std::vector<double> wet,double cap){
                island::LocalSolidLedger ledger;
                return island::survey_carbonate_recharge(strip,rock,wet,cap,ledger);
            };
            const auto supplied=survey({0,0,0},{0.,1.,1.},2.);
            CHECK(std::abs(supplied[0].metres_per_year-2./3.)<1e-12);
            CHECK(std::abs(supplied[1].inundated_metres_per_year-1./3.)<1e-12 && supplied[2].metres_per_year==0.);
            const auto limited=survey({0,0,0},{0.,1.,1.},.1);
            CHECK(limited[1].inundated_metres_per_year>0. && limited[1].inundated_metres_per_year<=.1);
            CHECK(survey({0,0,0},{0.,1.,1.},0.)[1].metres_per_year==0.);
            CHECK(survey({0,1,1},{0.,1.,1.},2.)[1].metres_per_year==0.);
            CHECK(survey({0,0,0},{1.,1.,1.},2.)[0].metres_per_year==0.);
        }
        {
            // A wind-exposed bowl with a single low outlet. Keep identical
            // topography when turning off the wind, thaw or mobile stock.
            auto bowl=early;
            double cx=0.,cz=0.;
            for(const auto& node:bowl.nodes){cx+=node.x;cz+=node.z;}
            cx/=bowl.nodes.size();cz/=bowl.nodes.size();
            for(auto& node:bowl.nodes){
                node.soil=10.;
                node.rock=90.+.012*(std::hypot(node.x-cx,node.z-cz)-275.);
                if(node.boundary)node.rock=node.z<cz && std::abs(node.x-cx)<60.?90.:95.;
            }
            auto run_wave=[&](double speed,double temperature,double stock){
                auto mesh=bowl;
                Config climate;
                climate.num={{"local.seconds_per_year",336.*86400.},{"surface.slide_friction_deg",38.},
                             {"local.shore_reference_m",100.},{"local.shore_lapse_c_km",6.5}};
                climate.vec={{"local.shore_wind_ms",{speed}},{"local.shore_from_deg",{270.}},
                             {"local.shore_temp_c",{temperature}},{"hydro.reach_lith_grain_mm",{4.,4.,4.,4.,4.}}};
                island::LocalSolidLedger ledger;ledger.direct_alluvium_m.assign(mesh.nodes.size(),stock);
                island::rework_lake_shores(mesh,climate,100000.,ledger);
                double change=0.;
                for(size_t i=0;i<mesh.nodes.size();++i){
                    const auto& node=mesh.nodes[i];CHECK(node.rock==bowl.nodes[i].rock && node.soil>=0.);
                    change+=(node.soil-bowl.nodes[i].soil)*node.area;
                }
                CHECK(std::abs(change)<1e-7);
                CHECK(std::abs(ledger.lake_banks.loose_m3-ledger.lake_banks.settled_m3)<1e-7);
                return ledger.lake_banks;
            };
            CHECK(run_wave(0.,10.,10.).loose_m3==0.);
            CHECK(run_wave(18.,-5.,10.).loose_m3==0.);
            CHECK(run_wave(18.,10.,0.).loose_m3==0.);
            const auto active=run_wave(18.,10.,10.);
            CHECK(active.contacts>0 && active.loose_m3>0. && active.peak_cut_m<2.);
        }
        island::WatershedBed bed;
        bed.terrain = early;
        for (auto& node : bed.terrain.nodes) node.rock = 100. + node.x * .02;
        bed.forming_config.num = {{"surface.lake_tol_m", .1}, {"hydro.river_min_q_m3s", .01},
                                  {"local.seconds_per_year", 336. * 86400.}};
        const std::vector<double> unchanged(early.nodes.size(), 0.);
        const auto flat = island::watershed_detail_levels(bed.terrain, unchanged, bed, 9, 9, 8);
        const auto inherited = island::watershed_detail_levels(early, unchanged, bed, 9, 9, 8);
        std::vector<double> registration(early.nodes.size());
        for (size_t i = 0; i < registration.size(); ++i) registration[i] = early.nodes[i].rock - bed.terrain.nodes[i].rock;
        CHECK(island::watershed_detail_levels(bed.terrain, registration, bed, 9, 9, 8) == inherited);
        for (double& shift : registration) shift = -shift;
        CHECK(island::watershed_detail_levels(early, registration, bed, 9, 9, 8) == flat);
        bed.forming_config.vec["local.fold_displacement_m"] = registration;
        CHECK(island::watershed_detail_levels(bed.terrain, unchanged, bed, 9, 9, 8) == inherited);
        CHECK(std::all_of(flat.begin(), flat.end(), [](int level) { return level == 1; }));
        CHECK(inherited[4 * 8 + 4] == 8);
        CHECK(inherited.front() < inherited[4 * 8 + 4]);
        bed.forming_config.num["watershed.background_detail_refinement"]=2;
        const auto& site=bed.terrain.cells[bed.terrain.cells.size()/2];
        bed.forming_config.vec["watershed.focus_detail_windows_m"]={site.x-1.,site.z-1.,site.x+1.,site.z+1.};
        const auto concentrated=island::watershed_detail_levels(bed.terrain,unchanged,bed,9,9,8);
        const int source_quad=site.source_cell;
        CHECK(concentrated[(source_quad/9)*8+source_quad%9]==8);
        CHECK(std::count(concentrated.begin(),concentrated.end(),uint8_t(8))==1);
    }
    {
        island::Group g;g.H=1;g.W=4;g.res_km=.01;g.year_s=336*86400;
        g.height=GridD(1,4,0);g.height.v={0,.2,1,-.1};
        g.island_id=Grid<int16_t>(1,4,0);g.lith=Grid<uint8_t>(1,4,island::LI_MARL);
        g.rain=GridD(1,4,1000);g.runoff=GridD(1,4,400);g.pet=GridD(1,4,500);
        g.bfi=GridD(1,4,.3);g.width_m=GridD(1,4,1);
        g.recv_i=GridI(1,4,0);g.recv_j=GridI(1,4,0);
        g.recv_j.v={1,2,3,-1};g.recv_i.v.back()=-1;
        island::LakeSet basins;island::LakeRec l;l.cells={0,1};l.spill_z=1;l.volume_m3=130;
        l.q_catch=1;basins.lakes.push_back(l);
        island::WatershedWeather w;
        w.rain_mm.assign(20,10);w.temp_c.assign(20,10);w.reference_temp_c.assign(336,10);
        w.climate_rain_mm=1000;w.reference_height_m=1;w.lapse_c_km=6.5;
        Config cfg;cfg.num={{"rivers.bands",2},{"rivers.snow_t_c",.5},{"rivers.melt_t_c",0},
            {"rivers.ddf_mm",3},{"rivers.quick_min_days",.5}};
        cfg.vec["water.recession_days"]={60,15,30,15,30};
        const auto r=island::watershed_season(g,basins,w,cfg,{3},{.001});
        CHECK(r.storage.lakes.size()==1 && r.station_flow_m3s.size()==20);
        CHECK(std::fabs(r.residual_m3)<1e-8 && std::fabs(r.storage.residual_m3)<1e-8);
        for(size_t d=0;d<20;++d) CHECK(std::fabs(r.station_flow_m3s[d]*86400-r.surface_exit_m3[d])<1e-8);
        const auto wet=island::watershed_season(g,basins,w,cfg,{3},{.001},1);
        CHECK(std::fabs(wet.residual_m3)<1e-8 && wet.storage.seep_m3>0);
        g.karst=Grid<uint8_t>(1,4,0);g.karst.v.back()=1;
        const auto sunk=island::watershed_season(g,basins,w,cfg,{3},{.001});
        CHECK(std::fabs(sunk.residual_m3)<1e-8 && sunk.surface_exit_m3.back()==0);
        CHECK(sunk.station_flow_m3s.back()==0 && sunk.underground_exit_m3.back()>0);
    }
    {
        const auto shape=island::channel_shape_budget(100,10,.5,100,-100,{10,20,100,200},.002,.035,15000,38,2700,64,61);
        CHECK(shape.status=="complete");
        CHECK(std::fabs(shape.rock_area_residual_m2)<1e-7);
        CHECK(std::fabs(shape.ground_area_residual_m2)<1e-7);
        CHECK(shape.max_slope_excess<1e-5);
        CHECK(std::fabs(shape.bed.front()-100)<1e-8 && std::fabs(shape.bed.back()-100)<1e-8);
        for(size_t k=0;k<shape.x.size();++k) CHECK(shape.bed[k]>=shape.rock[k] && shape.rock[k]>=-100);
        auto background=shape.x;for(double& x:background) x=100+.2*x;
        const auto tilted=island::channel_shape_budget(100,10,.5,100,-100,{10,20,100,200},.002,.035,15000,38,2700,64,61,background);
        CHECK(tilted.status=="complete" && std::fabs(tilted.ground_area_residual_m2)<1e-7);
        std::vector<island::ShapeSection> sections;
        std::vector<double> initial;
        for(int k=0;k<12;++k) {
            island::ShapeSection s;s.station=2*k;s.flow=0;s.x={-3,-2,-1,0,1,2,3};
            for(double x:s.x) s.bed.push_back(2+.2*std::sin(k)+.2*x*x);
            initial.push_back(5-*std::min_element(s.bed.begin(),s.bed.end()));sections.push_back(s);
        }
        const auto still=island::channel_shape_flow(sections,.035,initial,1000,1e-8,5);
        CHECK(still.status=="steady" && std::fabs(still.residual_m3)<1e-7);
        for(double stage:still.stage_z) CHECK(std::fabs(stage-5)<1e-8);
        sections.clear();initial.assign(12,1);
        const double q=5*std::pow(5.0/7,2.0/3)*std::sqrt(.001)/.035;
        for(int k=0;k<12;++k) {
            island::ShapeSection s;s.station=2*k;s.flow=q;s.x={-2.5,-1.25,0,1.25,2.5};
            s.bed.assign(5,10-.002*k);sections.push_back(s);
        }
        const auto uniform=island::channel_shape_flow(sections,.035,initial,10000,1e-7,sections.back().bed[0]+1);
        CHECK(uniform.status=="steady" && std::fabs(uniform.residual_m3)<1e-6);
        for(double depth:uniform.depth) CHECK(std::fabs(depth-1)<.01);
    }
    {
        // 两份岩面把最大岸坡高差放在对岸。同一原生岛只采用第一次调查圈定的缺口。
        Config cfg;
        cfg.num = {{"landform.enabled",1}, {"landform.cirque_min_above_m",0},
                   {"landform.collapse_min_km2",1}, {"landform.collapse_max_loss",.25},
                   {"landform.collapse_radius_min_km",1}, {"landform.collapse_radius_max_km",1.5},
                   {"landform.collapse_p",1}};
        cfg.vec["landform.collapse_relief_m"] = {1,2};
        island::Shape base_shape;
        base_shape.mask=Mask(11,11,0);
        base_shape.phi=GridD(11,11,-1.);
        for(int r=2;r<=8;++r) for(int c=2;c<=8;++c) {
            base_shape.mask(r,c)=1;
            base_shape.phi(r,c)=1.;
        }
        auto measure=[&](int peak_col, const island::CoastCollapse* coast) {
            auto shape=base_shape;
            island::Sculpt rock;
            rock.h=GridD(11,11,10.);
            rock.h(5,peak_col)=90.;
            auto rng=entity_rng(42,21,"coastal-cliff");
            const auto site=island::landform_pass(rng,{},cfg,49.,1.,shape,rock,coast);
            return std::make_pair(site,std::move(shape));
        };
        const auto left=measure(3,nullptr), right=measure(7,nullptr);
        CHECK(left.first.row>=0 && right.first.row>=0 && left.second.mask.v!=right.second.mask.v);
        const auto inherited=measure(7,&left.first);
        CHECK(inherited.second.mask.v==left.second.mask.v && inherited.second.phi.v==left.second.phi.v);
        const island::CoastCollapse intact;
        CHECK(measure(7,&intact).second.mask.v==base_shape.mask.v);
    }
    {
        using namespace island;
        LocalMesh pool;
        const std::array<std::array<double,2>,6> xy={{{0,0},{1,-1},{1,1},{2,0},{3,0},{1,0}}};
        for (const auto& p:xy) { LocalNode v;v.x=p[0];v.z=p[1];v.area=1.;pool.nodes.push_back(v); }
        pool.nodes[4].boundary=true;
        for (auto link:std::array<std::array<int,2>,7>{{{0,1},{0,2},{1,3},{2,3},{3,4},{0,5},{5,4}}}) {
            const int a=link[0],b=link[1];
            pool.edges.push_back({a,b,std::hypot(xy[a][0]-xy[b][0],xy[a][1]-xy[b][1]),1.});
        }
        pool.offsets={0};
        for (int i=0;i<6;++i) {
            for (size_t j=0;j<pool.edges.size();++j) {
                const auto& e=pool.edges[j];
                if (e.a==i || e.b==i) {pool.adjacent.push_back(e.a==i?e.b:e.a);pool.edge_index.push_back(int(j));}
            }
            pool.offsets.push_back(int(pool.adjacent.size()));
        }
        for (double bed_right:{7.,9.5}) {
            const std::vector<double> bed={8,7,bed_right,8,10,13};
            auto route=local_facet_routes(pool,bed);
            CHECK(route_flooded_conveyance(pool,bed,local_escape_levels(pool,bed),{1,1,1,1,0,0},route)==1);
            std::vector<double> q(6);
            route.deliver(0,1.,q);
            CHECK(q[1]+q[2]==1. && q[5]==0.);
            if (bed_right==7.) { CHECK(std::abs(q[1]-.5)<1e-12 && std::abs(q[2]-.5)<1e-12); }
            else { CHECK(q[1]>q[2] && q[2]>0.); }
            route.deliver(1,q[1],q);route.deliver(2,q[2],q);route.deliver(3,q[3],q);
            CHECK(q[4]==1.);
        }
    }
    {
        using namespace island;
        LocalMesh m;m.nodes.resize(9);m.offsets={0};
        for(int k=0;k<9;++k){
            m.nodes[k].area=1.;
            if(k<8)m.edges.push_back({k,k+1,1.,1.});
            if(k>0){m.adjacent.push_back(k-1);m.edge_index.push_back(k-1);}
            if(k<8){m.adjacent.push_back(k+1);m.edge_index.push_back(k);}
            m.offsets.push_back(int(m.adjacent.size()));
        }
        const std::vector<double> level(9,2.),bed={0,0,0,0,0,3,0,0,0};
        const std::vector<uint8_t> wet={1,1,1,1,1,0,1,1,1};
        // Two competing tributaries, a dry divide, and a separate third inlet.
        std::vector<double> before={1,1,1,1,1,0,0,2,0},delta=before;
        const auto balance=place_inlet_deltas(m,wet,level,bed,{2.5,0,0,0,2.5,0,2,0,0},1.,delta);
        CHECK(balance.inlets==3 && balance.basins==2 && std::abs(balance.retained_bulk_m3-7.)<1e-8);
        CHECK(delta[5]==0. && std::abs(delta[0]-delta[4])<1e-8 && delta[0]>delta[2]);
        CHECK(std::abs(delta[6]-1.5)<1e-8 && std::abs(delta[7]-.5)<1e-8 && delta[8]==0.);
        for(int k=0;k<9;++k)if(wet[k])CHECK(delta[k]>=0 && delta[k]<=level[k]-bed[k]);
        delta={2,2,1.5,2,2,0,0,0,0};
        place_inlet_deltas(m,wet,level,bed,{4.75,0,0,0,4.75,0,0,0,0},1.,delta);
        CHECK(std::abs(std::accumulate(delta.begin(),delta.end(),0.)-9.5)<1e-8);
        CHECK(std::abs(delta[0]-delta[4])<1e-8 && delta[0]==2. && delta[4]==2.);
    }
    {
        using namespace island;
        // A uniformly retreating planar river lowers equally at any spacing.
        for(double dx:{6.25,12.5,25.}){
            const double celerity=1.,slope=.04,speed=slope*celerity,rate=celerity/dx;
            const double d=moving_base_cut(dx*slope,speed,rate,100.);
            CHECK(std::abs(d-4.)<1e-12);
            const double first=moving_base_cut(dx*slope,speed,rate,37.);
            CHECK(std::abs(first+moving_base_cut(dx*slope+37*speed-first,speed,rate,63.)-d)<1e-12);
            CHECK(std::abs(moving_contact_time(dx*slope,speed,rate,first,100.)-37.)<1e-10);
        }
        CHECK(moving_base_cut(-1.,.01,1.,50.)==0.);
        CHECK(std::abs(moving_base_cut(-1.,.01,1.,150.)-moving_base_cut(0.,.01,1.,50.))<1e-12);
        CHECK(std::abs(moving_base_cut(2.,0.,.002,50.)+2.*std::expm1(-.1))<1e-14);
    }
    {
        using namespace island;
        LakeFloorGrid grid{0.0, 0.0, 9, 5, {}};
        const auto ground = [](double x, double z) {
            constexpr std::array<double, 9> valley{104., 100., 100., 103., 102., 100., 98., 97., 96.};
            const double u = x / ContinuousLake::basin_step_m;
            const int i = std::min(int(u), 7);
            return valley[i] + (u - i) * (valley[i + 1] - valley[i]) + std::abs(z - 32.) * .5
                + .5 * std::max(0.0, 1.0 - std::abs(x - 52.) / 4.);
        };
        std::vector<LakeDrainage> drainage;
        for (int k = 0; k < grid.cols * grid.rows; ++k) {
            const auto p = grid.point(k);
            grid.ground.push_back(ground(p[0], p[1]));
            drainage.push_back(k % grid.cols >= 4 ? LakeDrainage::exterior : LakeDrainage::depression);
        }
        ContinuousLake lake;
        lake.spill_m = 104.;
        const auto basin = calibrate_lake_floor(lake, grid, drainage, ground);
        CHECK(lake.spill_m == 103.25 && lake.outlet_x == 52. && lake.outlet_z == 32.);
        CHECK(lake.floor_m == 100. && !basin.empty());
        CHECK(std::none_of(basin.begin(), basin.end(), [&](int k) { return k % grid.cols >= 4; }));
        CHECK(grid.flood_crest[2 * grid.cols + 3] >= grid.ground[2 * grid.cols + 3]);
        lake.level_curve_m[7] = lake.spill_m;
        lake.level_curve_m[8] = lake.spill_m + 1.5;
        // 人为把粗分水线移进盆地。上坡小湾仍连通，越槛下泄的低谷仍排除。
        drainage[2 * grid.cols + 2] = LakeDrainage::exterior;
        trace_lake_basin(lake, grid, basin, drainage, ground);
        CHECK(!lake.basin.exterior[2 * grid.cols + 2]);
        CHECK(lake.basin.exterior[2 * grid.cols + 5]);
        CHECK(lake.east >= 32. && lake.east < 80.);
        const double step = bounded_lake_grid_step(100'000., 800'000., 16.);
        CHECK(step > 16. && (std::ceil(100'000. / step)+1.) * (std::ceil(800'000. / step)+1.) <= ContinuousLake::max_grid_cells);
    }
    {
        using namespace island;
        // 同一盆地在湿/干前期气象下跨年延续，正式回放的第 0 日不重置库容。
        IslandBody3D body;
        body.mean_rain_mm = 0.0;
        ContinuousLake lake;
        lake.floor_m = 90.0;
        lake.spill_m = 132.0;
        for (size_t i = 0; i < 8; ++i) {
            lake.level_curve_m[i] = lake.floor_m + 6.0 * i;
            lake.area_curve_m2[i] = 100.0 * i;
            lake.vol_curve_m3[i] = 300.0 * i * i;
        }
        lake.level_curve_m[8] = lake.spill_m + 1.5;
        lake.area_curve_m2[8] = 715.0;
        lake.vol_curve_m3[8] = lake.vol_curve_m3[7] + 1061.25;
        lake.max_volume_m3 = lake.vol_curve_m3[7];
        lake.mean_inflow_m3s = 0.0002;
        body.lakes.push_back(lake);
        LocalWaterForcing weather;
        weather.rain_mm = {0.0};
        weather.temp_c = {12.0};
        const auto full = body.solve_water_moment(weather, 0, weather.day_seconds);
        CHECK(full.lake_stage_m[0] >= lake.spill_m && full.lake_volume_m3[0] >= lake.max_volume_m3);

        weather.antecedent_rain_mm.assign(336, 0.0);
        weather.antecedent_temp_c.assign(336, 12.0);
        const auto dry = body.solve_water_moment(weather, 0, weather.day_seconds);
        CHECK(dry.lake_stage_m[0] < lake.spill_m && dry.lake_volume_m3[0] < full.lake_volume_m3[0]);
        weather.antecedent_rain_mm.assign(336, 16.0);
        const auto wet = body.solve_water_moment(weather, 0, weather.day_seconds);
        CHECK(wet.lake_stage_m[0] >= lake.spill_m && wet.lake_outflow_m3s[0] > 0.0);

        {
            auto series = weather;
            series.rain_mm = {0., 120., 3., 0.};
            series.temp_c = {12., 8., -2., 5.};
            IslandWaterCalendar calendar(body, series, 336);
            const auto midnight = calendar.solve(337, 0.);
            CHECK(midnight.day == 337 && midnight.lake_volume_m3 == wet.lake_volume_m3 &&
                  midnight.runoff_factor == wet.runoff_factor);
            CHECK(calendar.solve(337, 1.).lake_volume_m3 != midnight.lake_volume_m3);
            for (int d : {3, 0, 1, 2, 3}) {
                const auto expected = body.solve_water_moment(series, d, 12345.);
                const auto query = calendar.solve(336 + d, 12345.);
                CHECK(calendar.indexed_days() == 4 && query.lake_volume_m3 == expected.lake_volume_m3 &&
                      query.runoff_factor == expected.runoff_factor && query.topsoil_saturation == expected.topsoil_saturation);
            }
            series.temp_c.pop_back();
            bool rejected = false;
            try { IslandWaterCalendar invalid(body, series); }
            catch (const std::invalid_argument&) { rejected = true; }
            CHECK(rejected);
        }

        body.lakes[0].mean_inflow_m3s = 300.0 * 0.0028 / weather.day_seconds;
        weather.antecedent_rain_mm.clear();
        weather.antecedent_temp_c.clear();
        const auto closed = body.solve_water_moment(weather, 0, 0.0);
        CHECK(std::abs(closed.lake_stage_m[0] - lake.level_curve_m[3]) < 0.01);
        CHECK(closed.lake_outflow_m3s[0] == 0.0);
        // 均匀流、已淹没的深槽、漫滩共用一个摩阻方程。坡降只通过糙率影响输水能力。
        RiverStation section;
        section.z_thalweg = 20.;
        section.d_max_m = 3.;
        section.d_bf_m = 1.;
        section.w_bf_m = 10.;
        section.slope = .001;
        const double length = 10., uniform_q = bankfull_capacity(section);
        for (double h : {.7, 1.}) {
            const double flow = uniform_q * std::pow(h, 1. / .432);
            const double normal = 22. + h;
            CHECK(std::abs(backwater_stage(section, flow, length, normal - length * section.slope) - normal) < 1.e-6);
        }
        const double backed = backwater_stage(section, uniform_q, length, 24.);
        CHECK(backed > 24. && backed < 24. + length * section.slope);
        section.slope *= 2.;
        CHECK(std::abs(backwater_stage(section, uniform_q, length, 24.) - backed) < 1.e-6);
        section.w_fp_m = 40.;
        CHECK(backwater_stage(section, uniform_q, length, 24.) < backed);
        double last_stage = 22.;
        for (double flow : {1., 5., 15., 20., 25., 40., 80., 160.}) {
            const double stage = backwater_stage(section, flow, length, 22.);
            CHECK(stage > last_stage);
            last_stage = stage;
        }
        section.d_bf_m = section.d_max_m = 0.;
        const double sheet_q = section.w_fp_m * std::pow(.2, 5. / 3.) * std::sqrt(.01) / channel_roughness(section.slope);
        CHECK(std::abs(backwater_stage(section, sheet_q, length, 20.1) - 20.2) < 1.e-6);
        ContinuousReach mouth;
        mouth.into_lake = 0;
        for (double bank : {113., 109., 107., 108., 107.9, 107.5}) {
            RiverStation st;
            st.x = st.s_m = 8.0 * mouth.stations.size();
            st.z_orig = bank;
            st.z_sill = st.z_thalweg = bank - 0.20;
            st.q_mean_m3s = 4.0;
            st.d_bf_m = st.d_max_m = 0.20;
            mouth.stations.push_back(st);
        }
        mouth.length_m = mouth.stations.back().s_m;
        body.reaches.push_back(mouth);
        const auto bay = body.solve_water_moment(weather, 0, 0.0);
        const auto& line = bay.reach_stage_m.front();
        CHECK(std::is_sorted(line.rbegin(), line.rend()));
        CHECK(line[0] > bay.lake_stage_m[0]);
        for (size_t i = 3; i < line.size(); ++i) CHECK(line[i] == bay.lake_stage_m[0]);
        // 在湖面以上的平坦三角洲，槽深归零不等于断流。展宽后同流量下水深应下降。
        auto& front = body.reaches.front().stations.front();
        front.d_bf_m = front.d_max_m = 0.;
        front.z_thalweg = front.z_sill = front.z_orig;
        const auto sheet = body.solve_water_moment(weather, 0, 0.);
        front.w_fp_m *= 2.;
        const auto wider = body.solve_water_moment(weather, 0, 0.);
        CHECK(wider.reach_flow_m3s[0][0] > 0. && wider.reach_wet_width_m[0][0] == front.w_fp_m);
        CHECK(wider.reach_stage_m[0][0] > front.z_orig && wider.reach_stage_m[0][0] < sheet.reach_stage_m[0][0]);
    }
    {
        using namespace island;
        IslandBody3D body;
        body.rows = body.cols = 65;
        body.spacing_m = 8.0;
        body.rim_m = 80.0;
        const size_t cells = size_t(body.rows) * body.cols;
        body.ctrl_coast_m.assign(cells, 200.0f);
        body.ctrl_rock_m.resize(cells);
        body.ctrl_soil_m.assign(cells, 0.5f);
        body.ctrl_alluvium_m.assign(cells, 0.0f);
        body.ctrl_strat_top_m.assign(cells, 170.0f);
        body.ctrl_skel_top_m.assign(cells, 60.0f);
        body.ctrl_wt_m.assign(cells, 90.0f);
        body.ctrl_runoff_mm.assign(cells, 600.0f);
        for (int r = 0; r < body.rows; ++r) {
            for (int c = 0; c < body.cols; ++c) {
                const double x = c * body.spacing_m;
                body.ctrl_rock_m[size_t(r) * body.cols + c] = float(99.5 + 1.7 * std::max(0.0, std::min(x - 116.0, 280.0 - x)));
            }
        }
        ContinuousLake lake;
        lake.id = 0;
        lake.cx = 112.0; lake.cz = 160.0;
        lake.west = 32.0; lake.east = 320.0; lake.north = 80.0; lake.south = 240.0;
        lake.floor_m = 100.0; lake.spill_m = 106.0;
        lake.level_curve_m.fill(107.5);
        lake.core_pts.push_back({lake.cx, lake.cz});
        body.lakes.push_back(lake);
        body.rebuild_spatial_index();
        WaterMomentState lake_water;
        lake_water.lake_stage_m = {105.0};
        lake_water.lake_volume_m3 = {1500.0};
        double wet_x=112.0, dry_x=130.0;
        for (int i=0;i<32;++i) {
            const double x = 0.5*(wet_x+dry_x);
            if (body.sample_surface(x,160.0).ground_y > 105.0) dry_x=x; else wet_x=x;
        }
        const double cut_x = dry_x + 1.1;
        const auto bank = body.sample_surface(cut_x, 160.0);
        CHECK(bank.ground_y > 106.0 && bank.ground_y < 107.5);
        int32_t lake_id = -1;
        CHECK(body.evaluate_continuous_water(cut_x, 160.0, bank, lake_water).second <= 0.0);
        const auto cut = body.evaluate_continuous_water(cut_x, 160.0, bank, lake_water, &lake_id, 104.0);
        CHECK(cut.first == 105.0 && cut.second > 0.0 && lake_id == 0);
        const auto behind = body.sample_surface(264.0, 160.0);
        CHECK(body.evaluate_continuous_water(264.0, 160.0, behind, lake_water, &lake_id, 102.0).second <= 0.0 && lake_id == -1);

        // 108.5 m 窄脊位于 18 m 连通网采样之间，远侧低点仍须经实床射线判干。
        for (int r = 0; r < body.rows; ++r) {
            for (int c = 0; c < body.cols; ++c) body.ctrl_rock_m[size_t(r) * body.cols + c] = c == 27 ? 112.25f : 99.5f;
        }
        body.rebuild_spatial_index();
        CHECK(std::abs(body.sample_surface(216.0, 160.0).ground_y - 108.5) < 1e-9);
        const auto lee = body.sample_surface(248.0, 160.0);
        CHECK(lee.ground_y < 105.0 && body.evaluate_continuous_water(248.0, 160.0, lee, lake_water, &lake_id).second <= 0.0 && lake_id == -1);
        const auto outside_ridge = body.sample_surface(224.0, 160.0);
        CHECK(outside_ridge.ground_y < 105.0 && body.evaluate_continuous_water(224.0, 160.0, outside_ridge, lake_water,
            &lake_id, outside_ridge.ground_y - 0.75).second <= 0.0 && lake_id == -1);
        CHECK(body.evaluate_continuous_water(184.0, 160.0, body.sample_surface(184.0, 160.0), lake_water).second > 0.0);

        body.lakes.clear();
        for (int r = 0; r < body.rows; ++r) {
            const double z = r * body.spacing_m;
            const double ridge = std::max(0.0, 11.0 - 0.30 * std::abs(z - 320.0));
            for (int c = 0; c < body.cols; ++c) body.ctrl_rock_m[size_t(r) * body.cols + c] = float(99.5 + ridge);
        }
        ContinuousReach reach;
        reach.id = 0;
        reach.length_m = 256.0;
        reach.is_ephemeral = true;
        for (int i = 0; i <= 16; ++i) {
            RiverStation st;
            st.s_m = 16.0 * i; st.x = 112.0 + st.s_m; st.z = 224.0;
            st.tx = 1.0; st.tz = 0.0;
            st.z_orig = 100.0; st.z_thalweg = 98.5; st.z_rock_bed = 98.0; st.z_sill = 98.5;
            st.d_bf_m = st.d_max_m = 1.0; st.w_bf_m = 5.0; st.w_fp_m = 14.0;
            st.slope = 0.003; st.area_km2 = 1.0; st.q_mean_m3s = 0.4; st.q_bf_m3s = 1.3;
            reach.stations.push_back(st);
        }
        body.reaches.push_back(reach);
        body.rebuild_spatial_index();
        LocalWaterForcing weather;
        weather.rain_mm = {0.0, 60.0};
        weather.temp_c = weather.reference_temp_c = {12.0, 12.0};
        const auto dry = body.solve_water_moment(weather, 0);
        const auto ditch = body.sample_surface(240.0, 224.0);
        CHECK(ditch.reach_id == 0 && dry.reach_max_depth_m[0][8] == 0.0 && dry.reach_flow_m3s[0][8] == 0.0);
        CHECK(body.evaluate_continuous_water(240.0, 224.0, ditch, dry, nullptr, ditch.ground_y - 0.6).second == -25.0);
        const auto storm = body.solve_water_moment(weather, 1);
        CHECK(storm.max_overbank_extra_m == 0.0 && storm.reach_overbank_extra_m.empty());
        const std::vector<HydraulicNodeOverride> dam{{0, 8, -1, 107.0, -1.0, 0.0}};
        const auto empty_dam = body.solve_water_moment(weather, 0, 27000.0, &dam);
        CHECK(empty_dam.max_overbank_extra_m == 0.0 && empty_dam.reach_max_depth_m[0][8] == 0.0 &&
              empty_dam.total_surface_water_m3 == dry.total_surface_water_m3);
        const auto flooded = body.solve_water_moment(weather, 1, 27000.0, &dam);
        IslandWaterCalendar calendar(body, weather);
        CHECK(calendar.solve(1, 27000., &dam).reach_stage_m == flooded.reach_stage_m);
        CHECK(calendar.solve(1, 27000.).reach_stage_m == storm.reach_stage_m);
        CHECK(flooded.max_overbank_extra_m > 100.0 && flooded.reach_wet_width_m[0][8] > 14.0);
        const auto floodplain = body.sample_surface(240.0, 270.0);
        CHECK(floodplain.reach_id == -1 && body.evaluate_continuous_water(240.0, 270.0, floodplain, storm).second <= 0.0);
        CHECK(body.evaluate_continuous_water(240.0, 270.0, floodplain, flooded).second > 1.0);
        const auto next_valley = body.sample_surface(240.0, 384.0);
        CHECK(next_valley.ground_y < 107.0 && body.evaluate_continuous_water(240.0, 384.0, next_valley, flooded).second <= 0.0);
        const std::vector<HydraulicNodeOverride> closed_gate{{0, 8, -1, 107.0, 0.0, 0.0}};
        const auto backed_up = body.solve_water_moment(weather, 1, 27000.0, &closed_gate);
        CHECK(backed_up.reach_flow_m3s[0][9] == 0.0 && backed_up.reach_stage_m[0][8] >= 107.0);
        CHECK(body.evaluate_continuous_water(236.0, 254.0, body.sample_surface(236.0, 254.0), backed_up).second > 1.0);
        CHECK(body.evaluate_continuous_water(244.0, 254.0, body.sample_surface(244.0, 254.0), backed_up).second <= 0.0);
        CHECK(body.evaluate_continuous_water(244.0, 224.0, body.sample_surface(244.0, 224.0), backed_up).second <= 0.0);

        auto winding = body;
        auto& upstream = winding.reaches[0].stations;
        upstream[2].x=260.0; upstream[2].z=272.0;
        upstream[3].x=284.0; upstream[3].z=272.0;
        winding.rebuild_spatial_index();
        CHECK(backed_up.reach_dam_influence[0][2] >= 0 &&
              winding.evaluate_continuous_water(272.0, 272.0, winding.sample_surface(272.0, 272.0), backed_up).second > 1.0);

        auto outlet = body;
        outlet.lakes.emplace_back();
        outlet.lakes[0].outlet_crest_s_m=160.0;
        outlet.reaches[0].from_lake=0;
        auto natural = storm;
        std::fill(natural.reach_stage_m[0].begin(), natural.reach_stage_m[0].end(), 103.0);
        std::fill(natural.reach_max_depth_m[0].begin(), natural.reach_max_depth_m[0].end(), 4.5);
        auto unrelated = natural;
        unrelated.reach_dam_influence.emplace_back(reach.stations.size(), -1);
        const auto approach = body.sample_surface(208.0, 224.0);
        CHECK(body.evaluate_continuous_water(208.0, 224.0, approach, natural).second > .1);
        CHECK(outlet.evaluate_continuous_water(208.0, 224.0, approach, unrelated) ==
              outlet.evaluate_continuous_water(208.0, 224.0, approach, natural));

        // 同水位时，动水权重只受相对鞍顶的沿程和横向位置控制。
        natural.lake_stage_m = {103.};
        natural.lake_volume_m3 = {100.};
        outlet.lakes[0].outlet_width_m = 10.;
        auto weight = [&](double along, double cross) {
            auto p = approach;
            p.reach_id = 0;
            p.reach_s_m = outlet.lakes[0].outlet_crest_s_m + along;
            p.reach_n_m = cross;
            double w = -1.;
            outlet.evaluate_continuous_water(208., 224., p, natural, nullptr,
                std::numeric_limits<double>::quiet_NaN(), false, nullptr, &w);
            return w;
        };
        CHECK(weight(-2., 0.) == 0. && weight(0., 0.) == 0. && weight(.001, 0.) < 1.e-7);
        CHECK(std::abs(weight(10., 0.) - .5) < 1.e-9 && weight(20., 5.) == 1.);
        CHECK(weight(10., 5.) < weight(10., 0.) && weight(10., 5.) == weight(10., -5.));

        // 人造直槽两肩低于湖面、高于河面。令整张粗格都在盆内，故意留下
        // 零损失的假连通路径。越槛后，地表没有河段标记的外侧也不许蓄湖水。
        auto apron = outlet;
        auto& control_lake = apron.lakes[0];
        control_lake.spill_m = 102.75;
        control_lake.level_curve_m.back() = 104.25;
        control_lake.out_reach = 0;
        control_lake.access.step = 512.;
        control_lake.access.rows = control_lake.access.cols = 2;
        control_lake.access.head.assign(4,102.75f);
        control_lake.access.spill_loss.assign(4,0.f);
        for (auto& bucket : apron.buckets) bucket.lake_ids = {0};
        auto drawdown = natural;
        std::fill(drawdown.reach_stage_m[0].begin(),drawdown.reach_stage_m[0].end(),100.);
        for (double n : {-12.,-5.,5.,12.}) {
            auto bank = apron.sample_surface(320.,224.+n);
            bank.ground_y = 101.;
            CHECK(apron.evaluate_continuous_water(320.,224.+n,bank,drawdown).second <= 0.);
            CHECK(apron.evaluate_continuous_water(320.,224.+n,bank,natural).second > 0.);
        }
        CHECK(apron.evaluate_continuous_water(320.,224.,apron.sample_surface(320.,224.),drawdown).second > 0.);

        auto bend = body;
        auto& u = bend.reaches[0].stations;
        u.resize(4);
        u[0].x=112.0; u[0].z=316.0; u[1].x=368.0; u[1].z=316.0;
        u[2].x=368.0; u[2].z=410.0; u[3].x=112.0; u[3].z=410.0;
        bend.rebuild_spatial_index();
        WaterMomentState flood;
        flood.reach_stage_m = {{106.,106.,106.,106.}};
        flood.reach_flow_m3s = {{1.,1.,1.,1.}};
        flood.reach_max_depth_m = {{7.5,7.5,7.5,7.5}};
        flood.reach_overbank_extra_m = {{70.,70.,70.,70.}};
        flood.max_overbank_extra_m = 70.;
        const auto lee_flood = bend.sample_surface(160.0, 344.0);
        CHECK(bend.evaluate_continuous_water(160.0, 344.0, lee_flood, flood).second > .5);

        // 两条弦在站点相交。对弯道内侧的偏置点，从错误一侧的弦出发也能跨段收敛。
        std::vector<RiverStation> curve(3);
        for (int j = -1; j <= 1; ++j) {
            auto& p = curve[j + 1];
            p.s_m = (j + 1) * std::hypot(8., 1.);
            p.x = 8. * j; p.z = j * j;
            p.tx = 1. / std::hypot(1., .25); p.tz = .25 * j * p.tx;
            if (!j) p.tx = 1.;
        }
        for (double x : {-0.001, 0.001}) {
            int sid = x > 0. ? 0 : 1;
            double t = 1. - sid, n = 0., d2 = 0.;
            auto p = project_river_curve(curve, x, 3., sid, t, n, d2);
            CHECK(sid == (x > 0. ? 1 : 0));
            CHECK(std::abs((p.x - x)*p.dx + (p.z - 3.)*p.dz) < 1.e-8);
            CHECK(std::abs(n - 3.) < 1.e-7 && std::abs(p.dz/p.dx) < .0001);
        }
        // 干滩在岸线上游，静水三角洲的原始候选深度故意沿程起伏。
        ContinuousReach inlet;
        const double bed[] = {112.0, 106.0, 105.2, 104.4, 104.5, 104.0, 103.2};
        const double raw_cut[] = {3.0, 4.0, 3.0, 8.5, 1.5, 7.0, 6.0};
        inlet.length_m = 48.0;
        for (int i = 0; i < 7; ++i) {
            RiverStation st;
            st.s_m = 8.0 * i;
            st.z_orig = bed[i]; st.z_thalweg = bed[i] - raw_cut[i]; st.z_rock_bed = st.z_thalweg - 0.4;
            st.d_max_m = st.d_bf_m = raw_cut[i];
            inlet.stations.push_back(st);
        }
        ContinuousLake delta_lake;
        delta_lake.floor_m = 103.2;
        delta_lake.spill_m = 105.0;
        delta_lake.level_curve_m[7] = 105.0;
        delta_lake.level_curve_m.back() = 106.5;
        auto confined = inlet;
        settle_lake_inlet(inlet, 105.0, delta_lake, -1, [](double,double){return 103.2;});
        settle_lake_inlet(confined, 105.0, delta_lake, -1, [](double,double){return 120.;});
        CHECK(inlet.stations.back().w_bf_m >= 2.*confined.stations.back().w_bf_m);
        CHECK(inlet.stations[2].z_thalweg < delta_lake.spill_m);
        for (size_t i = 1; i < inlet.stations.size(); ++i) {
            const auto& st = inlet.stations[i];
            CHECK(st.z_thalweg <= inlet.stations[i-1].z_thalweg && st.z_thalweg <= st.z_orig);
            CHECK(st.d_bf_m <= st.d_max_m && st.d_max_m <= st.z_orig - st.z_thalweg + 1.e-9);
            CHECK(st.q_bf_m3s == bankfull_capacity(st) && st.w_bf_m <= st.w_fp_m);
        }
        CHECK(inlet.stations.back().z_thalweg == bed[6]);
    }
    {
        using namespace island;
        // 整岛三维连续底子（方案 A）核心自检：正向河谷/三维分层/ZIB1 归档与分块共边连续性
        Group g;
        g.H = 36; g.W = 36; g.res_km = 0.1; g.x0 = 10.0; g.y0 = -20.0; g.axis = 0.35;
        g.inp.seed = 42; g.inp.node = 6068; g.inp.height_m = 1350.0; g.inp.lapse_c_per_km = 6.0;
        g.height = GridD(g.H, g.W, 0.0);
        g.island_id = Grid<int16_t>(g.H, g.W, -1);
        g.coast_dist = GridD(g.H, g.W, -150.0);
        g.strat_top = GridD(g.H, g.W, 1580.0);
        g.skel_top = GridD(g.H, g.W, 1120.0);
        g.loose0 = GridD(g.H, g.W, 0.45);
        IslandRec irec;
        irec.id = 0; irec.rim = 1200.0; irec.peak = 1620.0; irec.keel = 1130.0; irec.age = 0.36;
        irec.strat = {true, 0.0, 260.0, 600.0, 95.0, 65.0, 12.0, 120.0, 1.0};
        g.islands.push_back(irec);
        for (int r = 0; r < g.H; ++r) {
            for (int c = 0; c < g.W; ++c) {
                const double dx = (c - 17.5) * 100.0, dz = (r - 17.5) * 100.0;
                const double rad = std::hypot(dx, dz);
                const double cd = 1450.0 - rad;
                g.coast_dist(r, c) = cd;
                if (cd > 0.0) {
                    g.island_id(r, c) = 0;
                    const double valley = 45.0 * std::abs(dz) / 1450.0;
                    g.height(r, c) = 1210.0 + 280.0 * std::max(0.0, 1.0 - dx / 1500.0) * (cd / 1450.0) + valley;
                    g.strat_top(r, c) = g.height(r, c) + 90.0;
                }
            }
        }
        Group survey = g;
        survey.runoff = GridD(g.H, g.W, 680.0);
        survey.rain = GridD(g.H, g.W, 1450.0);
        Config cfg;
        const auto body = IslandBody3D::build_from_structural_group(g, survey, cfg, 0);
        CHECK(body.rows > 10 && body.cols > 10 && !body.reaches.empty());

        // 验证 ZIB1 无损压缩序列化、边界校验与恢复精度
        const auto zib = body.serialize_zib1();
        CHECK(zib.size() > 32 && zib.size() < 40000);
        auto bad_zib = zib;
        bad_zib.back() ^= 0x5Au;
        bool rejected = false;
        try { (void)IslandBody3D::deserialize_zib1(bad_zib.data(), bad_zib.size()); }
        catch (const std::invalid_argument&) { rejected = true; }
        CHECK(rejected);
        const auto restored = IslandBody3D::deserialize_zib1(zib.data(), zib.size());
        int mouths = 0;
        for (const auto& r : restored.reaches) {
            if (!r.exits_island()) continue;
            ++mouths;
            const auto& end = r.stations.back();
            CHECK(restored.sample_surface(end.x,end.z).coast_dist_m <= -std::max(24.,end.w_bf_m));
            bool crossed = false;
            for (size_t j = r.stations.size()-1; j > 0; --j) {
                const auto &a=r.stations[j-1], &b=r.stations[j];
                if (!restored.sample_surface(a.x,a.z).land) continue;
                CHECK(a.z_thalweg >= b.z_thalweg && a.z_rock_bed >= b.z_rock_bed);
                for (int k=0; k<=32; ++k) {
                    const auto p=river_curve(a,b,k/32.);
                    const auto h=restored.sample_surface(p.x,p.z);
                    CHECK(h.bottom_y >= -4000. && h.ground_y-h.bottom_y >= std::max(restored.cliff_m,28.));
                    CHECK(h.ground_y <= a.z_thalweg + .1);
                }
                crossed=true;
                break;
            }
            CHECK(crossed);
        }
        CHECK(mouths>0);
        // 取整后的 Hermite 弧内也须满足弯曲半径，不能只量相邻弦的夹角。
        for (const auto& r : restored.reaches) {
            for (size_t i = 1; i < r.stations.size(); ++i) {
                const auto& a = r.stations[i-1];
                const auto& b = r.stations[i];
                for (int j = 0; j <= 16; ++j) {
                    const double t = j / 16.;
                    const double width = a.w_bf_m + t * (b.w_bf_m - a.w_bf_m);
                    CHECK(2.2 * width * std::abs(river_curve(a,b,t).curvature()) <= 1.);
                }
            }
        }
        const double cx = body.x0_m + 0.5 * body.cols * body.spacing_m;
        const double cz = body.z0_m + 0.5 * body.rows * body.spacing_m;
        const auto s0 = body.sample_surface(cx, cz);
        const auto s1 = restored.sample_surface(cx, cz);
        CHECK(s0.land && s1.land && std::abs(s0.ground_y - s1.ground_y) < 0.02);

        // 验证三维地下层序（表层松土 → 沉积岩 → 基底岩 → 浮石骨架 → 岛底之外为空气）
        const auto gp_soil = restored.sample_geology_3d(cx, s1.ground_y - 0.02, cz);
        const auto gp_pumice = restored.sample_geology_3d(cx, s1.skel_top_y - 25.0, cz);
        const auto gp_out = restored.sample_geology_3d(cx, s1.bottom_y - 20.0, cz);
        CHECK(gp_soil.inside_island && (gp_soil.mat == SUB_REGOLITH || gp_soil.mat == SUB_ALLUVIUM || gp_soil.mat == SUB_LIMESTONE));
        CHECK(gp_pumice.inside_island && gp_pumice.mat == SUB_PUMICE);
        CHECK(!gp_out.inside_island && gp_out.mat == SUB_AIR);

        // 验证多日水情、256m 分块贴线三角网与相邻块边界一致性
        LocalWaterForcing wf;
        wf.rain_mm = {0.0, 12.0, 55.0, 0.0};
        wf.temp_c = {9.0, 10.0, 8.5, 11.0};
        wf.reference_temp_c = wf.temp_c;
        const auto wm = restored.solve_water_moment(wf, 2, 27000.0);
        {
            auto branch = restored;
            branch.subsurface_network = branch.alluvial_banks = true;
            branch.cavities.clear();
            auto& r = branch.reaches.front();
            r.into_cavity = r.from_cavity = 0;
            r.sink_station = 0;
            r.spring_station = int(r.stations.size())-1;
            for (auto& st : r.stations) st.q_mean_m3s=1.;
            r.is_ephemeral=false;
            r.from_lake=-1;
            SubsurfaceCavity c;
            c.open_inlet=c.open_outlet=true;
            c.flow_mean_m3s=.25;
            for (const auto& st : r.stations) c.nodes.push_back({st.x,st.z_thalweg,st.z,2.,2.,.1});
            c.branches.push_back({c.nodes.front(),c.nodes.back()});
            branch.cavities.push_back(c);
            const auto raw=branch.serialize_zib1();
            auto read=IslandBody3D::deserialize_zib1(raw.data(),raw.size());
            CHECK(read.subsurface_network && read.cavities[0].branches.size()==1);
            auto pages=read.serialize_zib1(true);
            {
                // Tiny in-memory ZWW fixture. The test adapter returns the uncompressed bytes.
                std::string fields;
                auto put=[&](auto x) {fields.append(reinterpret_cast<const char*>(&x),sizeof(x));};
                put(86400.); put(1200.); put(1000.); put(6.);
                for (int field=0; field<3; ++field) {
                    put(uint32_t(336));
                    for (int d=0; d<336; ++d)
                        put(field ? (d==0 ? -1. : 10.) : d==0 ? 12. : d==2 ? 90. : 0.);
                }
                const std::string sha(40,'a');
                std::string file="ZWW1";
                file.append(reinterpret_cast<const char*>(&read.node_id),8);
                file+=sha;
                const uint32_t length=uint32_t(fields.size());
                file.append(reinterpret_cast<const char*>(&length),4);
                file+=fields;
                HydroSource source({read.seed,read.node_id,read.island_id,sha,1,3600.},
                    {reinterpret_cast<const char*>(pages.data()),pages.size()},file,
                    [](const uint8_t* p,size_t n,size_t) {return std::vector<uint8_t>(p,p+n);});
                const auto encoded=HydroInput::build(source).encode();
                const auto input=HydroInput::decode({reinterpret_cast<const char*>(encoded.data()),encoded.size()},source);
                CHECK(input.encode()==encoded && !input.cells().empty());
                CHECK(input.initial().stores.snow_mm>0. && input.integrate(86400.,172800.).melt_mm==12.);
                CHECK(input.integrate(0.,259200.).rain_mm==102.);
                const auto full=input.integrate(0.,259200.);
                const auto last=input.moment(3,0.).stores;
                const auto first=input.moment(0,0.).stores;
                const double expected=(102.+first.fast_mm+first.slow_mm-last.fast_mm-last.slow_mm)*
                                      input.area().effective_m2*.001;
                CHECK(std::abs(expected-full.runoff_m3())<1e-8*expected);
                double partial=0.;
                for (double t=0.; t<259200.; t+=37.)
                    partial+=input.integrate(t,std::min(t+37.,259200.)).supply_m3();
                CHECK(std::abs(partial-full.supply_m3())<1e-10*partial);
                const auto budget=input.year_budget(0);
                CHECK(std::abs(full.rain_m3-budget.river_m3-budget.rim_m3-budget.unlinked_spill_m3-
                               budget.land_loss_m3-budget.lake_loss_m3-budget.lake_storage_change_m3-
                               budget.snow_change_m3-budget.groundwater_change_m3)<1e-8*full.rain_m3);
            }
            const auto fetch=[&](size_t start,size_t len) {
                CHECK(start<=pages.size() && len<=pages.size()-start);
                return std::vector<uint8_t>(pages.data()+start,pages.data()+start+len);
            };
            auto lazy=IslandBody3D::open_zib1(pages.size(),fetch);
            CHECK(lazy.page_stats().grid_reads==0 && lazy.page_stats().read_bytes<pages.size());
            const auto& pit=c.nodes.front();
            CHECK(lazy.sample_surface(pit.x,pit.z).ground_y==read.sample_surface(pit.x,pit.z).ground_y);
            const size_t used=lazy.page_stats().read_bytes;
            CHECK(lazy.page_stats().grid_reads>0);
            (void)lazy.sample_surface(pit.x,pit.z);
            CHECK(lazy.page_stats().read_bytes==used);
            CHECK(IslandBody3D::deserialize_zib1(pages.data(),pages.size()).serialize_zib1()==read.serialize_zib1());
            pages.back()^=1;
            auto damaged=IslandBody3D::open_zib1(pages.size(),fetch);
            bool rejected=false;
            try {
                if (!damaged.lakes.empty()) (void)damaged.spatial_lake(damaged.lakes.size()-1);
                else (void)damaged.sample_surface(damaged.x0_m+(damaged.cols-1)*damaged.spacing_m,
                                                  damaged.z0_m+(damaged.rows-1)*damaged.spacing_m);
            } catch (const std::invalid_argument&) { rejected=true; }
            CHECK(rejected);
            const auto flowing=read.solve_water_moment(wf,2,27000.);
            read.reaches.front().into_cavity=read.reaches.front().from_cavity=-1;
            const auto control=read.solve_water_moment(wf,2,27000.);
            const auto stream=read.stream_edges(flowing);
            CHECK(stream.size()==c.nodes.size() && stream.front()[1]==read.cavities[0].nodes.front().y);
            const auto& at=c.nodes.front();
            const auto local=read.sample_cross_section(at.x-4.,at.z,at.x+4.,at.z,17,17,&flowing,at.y-4.,at.y+4.);
            CHECK(local.y_min==at.y-4. && local.y_max==at.y+4.);
            CHECK(local.mat_grid[8*17+8]==read.sample_geology_3d(at.x,at.y,at.z,&flowing).mat);
            const double diverted=flowing.cavity_flow_m3s[0];
            CHECK(diverted>0.);
            for (int i=0; i<=r.spring_station; ++i) {
                const double delta=control.reach_flow_m3s[0][i]-flowing.reach_flow_m3s[0][i];
                CHECK(std::abs(delta-(i<r.spring_station ? diverted : 0.))<1.e-10);
            }
            r.spring_station=0;
            const auto bad=branch.serialize_zib1();
            bool invalid=false;
            try { (void)IslandBody3D::deserialize_zib1(bad.data(),bad.size()); }
            catch (const std::invalid_argument&) { invalid=true; }
            CHECK(invalid);
        }
        const auto chunk_a = restored.build_chunk_mesh(6, 6, &wm);
        const auto chunk_b = restored.build_chunk_mesh(7, 6, &wm);
        CHECK(!chunk_a.triangles.empty() && !chunk_b.triangles.empty());
        const double seam_x = restored.x0_m + 7.0 * IslandBody3D::CHUNK_SIZE_M;
        int matched_seam_pts = 0;
        for (size_t i = 0; i < chunk_a.rock_y.size(); ++i) {
            if (std::abs(chunk_a.xyz[i * 3] - seam_x) > 1e-6) continue;
            for (size_t j = 0; j < chunk_b.rock_y.size(); ++j) {
                if (std::abs(chunk_b.xyz[j * 3] - seam_x) < 1e-6 &&
                    std::abs(chunk_a.xyz[i * 3 + 2] - chunk_b.xyz[j * 3 + 2]) < 1e-6) {
                    CHECK(std::abs(chunk_a.xyz[i * 3 + 1] - chunk_b.xyz[j * 3 + 1]) < 1e-9);
                    CHECK(std::abs(chunk_a.signed_depth_m[i] - chunk_b.signed_depth_m[j]) < 1e-9);
                    ++matched_seam_pts;
                }
            }
        }
        CHECK(matched_seam_pts >= 4);

        Group basin = g;
        basin.H = 48; basin.W = 84;
        basin.height = GridD(basin.H, basin.W, 0.0);
        basin.island_id = Grid<int16_t>(basin.H, basin.W, -1);
        basin.coast_dist = GridD(basin.H, basin.W, 0.0);
        basin.strat_top = GridD(basin.H, basin.W, 0.0);
        basin.skel_top = GridD(basin.H, basin.W, 1120.0);
        basin.loose0 = GridD(basin.H, basin.W, 0.45);
        for (int r = 0; r < basin.H; ++r) {
            for (int c = 0; c < basin.W; ++c) {
                const double x = (c - 41.5) * 100.0, z = (r - 23.5) * 100.0;
                const double coast = 2000.0 - std::hypot(0.53 * x, z);
                basin.coast_dist(r, c) = coast;
                if (coast <= 0.0) continue;
                basin.island_id(r, c) = 0;
                const double bar = 110.0 * std::exp(-std::pow((x - 390.0) / 270.0, 2.0));
                const double headwater = 0.075 * std::max(0.0, -x - 220.0);
                basin.height(r, c) = 1190.0 + 0.030 * (3700.0 - x) + 0.00007 * z * z + bar + headwater;
                basin.strat_top(r, c) = basin.height(r, c) + 90.0;
            }
        }
        Group basin_survey = basin;
        basin_survey.runoff = GridD(basin.H, basin.W, 2800.0);
        basin_survey.rain = GridD(basin.H, basin.W, 4000.0);
        const auto through_lake = IslandBody3D::build_from_structural_group(basin, basin_survey, cfg, 0);
        const auto lake_archive = through_lake.serialize_zib1();
        const auto restored_lake = IslandBody3D::deserialize_zib1(lake_archive.data(), lake_archive.size());
        CHECK(restored_lake.lakes.size() == through_lake.lakes.size() && !restored_lake.lakes.empty());
        for (const auto& lake : restored_lake.lakes) {
            for (int j = -8; j <= 8; ++j) {
                const double x = lake.outlet_x + 2.*j, z = lake.outlet_z - 3.*j;
                const auto whole = restored_lake.sample_surface(x, z);
                const auto contact = restored_lake.sample_collision_surface(x, z);
                CHECK(whole.land == contact.land && whole.coast_dist_m == contact.coast_dist_m &&
                      whole.ground_y == contact.ground_y && whole.bottom_y == contact.bottom_y &&
                      whole.nx == contact.nx && whole.ny == contact.ny && whole.nz == contact.nz);
            }
        }
        const auto same_quantized_field = [](const auto& a, const auto& b) {
            return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](float before, float after) {
                constexpr double scale = ContinuousLake::access_archive_scale;
                return after == float(double(std::llround(double(before) * scale)) * (1.0 / scale));
            });
        };
        for (size_t i = 0; i < restored_lake.lakes.size(); ++i) {
            const auto& a = through_lake.lakes[i];
            const auto& b = restored_lake.lakes[i];
            CHECK(a.basin.exterior == b.basin.exterior && a.basin.step == b.basin.step);
            CHECK(same_quantized_field(a.access.head, b.access.head) && same_quantized_field(a.access.spill_loss, b.access.spill_loss) &&
                a.core_access_m == b.core_access_m);
        }
        for (const auto& lk : through_lake.lakes) {
            CHECK(lk.level_curve_m.front() == lk.floor_m && lk.level_curve_m[7] == lk.spill_m);
            CHECK(lk.level_curve_m.back() == lk.spill_m + 1.5);
            CHECK(lk.max_volume_m3 == std::max(100.0, lk.vol_curve_m3[7]));
        }
        int outlets = 0;
        for (const auto& r : through_lake.reaches) {
            if (r.from_lake >= 0) {
                ++outlets;
                const auto& lk = through_lake.lakes[r.from_lake];
                for (const auto& st : r.stations) {
                    if (st.s_m > lk.outlet_crest_s_m) break;
                    CHECK(st.z_thalweg <= st.z_orig + 1.e-6);
                    if (st.s_m == lk.outlet_crest_s_m)
                        CHECK(std::abs(st.z_thalweg - lk.spill_m) < .02);
                }
            }
        }
        CHECK(outlets > 0);

        // 验证整岛无缝三维底座（地表非规则贴线三角网 + 连续地貌过渡场 + 整岛五层实心地层 + 空岛底壳）与水系帧导出契约
        CHECK(gp_soil.ksat_m_day > 0.0 && gp_pumice.ksat_m_day > gp_soil.ksat_m_day);
        const auto whole = restored.build_whole_island_base(2, 512.0);
        CHECK(whole.vertex_count > 100 && whole.triangle_count > 150);
        CHECK(whole.vertex_blend_f32.size() == size_t(whole.vertex_count) * 4);
        CHECK(!whole.coast_edges.empty() && !whole.channel_edges.empty());
        CHECK(!whole.catchments.empty() && whole.vertex_catchment.size() == whole.vertex_count);
        CHECK(!whole.bottom_tris.empty());
        // 壁顶与地表共用位置和边序，底壳反向复用顶面拓扑，壁底直接引用底壳索引。
        CHECK(whole.bottom_tris.size()==whole.triangles.size()+6*whole.coast_edges.size());
        for (size_t j=0;j<whole.coast_edges.size();j+=2) {
            const size_t k=whole.triangles.size()+6*j;
            for (size_t side=0;side<2;++side) {
                const auto top=whole.coast_edges[j+side];
                const auto wall=whole.bottom_tris[k+1-side];
                for (int axis=0;axis<3;++axis)
                    CHECK(whole.rel_xyz_f32[3*top+axis]==whole.bottom_rel_xyz_f32[3*wall+axis]);
                CHECK(whole.bottom_tris[k+(side ? 11 : 8)]==top);
            }
        }
        CHECK(whole.strata_vertex_count > 20 && whole.strata_tri_count > 20 && whole.strata_rim_edge_count > 8);
        CHECK(whole.strata_y_f32.size() == size_t(whole.strata_vertex_count) * 6);
        for (uint32_t sv = 0; sv < whole.strata_vertex_count; ++sv) {
            for (int L = 0; L < 5; ++L) {
                CHECK(whole.strata_y_f32[size_t(sv) * 6 + L] + 1e-4f >= whole.strata_y_f32[size_t(sv) * 6 + L + 1]);
            }
        }
        double lf_area_sum = 0.0;
        for (double a : whole.landform_area_m2) lf_area_sum += a;
        CHECK(lf_area_sum > 4.0e6);
        // 一角湿与两角湿，门槛正好经过等深边及全平面。
        const WetTriangle one(1., -1., -1.), two(1., -1., 1.);
        CHECK(one.fraction_above(0.) == .25 && two.fraction_above(0.) == .75);
        CHECK(one.mean_positive_depth() == 1./12. && two.mean_positive_depth() == 5./12.);
        CHECK(WetTriangle(4., 2., 2.).fraction_above(3.) == .25);
        CHECK(WetTriangle(3., 3., 3.).fraction_above(3.) == 0.);
        CHECK(WetTriangle(3., 3., 4.).fraction_above(3.) == 1.);
        CHECK(WetTriangle(-2., -1., 0.).mean_positive_depth() == 0.);
        const auto wframe = restored.evaluate_water_view_frame(whole, wm, 55.0);
        CHECK(wframe.cell_count >= 1 && wframe.water_vertices > 0 && (wframe.water_vertices % 3) == 0);
        CHECK(wframe.surface_payload.size() == 12u * (size_t(wframe.water_vertices) + size_t(wframe.split_shores)));
        CHECK(wframe.cells_payload.size() == 28u * size_t(wframe.cell_count));

        // 验证动态水工节点预留接口（人工筑坝抬高水位 + 抽水器源汇注入，天然只读底子零修改）
        CHECK(!restored.reaches.empty());
        if (!restored.reaches.empty()) {
            const int test_rid = 0;
            const int test_sid = int(restored.reaches[test_rid].stations.size() / 2);
            const double base_stg = wm.reach_stage_m[test_rid][test_sid];
            const double base_q = wm.reach_flow_m3s[test_rid].back();
            std::vector<HydraulicNodeOverride> ovs = {
                {test_rid, test_sid, -1, base_stg + 4.5, -1.0, 2.5}
            };
            const auto wm_dam = restored.solve_water_moment(wf, 2, 27000.0, &ovs);
            CHECK(wm_dam.reach_stage_m[test_rid][test_sid] >= base_stg + 4.5);
            CHECK(wm_dam.reach_flow_m3s[test_rid].back() > base_q + 2.4);
        }

        // 验证 MC 式三维实心方块地质体素采样（非空固体方块数 > 0 且尺寸精确对齐）
        const auto vox = restored.sample_voxel_geology(cx, cz, 96.0, 4.0, 64, 2);
        CHECK(vox.nx == 24 && vox.nz == 24 && vox.ny >= 24);
        CHECK(vox.rg_vol.size() == size_t(vox.nx) * size_t(vox.ny) * size_t(vox.nz) * 2);
        uint64_t solid_vox = 0;
        for (size_t m = 1; m < SUB_MAT_COUNT; ++m) solid_vox += vox.mat_counts[m];
        CHECK(solid_vox > 500);
    }
    if (fails) {
        std::printf("%d 项失败\n", fails);
        return 1;
    }
    std::printf("core_selftest 全过\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "core_selftest: %s\n", e.what());
    return 1;
}
