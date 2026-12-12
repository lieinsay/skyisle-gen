#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "skyisle/island/island_body_3d.hpp"
#include "skyisle/rng.hpp"

namespace skyisle::island::underground {

constexpr double rad = 3.14159265358979323846 / 180.;
using Path = std::vector<SubsurfaceNode>;

inline void validate(const IslandBody3D& body) {
    std::vector<int> owners(body.cavities.size(),0);
    for (const auto& r : body.reaches) {
        if (r.into_cavity == -1 && r.from_cavity == -1 && r.sink_station == -1 && r.spring_station == -1) continue;
        if (r.into_cavity != r.from_cavity || size_t(r.into_cavity) >= owners.size() ||
            r.sink_station < 0 || r.sink_station >= r.spring_station || size_t(r.spring_station) >= r.stations.size())
            throw std::invalid_argument("ZIB1 暗河两端或断面索引无效");
        const auto& cv = body.cavities[r.into_cavity];
        auto matches = [](const SubsurfaceNode& n, const RiverStation& s) {
            return std::hypot(n.x-s.x,n.z-s.z) < .02;
        };
        if (++owners[r.into_cavity] != 1 || cv.kind != 0 || !cv.open_inlet || !cv.open_outlet ||
            !matches(cv.nodes.front(),r.stations[r.sink_station]) || !matches(cv.nodes.back(),r.stations[r.spring_station]) ||
            !(cv.flow_mean_m3s > 0. && cv.flow_mean_m3s < r.stations[r.sink_station].q_mean_m3s))
            throw std::invalid_argument("ZIB1 暗河与地表河段的连通关系无效");
    }
    for (size_t i=0; i<body.cavities.size(); ++i) {
        const auto& cv = body.cavities[i];
        if (cv.id != int(i) || cv.kind > 2 || !std::isfinite(cv.dip_deg+cv.strike_deg+cv.flow_mean_m3s) ||
            (cv.kind==0) != (owners[i]==1))
            throw std::invalid_argument("ZIB1 地下实体编号、类型或水账归属无效");
    }
}

// 未实测地下传导率。以同坡两条并联通道的有效入流宽度分配来水，
// 开口受节理与河宽共同约束，落水口不拦截整条河。盲支洞不单独记流量。
inline bool conduit(IslandBody3D& b, ContinuousReach& r, int a, int z) {
    const auto& from = r.stations[a];
    const auto& to = r.stations[z];
    const double dx = to.x-from.x, dz = to.z-from.z, len = std::hypot(dx,dz);
    if (len < 380. || len > 2100. || from.q_mean_m3s < .01) return false;
    const auto start = b.sample_surface(from.x,from.z), end = b.sample_surface(to.x,to.z);
    const double drop = start.ground_y-end.ground_y;
    if (drop < 22. || start.lake_id>=0 || end.lake_id>=0 || start.bedrock_lith!=LI_LIME) return false;
    const auto& s = b.strat;
    const double bed = s.bed_lime*s.scale, period = (s.bed_lime+s.bed_marl)*s.scale;
    if (bed <= 0.) return false;
    const double radius = std::clamp(.18*bed,2.5,6.);
    const double throat = std::min(radius, .25*from.w_bf_m);
    const double q = from.q_mean_m3s*(2.*throat)/(2.*throat+from.w_bf_m);
    // 当作宽浅、粗糙的洞底河槽，用均匀流关系估计参考水深，实际分流逐时求。
    const double water = std::pow(.045*q/(radius*std::sqrt(drop/len)),.6);
    SubsurfaceCavity cv;
    cv.id = int(b.cavities.size());
    cv.open_inlet = cv.open_outlet = true;
    cv.flow_mean_m3s = q;
    cv.strike_deg = std::atan2(dz,dx)/rad;
    auto portal = [&](const RiverStation& st, double y, bool sink) {
        const double h = std::min(radius,st.d_bf_m+radius*(sink?.65:.30));
        cv.nodes.push_back({st.x,y-h,st.z,radius,h,water});
    };
    portal(from,start.ground_y,true);
    const int steps = int(std::ceil(len/18.));
    const double axis = b.plate_axis_rad, nx = -dz/len, nz = dx/len;
    const double alignment = std::cos(axis-std::atan2(dz,dx));
    int chamber = 0;
    double broadest = 0.;
    for (int i=0; i<=steps; ++i) {
        const double t = double(i)/steps;
        const double bias = std::sin(t*180.*rad)*std::min(.07*len,period)*alignment;
        const double x = from.x+t*dx+nx*bias;
        const double w = from.z+t*dz+nz*bias;
        const auto col = b.sample_surface(x,w);
        const double base = std::max(col.skel_top_y,col.strat_top_y-s.t_sed*s.scale);
        const double roof = col.rock_y-2.*radius;
        if (col.coast_dist_m < 4.*radius || roof-base < 2.*radius) return false;
        // 水头顺两端高差下降。开口下方先沿裂缝陡降，选与水力线最接近的灰岩层中面。
        const double grade = start.ground_y-drop*t-3.*radius;
        const double first = col.strat_top_y-(s.t_cap-s.bed_phase)*s.scale-.5*bed;
        double y = first+period*std::round((grade-first)/period);
        if (grade>col.strat_top_y-s.t_cap*s.scale) y=grade;
        // 层间竖井不能越过上游供水水头，出泉端允许受压上涌。
        if (base+radius>grade+radius) return false;
        y=std::clamp(std::min(y,grade+radius),base+radius,roof-radius);
        // 层面错动处溶蚀扩大，洞跨同时受顶、底板剩余厚度约束。
        const double jump = std::abs(y-cv.nodes.back().y);
        const double joint = std::min(1.,jump/bed+.25*std::abs(y-grade)/period)*std::sin(t*180.*rad);
        const double h = std::min({radius*(.72+joint),roof-y,y-base});
        const double width = std::min(radius*(1.+1.8*joint),h*1.85);
        if (width>broadest) { broadest=width; chamber=int(cv.nodes.size()); }
        cv.nodes.push_back({x,y,w,width,h,water});
    }
    portal(to,end.ground_y,false);
    // 交汇点的两向溶蚀和顶板失稳使洞厅扩展。保留实床与沉积层下界的安全距离。
    for (int i=std::max(2,chamber-2); i<=std::min(steps-1,chamber+2); ++i) {
        auto& n=cv.nodes[i];
        const auto col=b.sample_surface(n.x,n.z);
        const double base=std::max(col.skel_top_y,col.strat_top_y-s.t_sed*s.scale);
        const double spread=std::exp(-.62*(i-chamber)*(i-chamber));
        n.ry_m=std::min({n.ry_m+radius*spread,col.rock_y-n.y-radius,n.y-base});
        n.rx_m=std::min(n.rx_m+radius*spread,1.9*n.ry_m);
    }
    const auto junction = cv.nodes[chamber];
    const double junction_top = b.sample_surface(junction.x,junction.z).strat_top_y;
    Path arm{junction};
    for (int i=1; i<=7; ++i) {
        const double d = radius*2.*i;
        const double x = junction.x+nx*d+.15*dx/len*d;
        const double w = junction.z+nz*d+.15*dz/len*d;
        const auto col = b.sample_surface(x,w);
        const double y = junction.y + col.strat_top_y-junction_top;
        if (y+2.*radius>col.rock_y || y-radius<std::max(col.skel_top_y,col.strat_top_y-s.t_sed*s.scale)) break;
        const double h = radius*(1.-.12*i);
        arm.push_back({x,y,w,h,.8*h,0.});
    }
    if (arm.size()>=3) cv.branches.push_back(std::move(arm));
    r.into_cavity = r.from_cavity = cv.id;
    r.sink_station=a;
    r.spring_station=z;
    b.cavities.push_back(std::move(cv));
    return true;
}

// 岩脉沿板块主轴附近的共轭裂隙带生长，局部构造顶面的横坡改变走向与开度。
// 先把脉体限制在侵蚀后的辉长岩层内，再为倾斜及尖灭留出围岩。
inline void vein(IslandBody3D& b, Rng& rng, double x, double z) {
    const auto center = b.sample_surface(x,z);
    if (center.coast_dist_m < 600.) return;
    SubsurfaceCavity cv;
    cv.id=int(b.cavities.size());
    cv.kind=1;
    const double strike=b.plate_axis_rad+rng.uniform(-.28,.28);
    cv.strike_deg=strike/rad;
    cv.dip_deg=rng.uniform(64.,76.);
    const double reach=std::min(rng.uniform(450.,950.),.68*center.coast_dist_m);
    const int count=int(std::ceil(reach/25.));
    const double aperture=rng.uniform(4.5,8.5);
    const double skew=rng.uniform(-.18,.18);
    auto grow = [&](Path& path,double angle,double len,int steps,bool fork) {
        const double tx=std::cos(angle),tz=std::sin(angle);
        double bend=0.;
        for (int i=1; i<=steps; ++i) {
            const double t=double(i)/steps, d=len*t;
            const double px=x+tx*d-tz*bend, pz=z+tz*d+tx*bend;
            const auto col=b.sample_surface(px,pz);
            const double lo=std::max(col.skel_top_y,col.strat_top_y-(b.strat.t_sed+b.strat.t_gab)*b.strat.scale);
            const double hi=std::min(col.rock_y,col.strat_top_y-b.strat.t_sed*b.strat.scale);
            if (hi-lo<40. || col.coast_dist_m<180.) break;
            const double cross=(b.sample_surface(px-tz*20.,pz+tx*20.).strat_top_y-
                                b.sample_surface(px+tz*20.,pz-tx*20.).strat_top_y)/40.;
            // 薄上覆岩处卸荷，张裂隙向覆岩较小的一侧偏转。
            const double unloading=(b.sample_surface(px-tz*40.,pz+tx*40.).rock_y-
                                    b.sample_surface(px+tz*40.,pz-tx*40.).rock_y)/80.;
            bend += (len/steps)*std::clamp(1.5*cross-.75*unloading+skew*(1.-2.*t),-.40,.40);
            const double taper=std::sqrt(1.-.999*t*t)*(fork?.56:1.);
            const double dilation=std::clamp(1.+std::abs(cross)-.75*unloading,.45,1.50);
            path.push_back({px,lo+(hi-lo)*(.5+.08*(dilation-1.)),pz,aperture*taper*dilation,
                            .33*(hi-lo)*taper*std::sqrt(dilation),0.});
        }
    };
    const double lo=std::max(center.skel_top_y,center.strat_top_y-(b.strat.t_sed+b.strat.t_gab)*b.strat.scale);
    const double hi=std::min(center.rock_y,center.strat_top_y-b.strat.t_sed*b.strat.scale);
    if (hi-lo<40.) return;
    const SubsurfaceNode joint{x,.5*(hi+lo),z,aperture,.33*(hi-lo),0.};
    grow(cv.nodes,strike+180.*rad,reach,count,false);
    std::reverse(cv.nodes.begin(),cv.nodes.end());
    cv.nodes.push_back(joint);
    grow(cv.nodes,strike,reach,count,false);
    if (cv.nodes.size()<5) return;
    Path fork{joint};
    grow(fork,strike+rng.uniform(.35,.75),reach*.56,count/2,true);
    if (fork.size()>2) cv.branches.push_back(std::move(fork));
    b.cavities.push_back(std::move(cv));
}

// 以气室极大截面和颈部极小截面为节点。两者之间的半径一阶连续，
// 盲端向末室外收束。把过渡点写入源路径，让剖面、点查和三维网格使用同一条曲线。
inline void round_vesicles(Path& path,bool trunk) {
    Path out;
    auto cap=[&](const SubsurfaceNode& n,const SubsurfaceNode& next,int k) {
        const double phase=k*rad*14.;
        const double t=.6*n.rx_m*std::sin(phase)/std::hypot(n.x-next.x,n.y-next.y,n.z-next.z);
        out.push_back({n.x+t*(n.x-next.x),n.y+t*(n.y-next.y),n.z+t*(n.z-next.z),
                       n.rx_m*std::cos(phase),n.ry_m*std::cos(phase),0.});
    };
    if (trunk) for (int k=6; k>=1; --k) cap(path.front(),path[1],k);
    for (size_t i=1; i<path.size(); ++i) {
        const auto& a=path[i-1];
        const auto& z=path[i];
        const auto& prev=path[i>=2 ? i-2 : 0];
        const auto& next=path[std::min(i+1,path.size()-1)];
        for (int k=0; k<6; ++k) {
            const double t=double(k)/6., w=t*t*(3.-2.*t);
            auto cubic=[&](double SubsurfaceNode::*f) {
                return (1.-w)*(a.*f)+w*(z.*f)+.5*t*(1.-t)*((1.-t)*(z.*f-prev.*f)-t*(next.*f-a.*f));
            };
            out.push_back({cubic(&SubsurfaceNode::x),cubic(&SubsurfaceNode::y),cubic(&SubsurfaceNode::z),
                           a.rx_m+w*(z.rx_m-a.rx_m),a.ry_m+w*(z.ry_m-a.ry_m),0.});
        }
    }
    out.push_back(path.back());
    for (int k=1;k<=6;++k) cap(path.back(),path[path.size()-2],k);
    path=std::move(out);
}

inline void vesicles(IslandBody3D& b, Rng& rng, double x, double z) {
    const auto center=b.sample_surface(x,z);
    const double thickness=center.skel_top_y-center.bottom_y;
    if (center.coast_dist_m<800. || thickness<140.) return;
    SubsurfaceCavity cv;
    cv.id=int(b.cavities.size());
    cv.kind=2;
    const double axis=b.plate_axis_rad+rng.uniform(-1.1,1.1);
    cv.strike_deg=axis/rad;
    // 气泡集中在骨架内核，体量随可用厚度增加；薄壁颈部连接局部膨大的气室。
    const double unit=std::min(.085*thickness,std::sqrt(1.4*thickness));
    const double height=rng.uniform(.35,.64);
    const int chambers=std::clamp(int(thickness/(6.*unit)),2,9);
    auto append = [&](Path& path, double px, double pz, double fraction, double size) {
        const auto col=b.sample_surface(px,pz);
        const double h=col.skel_top_y-col.bottom_y;
        if (h<6.*unit || col.coast_dist_m<4.*unit) return false;
        const double radius = std::min(unit*size,.10*h);
        path.push_back({px,col.bottom_y+fraction*h,pz,radius,radius*rng.uniform(.55,.93),0.});
        return true;
    };
    double d=-unit*.7*(chambers-1);
    for (int i=0; i<2*chambers-1; ++i) {
        const double drift=unit*std::sin(d/(unit*2.))*.68;
        if (!append(cv.nodes,x+d*std::cos(axis)-drift*std::sin(axis),z+d*std::sin(axis)+drift*std::cos(axis),
                    height+.02*std::sin(d/unit),i%2 ? rng.uniform(.18,.44) : rng.uniform(.68,1.25))) break;
        d+=unit*rng.uniform(.5,.95);
    }
    if (cv.nodes.size()<3) return;
    for (int i=2; i+2<int(cv.nodes.size()); i+=6) {
        const auto n=cv.nodes[i];
        Path side{n};
        const double heading=axis+rng.uniform(.85,1.9)*(i%4 ? 1.:-1.);
        for (int j=1; j<=4; ++j) {
            const double f=unit*.68*j;
            if (!append(side,n.x+f*std::cos(heading),n.z+f*std::sin(heading),height+j*.018,j%2?.28:.78)) break;
        }
        if (side.size()>2) cv.branches.push_back(std::move(side));
    }
    round_vesicles(cv.nodes,true);
    for (auto& branch : cv.branches) round_vesicles(branch,false);
    b.cavities.push_back(std::move(cv));
}

inline void build(IslandBody3D& b, Rng& rng, double west, double east, double north, double south) {
    for (auto& r : b.reaches) {
        if (r.is_main_stem || r.is_ephemeral || r.length_m<420.) continue;
        const int n=int(r.stations.size());
        for (int a=n/6; a<n*2/3 && r.into_cavity<0; a+=std::max(1,n/20)) {
            if (r.stations[a].lith!=LI_LIME) continue;
            for (int z=n-4; z>a && r.into_cavity<0; z-=std::max(1,n/24)) {
                if (r.stations[a].z_thalweg-r.stations[z].z_thalweg<22.) break;
                if (r.stations[z].lith==LI_LIME) conduit(b,r,a,z);
            }
        }
    }
    // 沿用旧样板的构造带和浮力核候选采样范围，逐柱检查容纳空间。
    for (int i=0; i<5; ++i) {
        const double x=west+(.22+.14*i)*(east-west)+rng.uniform(-450.,450.);
        vein(b,rng,x,north+rng.uniform(.25,.75)*(south-north));
    }
    for (int i=0; i<8; ++i) {
        const double x=west+rng.uniform(.18,.82)*(east-west);
        vesicles(b,rng,x,north+rng.uniform(.18,.82)*(south-north));
    }
    validate(b);
}

} // namespace skyisle::island::underground
