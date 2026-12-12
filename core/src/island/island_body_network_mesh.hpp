#pragma once

#include "skyisle/island/island_body_3d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace skyisle::island::underground {

// 参考水带和换日后的水带共享同一组洞底、流量水深关系与返泉水头。
inline std::array<double,6> stream_edge(const SubsurfaceCavity& cv, size_t i, double ratio) {
    const auto& line=cv.nodes;
    const auto& n=line[i];
    const bool mouth=i==0 || i+1==line.size();
    const auto& a=mouth ? line.front() : line[i-1];
    const auto& b=mouth ? line.back() : line[i+1];
    const double angle=std::atan2(b.z-a.z,b.x-a.x);
    const double floor=n.y-.72*n.ry_m;
    const double depth=std::clamp(std::max(n.water_depth_m*ratio,line.back().y-floor),0.,.72*n.ry_m);
    const double y=mouth ? n.y : floor+depth;
    const double half=n.rx_m*std::min(.8,std::sqrt(depth/(.72*n.ry_m)));
    const double x=half*std::sin(angle), z=half*std::cos(angle);
    return {n.x+x,y,n.z-z,n.x-x,y,n.z+z};
}

// 支洞共用汇合点。每个断面沿真实三维切线平行推进，竖井端环落在实床，矿脉沿倾向展开。
template<class AddVertex>
void draw_network(const IslandBody3D& body, const SubsurfaceCavity& cv, WholeIslandBase3D& base,
                  AddVertex vertex, SubsurfaceCavitySummary& info) {
    constexpr int sides=20;
    constexpr double tau=6.283185307179586;
    const auto wall=uint32_t(cv.id)|(uint32_t(cv.kind)<<16);
    const bool ore=cv.kind==1;
    const double dip=cv.dip_deg*tau/360.;
    info.branch_count=int(cv.branches.size());
    if (cv.kind==0 && !cv.branches.empty()) {
        const auto& hall=cv.branches.front().front();
        info.center={hall.x,hall.y,hall.z};
    }
    info.max_span_m=0.;
    info.min_y=1.e18;
    info.max_y=-1.e18;
    auto& tris=base.cavity_tris;
    cv.each_path([&](const auto& line) {
        const bool trunk=&line==&cv.nodes;
        const bool open=trunk && cv.kind==0;
        std::array<uint32_t,sides> prev{}, ring{};
        uint32_t last_water=0;
        for (size_t i=0; i<line.size(); ++i) {
            const auto& n=line[i];
            const auto& a=line[i ? i-1 : 0];
            const auto& b=line[std::min(i+1,line.size()-1)];
            if (!trunk && i) info.length_m+=std::hypot(n.x-a.x,n.y-a.y,n.z-a.z);
            const bool mouth=open && (i==0 || i+1==line.size());
            const double angle = mouth ?
                std::atan2(line.back().z-line.front().z,line.back().x-line.front().x) : std::atan2(b.z-a.z,b.x-a.x);
            const double dx=std::cos(angle),dz=std::sin(angle);
            const double pitch=std::atan2(b.y-a.y,std::hypot(b.x-a.x,b.z-a.z));
            const double cp=std::cos(pitch), sp=std::sin(pitch);
            double low=1.e18, high=-1.e18;
            info.max_span_m=std::max(info.max_span_m,2.*n.rx_m);
            for (int j=0; j<sides; ++j) {
                const double phi=tau*j/sides, u=std::cos(phi),v=std::sin(phi);
                const double wave=(n.x+.33*n.z+n.y*.27)/(cv.kind==2 ? 37. : 12.);
                const double rib=mouth||ore ? 1. : 1.+.08*std::sin(3.*phi+wave)+.04*std::sin(7.*phi-wave*.6);
                const double half_y=mouth ? n.rx_m : (ore ? n.ry_m : rib*n.ry_m*(v<0. ? .72 : 1.));
                const double lateral=ore ? (n.rx_m*u-half_y*v*std::cos(dip))/std::sin(dip) : n.rx_m*rib*u;
                const double along=ore ? 0. : -sp*half_y*v;
                const double x=n.x-dz*lateral+dx*along, z=n.z+dx*lateral+dz*along;
                double y=n.y+half_y*v*(ore ? 1. : cp);
                const auto rock=body.sample_surface(x,z);
                // 核对真实偏移后的柱，不能拿中心柱当作整圈的包络。
                if (!rock.land) throw std::runtime_error("地下通路越过侧壁");
                if (mouth) y=rock.ground_y;
                else {
                    const double lo=cv.kind==2 ? rock.bottom_y+8. : rock.skel_top_y+4.;
                    const double hi=cv.kind==2 ? rock.skel_top_y-8. : rock.rock_y-3.;
                    if (!(lo<hi)) throw std::runtime_error("地下实体围岩厚度不足");
                    y=std::clamp(y,lo,hi);
                }
                low=std::min(low,y); high=std::max(high,y);
                const double across=ore ? u*std::sin(dip) : u;
                const double forward=ore ? 0. : -sp*v;
                ring[j]=vertex(x,y,z,-dz*across+dx*forward,ore ? u*std::cos(dip)+v*n.rx_m/n.ry_m : cp*v,
                               dx*across+dz*forward,wall);
            }
            info.min_y=std::min(info.min_y,low);
            info.max_y=std::max(info.max_y,high);
            info.vertical_extent_m=std::max(info.vertical_extent_m,high-low);
            if (i) for (int j=0; j<sides; ++j) {
                const int k=(j+1)%sides;
                tris.insert(tris.end(),{prev[j],ring[j],ring[k],prev[j],ring[k],prev[k]});
            }
            if (!open && (i+1==line.size() || (i==0 && trunk))) {
                const double sign=i ? 1. : -1.;
                const auto c=vertex(n.x,n.y,n.z,sign*dx,0.,sign*dz,wall);
                for (int j=0; j<sides; ++j) {
                    const int k=(j+1)%sides;
                    tris.insert(tris.end(),{c,ring[i ? k : j],ring[i ? j : k]});
                }
            }
            prev=ring;
            if (!open) continue;
            // 平底暗河沿洞底铺设。竖井处转成跌水帘，返泉口受下游水头顶托。
            const auto edge=stream_edge(cv,i,1.);
            const auto first=vertex(edge[0],edge[1],edge[2],0.,1.,0.,wall|(1u<<20));
            vertex(edge[3],edge[4],edge[5],0.,1.,0.,wall|(1u<<20));
            if (i) tris.insert(tris.end(),{last_water,first,first+1,last_water,first+1,last_water+1});
            last_water=first;
        }
    });
}

} // namespace skyisle::island::underground
