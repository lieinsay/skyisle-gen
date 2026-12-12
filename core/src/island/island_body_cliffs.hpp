#pragma once
#include "skyisle/island/island_body_3d.hpp"
#include <map>
#include <set>

namespace skyisle::island {

// 以宏观裸岩候选为起点，沿坡度和薄土的交集追踪边界。交点只按格边编号一次，
// 走到地貌带结束或闭合才停止。以崖内、崖外的高差区分崖顶和崖脚。
template<class Seeds,class Sample>
std::vector<HardBreakline> trace_cliff_bands(const Seeds &seeds,const Sample &sample) {
    using Cell=std::pair<int,int>;
    using Point=std::array<double,3>;
    constexpr double step=12.;
    struct Grade {double height,value;};
    struct Cross {Point p;double outside;};
    std::map<Cell,Grade> grid;
    std::vector<Cross> nodes;
    std::map<std::pair<Cell,Cell>,int> ids;
    std::set<Cell> seen;
    std::vector<Cell> todo;
    auto enqueue=[&](int i,int j) {
        if (seen.emplace(i,j).second) todo.emplace_back(i,j);
    };
    for (const auto &s:seeds) {
        const int i=int(std::floor(s.x/step)),j=int(std::floor(s.z/step));
        for (int y=j-2;y<=j+2;++y) for (int x=i-2;x<=i+2;++x) enqueue(x,y);
    }
    auto grade=[&](Cell key) {
        const auto entry=grid.try_emplace(key);
        if (entry.second) {
            const auto p=sample(key.first*step,key.second*step);
            const double g=std::hypot(p.nx,p.nz)/std::max(1.e-9,p.ny);
            entry.first->second={p.ground_y,std::min({g/.58-1.,1.-p.soil_m/.095,p.coast_dist_m/step-1.})};
        }
        return entry.first->second;
    };
    std::map<int,std::set<int>> graph;
    auto join=[&](int a,int b) {graph[a].insert(b);graph[b].insert(a);};
    for (size_t n=0;n<todo.size();++n) {
        const auto [i,j]=todo[n];
        const Cell q[]={{i,j},{i+1,j},{i+1,j+1},{i,j+1}};
        const Grade g[]={grade(q[0]),grade(q[1]),grade(q[2]),grade(q[3])};
        int cross[4],count=0;
        double mid=0.;
        for (int k=0;k<4;++k) {
            const int l=(k+1)%4;
            mid+=g[k].value;
            if ((g[k].value>0.)==(g[l].value>0.)) continue;
            const auto entry=ids.emplace(std::minmax(q[k],q[l]),int(nodes.size()));
            if (entry.second) {
                const double t=g[k].value/(g[k].value-g[l].value);
                const double x=(q[k].first+t*(q[l].first-q[k].first))*step;
                const double z=(q[k].second+t*(q[l].second-q[k].second))*step;
                nodes.push_back({{x,sample(x,z).ground_y,z},g[k].value>0. ? g[l].height-g[k].height : g[k].height-g[l].height});
            }
            cross[count++]=entry.first->second;
        }
        if (!count && g[0].value<=0.) continue;
        enqueue(i-1,j);enqueue(i+1,j);enqueue(i,j-1);enqueue(i,j+1);
        if (count==2) join(cross[0],cross[1]);
        if (count==4) {
            const int offset=(mid>0.)==(g[0].value>0.) ? 0 : 1;
            join(cross[offset],cross[1+offset]);join(cross[2+offset],cross[(3+offset)%4]);
        }
    }
    std::vector<HardBreakline> lines;
    for (auto &[start,links]:graph) {
        if (links.empty()) continue;
        int u=start;
        bool first=true;
        while (!graph[u].empty()) {
            const int v=*graph[u].begin();
            graph[u].erase(v);graph[v].erase(u);
            const uint8_t kind=nodes[u].outside+nodes[v].outside>0. ? 0 : 1;
            if (first || lines.back().kind!=kind) {
                lines.push_back({kind,{nodes[u].p}});
                first=false;
            }
            lines.back().pts.push_back(nodes[v].p);
            u=v;
        }
    }
    return lines;
}
} // namespace skyisle::island
