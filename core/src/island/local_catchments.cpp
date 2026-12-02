#include "skyisle/island/local_watershed.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace skyisle::island {

LocalCatchments delineate_local_catchments(const LocalMesh& mesh,const LocalRoute& routes) {
    if (routes.receiver.size()!=mesh.nodes.size() || routes.order.size()!=mesh.nodes.size())
        throw std::invalid_argument("流域划分缺少同一床面的接收边");
    LocalCatchments survey;
    auto& ids=survey.vertex_id;
    ids.resize(mesh.nodes.size(),-1);
    std::vector<double> area(ids.size());
    // 接收点按溢流面从低到高排列。双接收边模式取当地份额较大的主边作地表分区。
    for (int v:routes.order) {
        const int next=routes.receiver[v];
        const int outlet=next<0 ? v : ids.at(next);
        if (outlet<0 || !mesh.nodes[outlet].boundary) throw std::invalid_argument("流域的主接收边未到达岛缘出口");
        ids[v]=outlet;
        area[outlet]+=mesh.nodes[v].area;
    }
    for (size_t i=0;i<area.size();++i)
        if (area[i]>0) survey.regions.push_back({int(i),area[i],0.});
    std::sort(survey.regions.begin(),survey.regions.end(),[](const auto& a,const auto& b) {
        return a.area_m2!=b.area_m2 ? a.area_m2>b.area_m2 : a.outlet<b.outlet;
    });
    std::vector<int> number(ids.size());
    for (size_t i=0;i<survey.regions.size();++i) number[survey.regions[i].outlet]=int(i+1);
    for (int& id:ids) id=number.at(id);
    return survey;
}

namespace {
// 面积已按降序排列。在不同面积之间选择使两组组内离差平方和最小的切分。
// 无可区分的面积级时保留同一档，绝不按名额拆开相等的值。
size_t upper_area_band(const std::vector<LocalCatchment*>& ranked) {
    struct Spread {
        size_t n=0;
        double mean=0,m2=0;
        double add(double x) {
            const double delta=x-mean;
            mean+=delta/double(++n);
            m2+=delta*(x-mean);
            return m2;
        }
    };
    const size_t n=ranked.size();
    std::vector<double> suffix(n+1);
    Spread lower,upper;
    for (size_t i=n;i>0;--i) suffix[i-1]=lower.add(ranked[i-1]->area_m2);
    double best=std::numeric_limits<double>::infinity();
    size_t cut=n;
    for (size_t i=1;i<n;++i) {
        const double loss=upper.add(ranked[i-1]->area_m2)+suffix[i];
        if (ranked[i-1]->area_m2>ranked[i]->area_m2 && loss<best) {best=loss;cut=i;}
    }
    return cut;
}

// 线性三角面截取正水深的水平面积份额。岸线恰好经过角点或整条边时也适用。
double wet_fraction(std::array<double,3> d) {
    std::sort(d.begin(),d.end());
    const double a=d[0], b=d[1], c=d[2];
    if (c<=0) return 0;
    if (a>=0) return 1;
    if (b<=0) return (c/(c-a))*(c/(c-b));
    const double first=b/(b-a);
    return first+(1.-first)*(c/(c-a));
}
}

void rank_catchment_channels(const LocalMesh& mesh,const LocalRoute& routes,const std::vector<double>& contributing_m2,
        double min_m2,LocalCatchments& survey,const std::vector<uint8_t>* surveyed_edges) {
    struct Branch {
        int max_order=0,heads=0;
        bool tied=false;
        double length=0;
        int order() const { return max_order==0 ? 1 : max_order+int(tied); }
    };
    std::vector<Branch> branches(mesh.nodes.size());
    std::vector<bool> has_channel(survey.regions.size());
    // 只沿主接收边累计可连续追到出口的调查河路；分出又汇回的水股不能重复升阶。
    for (auto it=routes.order.rbegin();it!=routes.order.rend();++it) {
        const int v=*it,next=routes.receiver[v],index=survey.vertex_id[v]-1;
        const auto& branch=branches[v];
        auto& r=survey.regions[index];
        if (surveyed_edges) r.longest_channel_m=std::max(r.longest_channel_m,branch.length);
        if (next<0) {
            r.stream_order=branch.heads ? branch.order() : 0;
            r.headwaters=branch.heads;
            if (!surveyed_edges) r.longest_channel_m=branch.length;
            continue;
        }
        const bool surveyed=surveyed_edges ? (*surveyed_edges)[v]!=0 : contributing_m2[v]>=min_m2;
        // Tributaries can still drain through a lake to the same island outlet.
        // Carry their order, but do not add the virtual crossing to reach length.
        if (!surveyed && (!surveyed_edges || !branch.heads)) continue;
        if (surveyed) has_channel[index]=true;
        auto& downstream=branches[next];
        const int order=branch.order();
        if (order>downstream.max_order) {downstream.max_order=order;downstream.tied=false;}
        else if (order==downstream.max_order) downstream.tied=true;
        downstream.heads+=std::max(1,branch.heads);
        const auto &a=mesh.nodes[v],&b=mesh.nodes[next];
        if (surveyed)
            downstream.length=std::max(downstream.length,branch.length+std::hypot(a.x-b.x,a.z-b.z));
    }
    std::vector<LocalCatchment*> ranked;
    for (size_t i=0;i<survey.regions.size();++i) {
        auto& r=survey.regions[i];
        r.major_scale=false; r.channel_rank=0;
        if (!has_channel[i]) continue;
        ranked.push_back(&r);
        r.channel_rank=int(ranked.size());
    }
    // 主河需要岛内较大的汇水陆地，且至少经过两级同阶汇合（Strahler 三级）。
    const size_t count=upper_area_band(ranked);
    for (size_t i=0;i<count;++i) ranked[i]->major_scale=ranked[i]->stream_order>=3;
}

void measure_catchment_wet_area(const LocalMesh& mesh,const std::vector<WaterBedFace>& faces,LocalCatchments& survey) {
    if (faces.size()!=mesh.triangles.size() || survey.vertex_id.size()!=mesh.nodes.size())
        throw std::invalid_argument("流域和当刻湿面不属于同一三角网");
    for (auto& region:survey.regions) region.wet_area_m2=0;
    for (size_t i=0;i<faces.size();++i) {
        const auto& v=faces[i].v;
        const std::array<double,3> d={v[0].stage-v[0].bed,v[1].stage-v[1].bed,v[2].stage-v[2].bed};
        if (std::max({d[0],d[1],d[2]})<=0) continue;
        const auto& tri=mesh.triangles[i];
        const int ids[]={survey.vertex_id[tri.a],survey.vertex_id[tri.b],survey.vertex_id[tri.c]};
        if (ids[0]==ids[1] && ids[0]==ids[2]) {
            survey.regions[ids[0]-1].wet_area_m2+=tri.area*wet_fraction(d);
            continue;
        }
        // 与源顶点的 area/3 控制面积一致。边中点与重心将每个角的份额分成两块。
        const double center=(d[0]+d[1]+d[2])/3.;
        for (int j=0;j<3;++j) {
            const double after=.5*(d[j]+d[(j+1)%3]), before=.5*(d[j]+d[(j+2)%3]);
            survey.regions[ids[j]-1].wet_area_m2+=tri.area/6.*(
                wet_fraction({d[j],after,center})+wet_fraction({d[j],center,before}));
        }
    }
}
}
