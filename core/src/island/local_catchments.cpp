#include "skyisle/island/local_watershed.hpp"
#include <algorithm>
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
