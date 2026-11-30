#include "skyisle/island/local_watershed.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace skyisle::island {

std::vector<DrainagePoint> survey_local_channels(const LocalMesh& mesh,const Config& config,
        std::vector<std::array<int,2>>* channel_edges) {
    std::vector<double> ground,area;
    ground.reserve(mesh.nodes.size());
    area.reserve(mesh.nodes.size());
    for (const auto& v:mesh.nodes) {
        ground.push_back(v.rock+v.soil);
        area.push_back(v.area);
    }
    const auto routes=config.get("local.facet_flow",0)!=0 ? local_facet_routes(mesh,ground) : local_routes(mesh,ground);
    for (auto i=routes.order.rbegin();i!=routes.order.rend();++i) routes.deliver(*i,area[*i],area);
    const double min_m2=config.get("hydro.stream_min_km2")*1e6;
    std::vector<DrainagePoint> points;
    if (channel_edges) channel_edges->clear();
    for (size_t i=0;i<area.size();++i) {
        if (area[i]<min_m2 || routes.receiver[i]<0) continue;
        points.push_back({mesh.nodes[i].x,mesh.nodes[i].z,area[i]*1e-6,int(i)});
        if (channel_edges) routes.receivers(int(i),[&](int to,double fraction) {
            if (fraction>0.) channel_edges->push_back({int(i),to});
        });
    }
    return points;
}

void mark_local_channel_flow(const LocalMesh& mesh,const std::vector<DrainagePoint>& channels,
        const std::vector<double>& flow,std::vector<WaterBedFace>& faces) {
    if (flow.size()!=mesh.faces.size() || faces.size()!=mesh.triangles.size())
        throw std::invalid_argument("河道量测缺少同一网格的水面或边流量");
    std::vector<bool> surveyed(mesh.nodes.size()), exchanging(mesh.cells.size());
    for (const auto& point:channels) surveyed.at(point.vertex)=true;
    for (size_t i=0;i<flow.size();++i) {
        if (flow[i]==0.) continue;
        const auto& edge=mesh.faces[i];
        exchanging[edge.a]=true;
        if (edge.b>=0) exchanging[edge.b]=true;
    }
    for (size_t i=0;i<faces.size();++i) {
        const auto& t=mesh.triangles[i];
        const int ids[]={t.a,t.b,t.c};
        auto& face=faces[i];
        face.channel_flow=false;
        if (!exchanging[t.cell]) continue;
        for (int k=0;k<3;++k)
            if (surveyed[ids[k]] && face.v[k].stage>face.v[k].bed) face.channel_flow=true;
    }
}

namespace {
struct Crossing {
    double offset,depth;
};
struct Interval {
    Crossing left,right;
};

// 与已经裁湿的三角形相交，保留端点水深。横断线只接触一个露出顶点时不能跨到另一个水面。
bool intersect_section(const WaterBedFace& face,double x,double z,double nx,double nz,Interval& interval) {
    interval={{std::numeric_limits<double>::infinity(),0.},{-std::numeric_limits<double>::infinity(),0.}};
    auto add=[&](double t,double depth) {
        if (t<interval.left.offset) interval.left={t,depth};
        if (t>interval.right.offset) interval.right={t,depth};
    };
    for (int i=0;i<3;++i) {
        const auto& a=face.v[i];
        const auto& b=face.v[(i+1)%3];
        const double da=nx*(a.z-z)-nz*(a.x-x),db=nx*(b.z-z)-nz*(b.x-x);
        const double t=nx*(a.x-x)+nz*(a.z-z),depth=a.stage-a.bed;
        if (std::abs(da)<=1e-9) add(t,depth);
        if ((da>0&&db<0)||(da<0&&db>0)) {
            const double f=da/(da-db);
            add(t+f*(nx*(b.x-a.x)+nz*(b.z-a.z)),depth+f*((b.stage-b.bed)-depth));
        }
    }
    return interval.left.offset<interval.right.offset && std::max(interval.left.depth,interval.right.depth)>0.;
}
}

double WatershedGeometry::channel_width(double x,double z,int island,double flow_x,double flow_z) const {
    const double speed=std::hypot(flow_x,flow_z);
    if (!(speed>0) || !std::isfinite(speed)) return 0.;
    const double nx=-flow_z/speed,nz=flow_x/speed;
    // 包围整个本岛的源栅格给出搜索上限。通常一个原生格距就能遇到两岸。
    const double limit=res*(std::hypot(double(background.H),double(background.W))+2.);
    std::vector<WaterBedFace> wet;
    std::vector<Interval> cuts;
    for (double span=res;span<=limit;span=std::min(2.*span,limit)) {
        cuts.clear();
        for (size_t id:query_faces(x-std::abs(nx)*span,z-std::abs(nz)*span,x+std::abs(nx)*span,z+std::abs(nz)*span)) {
            const auto& source=faces[id];
            if (source.island!=island || source.kind!=1) continue;
            wet.clear();
            append_water_kind(source,0.,false,wet);
            for (const auto& part:wet) {
                Interval cut;
                if (intersect_section(part,x,z,nx,nz,cut)) cuts.push_back(cut);
            }
        }
        std::sort(cuts.begin(),cuts.end(),[](const auto& a,const auto& b){return a.left.offset<b.left.offset;});
        bool expand=false;
        for (size_t i=0;i<cuts.size();) {
            Interval reach=cuts[i++];
            while (i<cuts.size()) {
                const auto& next=cuts[i];
                const double gap=next.left.offset-reach.right.offset;
                if (gap>1e-7 || (gap>=-1e-7 && std::min(next.left.depth,reach.right.depth)<=1e-9)) break;
                if (next.right.offset>reach.right.offset) reach.right=next.right;
                ++i;
            }
            if (reach.left.offset>1e-7 || reach.right.offset< -1e-7) continue;
            if (span>=limit || (reach.left.offset> -span+1e-7 && reach.right.offset<span-1e-7))
                return reach.right.offset-reach.left.offset;
            expand=true;
            break;
        }
        if (!expand || span>=limit) break;
    }
    return 0.;
}

bool WatershedGeometry::nearest_wet_channel(double x,double z,int island,double radius,double min_area_km2,WettedChannel& result) const {
    if (!drainage) return false;
    bool found=false;
    double best=radius;
    for (const auto& p:*drainage) {
        if (p.area_km2<min_area_km2) continue;
        const double distance=std::hypot(p.x-x,p.z-z);
        if (distance>=best) continue;
        int kind=0;
        const WaterBedFace* face=nullptr;
        const double level=stage(p.x,p.z,island,&kind,&face);
        if (kind!=1 || !face || !face->current_known || level<=ground(p.x,p.z,island)) continue;
        const double speed=std::hypot(face->flow_x,face->flow_z);
        if (!(speed>0)) continue;
        const double width=channel_width(p.x,p.z,island,face->flow_x,face->flow_z);
        if (!(width>0)) continue;
        result={p,face->flow_x/speed,face->flow_z/speed,width};
        best=distance;
        found=true;
    }
    return found;
}
}
