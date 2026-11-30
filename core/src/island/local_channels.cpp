#include "skyisle/island/local_watershed.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace skyisle::island {

std::vector<DrainagePoint> survey_local_channels(const LocalMesh& mesh,const Config& config,
        std::vector<std::array<int,2>>* channel_edges,LocalCatchments* catchments) {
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
    if (catchments) {
        *catchments=delineate_local_catchments(mesh,routes);
        rank_catchment_channels(mesh,routes,area,min_m2,*catchments);
    }
    std::vector<DrainagePoint> points;
    if (channel_edges) channel_edges->clear();
    for (size_t i=0;i<area.size();++i) {
        if (area[i]<min_m2 || routes.receiver[i]<0) continue;
        DrainagePoint station{mesh.nodes[i].x,mesh.nodes[i].z,area[i]*1e-6,int(i)};
        int branch=0;
        routes.receivers(int(i),[&](int to,double fraction) {
            if (fraction<=0.) return;
            station.downstream[branch++]=to;
            if (channel_edges) channel_edges->push_back({int(i),to});
        });
        points.push_back(station);
    }
    return points;
}

namespace {
struct OpenEdge { int a,b,slot; double lo=0,hi=1; };

bool clip_positive(double d0,double d1,OpenEdge& edge) {
    if (d0<=0 && d1<=0) return false;
    if (d0<=0) edge.lo=std::max(edge.lo,d0/(d0-d1));
    if (d1<=0) edge.hi=std::min(edge.hi,d0/(d0-d1));
    return edge.lo<edge.hi;
}

bool clip_open_water(const WaterBedFace& face,int u,int v,OpenEdge& edge) {
    const auto& a=face.v[u]; const auto& b=face.v[v];
    return clip_positive(a.stage-a.bed,b.stage-b.bed,edge) &&
        (!std::isfinite(face.retained_spill) || clip_positive(a.bed-face.retained_spill,b.bed-face.retained_spill,edge));
}

// 一个水力单元只有一份库存和边交换量。沿其内部真实相接的敞水区传递河道标记。
// 露出的脊、只接触一个点的水角、湖口以下与无河路依据的坡面薄水均分开。
void connect_channel_patches(const LocalMesh& mesh,const LocalCell& cell,std::vector<WaterBedFace>& faces,
        std::vector<OpenEdge>& edges,std::vector<int>& parent,std::vector<uint8_t>& channel) {
    const auto& tris=cell.triangles;
    if (tris.size()<2 || std::none_of(tris.begin(),tris.end(),[&](int t){return faces[t].channel_flow;})) return;
    edges.clear(); parent.resize(tris.size()); channel.resize(tris.size());
    std::iota(parent.begin(),parent.end(),0);
    for (size_t slot=0;slot<tris.size();++slot) {
        const auto& t=mesh.triangles[tris[slot]];
        const auto& f=faces[tris[slot]];
        channel[slot]=f.channel_flow;
        if (f.kind!=1 && !f.channel_flow) continue;
        const int ids[]={t.a,t.b,t.c};
        for (int j=0;j<3;++j) {
            int u=j,v=(j+1)%3;
            if (ids[u]>ids[v]) std::swap(u,v);
            OpenEdge edge{ids[u],ids[v],int(slot)};
            if (clip_open_water(f,u,v,edge)) edges.push_back(edge);
        }
    }
    std::sort(edges.begin(),edges.end(),[](const auto& a,const auto& b) {
        return std::tie(a.a,a.b)<std::tie(b.a,b.b);
    });
    const auto root=[&](int k) {
        while (parent[k]!=k) {parent[k]=parent[parent[k]]; k=parent[k];}
        return k;
    };
    for (size_t j=1;j<edges.size();++j) {
        const auto &a=edges[j-1],&b=edges[j];
        if (a.a!=b.a || a.b!=b.b || std::min(a.hi,b.hi)<=std::max(a.lo,b.lo)) continue;
        const int left=root(a.slot),right=root(b.slot);
        parent[right]=left;
        channel[left]|=channel[right];
    }
    for (size_t j=0;j<tris.size();++j) faces[tris[j]].channel_flow=channel[root(int(j))]!=0;
}

// 沿同一控制体界面在两侧裁湿，必须确有非零通量通过相接的两片河水。
// 单个湿角、静止湖水、山坡上的薄水都不能单独证明有一段河流。
bool clip_channel_side(const LocalMesh& mesh,const std::vector<WaterBedFace>& faces,int cell,OpenEdge& edge) {
    for (int ti:mesh.cells[cell].triangles) {
        const auto& f=faces[ti];
        if (!f.channel_flow) continue;
        const auto& t=mesh.triangles[ti];
        const int nodes[]={t.a,t.b,t.c};
        int u=-1,v=-1;
        for (int k=0;k<3;++k) {
            if (nodes[k]==edge.a) u=k;
            if (nodes[k]==edge.b) v=k;
        }
        if (u>=0 && v>=0) return clip_open_water(f,u,v,edge);
    }
    return false;
}
}

void mark_local_channel_flow(const LocalMesh& mesh,const std::vector<DrainagePoint>& channels,
        const std::vector<double>& flow,std::vector<WaterBedFace>& faces,LocalCatchments* survey) {
    if (flow.size()!=mesh.faces.size() || faces.size()!=mesh.triangles.size())
        throw std::invalid_argument("河道量测缺少同一网格的水面或边流量");
    std::vector<int> station(mesh.nodes.size(),-1);
    for (int i=0;i<int(channels.size());++i) station.at(channels[i].vertex)=i;
    std::vector<bool> exchanging(mesh.cells.size());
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
        if (!exchanging[t.cell] || face.kind!=1) continue;
        // A wet corner touching a mapped river does not locate the entire
        // neighbouring shelf in its channel. Seed only a positive wet length
        // of an actual surveyed reach, then follow connected open water.
        for (int k=0;k<3 && !face.channel_flow;++k) {
            const int s=station[ids[k]];
            if (s<0) continue;
            const auto& branches=channels[s].downstream;
            for (int other:{(k+1)%3,(k+2)%3}) {
                if (ids[other]!=branches[0] && ids[other]!=branches[1]) continue;
                OpenEdge edge{ids[k],ids[other],0};
                if (clip_open_water(face,k,other,edge)) {face.channel_flow=true;break;}
            }
        }
    }
    std::vector<OpenEdge> edges;
    std::vector<int> parent;
    std::vector<uint8_t> channel;
    for (size_t i=0;i<mesh.cells.size();++i)
        if (exchanging[i]) connect_channel_patches(mesh,mesh.cells[i],faces,edges,parent,channel);
    if (!survey) return;
    for (auto& region:survey->regions) region.flowing_edges=0;
    for (size_t i=0;i<mesh.faces.size();++i) {
        const auto& f=mesh.faces[i];
        if (flow[i]==0. || f.b<0) continue;
        OpenEdge edge{f.u,f.v,0};
        if (!clip_channel_side(mesh,faces,f.a,edge) || !clip_channel_side(mesh,faces,f.b,edge)) continue;
        const int left=survey->vertex_id[f.u]-1, right=survey->vertex_id[f.v]-1;
        if (left==right || edge.lo<.5) ++survey->regions[left].flowing_edges;
        if (right!=left && edge.hi>.5) ++survey->regions[right].flowing_edges;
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
