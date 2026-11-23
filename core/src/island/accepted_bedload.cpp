#include "accepted_bedload.hpp"
#include "skyisle/island/local_bedload.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace skyisle::island {
AcceptedBedload::AcceptedBedload(const LocalMesh& m,const LocalWaterForcing& w,
        LocalWaterResult& result,double manning):mesh(m),ledger(result),roughness(manning),
        grain(w.grain_m),skin(w.skin_fraction),concentration(w.feed_solid_m3_per_water_m3),solid(1-m.porosity),
        local(m.cells.size(),-1),feed(m.faces.size()),stock(m.nodes.size()),bed(m.nodes.size()),delta(m.nodes.size()) {
    if(!(grain>0 && skin>=0 && skin<=1 && concentration>=0 && solid>0 && std::isfinite(grain+concentration)) ||
       w.immobile_soil_m.size()!=m.nodes.size())throw std::invalid_argument("accepted bedload: invalid material source");
    for(int k:w.sediment_cells){
        if(k<0 || size_t(k)>=local.size() || local[k]>=0)throw std::invalid_argument("accepted bedload: invalid study cell");
        local[k]=int(physical.size());physical.push_back(k);
    }
    for(int f:w.sediment_feed_faces){
        if(f<0 || size_t(f)>=feed.size())throw std::invalid_argument("accepted bedload: invalid supply face");
        const auto& edge=m.faces[f];
        if(edge.b<0 || (local[edge.a]>=0)==(local[edge.b]>=0))throw std::invalid_argument("accepted bedload: feed must cross study boundary");
        feed[f]=1;
    }
    for(size_t v=0;v<m.nodes.size();++v){
        const auto& n=m.nodes[v];const double floor=w.immobile_soil_m[v];
        if(!(floor>=0 && floor<=n.soil+1e-8))throw std::invalid_argument("accepted bedload: invalid immobile store");
        stock[v]=n.boundary?0.:std::max(0.,n.soil-floor);bed[v]=n.rock+n.soil;
    }
    const size_t nc=physical.size();visited.resize(nc);arriving.resize(nc);capacity.resize(nc);
    indegree.resize(nc);downstream.resize(nc);stage.resize(nc);ledger.sediment_change_m.resize(stock.size());
}
void AcceptedBedload::touch(int c,double head){
    if(c<0 || visited[c])return;
    touched.push_back(c);visited[c]=1;stage[c]=head;
}
void AcceptedBedload::face(int index,double q,double ha,double hb,double dt){
    if(q==0)return;
    const auto& edge=mesh.faces[index];const bool forward=q>0;
    const int a=local[edge.a],b=edge.b<0?-1:local[edge.b],up=forward?a:b,down=forward?b:a;
    if(up<0 && (down<0 || !feed[index]))return;
    if(up<0)ledger.sediment_feed_water_m3+=std::abs(q)*dt;
    const double head=forward?ha:hb,tail=forward?hb:ha,low=std::min(bed[edge.u],bed[edge.v]),high=std::max(bed[edge.u],bed[edge.v]);
    if(head<=low)return;
    // This traction law covers a submerged bed. A jet crossing an exposed
    // sill needs separate impact and downstream entrainment physics.
    if(edge.b>=0 && tail<=low){ledger.sediment_free_overfall_water_m3+=std::abs(q)*dt;return;}
    const double fraction=head<high?(head-low)/(high-low):1.;
    const double width=edge.length*fraction,area=.5*width*(head-low+std::max(0.,head-high));
    const double radius=area/(std::hypot(edge.length,high-low)*fraction),velocity=std::abs(q)/area;
    ledger.sediment_wet_face_water_m3+=std::abs(q)*dt;
    if(velocity>std::sqrt(9.81*area/width))ledger.sediment_supercritical_water_m3+=std::abs(q)*dt;
    const double volume=dt*gravel_bedload_capacity(width,velocity,radius,grain,roughness,skin);
    if(!std::isfinite(volume))throw std::runtime_error("accepted bedload: nonfinite face capacity");
    if(volume<=0)return;
    touch(down,tail);touch(up,head);
    if(up<0){const double supply=std::min(volume,dt*std::abs(q)*concentration);arriving[down]+=supply;ledger.sediment_in_m3+=supply;}
    else {capacity[up]+=volume;downstream[up].push_back({down,volume});if(down>=0)++indegree[down];}
}
void AcceptedBedload::advance(){
    std::vector<int> queue,changed;queue.reserve(touched.size());
    for(int c:touched)if(!indegree[c])queue.push_back(c);
    std::vector<Share> shares;
    for(size_t i=0;i<queue.size();++i){
        const int c=queue[i];shares.clear();double area=0,available=0;
        for(int j:mesh.cells[physical[c]].triangles){
            const auto& t=mesh.triangles[j];const std::array<int,3> ids{t.a,t.b,t.c};
            const auto wet=local_wet_vertex_areas(t,{bed[t.a],bed[t.b],bed[t.c]},stage[c]);
            for(int a=0;a<3;++a){const int v=ids[a];if(mesh.nodes[v].boundary || wet[a]<=0)continue;
                shares.push_back({v,wet[a]});area+=wet[a];available+=wet[a]*stock[v]*solid;}
        }
        const double passing=std::min(capacity[c],arriving[c]+available),net=arriving[c]-passing;
        if(net>0 && !(area>0))throw std::runtime_error("accepted bedload: deposition lacks wet support");
        for(const auto& share:shares){const int v=share.vertex;
            const double mass=net<0?net*share.area*stock[v]*solid/available:net*share.area/area;
            if(mass!=0){if(delta[v]==0)changed.push_back(v);delta[v]+=mass;}
        }
        for(const auto& lane:downstream[c]){
            const double sent=passing*lane.capacity/capacity[c];ledger.sediment_routed_m3+=sent;
            if(lane.target<0)ledger.sediment_out_m3+=sent;
            else {arriving[lane.target]+=sent;if(--indegree[lane.target]==0)queue.push_back(lane.target);}
        }
    }
    if(queue.size()!=touched.size())throw std::runtime_error("accepted bedload: cyclic accepted sediment transfers");
    for(int v:changed){const double dh=delta[v]/(mesh.nodes[v].area*solid);delta[v]=0.;stock[v]+=dh;
        if(stock[v]<-1e-8)throw std::runtime_error("accepted bedload: source exhausted");
        stock[v]=std::max(0.,stock[v]);ledger.sediment_change_m[v]+=dh;
        ledger.sediment_max_change_m=std::max(ledger.sediment_max_change_m,std::abs(ledger.sediment_change_m[v]));}
    for(int c:touched){visited[c]=0;arriving[c]=0;capacity[c]=0;downstream[c].clear();}
    touched.clear();
}
void AcceptedBedload::finish(){
    double stored=0.;for(size_t v=0;v<mesh.nodes.size();++v)stored+=ledger.sediment_change_m[v]*mesh.nodes[v].area*solid;
    ledger.sediment_residual_m3=ledger.sediment_in_m3-ledger.sediment_out_m3-stored;
}
}
