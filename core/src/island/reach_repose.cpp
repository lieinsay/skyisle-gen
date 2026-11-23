#include "reach_repose.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace skyisle::island {
namespace {
Config parameters(double friction,double tolerance){
    if(!(friction>0 && friction<90 && tolerance>0) || !std::isfinite(friction+tolerance))throw std::invalid_argument("gravel repose: invalid slope material");
    Config c;c.num["surface.slide_friction_deg"]=friction;c.num["surface.gs_tol_m"]=tolerance;return c;
}
}
ReachRepose::ReachRepose(const ReachLandformSurvey& s,const ReachLandformForcing& f):material(parameters(f.repose_degrees,f.repose_tolerance_m)){
    const size_t n=s.area.size();if(s.slope_edges.empty() || s.slope_edges.size()!=s.slope_lengths.size() || s.slope_frontier.size()!=n || s.slope_rim.size()!=n)
        throw std::invalid_argument("gravel repose: incomplete native edge graph");
    terrain.nodes.resize(n);terrain.porosity=f.gravel_porosity;terrain.offsets.assign(n+1,0);
    for(size_t i=0;i<n;++i){auto& v=terrain.nodes[i];v.area=s.area[i];v.boundary=s.slope_rim[i]!=0;
        v.rock=s.rock[i]+s.immobile[i]+s.carbonate[i];v.soil=std::max(0.,s.soil[i]-s.immobile[i]);}
    for(size_t i=0;i<s.slope_edges.size();++i){const auto [a,b]=s.slope_edges[i];const double l=s.slope_lengths[i];
        if(a<0 || b<0 || size_t(a)>=n || size_t(b)>=n || a==b || !(l>0 && std::isfinite(l)))throw std::invalid_argument("gravel repose: invalid physical edge");
        terrain.edges.push_back({a,b,l,0.});++terrain.offsets[a+1];++terrain.offsets[b+1];}
    std::partial_sum(terrain.offsets.begin(),terrain.offsets.end(),terrain.offsets.begin());auto cursor=terrain.offsets;
    terrain.adjacent.resize(terrain.offsets.back());terrain.edge_index.resize(terrain.offsets.back());
    for(size_t i=0;i<terrain.edges.size();++i){const auto& e=terrain.edges[i];for(const auto [a,b]:{std::pair<int,int>{e.a,e.b},{e.b,e.a}}){const int j=cursor[a]++;terrain.adjacent[j]=b;terrain.edge_index[j]=int(i);}}
}
void ReachRepose::settle(const ReachLandformSurvey& s,ReachLandformResult& result,const std::vector<int>& disturbed){
    if(disturbed.empty())return;
    for(int k:disturbed){auto& v=terrain.nodes[k];v.rock=s.rock[k]+s.immobile[k]+result.carbonate[k];v.soil=std::max(0.,result.soil[k]-s.immobile[k]);}
    LocalSolidLedger ledger;std::vector<int> changed;local_relax_loose(terrain,material,ledger,&disturbed,&changed);
    for(int k:changed){if(s.slope_frontier[k] && !terrain.nodes[k].boundary)throw std::runtime_error("gravel repose: enlarge the native terrain halo");
        const double next=s.immobile[k]+terrain.nodes[k].soil;result.maximum_gravity_adjustment_m=std::max(result.maximum_gravity_adjustment_m,std::abs(next-result.soil[k]));result.soil[k]=next;}
    result.gravity_transfer_m3+=ledger.loose_face_transfer;result.gravity_export_m3+=ledger.gravity_out;
}
GravelReposeResult settle_native_gravel(const LocalMesh& m,const std::vector<double>& soil,const std::vector<double>& fixed,
        const std::vector<int>& disturbed,double friction,double tolerance){
    const size_t n=m.nodes.size();if(soil.size()!=n || fixed.size()!=n)throw std::invalid_argument("gravel repose: wrong source inventories");
    LocalMesh terrain;terrain.porosity=m.porosity;terrain.nodes=m.nodes;terrain.edges=m.edges;terrain.offsets=m.offsets;terrain.adjacent=m.adjacent;terrain.edge_index=m.edge_index;
    for(size_t k=0;k<n;++k){if(!(fixed[k]>=0 && soil[k]+1e-8>=fixed[k]) || !std::isfinite(soil[k]+fixed[k]))throw std::invalid_argument("gravel repose: invalid finite mobile stock");
        terrain.nodes[k].rock+=fixed[k];terrain.nodes[k].soil=std::max(0.,soil[k]-fixed[k]);}
    LocalSolidLedger ledger;std::vector<int> changed;const auto cfg=parameters(friction,tolerance);local_relax_loose(terrain,cfg,ledger,&disturbed,&changed);
    GravelReposeResult r;r.soil=soil;r.moved=ledger.loose_face_transfer;r.out=ledger.gravity_out;r.excess=ledger.max_loose_slope_excess_m;r.residual=-r.out;
    for(int k:changed){r.soil[k]=fixed[k]+terrain.nodes[k].soil;r.residual-=(r.soil[k]-soil[k])*m.nodes[k].area*(1.-m.porosity);}
    return r;
}
}
