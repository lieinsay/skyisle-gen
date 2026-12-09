#include "skyisle/island/bank_curve.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <unordered_map>

namespace skyisle::island {
namespace {
uint64_t key(int a,int b){return (uint64_t(uint32_t(std::min(a,b)))<<32)|uint32_t(std::max(a,b));}
using Three=std::array<double,3>;
double quadratic(const Three& x,const Three& y,double at){
    double value=0.;
    for(int j=0;j<3;++j){const int k=(j+1)%3,l=(j+2)%3;value+=y[j]*(at-x[k])*(at-x[l])/((x[j]-x[k])*(x[j]-x[l]));}
    return value;
}
int continuation(const LocalMesh& m,int from,int through,int lith){
    const auto& a=m.nodes[from];const auto& b=m.nodes[through];const double dx=b.x-a.x,dz=b.z-a.z;
    const double len=std::hypot(dx,dz);int nearest=-1;double best=INFINITY;
    for(int e=m.offsets[through];e<m.offsets[through+1];++e){
        const int i=m.adjacent[e];const auto& c=m.nodes[i];const double x=c.x-b.x,z=c.z-b.z;
        const double distance=std::hypot(x,z);
        if(x*dx+z*dz<=0 || std::abs(dx*z-dz*x)>1e-8*len*distance || distance>=best ||
            lith_at(c.rock,c.top,c.floor,m.strat)!=lith)continue;
        nearest=i;best=distance;
    }
    return nearest;
}
}
std::vector<BankCurvePlan::RockProfile> surveyed_rock_edges(const LocalMesh& m,const std::vector<uint8_t>& shoreline,
                                                           const std::vector<uint8_t>& protect){
    std::vector<BankCurvePlan::RockProfile> result;
    for(const auto& e:m.edges){
        if(!shoreline[e.a] || !shoreline[e.b] || protect[e.a] || protect[e.b])continue;
        const auto& a=m.nodes[e.a];const auto& b=m.nodes[e.b];
        if(a.boundary||b.boundary || (a.soil>0 && b.soil>0))continue;
        const int lith=lith_at(a.rock,a.top,a.floor,m.strat);
        if(lith==LI_PUMICE || lith_at(b.rock,b.top,b.floor,m.strat)!=lith)continue;
        const int before=continuation(m,e.b,e.a,lith),after=continuation(m,e.a,e.b,lith);
        if(before<0 || after<0)continue;
        const auto& left=m.nodes[before];const auto& right=m.nodes[after];const double length=e.length;
        const double x0=-std::hypot(left.x-a.x,left.z-a.z),x3=length+std::hypot(right.x-b.x,right.z-b.z);
        const Three xa{x0,length,x3},ya{left.rock,b.rock,right.rock};
        const Three xb{x0,0.,x3},yb{left.rock,a.rock,right.rock};
        const double error_a=std::abs(quadratic(xa,ya,0.)-a.rock),error_b=std::abs(quadratic(xb,yb,length)-b.rock);
        const double chord_a=std::abs(left.rock-x0/(length-x0)*(b.rock-left.rock)-a.rock);
        const double chord_b=std::abs(a.rock+length/x3*(right.rock-a.rock)-b.rock);
        const double midpoint=.5*(a.rock+b.rock);
        const double da=quadratic(xa,ya,.5*length)-midpoint,db=quadratic(xb,yb,.5*length)-midpoint;
        // Both held-out soundings must improve over the straight chord.
        // Use their measured predictive gain to attenuate the smaller
        // correction. An unresolved crease cannot qualify just from lithology.
        if(da*db<=0 || error_a>=chord_a || error_b>=chord_b || chord_a+chord_b<1e-9)continue;
        const double confidence=1.-(error_a+error_b)/(chord_a+chord_b);
        const double delta=std::copysign(confidence*std::min({std::abs(da),std::abs(db),.25*std::abs(a.rock-b.rock)}),da);
        if(std::abs(delta)>1e-8)result.push_back({e.a,e.b,delta,std::max(error_a,error_b),std::max(chord_a,chord_b)});
    }
    return result;
}

void reconstruct_bank_rock(const LocalMesh& m,const BankCurvePlan& plan,BankBedChange& result){
    if(plan.rock_profiles.empty())return;
    auto& target=result.mesh;
    std::unordered_map<uint64_t,double> profile;
    for(const auto& e:plan.rock_profiles)profile[key(e.a,e.b)]=e.midpoint_delta;
    struct Patch {
        Three edge{};
        std::unordered_map<int,Three> values; // quadratic correction, boundary-zero bubble, integrated nodal weight
        double mean=0.,integral=0.;
    };
    std::unordered_map<int,Patch> patches;
    std::unordered_map<uint64_t,int> incident;
    std::vector<int> owner(m.triangles.size());std::iota(owner.begin(),owner.end(),0);
    auto root=[&](int i){while(i!=owner[i]){owner[i]=owner[owner[i]];i=owner[i];}return i;};
    for(size_t i=0;i<m.triangles.size();++i){
        const auto& t=m.triangles[i];const int v[]={t.a,t.b,t.c};
        for(int j=0;j<3;++j){
            const auto k=key(v[j],v[(j+1)%3]);auto found=profile.find(k);if(found==profile.end())continue;
            patches[int(i)].edge[j]=found->second;const auto entry=incident.emplace(k,int(i));
            if(!entry.second)owner[root(int(i))]=root(entry.first->second);
        }
    }
    for(size_t i=0;i<target.triangles.size();++i){
        const int parent=result.parent_face[i];auto p=patches.find(parent);if(p==patches.end())continue;
        auto& patch=p->second;const auto& t=m.triangles[parent];const auto& sub=target.triangles[i];
        const auto& a=m.nodes[t.a];const auto& b=m.nodes[t.b];const auto& c=m.nodes[t.c];
        const double dx=b.x-a.x,dz=b.z-a.z,ex=c.x-a.x,ez=c.z-a.z,det=dx*ez-dz*ex;
        for(int k:{sub.a,sub.b,sub.c}){
            const auto& v=target.nodes[k];const double x=v.x-a.x,z=v.z-a.z;
            const double u=std::clamp((x*ez-z*ex)/det,0.,1.),w=std::clamp((dx*z-dz*x)/det,0.,1.),s=std::max(0.,1.-u-w);
            const double d=k<int(m.nodes.size())?0.:4.*(s*u*patch.edge[0]+u*w*patch.edge[1]+w*s*patch.edge[2]);
            const double bubble=std::min({s,u,w})>1e-9?s*u*w:0.;
            auto& row=patch.values[k];row[0]=d;row[1]=bubble;row[2]+=sub.area/3.;
            patch.mean+=d*sub.area/3.;patch.integral+=bubble*sub.area/3.;
        }
    }
    std::unordered_map<int,double> gain;
    for(auto& entry:patches){
        const auto& t=m.triangles[entry.first];auto& patch=entry.second;const int id=root(entry.first);
        auto slot=gain.emplace(id,1.);double& allowed=slot.first->second;
        if(patch.integral<=0.){allowed=0.;continue;}
        const double low=std::min({m.nodes[t.a].rock,m.nodes[t.b].rock,m.nodes[t.c].rock}),
                     high=std::max({m.nodes[t.a].rock,m.nodes[t.b].rock,m.nodes[t.c].rock});
        for(auto& [k,v]:patch.values){
            v[0]-=patch.mean/patch.integral*v[1];const auto& node=target.nodes[k];const double dz=v[0];
            if(std::abs(dz)<1e-10)continue;
            const double bound=dz>0?high:std::max(low,node.floor);
            allowed=std::min(allowed,std::clamp((bound-node.rock)/dz,0.,1.));
            const int lith=lith_at(node.rock,node.top,node.floor,m.strat);
            if(lith_at(node.rock+allowed*dz,node.top,node.floor,m.strat)!=lith){
                double lo=0,hi=allowed;for(int n=0;n<40;++n){
                    const double s=(lo+hi)*.5;
                    if(lith_at(node.rock+s*dz,node.top,node.floor,m.strat)==lith)lo=s;else hi=s;
                }
                allowed=lo;
            }
        }
    }
    std::unordered_map<int,double> change;
    for(const auto& [parent,patch]:patches){
        const double fraction=gain.at(root(parent));if(fraction<=0.)continue;
        ++result.rock_faces;double residual=0.;
        for(const auto& [k,value]:patch.values){
            const double delta=fraction*value[0];residual+=value[2]*delta;
            const auto out=change.emplace(k,delta);
            if(!out.second && std::abs(out.first->second-delta)>1e-7)throw std::runtime_error("rock reconstruction: discontinuous shared edge");
        }
        result.rock_residual_m3=std::max(result.rock_residual_m3,std::abs(residual));
    }
    for(auto [node,delta]:change){
        target.nodes[node].rock+=delta;result.max_rock_change_m=std::max(result.max_rock_change_m,std::abs(delta));
    }
}
} // namespace skyisle::island
