#include "skyisle/island/bank_curve.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace skyisle::island {
LocalMesh bank_hydraulic_cells(const LocalMesh& source,const BankCurvePlan* plan,int resolution,const std::vector<int>& portals){
    if(!source.hydraulic || source.triangles.empty() || resolution<2 || resolution>64)
        throw std::invalid_argument("bank storage: expected source hydraulic cells and a valid subdivision");
    struct Edge {int a=-1,b=-1;};
    std::vector<Edge> sides(source.edges.size());
    std::vector<std::vector<int>> groups(source.cells.size());
    std::vector<int> first_group;
    if(plan)for(const auto& r:plan->ribbons){
        first_group.push_back(int(groups.size()));groups.resize(groups.size()+4*(r.sections.size()-1));
    }
    std::vector<uint8_t> fixed_node(source.nodes.size()),fixed_cell(source.cells.size());
    for(int k:portals)fixed_node.at(k)=1;
    for(const auto& t:source.triangles)if(fixed_node[t.a]||fixed_node[t.b]||fixed_node[t.c])fixed_cell[t.cell]=1;
    std::vector<int> membership(source.triangles.size());
    for(size_t i=0;i<source.triangles.size();++i){
        const auto& t=source.triangles[i];int group=t.cell;
        if(plan && !fixed_cell[t.cell]){
            const auto& a=source.nodes[t.a];const auto& b=source.nodes[t.b];const auto& c=source.nodes[t.c];
            const double x=(a.x+b.x+c.x)/3.,z=(a.z+b.z+c.z)/3.;
            for(size_t ri=0;ri<plan->ribbons.size();++ri){
                const auto& r=plan->ribbons[ri];
                if(x<r.bounds[0]||x>r.bounds[2]||z<r.bounds[1]||z>r.bounds[3])continue;
                const double dx=x-r.x,dz=z-r.z,s=dx*r.dx+dz*r.dz,n=dx*r.dz-dz*r.dx;
                if(s<=r.sections.front().s || s>=r.sections.back().s)continue;
                const double along=(s-r.sections.front().s)/r.spacing;const int interval=std::min(int(along),int(r.sections.size())-2);
                const double f=along*resolution-std::floor(along*resolution);
                const double start=s-f*r.spacing/resolution;
                const double bank=r.bank(start)*(1.-f)+r.bank(start+r.spacing/resolution)*f;
                const double lateral=(n-bank)/r.width;
                if(lateral<=-1. || lateral>=1.)continue;
                group=first_group[ri]+4*interval+std::clamp(int((lateral+1.)*2.),0,3);break;
            }
        }
        membership[i]=group;groups[group].push_back(int(i));
    }
    std::vector<std::vector<int>> interior(groups.size());
    std::vector<int> parent(source.triangles.size());std::iota(parent.begin(),parent.end(),0);
    std::vector<double> low(parent.size());
    auto height=[&](int k){return source.nodes[k].rock+source.nodes[k].soil;};
    for(size_t i=0;i<source.triangles.size();++i){
        const auto& t=source.triangles[i];const int v[]={t.a,t.b,t.c};
        low[i]=std::min({height(t.a),height(t.b),height(t.c)});
        for(int j=0;j<3;++j){
            const int a=v[j],b=v[(j+1)%3];
            int idx=-1;
            for(int k=source.offsets[a];k<source.offsets[a+1];++k)if(source.adjacent[k]==b){idx=source.edge_index[k];break;}
            if(idx<0)throw std::runtime_error("bank storage: triangle edge missing");
            auto& s=sides[idx];if(s.a<0)s.a=int(i);else{
                if(s.b>=0)throw std::runtime_error("bank storage: non-manifold edge");
                s.b=int(i);if(membership[s.a]==membership[i])interior[membership[i]].push_back(idx);
            }
        }
    }
    auto root=[&](int i){while(i!=parent[i]){parent[i]=parent[parent[i]];i=parent[i];}return i;};
    auto lip=[&](int i){const auto& e=source.edges[i];return std::min(height(e.a),height(e.b));};
    LocalMesh result=source;result.cells.clear();result.faces.clear();
    std::vector<int> owner(parent.size(),-1);
    for(size_t ci=0;ci<groups.size();++ci){
        if(groups[ci].empty())continue;
        auto& edges=interior[ci];
        std::sort(edges.begin(),edges.end(),[&](int a,int b){const double x=lip(a),y=lip(b);return x==y?a<b:x<y;});
        for(int ei:edges){
            const auto& s=sides[ei];int a=root(s.a),b=root(s.b);if(a==b)continue;
            const double sill=lip(ei),birth=std::max(low[a],low[b]);
            // A higher store may merge only when its common edge opens from
            // its very first wet level. A real intervening sill stays separate.
            const double roundoff=64.*std::numeric_limits<double>::epsilon()*std::max(1.,std::abs(sill));
            if(sill>birth+roundoff)continue;
            if(a>b)std::swap(a,b);parent[b]=a;low[a]=std::min(low[a],low[b]);
        }
        const size_t began=result.cells.size();
        for(int ti:groups[ci]){
            const int cluster=root(ti);int& id=owner[cluster];
            if(id<0){id=int(result.cells.size());result.cells.emplace_back();}
            auto& c=result.cells[id];const auto& t=source.triangles[ti];
            if(c.triangles.empty())c.source_cell=source.cells[t.cell].source_cell;
            c.triangles.push_back(ti);c.area+=t.area;
            c.x+=t.area*(source.nodes[t.a].x+source.nodes[t.b].x+source.nodes[t.c].x)/3.;
            c.z+=t.area*(source.nodes[t.a].z+source.nodes[t.b].z+source.nodes[t.c].z)/3.;
            result.triangles[ti].cell=id;
        }
        if(result.cells.size()==began+1 && ci<source.cells.size() && groups[ci].size()==source.cells[ci].triangles.size())
            result.cells.back()=source.cells[ci];
        else{
            ++result.hydraulic_split_cells;
            for(size_t i=began;i<result.cells.size();++i){auto& c=result.cells[i];c.x/=c.area;c.z/=c.area;}
        }
    }
    std::vector<uint8_t> was_split(result.cells.size());
    for(size_t c=0;c<result.cells.size();++c)was_split[c]=result.cells[c].vertices.empty();
    for(size_t ei=0;ei<sides.size();++ei){
        const auto& e=source.edges[ei];const auto& s=sides[ei];
        const int a=result.triangles[s.a].cell,b=s.b<0?-1:result.triangles[s.b].cell;
        if(a==b)continue;
        const auto& c=result.cells[a];const auto& u=result.nodes[e.a];const auto& v=result.nodes[e.b];
        const double x=b<0?.5*(u.x+v.x):result.cells[b].x,z=b<0?.5*(u.z+v.z):result.cells[b].z;
        const double dist=std::hypot(c.x-x,c.z-z);
        if(!(dist>0.))throw std::runtime_error("bank storage: coincident controls");
        result.faces.push_back({a,b,e.a,e.b,e.length,dist});
        for(int k:{a,b})if(k>=0 && was_split[k]){
            result.cells[k].vertices.push_back(e.a);result.cells[k].vertices.push_back(e.b);
        }
    }
    for(size_t i=0;i<result.cells.size();++i)if(was_split[i]){
        auto& c=result.cells[i];auto& ids=c.vertices;std::sort(ids.begin(),ids.end());ids.erase(std::unique(ids.begin(),ids.end()),ids.end());
        // The measured faces above are the actual boundary. The vertex list
        // is used for membership and station lookup on this hydraulic mesh.
        std::sort(ids.begin(),ids.end(),[&](int a,int b){
            const auto& u=result.nodes[a];const auto& v=result.nodes[b];
            const double ua=std::atan2(u.z-c.z,u.x-c.x),va=std::atan2(v.z-c.z,v.x-c.x);return ua==va?a<b:ua<va;
        });
    }
    return result;
}
} // namespace skyisle::island
