#include "skyisle/island/local_watershed.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>

namespace skyisle::island {
namespace {
// A PL sublevel set changes its components only at vertex heights. Activate
// tied vertices together, including horizontal sills, before counting them.
bool connected_sublevels(const LocalMesh& m,const std::vector<int>& vertices,std::vector<int>& local){
    const int nv=int(vertices.size());std::vector<int> order(nv),parent(nv,-1);
    auto height=[&](int i){const auto& n=m.nodes[vertices[i]];return n.rock+n.soil;};
    std::iota(order.begin(),order.end(),0);std::sort(order.begin(),order.end(),[&](int a,int b){return height(a)<height(b);});
    for(int i=0;i<nv;++i)local[vertices[i]]=i;
    auto root=[&](int a){while(a!=parent[a]){parent[a]=parent[parent[a]];a=parent[a];}return a;};
    int components=0;bool connected=true;
    for(int from=0;from<nv && connected;){
        int until=from;const double z=height(order[from]);
        while(until<nv && height(order[until])==z){const int a=order[until++];parent[a]=a;++components;}
        for(int j=from;j<until;++j){const int a=order[j],v=vertices[a];
            for(int p=m.offsets[v];p<m.offsets[v+1];++p){const int b=local[m.adjacent[p]];
                if(b<0 || parent[b]<0)continue;
                const int ra=root(a),rb=root(b);if(ra!=rb){parent[rb]=ra;--components;}
            }
        }
        connected=components==1;from=until;
    }
    for(int v:vertices)local[v]=-1;
    return connected;
}
}

LocalMesh local_coarsen_water(const LocalMesh& fine,double span,const std::vector<int>& protected_quads,
        const std::vector<int>& portals){
    if(!fine.hydraulic || fine.cells.empty() || !(span>0 && span<=fine.source_res && std::isfinite(span)))
        throw std::invalid_argument("water aggregation: invalid physical grid or span");
    const double ratio=fine.source_res/span;
    if(std::fabs(ratio-std::round(ratio))>1e-8 || ratio>64)throw std::invalid_argument("water aggregation: span must tile the source quad");
    std::set<int> preserve(protected_quads.begin(),protected_quads.end());std::vector<bool> portal(fine.nodes.size());
    for(int v:portals){if(v<0 || size_t(v)>=portal.size())throw std::invalid_argument("water aggregation: invalid portal");portal[v]=true;}
    double ox=INFINITY,oz=INFINITY;for(const auto& n:fine.nodes){ox=std::min(ox,n.x);oz=std::min(oz,n.z);}
    using Key=std::tuple<int,int,int>;std::map<Key,std::vector<int>> groups;
    for(size_t i=0;i<fine.cells.size();++i){const auto& c=fine.cells[i];
        if(!preserve.count(c.source_cell))groups[{c.source_cell,int(std::floor((c.x-ox)/span)),int(std::floor((c.z-oz)/span))}].push_back(int(i));
    }
    LocalMesh out=fine;out.cells.clear();out.faces.clear();std::vector<int> owner(fine.cells.size(),-1),local(fine.nodes.size(),-1);
    const double eps=1e-7;
    for(const auto& [key,cells]:groups){
        if(cells.size()<2)continue;
        const auto [source,xbin,zbin]=key;const double x0=ox+xbin*span,z0=oz+zbin*span;
        LocalCell c;c.source_cell=source;std::vector<int> vertices;bool regular=true;
        for(int old:cells){const auto& part=fine.cells[old];c.area+=part.area;
            for(int ti:part.triangles){const auto& t=fine.triangles[ti];c.triangles.push_back(ti);
                for(int v:{t.a,t.b,t.c}){const auto& n=fine.nodes[v];vertices.push_back(v);
                    if(portal[v] || n.x<x0-eps || n.x>x0+span+eps || n.z<z0-eps || n.z>z0+span+eps)regular=false;
                }
            }
        }
        // Only complete, convex squares have the adjacency used below. Their
        // area centroid and full exterior ring are known exactly.
        if(!regular || std::fabs(c.area-span*span)>1e-8*span*span)continue;
        std::sort(vertices.begin(),vertices.end());vertices.erase(std::unique(vertices.begin(),vertices.end()),vertices.end());
        if(!connected_sublevels(fine,vertices,local))continue;
        c.x=x0+.5*span;c.z=z0+.5*span;
        for(int v:vertices){const auto& n=fine.nodes[v];
            if(std::min({std::fabs(n.x-x0),std::fabs(n.x-x0-span),std::fabs(n.z-z0),std::fabs(n.z-z0-span)})<eps)c.vertices.push_back(v);
        }
        std::sort(c.vertices.begin(),c.vertices.end(),[&](int a,int b){return std::atan2(fine.nodes[a].z-c.z,fine.nodes[a].x-c.x)<std::atan2(fine.nodes[b].z-c.z,fine.nodes[b].x-c.x);});
        const int id=int(out.cells.size());for(int old:cells)owner[old]=id;out.cells.push_back(std::move(c));
    }
    for(size_t k=0;k<fine.cells.size();++k)if(owner[k]<0){owner[k]=int(out.cells.size());out.cells.push_back(fine.cells[k]);}
    for(auto& t:out.triangles)t.cell=owner[t.cell];
    for(auto edge:fine.faces){edge.a=owner[edge.a];if(edge.b>=0)edge.b=owner[edge.b];if(edge.a==edge.b)continue;
        const auto& c=out.cells[edge.a];const auto& u=out.nodes[edge.u];const auto& v=out.nodes[edge.v];
        const double x=edge.b>=0?out.cells[edge.b].x:(u.x+v.x)*.5,z=edge.b>=0?out.cells[edge.b].z:(u.z+v.z)*.5;
        edge.distance=std::hypot(c.x-x,c.z-z);if(!(edge.distance>0))throw std::runtime_error("water aggregation: coincident control centres");
        out.faces.push_back(edge);
    }
    return out;
}
}
