#include "skyisle/island/local_watershed.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace skyisle::island {
namespace {
using Basis=std::array<double,3>;
Basis vertex_basis(const LocalMesh& parent,const LocalTriangle& triangle,const LocalNode& p){
    const auto& a=parent.nodes[triangle.a];const auto& b=parent.nodes[triangle.b];const auto& c=parent.nodes[triangle.c];
    const double bx=b.x-a.x,bz=b.z-a.z,cx=c.x-a.x,cz=c.z-a.z,px=p.x-a.x,pz=p.z-a.z,det=bx*cz-cx*bz;
    const double u=(px*cz-cx*pz)/det,v=(bx*pz-px*bz)/det;
    return {1-u-v,u,v};
}
bool inside(const Basis& b){return std::min({b[0],b[1],b[2]})>=-1e-10;}
}
LocalTerrainProjection local_project_terrain(const LocalMesh& parent,LocalMesh& target){
    if(parent.island!=target.island || parent.source_res!=target.source_res || parent.hydraulic || target.hydraulic)
        throw std::invalid_argument("terrain projection: expected matching solid source and target");
    std::unordered_map<int,std::vector<int>> quads;
    for(size_t i=0;i<parent.triangles.size();++i)quads[parent.cells[parent.triangles[i].cell].source_cell].push_back(int(i));
    LocalTerrainProjection out;out.vertices.resize(target.nodes.size(),{-1,-1,-1});out.weights.resize(target.nodes.size());
    std::vector<std::array<double,2>> field(target.nodes.size());std::vector<Basis> integral(parent.cells.size());
    for(const auto& cell:target.cells){
        const auto found=quads.find(cell.source_cell);if(found==quads.end())throw std::invalid_argument("terrain projection: unmatched target quad");
        for(int ti:cell.triangles){const auto& child=target.triangles[ti];const std::array<int,3> ids{child.a,child.b,child.c};
            std::array<Basis,3> basis;int source=-1;
            for(int candidate:found->second){const auto& t=parent.triangles[candidate];
                int j=0;for(;j<3;++j){basis[j]=vertex_basis(parent,t,target.nodes[ids[j]]);if(!inside(basis[j]))break;}
                if(j==3){source=candidate;break;}
            }
            if(source<0)throw std::invalid_argument("terrain projection: a target face crosses a parent triangle boundary");
            const auto& tri=parent.triangles[source];auto& total=integral[tri.cell];total[0]+=child.area;
            for(int j=0;j<3;++j){const int k=ids[j];
                if(out.vertices[k][0]<0){out.vertices[k]={tri.a,tri.b,tri.c};auto& w=out.weights[k];w=basis[j];
                    for(auto& a:w)a=std::max(0.,a);const double sum=w[0]+w[1]+w[2];
                    for(int t=0;t<3;++t){w[t]/=sum;const auto& n=parent.nodes[out.vertices[k][t]];field[k][0]+=w[t]*n.rock;field[k][1]+=w[t]*n.soil;}
                    if(field[k][0]<target.nodes[k].floor-1e-8 || field[k][1]<0)throw std::invalid_argument("terrain projection: source material outside target bounds");
                }
                total[1]+=child.area*field[k][0]/3;total[2]+=child.area*field[k][1]/3;
            }
        }
    }
    for(size_t i=0;i<parent.cells.size();++i){const auto& cell=parent.cells[i];const auto& got=integral[i];
        Basis expected{cell.area,0.,0.};
        for(int ti:cell.triangles){const auto& t=parent.triangles[ti];for(int k:{t.a,t.b,t.c}){expected[1]+=t.area*parent.nodes[k].rock/3;expected[2]+=t.area*parent.nodes[k].soil/3;}}
        for(int j=0;j<3;++j)if(std::fabs(got[j]-expected[j])>1e-9*std::max(1.,std::fabs(expected[j])))throw std::invalid_argument("terrain projection: source and target disagree on a physical cell integral");
        out.max_quad_rock_error_m3=std::max(out.max_quad_rock_error_m3,std::fabs(got[1]-expected[1]));
        out.max_quad_soil_error_m3=std::max(out.max_quad_soil_error_m3,std::fabs(got[2]-expected[2]));
    }
    for(size_t k=0;k<target.nodes.size();++k)if(out.vertices[k][0]<0)throw std::invalid_argument("terrain projection: unrepresented target vertex");
    for(size_t k=0;k<target.nodes.size();++k){target.nodes[k].rock=field[k][0];target.nodes[k].soil=field[k][1];}
    target.porosity=parent.porosity;
    return out;
}
}
