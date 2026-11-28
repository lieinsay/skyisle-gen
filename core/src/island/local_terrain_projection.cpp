#include "skyisle/island/local_watershed.hpp"
#include "skyisle/island/local_passages.hpp"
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

LocalMappedPassages local_project_passages(const LocalMesh& source, const LocalMesh& target,
        const LocalTerrainProjection& projection, const LocalMappedPassages& native_passages) {
    if (target.nodes.size() != projection.vertices.size() || target.nodes.size() != projection.weights.size()) {
        throw std::invalid_argument("passage projection: target does not match the terrain projection");
    }
    struct CoveredBudget {
        double area = 0;
        double soil = 0;
    };
    LocalMappedPassages projected = native_passages;
    std::vector<int> owner(source.nodes.size(), -1), exact(source.nodes.size(), -1);
    std::vector<CoveredBudget> expected(projected.pipes.size()), actual(projected.pipes.size());
    for (size_t index = 0; index < projected.pipes.size(); ++index) {
        auto& pipe = projected.pipes[index];
        if (!pipe.covered_weights.empty() || !pipe.covered_soil_per_area.empty()) {
            throw std::invalid_argument("passage projection: expected native cover");
        }
        for (int node : pipe.covered_nodes) {
            if (owner.at(node) >= 0) throw std::invalid_argument("passage projection: duplicate native cover");
            owner[node] = static_cast<int>(index);
            expected[index].area += source.nodes[node].area;
            expected[index].soil += source.nodes[node].area * source.nodes[node].soil;
        }
        pipe.covered_nodes.clear();
    }

    for (size_t node = 0; node < target.nodes.size(); ++node) {
        const auto& vertices = projection.vertices[node];
        const auto& weights = projection.weights[node];
        std::array<int,3> owners;
        for (size_t corner = 0; corner < vertices.size(); ++corner) {
            const int vertex = vertices[corner];
            owners[corner] = owner.at(vertex);
            if (weights[corner] >= 1. - 1e-10 &&
                    std::hypot(source.nodes[vertex].x - target.nodes[node].x,
                               source.nodes[vertex].z - target.nodes[node].z) <= 1e-7) {
                exact[vertex] = static_cast<int>(node);
            }
        }
        for (size_t corner = 0; corner < owners.size(); ++corner) {
            const int index = owners[corner];
            if (index < 0 || weights[corner] <= 0) continue;
            double fraction = 0, soil = 0;
            for (size_t j = corner; j < owners.size(); ++j) {
                if (owners[j] == index) {
                    fraction += weights[j];
                    soil += weights[j] * source.nodes[vertices[j]].soil;
                    owners[j] = -1;
                }
            }
            auto& pipe = projected.pipes[index];
            pipe.covered_nodes.push_back(static_cast<int>(node));
            pipe.covered_weights.push_back(fraction);
            pipe.covered_soil_per_area.push_back(soil);
            actual[index].area += fraction * target.nodes[node].area;
            actual[index].soil += soil * target.nodes[node].area;
        }
    }

    auto remap = [&](int vertex) {
        const int mapped = exact.at(vertex);
        if (mapped < 0) throw std::invalid_argument("passage projection: target dropped a native portal");
        return mapped;
    };
    auto agrees = [](double observed, double initial) {
        return std::abs(observed - initial) <= 1e-6 + 1e-11 * initial;
    };
    for (size_t index = 0; index < projected.pipes.size(); ++index) {
        auto& pipe = projected.pipes[index];
        pipe.inlet_node = remap(pipe.inlet_node);
        pipe.spring_node = remap(pipe.spring_node);
        if (!agrees(actual[index].area, expected[index].area) || !agrees(actual[index].soil, expected[index].soil)) {
            throw std::invalid_argument("passage projection: recharge footprint or soil stock changed");
        }
    }
    for (int& portal : projected.portal_nodes) portal = remap(portal);
    std::sort(projected.portal_nodes.begin(), projected.portal_nodes.end());
    return projected;
}

RegisteredRockProjection apply_registered_rock(const LocalMesh& survey,const std::vector<double>& correction,LocalMesh& target) {
    if(survey.island!=target.island || survey.source_res!=target.source_res || survey.hydraulic || target.hydraulic ||
       correction.size()!=survey.nodes.size())throw std::invalid_argument("registered rock: incompatible survey");
    struct Quad {
        std::vector<int> source,target_faces;
        double area=0,target_area=0,expected=0,got=0,absolute=0,up=0,down=0,factor=0;
    };
    std::unordered_map<int,Quad> quads;
    for(size_t k=0;k<correction.size();++k) {
        if(!std::isfinite(correction[k]) || (survey.nodes[k].boundary && correction[k]!=0.))
            throw std::invalid_argument("registered rock: invalid source adjustment");
    }
    for(size_t i=0;i<survey.triangles.size();++i) {
        const auto& t=survey.triangles[i];auto& q=quads[survey.cells[t.cell].source_cell];
        q.source.push_back(int(i));q.area+=t.area;
        for(int id:{t.a,t.b,t.c}){q.expected+=t.area*correction[id]/3.;q.absolute+=t.area*std::abs(correction[id])/3.;}
    }
    struct Sample {double delta=0,lo=0,hi=0;int owner=-1;bool measured=false;};
    std::vector<Sample> values(target.nodes.size());
    std::vector<bool> shared(survey.nodes.size(),false);
    for(size_t i=0;i<target.triangles.size();++i) {
        const auto& t=target.triangles[i];
        const int cell=target.cells[t.cell].source_cell;const auto found=quads.find(cell);
        if(found==quads.end())throw std::invalid_argument("registered rock: unmatched target support");
        auto& q=found->second;q.target_area+=t.area;q.target_faces.push_back(int(i));
        for(int id:{t.a,t.b,t.c}) {
            auto& p=values[id];const auto& n=target.nodes[id];
            if(p.owner==-1) {
                bool covered=false;
                for(int j:q.source) {
                    const auto& src=survey.triangles[j];auto weight=vertex_basis(survey,src,n);
                    if(!inside(weight))continue;
                    const double d[]={correction[src.a],correction[src.b],correction[src.c]};
                    for(auto& v:weight)v=std::clamp(v,0.,1.);
                    const double sum=weight[0]+weight[1]+weight[2];
                    p.delta=(weight[0]*d[0]+weight[1]*d[1]+weight[2]*d[2])/sum;
                    p.lo=std::max(n.floor-n.rock,std::min({d[0],d[1],d[2]}));
                    p.hi=std::max({d[0],d[1],d[2]});
                    const auto largest=std::max_element(weight.begin(),weight.end());
                    p.measured=*largest>=1.-1e-10;
                    if(p.measured)shared[std::array<int,3>{src.a,src.b,src.c}[largest-weight.begin()]]=true;
                    if(p.lo>p.hi+1e-8 || (p.measured && p.delta<p.lo-1e-8))
                        throw std::invalid_argument("registered rock: adjustment crosses the rock floor");
                    p.delta=std::clamp(p.delta,std::min(p.lo,p.hi),p.hi);
                    p.owner=cell;covered=true;break;
                }
                if(!covered)throw std::invalid_argument("registered rock: target vertex outside survey");
            } else if(p.owner!=cell)p.owner=-2;
            q.got+=t.area*p.delta/3.;
        }
    }
    // Different adaptive transition diagonals need not be nested away from a
    // surveyed outcrop. Remap the adjustment alone. On a nonmatching support,
    // only unmeasured interior nodes may compensate a volume discrepancy, and
    // only within the measured local range. Shared vertices remain exact.
    for(size_t i=0;i<values.size();++i) {
        const auto& p=values[i];if(p.owner<0 || p.measured || target.nodes[i].boundary)continue;
        auto& q=quads.at(p.owner);const double a=target.nodes[i].area;
        q.up+=(p.hi-p.delta)*a;q.down+=(p.delta-p.lo)*a;
    }
    RegisteredRockProjection result;
    for(auto& item:quads) {
        auto& q=item.second;
        if(std::abs(q.area-q.target_area)>1e-9*std::max(1.,q.area))
            throw std::invalid_argument("registered rock: different source and target footprints");
        const double error=q.expected-q.got,tol=1e-7+1e-10*q.absolute;
        if(std::abs(error)>tol) {
            const double room=error>0?q.up:q.down;
            if(room<=0. || std::abs(error)>room+tol)
                throw std::invalid_argument("registered rock: target lacks interior support for conservative transfer");
            q.factor=std::clamp(error/room,-1.,1.);++result.adjusted_quads;
        }
        q.got=0.;
    }
    for(size_t i=0;i<values.size();++i) {
        auto& p=values[i];const auto& n=target.nodes[i];
        if(p.owner==-1 || (n.boundary && std::abs(p.delta)>1e-8))
            throw std::invalid_argument("registered rock: target boundary differs");
        if(p.owner>=0 && !p.measured && !n.boundary) {
            const double f=quads.at(p.owner).factor;
            const double adjustment=f*(f>0?p.hi-p.delta:p.delta-p.lo);
            p.delta+=adjustment;
            result.maximum_redistribution_m=std::max(result.maximum_redistribution_m,std::abs(adjustment));
        }
    }
    for(const auto& t:target.triangles) {
        auto& q=quads.at(target.cells[t.cell].source_cell);
        for(int id:{t.a,t.b,t.c})q.got+=t.area*values[id].delta/3.;
    }
    for(const auto& item:quads) {
        const auto& q=item.second;const double error=std::abs(q.expected-q.got);
        if(error>1e-7+1e-10*q.absolute)throw std::runtime_error("registered rock: unclosed native rock budget");
        result.max_native_volume_error_m3=std::max(result.max_native_volume_error_m3,error);
    }
    // Even a conservative coarsening may cancel two neighbouring outcrops. Every
    // original observation must be recoverable on the target's linear surface.
    for(const auto& t:survey.triangles)for(int id:{t.a,t.b,t.c}) {
        if(shared[id])continue;
        const auto& p=survey.nodes[id];
        const auto& q=quads.at(survey.cells[t.cell].source_cell);
        bool found=false;
        for(int i:q.target_faces) {
            const auto& face=target.triangles[i];const auto w=vertex_basis(target,face,p);
            if(!inside(w))continue;
            const double actual=w[0]*values[face.a].delta+w[1]*values[face.b].delta+w[2]*values[face.c].delta;
            if(std::abs(actual-correction[id])>1e-8)
                throw std::invalid_argument("registered rock: target cannot represent an original observation");
            found=true;break;
        }
        if(!found)throw std::invalid_argument("registered rock: missing original observation");
        shared[id]=true;
    }
    for(size_t i=0;i<values.size();++i)target.nodes[i].rock+=values[i].delta;
    return result;
}
}
