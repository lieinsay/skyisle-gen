#include "skyisle/island/bank_curve.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace skyisle::island {
namespace {
using Box=std::array<double,4>;
using Bin=std::pair<int,int>;
using Corner=std::array<int,3>;
using Weights=std::array<double,3>;
double ground(const LocalNode& n){return n.rock+n.soil;}
uint64_t edge_key(int a,int b){return (uint64_t(uint32_t(std::min(a,b)))<<32)|uint32_t(std::max(a,b));}
double cross(double ax,double az,double bx,double bz){return ax*bz-az*bx;}
Box box(const LocalNode& a,const LocalNode& b,const LocalNode& c){
    return {std::min({a.x,b.x,c.x}),std::min({a.z,b.z,c.z}),std::max({a.x,b.x,c.x}),std::max({a.z,b.z,c.z})};
}
bool meets(const Box& a,const Box& b){return a[0]<=b[2] && a[2]>=b[0] && a[1]<=b[3] && a[3]>=b[1];}
template<class F> void visit_bins(const Box& b,double size,F visit){
    for(int x=int(std::floor(b[0]/size));x<=int(std::floor(b[2]/size));++x)
        for(int z=int(std::floor(b[1]/size));z<=int(std::floor(b[3]/size));++z)visit(Bin{x,z});
}
bool barycentric(const LocalMesh& m,const LocalTriangle& t,double x,double z,Weights& p){
    const auto& a=m.nodes[t.a];const auto& b=m.nodes[t.b];const auto& c=m.nodes[t.c];
    const double det=cross(b.x-a.x,b.z-a.z,c.x-a.x,c.z-a.z);
    p[1]=cross(x-a.x,z-a.z,c.x-a.x,c.z-a.z)/det;
    p[2]=cross(b.x-a.x,b.z-a.z,x-a.x,z-a.z)/det;p[0]=1.-p[1]-p[2];
    return std::min({p[0],p[1],p[2]})>=-1e-9;
}
LocalNode interpolate(const LocalMesh& m,Corner ids,Weights p,int source){
    LocalNode n;n.source_cell=source;
    for(int i=0;i<3;++i){const auto& v=m.nodes[ids[i]];const double a=p[i];
        n.x+=a*v.x;n.z+=a*v.z;n.rock+=a*v.rock;n.soil+=a*v.soil;n.top+=a*v.top;n.floor+=a*v.floor;
        n.rain_mm+=a*v.rain_mm;n.runoff_mm+=a*v.runoff_mm;n.pet_mm+=a*v.pet_mm;n.bfi+=a*v.bfi;
    }
    return n;
}
struct Inverse {double x,z,jacobian,datum,shoulder;};
bool inverse(const BankBend& b,const LocalNode& v,Inverse& source){
    const double x=v.x-.5*(b.a.x+b.b.x),z=v.z-.5*(b.a.z+b.b.z);
    const double q=(x*b.dx+z*b.dz)/b.half_span;
    if(std::abs(q)>=1.)return false;
    // Between equal-distance trim points the quadratic Bezier has a linear
    // chord coordinate. The wider mobile ribbon tapers back to the fixed bed.
    const double old_n=b.sag*(1.-std::abs(q)),new_n=.5*b.sag*(1.-q*q);
    const double shift=new_n-old_n,width=2.*std::abs(b.sag)*(1.-std::abs(q));
    const double target=(z*b.dx-x*b.dz-old_n)/width;
    if(std::abs(target)>=1.)return false;
    double lo=-1.,hi=1.;
    for(int step=0;step<40;++step){
        const double u=.5*(lo+hi),t=1.-u*u;
        if(u+shift/width*t*t<target)lo=u;else hi=u;
    }
    const double u=.5*(lo+hi),offset=(u-target)*width;
    const double flank=u*u*(1.-u*u)*(1.-u*u);
    source={v.x-offset*b.dz,v.z+offset*b.dx,1.-4.*shift/width*u*(1.-u*u),
            b.control.height+std::abs(q)*((q<0?b.a.height:b.b.height)-b.control.height),
            6.75*flank*(1.-q*q)*(1.-q*q)};
    return true;
}
bool critical(const LocalMesh& m,int k){
    const auto& a=m.nodes[k];std::vector<std::pair<double,bool>> sides;
    for(int i=m.offsets[k];i<m.offsets[k+1];++i){
        const auto& b=m.nodes[m.adjacent[i]];
        if(ground(a)!=ground(b))sides.emplace_back(std::atan2(b.z-a.z,b.x-a.x),ground(b)>ground(a));
    }
    std::sort(sides.begin(),sides.end());int turns=0;
    for(size_t i=0;i<sides.size();++i)turns+=sides[i].second!=sides[(i+1)%sides.size()].second;
    return turns!=2;
}

// Insert the bank itself in the source triangulation. Additional samples
// on both flanks resolve the mobile cover without refining a whole island.
// Parent hydraulic ownership and all pre-existing mesh edges are respected.
class Breaklines {
    static constexpr double eps=1e-7; // metres, used only to identify coincident construction vertices
    const LocalMesh& base;
    LocalMesh& mesh;
    std::vector<int>& parent;
    const std::map<Bin,std::vector<int>>& bins;
    double size;
    std::unordered_map<int,std::vector<int>> parts;
    std::unordered_map<uint64_t,int> splits;
    struct Hit {int tri,side;};

    std::vector<int> parents_at(const Box& bounds)const{
        std::vector<int> out;
        visit_bins(bounds,size,[&](Bin key){auto s=bins.find(key);if(s!=bins.end())out.insert(out.end(),s->second.begin(),s->second.end());});
        std::sort(out.begin(),out.end());out.erase(std::unique(out.begin(),out.end()),out.end());return out;
    }
    void replace(int i,Corner ids,bool append){
        const int old=parent[i];LocalTriangle t{ids[0],ids[1],ids[2],mesh.triangles[i].cell,0.};
        if(append){
            parts.at(old).push_back(int(mesh.triangles.size()));mesh.triangles.push_back(t);parent.push_back(old);
        }else mesh.triangles[i]=t;
    }
    int insert(double x,double z){
        std::vector<Hit> hits;Weights weights{};int owner=-1;
        for(int p:parents_at({x-eps,z-eps,x+eps,z+eps})){
            const auto& macro=base.triangles[p];
            Weights original;
            if(!barycentric(base,macro,x,z,original))continue;
            const auto loc=parts.find(p);if(loc==parts.end())continue;
            for(int i:loc->second){
                const auto& t=mesh.triangles[i];const Corner v{t.a,t.b,t.c};
                double sides[3];int on=-1;
                for(int j=0;j<3;++j){
                    const auto& a=mesh.nodes[v[j]];const auto& b=mesh.nodes[v[(j+1)%3]];
                    if(std::hypot(x-a.x,z-a.z)<=eps)return v[j];
                    const double dx=b.x-a.x,dz=b.z-a.z;
                    sides[j]=cross(dx,dz,x-a.x,z-a.z)/std::hypot(dx,dz);
                    if(std::abs(sides[j])<=eps)on=j;
                }
                if(*std::min_element(sides,sides+3)<-eps && *std::max_element(sides,sides+3)>eps)continue;
                hits.push_back({i,on});owner=p;weights=original;
            }
        }
        if(hits.empty())return -1;
        uint64_t split_edge=0;bool edge=false;
        for(auto h:hits)if(h.side>=0){
            const auto& t=mesh.triangles[h.tri];const Corner v{t.a,t.b,t.c};
            split_edge=edge_key(v[h.side],v[(h.side+1)%3]);edge=true;break;
        }
        const auto& t=base.triangles[owner];
        auto node=interpolate(base,{t.a,t.b,t.c},weights,base.cells[t.cell].source_cell);
        node.x=x;node.z=z;const int index=int(mesh.nodes.size());mesh.nodes.push_back(node);
        if(edge)splits[split_edge]=index;
        for(auto h:hits){
            const auto t0=mesh.triangles[h.tri];const Corner v{t0.a,t0.b,t0.c};
            if(edge){
                if(h.side<0 || edge_key(v[h.side],v[(h.side+1)%3])!=split_edge)continue;
                const int a=v[h.side],b=v[(h.side+1)%3],c=v[(h.side+2)%3];
                replace(h.tri,{a,index,c},true);replace(h.tri,{index,b,c},false);
            }else{
                replace(h.tri,{v[0],v[1],index},true);replace(h.tri,{v[1],v[2],index},true);
                replace(h.tri,{v[2],v[0],index},false);break;
            }
        }
        return index;
    }
    void constrain(int a,int b) {
        if(a<0 || b<0 || a==b)return;
        const auto p=mesh.nodes[a],q=mesh.nodes[b];const double dx=q.x-p.x,dz=q.z-p.z,len=std::hypot(dx,dz);
        const Box bounds{std::min(p.x,q.x)-eps,std::min(p.z,q.z)-eps,std::max(p.x,q.x)+eps,std::max(p.z,q.z)+eps};
        const auto local=parents_at(bounds);
        std::vector<int> crossed;std::unordered_map<uint64_t,int> cuts;
        auto side=[&](int k){const auto& v=mesh.nodes[k];const double d=cross(dx,dz,v.x-p.x,v.z-p.z)/len;
            return std::abs(d)<=eps?0.:d;};
        for(int macro:local){
            const auto it=parts.find(macro);if(it==parts.end())continue;
            const auto& orig=base.triangles[macro];
            if(!meets(box(base.nodes[orig.a],base.nodes[orig.b],base.nodes[orig.c]),bounds))continue;
            for(int ti:it->second){
                const auto t=mesh.triangles[ti];const Corner v{t.a,t.b,t.c};bool hit=false;
                for(int k=0;k<3;++k){
                    const int u=v[k],w=v[(k+1)%3];const double du=side(u),dw=side(w);
                    if(du*dw>=0.)continue;
                    const double f=du/(du-dw),x=mesh.nodes[u].x+f*(mesh.nodes[w].x-mesh.nodes[u].x),
                                 z=mesh.nodes[u].z+f*(mesh.nodes[w].z-mesh.nodes[u].z);
                    const double along=((x-p.x)*dx+(z-p.z)*dz)/len;
                    if(along<=eps || along>=len-eps)continue;
                    hit=true;const auto key=edge_key(u,w);
                    if(!cuts.count(key)){
                        auto node=interpolate(mesh,{u,w,w},{1.-f,f,0.},base.cells[t.cell].source_cell);
                        node.x=x;node.z=z;const int n=int(mesh.nodes.size());mesh.nodes.push_back(node);
                        cuts[key]=n;splits[key]=n;
                    }
                }
                if(hit)crossed.push_back(ti);
            }
        }
        for(int i:crossed){
            const auto t=mesh.triangles[i];const Corner v{t.a,t.b,t.c};std::vector<Corner> pieces;
            for(double sign:{1.,-1.}){
                std::vector<int> polygon;
                for(int k=0;k<3;++k){
                    const int u=v[k],w=v[(k+1)%3];
                    if(sign*side(u)>=0.)polygon.push_back(u);
                    const auto it=cuts.find(edge_key(u,w));
                    if(it!=cuts.end())polygon.push_back(it->second);
                }
                for(size_t j=1;j+1<polygon.size();++j)pieces.push_back({polygon[0],polygon[j],polygon[j+1]});
            }
            if(pieces.size()<2)throw std::runtime_error("bank curve: unclosed chord split");
            for(size_t j=1;j<pieces.size();++j)replace(i,pieces[j],true);
            replace(i,pieces[0],false);
        }
    }
    void expand(int a,int b,std::vector<int>& out)const{
        const auto it=splits.find(edge_key(a,b));
        if(it==splits.end()){out.push_back(a);return;}
        expand(a,it->second,out);expand(it->second,b,out);
    }
public:
    Breaklines(const LocalMesh& source,LocalMesh& target,std::vector<int>& parents,
               const std::map<Bin,std::vector<int>>& lookup,double bin):
        base(source),mesh(target),parent(parents),bins(lookup),size(bin){
        for(const auto& bin_faces:bins)for(int i:bin_faces.second)parts.try_emplace(i);
        for(size_t i=0;i<parent.size();++i){auto it=parts.find(parent[i]);if(it!=parts.end())it->second.push_back(int(i));}
    }
    size_t add(const BankCurvePlan& plan,int resolution){
        size_t total=0;
        for(const auto& bend:plan.bends){
            const int steps=std::max(4,resolution+(resolution%2));std::vector<int> axis;
            const double mx=(bend.a.x+bend.b.x)*.5,mz=(bend.a.z+bend.b.z)*.5;
            for(int j=0;j<=steps;++j){
                const double q=2.*j/steps-1.,old=bend.sag*(1.-std::abs(q)),shift=.5*bend.sag*(1.-q*q)-old;
                const double width=2.*std::abs(bend.sag)*(1.-std::abs(q));
                for(double u:{-1.,-.75,-.5,-.25,0.,.25,.5,.75,1.}){
                    const double v=old+width*u+shift*(1.-u*u)*(1.-u*u);
                    const int k=insert(mx+q*bend.half_span*bend.dx-v*bend.dz,mz+q*bend.half_span*bend.dz+v*bend.dx);
                    if(u==0.)axis.push_back(k);
                }
            }
            for(size_t j=1;j<axis.size();++j)if(axis[j-1]>=0 && axis[j]>=0){constrain(axis[j-1],axis[j]);++total;}
        }
        for(const auto& ribbon:plan.ribbons){
            const int steps=int(ribbon.sections.size()-1)*resolution;
            std::vector<std::vector<int>> stations(ribbon.sections.size());
            for(double factor:{-1.,-.75,-.5,-.25,0.,.25,.5,.75,1.}){
                int previous=-1;
                for(int j=0;j<=steps;++j){
                    const double s=ribbon.sections.front().s+(ribbon.sections.back().s-ribbon.sections.front().s)*j/steps;
                    const auto p=ribbon.position(s,factor*ribbon.width);const int node=insert(p[0],p[1]);
                    if(j%resolution==0)stations[j/resolution].push_back(node);
                    if(previous>=0 && node>=0){constrain(previous,node);++total;}
                    previous=node;
                }
            }
            for(const auto& row:stations)for(size_t i=1;i<row.size();++i)constrain(row[i-1],row[i]);
        }
        for(const auto& axis:plan.section_axes){
            const auto& ribbon=plan.ribbons[axis.left];const double start=axis.stations.front()[0];
            const int steps=int(axis.stations.size()-1)*resolution;int previous=-1;
            for(int i=0;i<=steps;++i){
                const double s=start+i*ribbon.spacing/resolution;const auto p=axis.position(plan.ribbons,s);
                const int node=insert(p[0],p[1]);if(i && previous>=0 && node>=0){constrain(previous,node);++total;}previous=node;
            }
        }
        for(auto& cell:mesh.cells){
            std::vector<int> perimeter;
            for(size_t j=0;j<cell.vertices.size();++j)
                expand(cell.vertices[j],cell.vertices[(j+1)%cell.vertices.size()],perimeter);
            cell.vertices=std::move(perimeter);cell.triangles.clear();cell.area=0.;
        }
        for(auto& p:mesh.nodes)p.area=0.;
        for(size_t i=0;i<mesh.triangles.size();++i){
            auto& t=mesh.triangles[i];const auto& a=mesh.nodes[t.a];const auto& b=mesh.nodes[t.b];const auto& c=mesh.nodes[t.c];
            t.area=.5*std::abs(cross(b.x-a.x,b.z-a.z,c.x-a.x,c.z-a.z));
            if(!(t.area>0.))throw std::runtime_error("bank curve: degenerate constrained face");
            auto& cell=mesh.cells[t.cell];cell.area+=t.area;cell.triangles.push_back(int(i));
            for(int k:{t.a,t.b,t.c})mesh.nodes[k].area+=t.area/3.;
        }
        std::vector<LocalFace> faces;faces.reserve(mesh.faces.size());
        for(const auto& f:mesh.faces){
            std::vector<int> nodes;expand(f.u,f.v,nodes);nodes.push_back(f.v);
            for(size_t j=1;j<nodes.size();++j){
                const auto& a=mesh.nodes[nodes[j-1]];const auto& b=mesh.nodes[nodes[j]];
                const double d=f.b>=0?f.distance:std::hypot(mesh.cells[f.a].x-.5*(a.x+b.x),mesh.cells[f.a].z-.5*(a.z+b.z));
                faces.push_back({f.a,f.b,nodes[j-1],nodes[j],std::hypot(a.x-b.x,a.z-b.z),d});
            }
        }
        mesh.faces=std::move(faces);
        return total;
    }
};
}

BankBedChange realize_bank_curves(const LocalMesh& original,const BankCurvePlan& plan,int resolution) {
    if(!original.hydraulic || resolution<2 || resolution>64 || plan.source_geometry!=bank_source_identity(original))
        throw std::invalid_argument("bank curves: invalid hydraulic base or subdivision");
    constexpr int n=4;
    BankBedChange result;
    if(plan.bends.empty() && plan.rock_profiles.empty() && plan.ribbons.empty()){
        result.mesh=original;result.parent_face.resize(original.triangles.size());
        std::iota(result.parent_face.begin(),result.parent_face.end(),0);return result;
    }
    const double bin=original.source_res/4.;
    std::vector<Box> disks;std::map<Bin,std::vector<int>> bends,source_faces;
    for(size_t i=0;i<plan.bends.size();++i){
        const auto& b=plan.bends[i];const double x=b.control.x,z=b.control.z,r=b.radius;
        disks.push_back({x-r,z-r,x+r,z+r});visit_bins(disks.back(),bin,[&](Bin k){bends[k].push_back(int(i));});
    }
    std::map<Bin,std::vector<int>> ribbon_bins;
    for(size_t i=0;i<plan.ribbons.size();++i)visit_bins(plan.ribbons[i].bounds,bin,[&](Bin k){ribbon_bins[k].push_back(int(i));});
    std::vector<uint8_t> refine(original.triangles.size());
    std::unordered_map<uint64_t,bool> curved_rock;
    for(const auto& e:plan.rock_profiles)curved_rock.emplace(edge_key(e.a,e.b),true);
    std::unordered_map<uint64_t,std::vector<int>> split;
    for(size_t i=0;i<original.triangles.size();++i){
        const auto& t=original.triangles[i];const auto bounds=box(original.nodes[t.a],original.nodes[t.b],original.nodes[t.c]);
        refine[i]=curved_rock.count(edge_key(t.a,t.b)) || curved_rock.count(edge_key(t.b,t.c)) || curved_rock.count(edge_key(t.c,t.a));
        visit_bins(bounds,bin,[&](Bin k){
            auto it=bends.find(k);auto ribbons=ribbon_bins.find(k);
            if(it==bends.end() && ribbons==ribbon_bins.end())return;
            source_faces[k].push_back(int(i));
            if(it!=bends.end())for(int j:it->second)if(meets(bounds,disks[j])){refine[i]=1;break;}
            if(ribbons!=ribbon_bins.end())for(int j:ribbons->second)if(meets(bounds,plan.ribbons[j].bounds)){refine[i]=1;break;}
        });
        if(refine[i])for(auto e:{edge_key(t.a,t.b),edge_key(t.b,t.c),edge_key(t.c,t.a)})split.try_emplace(e);
    }
    auto& target=result.mesh;
    target.island=original.island;target.refinement=original.refinement;target.source_res=original.source_res;
    target.strat=original.strat;target.porosity=original.porosity;target.hydraulic=true;
    target.hydraulic_split_cells=original.hydraulic_split_cells;target.nodes=original.nodes;
    for(auto& p:target.nodes){p.area=0.;p.boundary=false;}
    target.cells.resize(original.cells.size());
    auto add_node=[&](Corner ids,Weights p,int source){
        const int k=int(target.nodes.size());target.nodes.push_back(interpolate(original,ids,p,source));return k;
    };
    auto edge_node=[&](int a,int b,int j,int source){
        if(j==0)return a;if(j==n)return b;
        const auto key=edge_key(a,b);auto& ids=split.at(key);
        if(ids.empty()){
            const int low=std::min(a,b),high=std::max(a,b);
            for(int i=1;i<n;++i)ids.push_back(add_node({low,high,high},{double(n-i)/n,double(i)/n,0.},source));
        }
        return ids[(a<b?j:n-j)-1];
    };
    for(size_t i=0;i<original.cells.size();++i){
        const auto& before=original.cells[i];auto& after=target.cells[i];
        after.x=before.x;after.z=before.z;after.source_cell=before.source_cell;
        for(size_t j=0;j<before.vertices.size();++j){
            const int a=before.vertices[j],b=before.vertices[(j+1)%before.vertices.size()];
            after.vertices.push_back(a);
            if(split.count(edge_key(a,b)))for(int k=1;k<n;++k)after.vertices.push_back(edge_node(a,b,k,before.source_cell));
        }
    }
    auto face=[&](int a,int b,int c,int owner,int parent){
        const auto& p=target.nodes[a];const auto& q=target.nodes[b];const auto& r=target.nodes[c];
        const double area=.5*std::abs(cross(q.x-p.x,q.z-p.z,r.x-p.x,r.z-p.z));
        if(!(area>0.))throw std::runtime_error("bank curve: degenerate subtriangle");
        auto& cell=target.cells[owner];cell.triangles.push_back(int(target.triangles.size()));cell.area+=area;
        target.triangles.push_back({a,b,c,owner,area});result.parent_face.push_back(parent);
        for(int k:{a,b,c})target.nodes[k].area+=area/3.;
    };
    for(size_t ti=0;ti<original.triangles.size();++ti){
        const auto& t=original.triangles[ti];const Corner ids{t.a,t.b,t.c};const int source=original.cells[t.cell].source_cell;
        if(refine[ti]){
            ++result.refined_faces;
            std::vector<int> sites((n+1)*(n+1));
            auto at=[&](int i,int j)->int&{return sites[j*(n+1)+i];};
            for(int j=0;j<=n;++j)for(int i=0;i+j<=n;++i){
                if(j==0)at(i,j)=edge_node(t.a,t.b,i,source);
                else if(i==0)at(i,j)=edge_node(t.a,t.c,j,source);
                else if(i+j==n)at(i,j)=edge_node(t.b,t.c,j,source);
                else at(i,j)=add_node(ids,{double(n-i-j)/n,double(i)/n,double(j)/n},source);
            }
            for(int j=0;j<n;++j)for(int i=0;i+j<n;++i){
                face(at(i,j),at(i+1,j),at(i,j+1),t.cell,int(ti));
                if(i+j+1<n)face(at(i+1,j),at(i+1,j+1),at(i,j+1),t.cell,int(ti));
            }
        } else if(split.count(edge_key(t.a,t.b)) || split.count(edge_key(t.b,t.c)) || split.count(edge_key(t.c,t.a))){
            const int center=add_node(ids,{1./3,1./3,1./3},source);
            for(int j=0;j<3;++j){
                const int a=ids[j],b=ids[(j+1)%3];int last=a;
                if(split.count(edge_key(a,b)))for(int i=1;i<n;++i){
                    const int next=edge_node(a,b,i,source);face(center,last,next,t.cell,int(ti));last=next;
                }
                face(center,last,b,t.cell,int(ti));
            }
        }else face(t.a,t.b,t.c,t.cell,int(ti));
    }
    for(const auto& f:original.faces){
        const int steps=split.count(edge_key(f.u,f.v))?n:1;int last=f.u;
        for(int i=1;i<=steps;++i){
            const int next=i==steps?f.v:edge_node(f.u,f.v,i,original.cells[f.a].source_cell);
            const auto& a=target.nodes[last];const auto& b=target.nodes[next];
            const double length=std::hypot(a.x-b.x,a.z-b.z);
            const double dist=f.b>=0?f.distance:std::hypot(target.cells[f.a].x-.5*(a.x+b.x),target.cells[f.a].z-.5*(a.z+b.z));
            target.faces.push_back({f.a,f.b,last,next,length,dist});last=next;
        }
    }
    result.constrained_spans=Breaklines(original,target,result.parent_face,source_faces,bin).add(plan,resolution);
    reconstruct_bank_rock(original,plan,result);
    // Lift the old bed through the bounded change of plan coordinates. The
    // signed column relative to the surveyed grade transforms by 1/J. Its
    // integral on a ribbon fixed at the perimeter is unchanged. Limit to
    // actual cover above the immobile rock, then close the discrete sediment
    // budget separately at each bend (no transport from another bank).
    struct Change {int vertex,bend;double height,down,up;bool guide;};
    std::vector<Change> changes;
    std::vector<uint8_t> fixed(original.nodes.size());
    for(int k:plan.fixed_nodes)fixed.at(k)=1;
    const size_t nb=plan.bends.size();
    std::vector<double> cuts(nb),fills(nb),free_cut(nb),free_fill(nb),donor(nb),receiver(nb);
    std::vector<uint8_t> feasible(nb,1);
    for(size_t i=0;i<target.nodes.size();++i){
        const auto& v=target.nodes[i];
        const auto it=bends.find({int(std::floor(v.x/bin)),int(std::floor(v.z/bin))});if(it==bends.end())continue;
        for(int j:it->second){
            const auto& b=plan.bends[j];Inverse p;
            if(std::hypot(v.x-b.control.x,v.z-b.control.z)>b.radius || !inverse(b,v,p))continue;
            const double x=v.x-.5*(b.a.x+b.b.x),z=v.z-.5*(b.a.z+b.b.z);
            const double q=(x*b.dx+z*b.dz)/b.half_span;
            const int steps=std::max(4,resolution+(resolution%2));const double pos=(q+1.)*.5*steps;
            const double start=std::floor(pos)*2./steps-1.,end=start+2./steps,fraction=pos-std::floor(pos);
            const double chord=.5*b.sag*(1.-(1.-fraction)*start*start-fraction*end*end);
            const bool guide=std::abs(z*b.dx-x*b.dz-chord)<2e-7;
            if(v.soil<=0. || (i<original.nodes.size() && (fixed[i] || original.nodes[i].boundary || critical(original,int(i))))){
                if(guide && std::abs(ground(v)-p.datum)>1.e-7)feasible[j]=0;
                break;
            }
            const auto local=source_faces.find({int(std::floor(p.x/bin)),int(std::floor(p.z/bin))});
            if(local==source_faces.end())break;
            for(int parent:local->second){
                const auto& t=original.triangles[parent];Weights a;
                if(!barycentric(original,t,p.x,p.z,a))continue;
                const double old=a[0]*ground(original.nodes[t.a])+a[1]*ground(original.nodes[t.b])+a[2]*ground(original.nodes[t.c]);
                if(guide && p.datum<v.rock-1.e-8)feasible[j]=0;
                const double height=guide?p.datum:p.datum+(old-p.datum)/p.jacobian;
                const double correction=std::max(-v.soil,height-ground(v));
                const double g=ground(v),low=std::min(g,g+correction),high=std::max(g,g+correction);
                double floor=std::max(v.rock,std::min({ground(original.nodes[t.a]),ground(original.nodes[t.b]),ground(original.nodes[t.c])}));
                double ceiling=std::max({ground(original.nodes[t.a]),ground(original.nodes[t.b]),ground(original.nodes[t.c])});
                if(low>=p.datum)floor=std::max(floor,p.datum);
                if(high<=p.datum)ceiling=std::min(ceiling,p.datum);
                const double down=guide?0.:p.shoulder*std::max(0.,low-floor);
                const double up=guide?0.:p.shoulder*std::max(0.,ceiling-high);
                if(correction!=0. || down>0. || up>0.){
                    changes.push_back({int(i),j,correction,down,up,guide});
                    (correction>0?fills:cuts)[j]+=std::abs(correction)*v.area;
                    if(!guide)(correction>0?free_fill:free_cut)[j]+=std::abs(correction)*v.area;
                    donor[j]+=down*v.area;receiver[j]+=up*v.area;
                }
                break;
            }
            break;
        }
    }
    std::vector<double> cut_scale(nb,1.),fill_scale(nb,1.),remove(nb),add(nb),residual(nb);
    result.transferred_by_bend.resize(nb);
    for(size_t j=0;j<nb;++j){
        const double excess=fills[j]-cuts[j];
        const double need_cut=std::max(0.,excess-free_fill[j]),need_fill=std::max(0.,-excess-free_cut[j]);
        if(need_cut>donor[j]+1e-12 || need_fill>receiver[j]+1e-12)feasible[j]=0;
        if(donor[j]>0.)remove[j]=std::min(1.,need_cut/donor[j]);
        if(receiver[j]>0.)add[j]=std::min(1.,need_fill/receiver[j]);
        if(excess>0. && free_fill[j]>0.)fill_scale[j]=std::max(0.,1.-excess/free_fill[j]);
        if(excess<0. && free_cut[j]>0.)cut_scale[j]=std::max(0.,1.+excess/free_cut[j]);
    }
    for(const auto& c:changes){
        if(!feasible[c.bend])continue;
        auto& v=target.nodes[c.vertex];
        const double scale=c.guide?1.:(c.height>0?fill_scale[c.bend]:cut_scale[c.bend]);
        const double before=v.soil;v.soil=std::max(0.,before+c.height*scale-c.down*remove[c.bend]+c.up*add[c.bend]);
        const double delta=v.soil-before;residual[c.bend]+=delta*v.area;
        (delta>0?result.fill_m3:result.cut_m3)+=std::abs(delta)*v.area;
        if(delta>0)result.transferred_by_bend[c.bend]+=delta*v.area;
        result.max_change_m=std::max(result.max_change_m,std::abs(delta));
    }
    for(size_t i=0;i<residual.size();++i){
        result.active_bends+=result.transferred_by_bend[i]>0.;
        result.max_patch_residual_m3=std::max(result.max_patch_residual_m3,std::abs(residual[i]));
    }
    realize_bank_ribbons(original,plan,result);
    assemble_local_edges(target);
    std::vector<uint8_t> rim(target.nodes.size());
    for(const auto& f:target.faces)if(f.b<0)rim[f.u]=rim[f.v]=1;
    for(size_t i=0;i<target.nodes.size();++i)if(!(target.nodes[i].area>0.) || target.nodes[i].boundary!=bool(rim[i]))
        throw std::runtime_error("bank curve: an interior mesh edge is open or a vertex is unused");
    for(size_t i=0;i<target.cells.size();++i)
        if(std::abs(target.cells[i].area-original.cells[i].area)>1e-8*std::max(1.,original.cells[i].area))
            throw std::runtime_error("bank curve: inconsistent cell footprint");
    return result;
}

LocalMappedPassages bank_curve_passages(const LocalMesh& solid,const LocalMesh& target,const std::vector<int>& parents,
                                        const Config& config,double specific_yield,double ground_speed_m_s) {
    if(solid.island!=target.island || parents.size()!=target.triangles.size() || solid.nodes.size()>target.nodes.size())
        throw std::invalid_argument("curve groundwater: bed and refinement do not match");
    LocalTerrainProjection projection;
    projection.vertices.resize(target.nodes.size(),{-1,-1,-1});projection.weights.resize(target.nodes.size());
    std::vector<double> native_soil(target.nodes.size());
    for(size_t ti=0;ti<parents.size();++ti){
        const auto& t=solid.triangles.at(parents[ti]);const auto& child=target.triangles[ti];
        for(int k:{child.a,child.b,child.c}){
            if(projection.vertices[k][0]>=0)continue;
            const auto& v=target.nodes[k];Weights p;
            if(!barycentric(solid,t,v.x,v.z,p))throw std::invalid_argument("curve groundwater: invalid source triangle");
            for(auto& weight:p)weight=std::clamp(weight,0.,1.);
            const double sum=p[0]+p[1]+p[2];for(auto& weight:p)weight/=sum;
            projection.vertices[k]={t.a,t.b,t.c};projection.weights[k]=p;
            native_soil[k]=p[0]*solid.nodes[t.a].soil+p[1]*solid.nodes[t.b].soil+p[2]*solid.nodes[t.c].soil;
        }
    }
    auto mapped=local_project_passages(solid,target,projection,local_map_passages(solid,config,specific_yield,ground_speed_m_s));
    for(auto& pipe:mapped.pipes)for(size_t j=0;j<pipe.covered_nodes.size();++j){
        const int node=pipe.covered_nodes[j];
        auto& fraction=pipe.covered_weights[j];
        if(!(fraction>0. && fraction<=1.+4.*std::numeric_limits<double>::epsilon()))
            throw std::runtime_error("curve groundwater: invalid projected cover fraction");
        fraction=std::min(fraction,1.);
        // Keep the actual geographical share. The pore stock follows the
        // changed finite cover on the new source; rock and portal positions stay fixed.
        pipe.covered_soil_per_area[j]=native_soil[node]>0.?
            pipe.covered_soil_per_area[j]*target.nodes[node].soil/native_soil[node]:0.;
    }
    return mapped;
}
} // namespace skyisle::island
