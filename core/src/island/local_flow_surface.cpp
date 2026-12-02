#include "skyisle/island/local_watershed.hpp"
#include "skyisle/island/local_lakes.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace skyisle::island {
namespace {
struct SurfaceCell {
    double area=0, x=0, z=0, mean_bed=0, low=std::numeric_limits<double>::infinity();
    double low_x=0, low_z=0, gx=0, gz=0, mean_depth=0;
    double flat_error=0, slope_error=0, downhill_drop=0;
    double outgoing_flux=0, outgoing_flux_drop=0;
    double transport_x=0, transport_z=0, outlet_bed=std::numeric_limits<double>::infinity();
    double upper_stage=-std::numeric_limits<double>::infinity();
    double inlet_q=0,outlet_q=0;
    int inlet_node=-1,outlet_node=-1;
    bool inflow=false, broken_exchange=false,retained=false;
    std::vector<int> dry_crests;
};

// Exact positive depth integral / plan area for a linear triangle. All summands
// are nonnegative even when only a microscopic corner is inundated.
double mean_positive(std::array<double,3> d) {
    std::sort(d.begin(),d.end());
    const double a=d[0], b=d[1], c=d[2];
    if (c<=0) return 0;
    if (a>=0) return (a+b+c)/3;
    const double high=c/(c-a);
    if (b<=0) return (c/3)*high*(c/(c-b));
    return (high*(b+c)+(1-high)*(b/(b-a))*b)/3;
}

void observe(SurfaceCell& cell, const SurfaceCell& other, double dh, double flux) {
    const double slope_drop=cell.gx*(other.x-cell.x)+cell.gz*(other.z-cell.z);
    const double w=std::abs(flux);
    cell.flat_error+=w*dh*dh;
    cell.slope_error+=w*(slope_drop-dh)*(slope_drop-dh);
    cell.inflow|=flux<0;
    if (flux>0) {
        cell.outgoing_flux+=flux;
        cell.outgoing_flux_drop+=flux*std::max(0.,-dh);
    }
    cell.transport_x+=flux*(other.x-cell.x);
    cell.transport_z+=flux*(other.z-cell.z);
    if (flux>0 && slope_drop<0) cell.downhill_drop=std::max(cell.downhill_drop,-dh);
}

bool throughflow(const SurfaceCell& c) {
    return !c.retained && c.inflow && c.outgoing_flux_drop>c.mean_depth*c.outgoing_flux;
}

// The transverse slope of a bank is not a downstream water-surface slope.
// Fit a longitudinal plane only where the actual PL bed rises on *both*
// sides of a descending edge and measured transport follows that valley.
void reconstruct_valleys(const LocalMesh& m,const std::vector<SurfaceCell>& cells,
        const std::vector<double>& volume,std::vector<WaterBedFace>& faces) {
    struct Grade { double x=0,z=0,weight=0; };
    std::vector<Grade> grades(cells.size());
    std::vector<int> first(m.edges.size(),-1);
    for (int ti=0;ti<int(m.triangles.size());++ti) {
        const auto& t=m.triangles[ti];
        const int ids[]={t.a,t.b,t.c};
        for (int k=0;k<3;++k) {
            const int u=ids[k],v=ids[(k+1)%3];
            const auto begin=m.adjacent.begin()+m.offsets[u],end=m.adjacent.begin()+m.offsets[u+1];
            const auto it=std::find(begin,end,v);
            if (it==end) throw std::invalid_argument("valley surface: missing bed edge");
            int& incident=first[m.edge_index[it-m.adjacent.begin()]];
            if (incident<0) {incident=3*ti+k;continue;}
            const int other=incident/3;
            if (!throughflow(cells[t.cell]) && !throughflow(cells[m.triangles[other].cell])) continue;
            const auto &a=faces[ti].v[k],&b=faces[ti].v[(k+1)%3];
            const double dx=b.x-a.x,dz=b.z-a.z,length2=dx*dx+dz*dz;
            const double rise=b.bed-a.bed;
            if (!rise || length2<=0) continue;
            const double gx=rise*dx/length2,gz=rise*dz/length2;
            const auto bank=[&](const WaterBedVertex& p) {
                return p.bed-a.bed-gx*(p.x-a.x)-gz*(p.z-a.z);
            };
            const double relief=std::min(bank(faces[ti].v[(k+2)%3]),bank(faces[other].v[(incident%3+2)%3]));
            const double roundoff=128*std::numeric_limits<double>::epsilon()*std::max({1.,std::abs(a.bed),std::abs(b.bed)});
            if (relief<=roundoff) continue;
            const auto accumulate=[&](int cell) {
                const auto& c=cells[cell];
                if (!throughflow(c) || relief<=c.mean_depth || gx*c.transport_x+gz*c.transport_z>=0) return;
                auto& g=grades[cell];
                const double weight=std::sqrt(length2)*relief;
                g.x+=weight*gx;g.z+=weight*gz;g.weight+=weight;
            };
            accumulate(t.cell);
            if (m.triangles[other].cell!=t.cell) accumulate(m.triangles[other].cell);
        }
    }
    for (size_t i=0;i<grades.size();++i) {
        const auto& c=cells[i];
        auto& g=grades[i];
        // At a bend the incoming and outgoing sections may lie against the
        // same bank. Their low stations are stronger evidence of the path
        // than averaging unrelated creases elsewhere in a compound control.
        const auto& tris=m.cells[i].triangles;
        if (throughflow(c) && c.broken_exchange && c.inlet_node>=0 && c.outlet_node>=0 && c.inlet_node!=c.outlet_node &&
            (g.weight || std::any_of(tris.begin(),tris.end(),[&](int t){return faces[t].kind==1;}))) {
            const auto &a=m.nodes[c.inlet_node],&b=m.nodes[c.outlet_node];
            const auto begin=m.adjacent.begin()+m.offsets[c.inlet_node],end=m.adjacent.begin()+m.offsets[c.inlet_node+1];
            const double dx=b.x-a.x,dz=b.z-a.z,drop=(a.rock+a.soil)-(b.rock+b.soil);
            if (drop>0 && std::find(begin,end,c.outlet_node)!=end) {
                const double gx=-drop*dx/(dx*dx+dz*dz),gz=-drop*dz/(dx*dx+dz*dz);
                double low=std::numeric_limits<double>::infinity(),high=-low;
                bool bank=false;
                for (int ti:tris) for (const auto& v:faces[ti].v) {
                    const double residual=v.bed-c.gx*(v.x-a.x)-c.gz*(v.z-a.z);
                    low=std::min(low,residual);high=std::max(high,residual);
                    bank|=v.bed-(a.rock+a.soil)-gx*(v.x-a.x)-gz*(v.z-a.z)>c.mean_depth;
                }
                // A planar hillside can also have a high corner on one side of
                // an oblique transect. It has no resolved bank or cross-slope break.
                if (bank && (g.weight || high-low>c.mean_depth)) g={gx,gz,1};
            }
        }
        if (!g.weight) continue;
        const auto tilt=[&](double x,double z){return (g.x*(x-c.x)+g.z*(z-c.z))/g.weight;};
        double lo=std::numeric_limits<double>::infinity(),hi=-lo;
        for (int ti:m.cells[i].triangles) for (const auto& p:faces[ti].v) {
            const double bed=p.bed-tilt(p.x,p.z);
            lo=std::min(lo,bed);hi=std::max(hi,bed);
        }
        hi+=c.mean_depth;
        for (int step=0;step<48;++step) {
            const double mid=(lo+hi)*.5;
            double inventory=0;
            for (int ti:m.cells[i].triangles) {
                std::array<double,3> d;
                for (int k=0;k<3;++k) {
                    const auto& p=faces[ti].v[k];
                    d[k]=mid+tilt(p.x,p.z)-p.bed;
                }
                inventory+=m.triangles[ti].area*mean_positive(d);
            }
            if (inventory<volume[i]) lo=mid; else hi=mid;
        }
        const double h=(lo+hi)*.5;
        bool crosses=false;
        for (int fi:c.dry_crests) for (int v:{m.faces[fi].u,m.faces[fi].v}) {
            const auto& n=m.nodes[v];crosses|=h+tilt(n.x,n.z)>n.rock+n.soil+1e-9;
        }
        if (crosses) continue;
        for (int ti:m.cells[i].triangles) {
            auto& face=faces[ti];
            face.kind=1;
            for (auto& p:face.v) p.stage=h+tilt(p.x,p.z);
        }
    }
}

struct InterfaceSection {
    int triangle=-1,u=0,v=0;
};

InterfaceSection section_of(const LocalMesh& m,int cell,const LocalFace& edge) {
    for (int ti:m.cells[cell].triangles) {
        const auto& t=m.triangles[ti];const int ids[]={t.a,t.b,t.c};
        int u=-1,v=-1;
        for (int k=0;k<3;++k) {
            if (ids[k]==edge.u) u=k;
            if (ids[k]==edge.v) v=k;
        }
        if (u>=0 && v>=0) return {ti,u,v};
    }
    throw std::invalid_argument("flow surface: missing control interface");
}

// With a linear bed on an edge these are the exact positive section per unit
// length and its inverse. A dry receiver contributes zero area, never a
// negative column that could cancel the water crossing the measured section.
double section_depth(double low,double high) {
    if (high<=0) return 0;
    if (low>=0) return (low+high)*.5;
    return .5*high*(high/(high-low));
}

struct RunoffOpening {
    InterfaceSection section;
    double discharge, length, perimeter, hydraulic_grade, surface_grade;
    bool free_outlet;
};

// The inventory alone does not determine wetted width. Test the proposed
// section with the same Manning roughness and actual signed boundary flow.
// Taking the larger of the measured head gradient and local surface slope is
// a generous capacity bound. A section that fails it cannot carry this flow.
double runoff_capacity(const RunoffOpening& e,double d0,double d1,double tilt,double manning) {
    const double high=std::max(d0,d1),low=std::min(d0,d1);
    if (high<=0.) return 0.;
    const double wet=low>=0.?1.:high/(high-low),bottom=std::max(0.,low);
    if (e.free_outlet) {
        const double ratio=bottom/high;
        const double mean=ratio==0.?.4:ratio==1.?1.:-std::expm1(2.5*std::log(ratio))/(2.5*(1.-ratio));
        return std::sqrt(9.81)*std::pow(2./3.,1.5)*e.length*wet*high*std::sqrt(high)*mean;
    }
    const double mean=.5*(high+bottom),radius=e.length*mean/e.perimeter;
    const double conveyance=e.length*wet*mean*std::cbrt(radius*radius)/manning;
    return conveyance*std::sqrt(std::max(e.hydraulic_grade,tilt*e.surface_grade));
}

void constrain_runoff(const LocalMesh& m,const std::vector<SurfaceCell>& cells,const std::vector<double>& head,
        const std::vector<double>& volume,const std::vector<double>& flow,double manning,std::vector<WaterBedFace>& faces) {
    std::vector<uint8_t> moving(cells.size());
    for (size_t t=0;t<faces.size();++t) if (faces[t].kind==3) moving[m.triangles[t].cell]=1;
    std::vector<std::vector<RunoffOpening>> openings(cells.size());
    auto ground=[&](int k){return m.nodes[k].rock+m.nodes[k].soil;};
    for (size_t i=0;i<m.faces.size();++i) {
        const auto& edge=m.faces[i];
        if (flow[i]==0.) continue;
        const int donor=flow[i]>0?edge.a:edge.b, next=flow[i]>0?edge.b:edge.a;
        if (donor<0 || !moving[donor]) continue;
        const double a=ground(edge.u),b=ground(edge.v);
        const auto section=section_of(m,donor,edge);
        const auto& p=faces[section.triangle].v;
        const double dx=p[1].x-p[0].x,dz=p[1].z-p[0].z,ex=p[2].x-p[0].x,ez=p[2].z-p[0].z;
        const double dh=p[1].stage-p[0].stage,eh=p[2].stage-p[0].stage;
        const double grade=std::hypot(dh*ez-eh*dz,dx*eh-ex*dh)/std::abs(dx*ez-dz*ex);
        const double tail=next<0?std::min(a,b):std::max(std::min(a,b),head[next]);
        openings[donor].push_back({section,std::abs(flow[i]),edge.length,std::hypot(edge.length,b-a),
            std::max(0.,head[donor]-tail)/edge.distance,grade,next<0});
    }
    for (size_t i=0;i<cells.size();++i) {
        if (!moving[i] || openings[i].empty()) continue;
        const double h=head[i];
        auto depth=[&](const InterfaceSection& sec,int corner,double t,double lift) {
            const auto& f=faces[sec.triangle];const auto& p=f.v[corner];
            return h-p.bed+(f.kind==3?t*(p.stage-h)+lift:0.);
        };
        std::vector<InterfaceSection> crests;
        for (int e:cells[i].dry_crests) crests.push_back(section_of(m,int(i),m.faces[e]));
        auto supported=[&](double t,double lift) {
            for (const auto& s:crests)
                if (std::max(depth(s,s.u,t,lift),depth(s,s.v,t,lift))>1e-9) return false;
            for (const auto& e:openings[i]) {
                const auto& s=e.section;
                if (runoff_capacity(e,depth(s,s.u,t,lift),depth(s,s.v,t,lift),t,manning)
                        <e.discharge*(1.-1e-8)) return false;
            }
            return true;
        };
        if (supported(1.,0.)) continue;
        auto inventory=[&](double t,double lift) {
            double sum=0.;
            for (int ti:m.cells[i].triangles) {
                const auto& f=faces[ti];
                std::array<double,3> d;
                for (int k=0;k<3;++k) d[k]=h-f.v[k].bed+(f.kind==3?t*(f.v[k].stage-h)+lift:0.);
                sum+=m.triangles[ti].area*mean_positive(d);
            }
            return sum;
        };
        double bound=0.;
        for (int ti:m.cells[i].triangles) if (faces[ti].kind==3)
            for (const auto& p:faces[ti].v) bound=std::max(bound,h-p.stage);
        double lo=0.,hi=1.,accepted_lift=0.;
        // Both endpoints have the same inventory. Convexity of positive
        // depth bounds the intermediate vertical correction between 0 and
        // the shift needed to restore every originally wet corner.
        if (supported(0.,0.)) for (int step=0;step<32;++step) {
            const double t=.5*(lo+hi);
            double lower=0.,upper=t*bound;
            for (int solve=0;solve<45;++solve) {
                const double lift=.5*(lower+upper);
                if (inventory(t,lift)<volume[i]) lower=lift; else upper=lift;
            }
            const double lift=.5*(lower+upper);
            if (supported(t,lift)) {lo=t;accepted_lift=lift;} else hi=t;
        }
        for (int ti:m.cells[i].triangles) if (faces[ti].kind==3) {
            auto& f=faces[ti];
            for (auto& p:f.v) p.stage=h+lo*(p.stage-h)+accepted_lift;
            if (lo==0.) f.kind=1;
        }
    }
}

// Pin the shared section while conserving the accepted stock. Away from the
// section keep the signed dry relief and scale the existing wet columns.
// This preserves downstream wet low points. Reject a contact if the existing
// mesh cannot carry that section with the water actually available.
using PinnedStages=std::vector<std::pair<int,double>>;

double pinned_stage(const PinnedStages& pins,int node) {
    for (const auto& pin:pins) if (pin.first==node) return pin.second;
    return -std::numeric_limits<double>::infinity();
}

bool fit_contact(const LocalMesh& m,int cell,const PinnedStages& pins,double target,double upper,
        const std::vector<WaterBedFace>& faces,std::vector<WaterBedFace>& fitted) {
    const auto& tris=m.cells[cell].triangles;
    fitted.clear();
    for (int ti:tris) fitted.push_back(faces[ti]);
    const auto apply=[&](double scale) {
        double inventory=0;
        for (size_t j=0;j<tris.size();++j) {
            const int ti=tris[j];const auto& t=m.triangles[ti];const int ids[]={t.a,t.b,t.c};
            std::array<double,3> depths;
            for (int k=0;k<3;++k) {
                auto& p=fitted[j].v[k];
                const double d=faces[ti].v[k].stage-p.bed;
                const double pin=pinned_stage(pins,ids[k]);
                p.stage=std::isfinite(pin)?pin:std::min(std::max(upper,faces[ti].v[k].stage),p.bed+(d>0?scale*d:d));
                depths[k]=p.stage-p.bed;
            }
            inventory+=t.area*mean_positive(depths);
        }
        return inventory;
    };
    double lo=0,hi=1;
    if (apply(lo)>target) return false;
    double previous=0,stored=apply(hi);
    while (stored<target) {
        if (stored<=previous) return false;
        previous=stored;hi*=2;stored=apply(hi);
    }
    for (int it=0;it<46;++it) {
        const double mid=(lo+hi)*.5;
        if (apply(mid)<target) lo=mid; else hi=mid;
    }
    const double actual=apply((lo+hi)*.5);
    return std::abs(actual-target)<=1e-8+1e-10*target;
}

void join_flow_sections(const LocalMesh& m,const std::vector<SurfaceCell>& cells,const std::vector<double>& head,
        const std::vector<double>& volume,const std::vector<double>& flux,std::vector<WaterBedFace>& faces) {
    std::vector<int> open;
    for (size_t i=0;i<m.faces.size();++i) {
        const auto& f=m.faces[i];
        const double q=flux[i];
        if (f.b<0 || q==0) continue;
        const int from=q>0?f.a:f.b, to=q>0?f.b:f.a;
        if (!throughflow(cells[from])) continue;
        const double invert=std::min(m.nodes[f.u].rock+m.nodes[f.u].soil,m.nodes[f.v].rock+m.nodes[f.v].soil);
        if (head[from]<=invert || head[to]>invert) continue;
        const auto& receiver=cells[to];
        // A slow, deep reach can receive a real current across a dry storage
        // edge. Its dominant inlet may be joined if its measured downstream
        // head loss spans that deficit. A retained pool keeps its level.
        if (!throughflow(receiver) && (receiver.retained || std::abs(q)!=receiver.inlet_q ||
            receiver.outgoing_flux_drop<=(invert-head[to])*receiver.outgoing_flux)) continue;
        open.push_back(int(i));
    }
    std::stable_sort(open.begin(),open.end(),[&](int a,int b){return std::abs(flux[a])>std::abs(flux[b]);});
    std::unordered_map<int,PinnedStages> pinned;
    std::vector<WaterBedFace> left,right;
    for (int fi:open) {
        const auto& e=m.faces[fi];
        const auto a=section_of(m,e.a,e),b=section_of(m,e.b,e);
        const auto& fa=faces[a.triangle];const auto& fb=faces[b.triangle];
        if (fa.kind!=1 || fb.kind!=1) continue;
        const auto &u=fa.v[a.u],&v=fa.v[a.v];
        const double low=std::min(u.bed,v.bed),high=std::max(u.bed,v.bed);
        const double da=section_depth(head[e.a]-high,head[e.a]-low),db=section_depth(head[e.b]-high,head[e.b]-low);
        const double donor=head[flux[fi]>0?e.a:e.b];
        // A banked longitudinal profile can already carry the flow. Do not turn
        // it back into a horizontal shelf if both halves cover the donor opening.
        const auto covers=[&](const WaterBedFace& f,const InterfaceSection& s) {
            const auto &p=f.v[s.u],&q=f.v[s.v];
            const double d0=p.stage-p.bed,d1=q.stage-q.bed;
            if (donor>=high) return std::min(d0,d1)>0;
            const double t=(donor-p.bed)/(q.bed-p.bed);
            return (p.bed<q.bed?d0:d1)>0 && d0+(d1-d0)*t>=0;
        };
        if (donor<high && covers(fa,a) && covers(fb,b)) continue;
        const auto distance=[&](int cell) {
            const auto& c=m.cells[cell];
            return std::abs((c.x-u.x)*(v.z-u.z)-(c.z-u.z)*(v.x-u.x));
        };
        const double wa=distance(e.b),wb=distance(e.a);
        if (wa+wb==0) continue;
        const double d=(wa*da+wb*db)/(wa+wb),relief=std::abs(u.bed-v.bed);
        double level=low+(2*d<relief?std::sqrt(2*d*relief):d+.5*relief);
        const int to=flux[fi]>0?e.b:e.a;
        if (!throughflow(cells[to])) {
            const auto& receiver=cells[to];
            level=std::min(level,head[to]+receiver.outgoing_flux_drop/receiver.outgoing_flux);
        }
        auto lp=pinned[e.a],rp=pinned[e.b];
        bool conflict=false;
        for (int node:{e.u,e.v}) {
            const double l=pinned_stage(lp,node),r=pinned_stage(rp,node);
            if (std::isfinite(l) && std::isfinite(r) && l!=r) {conflict=true;break;}
            const double h=std::isfinite(l)?l:std::isfinite(r)?r:level;
            if (!std::isfinite(l)) lp.emplace_back(node,h);
            if (!std::isfinite(r)) rp.emplace_back(node,h);
        }
        if (conflict) continue;
        const auto barrier=[&](int cell) {
            for (int closed:cells[cell].dry_crests) for (int n:{m.faces[closed].u,m.faces[closed].v})
                if ((n==e.u || n==e.v) && pinned_stage(lp,n)>m.nodes[n].rock+m.nodes[n].soil) return true;
            return false;
        };
        if (barrier(e.a) || barrier(e.b) || !fit_contact(m,e.a,lp,volume[e.a],cells[e.a].upper_stage,faces,left) ||
            !fit_contact(m,e.b,rp,volume[e.b],cells[e.b].upper_stage,faces,right)) continue;
        for (size_t j=0;j<left.size();++j) faces[m.cells[e.a].triangles[j]]=left[j];
        for (size_t j=0;j<right.size();++j) faces[m.cells[e.b].triangles[j]]=right[j];
        pinned[e.a]=std::move(lp);pinned[e.b]=std::move(rp);
    }
}

// A supported pool face is submerged on both sides by more than the observed
// head difference. A slope reconstruction may improve continuity there but
// cannot introduce an extra step or remove the only shared wet interval.
void preserve_submerged_edges(const LocalMesh& m,const std::vector<double>& head,
                              std::vector<WaterBedFace>& result) {
    if(std::none_of(result.begin(),result.end(),[](const auto& f){return f.kind==3;}))return;
    std::vector<int> first(m.edges.size(),-1),parent(m.cells.size());
    std::vector<uint8_t> restore(m.cells.size(),0);
    std::iota(parent.begin(),parent.end(),0);
    auto root=[&](int i) {
        while(parent[i]!=i){parent[i]=parent[parent[i]];i=parent[i];}
        return i;
    };
    auto levels=[&](int ti,int corner,int start) {
        const auto& tri=m.triangles[ti];const int ids[]={tri.a,tri.b,tri.c};
        const auto& v=result[ti].v;
        std::array<double,2> z={v[corner].stage,v[(corner+1)%3].stage};
        if(ids[corner]!=start)std::swap(z[0],z[1]);
        return z;
    };
    auto wet_span=[](double d0,double d1,double& lo,double& hi) {
        if(d0<=0 && d1<=0){hi=lo;return;}
        if(d0<=0)lo=std::max(lo,d0/(d0-d1));
        if(d1<=0)hi=std::min(hi,d0/(d0-d1));
    };
    for(int ti=0;ti<int(m.triangles.size());++ti) {
        const auto& t=m.triangles[ti];const int ids[]={t.a,t.b,t.c};
        for(int k=0;k<3;++k) {
            const int u=ids[k],v=ids[(k+1)%3];
            const auto it=std::find(m.adjacent.begin()+m.offsets[u],m.adjacent.begin()+m.offsets[u+1],v);
            if(it==m.adjacent.begin()+m.offsets[u+1])throw std::invalid_argument("flow surface: missing shared bed edge");
            const int edge=m.edge_index[size_t(it-m.adjacent.begin())];
            if(first[edge]<0){first[edge]=3*ti+k;continue;}
            const int other=first[edge]/3;
            const bool slope_a=result[ti].kind==3,slope_b=result[other].kind==3;
            if(!slope_a && !slope_b)continue;
            const int a=t.cell,b=m.triangles[other].cell;
            const double z0=m.nodes[u].rock+m.nodes[u].soil,z1=m.nodes[v].rock+m.nodes[v].soil;
            const double common=std::min(head[a],head[b]),drop=std::abs(head[a]-head[b]);
            if(common-std::min(z0,z1)<=drop)continue;
            int ra=root(a),rb=root(b);
            // Two mutually wet tilted controls must be restored together if a
            // third neighbour anchors one of them. Fixed controls do not link
            // otherwise independent tributaries. The result is order independent.
            if(slope_a && slope_b && ra!=rb) {
                parent[rb]=ra;restore[ra]|=restore[rb];rb=ra;
            }
            const auto left=levels(ti,k,u),right=levels(other,first[edge]%3,u);
            const double d0=left[0]-right[0],d1=left[1]-right[1];
            double lo=0.,hi=1.;
            wet_span(common-z0,common-z1,lo,hi);
            const double jump=std::max(std::abs(d0+(d1-d0)*lo),std::abs(d0+(d1-d0)*hi));
            const double roundoff=128.*std::numeric_limits<double>::epsilon()*std::max({1.,std::abs(head[a]),std::abs(head[b])});
            lo=0.;hi=1.;
            wet_span(left[0]-z0,left[1]-z1,lo,hi);
            wet_span(right[0]-z0,right[1]-z1,lo,hi);
            if(jump>drop+roundoff || hi<=lo) {
                if(slope_a)restore[ra]=1;
                if(slope_b)restore[rb]=1;
            }
        }
    }
    for(size_t i=0;i<result.size();++i) {
        auto& f=result[i];const int cell=m.triangles[i].cell;
        if(f.kind!=3 || !restore[root(cell)])continue;
        f.kind=1;for(auto& v:f.v)v.stage=head[cell];
    }
}
}

std::vector<WaterBedFace> local_flow_surface(const LocalMesh& m,const std::vector<double>& head,
        const std::vector<double>& volume,const std::vector<double>& flux,const LocalBasinSurvey* basins,
        double runoff_manning_n) {
    if (head.size()!=m.cells.size() || volume.size()!=m.cells.size() || flux.size()!=m.faces.size())
        throw std::invalid_argument("flow surface: incomplete accepted state");
    auto result=local_faces(m,head);
    std::vector<SurfaceCell> cells(m.cells.size());
    for (size_t i=0;i<m.cells.size();++i) {
        if (!std::isfinite(head[i]) || !std::isfinite(volume[i]) || volume[i]<0)
            throw std::invalid_argument("flow surface: invalid stage or storage");
        if (volume[i]==0) {
            for (int ti:m.cells[i].triangles) for (const auto& v:result[ti].v)
                if (head[i]>v.bed+1e-9) throw std::invalid_argument("flow surface: wet stage on empty storage");
            continue;
        }
        auto& c=cells[i];
        c.upper_stage=head[i];
        double original=0;
        for (int ti:m.cells[i].triangles) {
            const double area=m.triangles[ti].area;
            const auto& t=result[ti].v;
            const double x1=t[1].x-t[0].x,z1=t[1].z-t[0].z,x2=t[2].x-t[0].x,z2=t[2].z-t[0].z;
            const double h1=t[1].bed-t[0].bed,h2=t[2].bed-t[0].bed,det=x1*z2-x2*z1;
            c.gx+=area*(h1*z2-h2*z1)/det;
            c.gz+=area*(x1*h2-x2*h1)/det;
            for (const auto& v:t) {
                c.x+=area*v.x/3; c.z+=area*v.z/3; c.mean_bed+=area*v.bed/3;
                if (v.bed<c.low) {c.low=v.bed;c.low_x=v.x;c.low_z=v.z;}
            }
            c.area+=area;
            original+=area*mean_positive({head[i]-t[0].bed,head[i]-t[1].bed,head[i]-t[2].bed});
        }
        if (!(c.area>0) || std::abs(original-volume[i])>1e-6+1e-9*volume[i])
            throw std::invalid_argument("flow surface: accepted inventory does not match the storage head");
        c.x/=c.area;c.z/=c.area;c.mean_bed/=c.area;c.gx/=c.area;c.gz/=c.area;c.mean_depth=volume[i]/c.area;
        // A storage-equivalent head on a partly wet slope refers to the low side
        // of a cell. On a plane a uniform sheet satisfies H = bed(x,z) + V/A at
        // this position, including for opposite triangle orientations.
        if (c.mean_bed>c.low) {
            const double to_low=std::clamp((c.mean_bed+c.mean_depth-head[i])/(c.mean_bed-c.low),0.,1.);
            c.x+=to_low*(c.low_x-c.x);c.z+=to_low*(c.low_z-c.z);
        }
    }
    auto ground=[&](int v){return m.nodes[v].rock+m.nodes[v].soil;};
    for (size_t fi=0;fi<m.faces.size();++fi) {
        const auto& f=m.faces[fi];const double q=flux[fi];
        if (!std::isfinite(q)) throw std::invalid_argument("flow surface: invalid measured flux");
        const double lip=std::min(ground(f.u),ground(f.v));
        if (q>0) cells[f.a].outlet_bed=std::min(cells[f.a].outlet_bed,lip);
        if (q<0 && f.b>=0) cells[f.b].outlet_bed=std::min(cells[f.b].outlet_bed,lip);
        if (f.b>=0 && volume[f.a]>0 && volume[f.b]>0 && q!=0) {
            auto& from=cells[q>0?f.a:f.b];auto& to=cells[q>0?f.b:f.a];
            const int low=ground(f.u)<=ground(f.v)?f.u:f.v;
            if (std::abs(q)>from.outlet_q) {from.outlet_q=std::abs(q);from.outlet_node=low;}
            if (std::abs(q)>to.inlet_q) {to.inlet_q=std::abs(q);to.inlet_node=low;}
            cells[f.a].upper_stage=std::max(cells[f.a].upper_stage,head[f.b]);
            cells[f.b].upper_stage=std::max(cells[f.b].upper_stage,head[f.a]);
            observe(cells[f.a],cells[f.b],head[f.b]-head[f.a],q);
            observe(cells[f.b],cells[f.a],head[f.a]-head[f.b],-q);
            if (std::min(head[f.a],head[f.b])<=lip) {
                cells[f.a].broken_exchange=true;
                cells[f.b].broken_exchange=true;
            }
        }
        if (q!=0) continue;
        // A closed dry divide between lower storage on either side, a dry
        // neighbor, or an unflowing boundary cannot be opened by reconstruction.
        auto barrier=[&](int i,int j){
            if (volume[i]==0 || head[i]>lip) return;
            if (j<0 || volume[j]==0 || (head[j]<=lip && cells[i].mean_bed<lip && cells[j].mean_bed<lip))
                cells[i].dry_crests.push_back(int(fi));
        };
        barrier(f.a,f.b);if (f.b>=0) barrier(f.b,f.a);
    }
    for (size_t i=0;i<cells.size();++i) {
        const auto& c=cells[i];
        // The bed-following (kinematic) surface must explain the observed head
        // differences better than a level pool, and an outgoing head drop must
        // exceed the average column. Otherwise retain the measured pool surface.
        // Only the receiving water can draw this inventory down. A tiny
        // tributary entering above the pool contributes no downstream drop.
        // Weight multiple receiving faces by what actually leaves through them.
        if (c.outgoing_flux_drop<=c.mean_depth*c.outgoing_flux) continue;
        const bool follows_slope=c.downhill_drop>c.mean_depth && c.slope_error<c.flat_error;
        // Near a common low vertex consecutive representatives can coincide or
        // point across the local gradient. The actual inflow and outflow still
        // witness through-transport. Use it only where the lowest vertex drains
        // at an actual outlet and the head difference exceeds the stored column.
        const bool broken_runoff=c.broken_exchange && c.inflow && c.low>=c.outlet_bed-1e-9;
        if (!follows_slope && !broken_runoff) continue;
        auto tilt=[&](double x,double z){return c.gx*(x-c.x)+c.gz*(z-c.z);};
        double hi=-std::numeric_limits<double>::infinity(),mean=0;
        for (int ti:m.cells[i].triangles) for (const auto& v:result[ti].v) {
            const double bed=v.bed-tilt(v.x,v.z);
            hi=std::max(hi,bed);mean+=m.triangles[ti].area*bed/3;
        }
        const double level=mean/c.area+c.mean_depth;
        // A single inclined plane is appropriate on a resolved slope. Across a
        // compound control it can strand water in *new* isolated corners. There
        // retain each source triangle's original inventory and dry footprint of
        // triangles; only distribute its own moving inventory along its facet.
        const bool plane=level>=hi && c.low>=c.outlet_bed-1e-9;
        bool crosses=false;
        for (int fi:c.dry_crests) for (int v:{m.faces[fi].u,m.faces[fi].v}) {
            const auto& n=m.nodes[v];crosses|=!plane || level+tilt(n.x,n.z)>ground(v)+1e-9;
        }
        if (crosses) continue;
        for (int ti:m.cells[i].triangles) {
            auto& face=result[ti];
            if (plane) {
                face.kind=3;
                for (auto& v:face.v) v.stage=level+tilt(v.x,v.z);
                continue;
            }
            const auto &a=face.v[0], &b=face.v[1], &d=face.v[2];
            if (std::min({a.bed,b.bed,d.bed})<c.outlet_bed-1e-9) continue;
            const double dx1=b.x-a.x,dz1=b.z-a.z,dx2=d.x-a.x,dz2=d.z-a.z,det=dx1*dz2-dx2*dz1;
            const double gx=((b.bed-a.bed)*dz2-(d.bed-a.bed)*dz1)/det;
            const double gz=(dx1*(d.bed-a.bed)-dx2*(b.bed-a.bed))/det;
            if (gx*c.transport_x+gz*c.transport_z>=0) continue;
            const double depth=mean_positive({head[i]-a.bed,head[i]-b.bed,head[i]-d.bed});
            if (!(depth>0 && depth<c.downhill_drop)) continue;
            face.kind=3;
            for (auto& v:face.v) v.stage=v.bed+depth;
        }
    }
    if (runoff_manning_n>0.) constrain_runoff(m,cells,head,volume,flux,runoff_manning_n,result);
    preserve_submerged_edges(m,head,result);
    if (std::none_of(cells.begin(),cells.end(),throughflow)) return result;
    LocalBasinSurvey measured;
    if (!basins) {measured=survey_local_basins(m);basins=&measured;}
    for (const auto& p:basins->patches) {
        const double cap=std::min(p.spill,head[p.cell]);
        for (int ti:p.triangles) for (const auto& v:result[ti].v)
            if (v.bed<cap && volume[p.cell]>0) cells[p.cell].retained=true;
    }
    reconstruct_valleys(m,cells,volume,result);
    join_flow_sections(m,cells,head,volume,flux,result);
    return result;
}

std::vector<std::array<double,3>> local_surface_current(const LocalMesh& m,
        const std::vector<double>& head,const std::vector<double>& volume,const std::vector<double>& flux) {
    if(head.size()!=m.cells.size() || volume.size()!=head.size() || flux.size()!=m.faces.size())
        throw std::invalid_argument("surface current: incomplete hydraulic snapshot");
    struct Fit { double xx=0,xz=0,zz=0,bx=0,bz=0; };
    std::vector<Fit> fits(m.cells.size());
    for(size_t k=0;k<head.size();++k)
        if(!std::isfinite(head[k]) || !(volume[k]>=0 && std::isfinite(volume[k])))
            throw std::invalid_argument("surface current: invalid storage or stage");
    for(size_t i=0;i<m.faces.size();++i) {
        const auto& f=m.faces[i];const auto& u=m.nodes[f.u];const auto& v=m.nodes[f.v];
        const double q=flux[i];
        if(!std::isfinite(q))throw std::invalid_argument("surface current: invalid measured discharge");
        double nx=(v.z-u.z)/f.length,nz=(u.x-v.x)/f.length;
        const auto& a=m.cells[f.a];
        if(nx*((u.x+v.x)*.5-a.x)+nz*((u.z+v.z)*.5-a.z)<0){nx=-nx;nz=-nz;}
        auto add=[&](int k) {
            if(k<0 || volume[k]==0)return;
            const double stage=q==0?head[k]:head[q<0 && f.b>=0?f.b:f.a];
            const double d0=stage-(u.rock+u.soil),d1=stage-(v.rock+v.soil);
            const double low=std::min(d0,d1),high=std::max(d0,d1);
            if(high<=0)return;
            const double section=.5*f.length*(low>=0?high+low:high*(high/(high-low)));
            // Area-weighted fit of signed normal velocity Q / wetted section.
            // Changing owner reverses both Q and the face normal.
            auto& w=fits[k];
            w.xx+=section*nx*nx;w.xz+=section*nx*nz;w.zz+=section*nz*nz;
            w.bx+=q*nx;w.bz+=q*nz;
        };
        add(f.a);add(f.b);
    }
    std::vector<std::array<double,3>> result(fits.size());
    for(size_t k=0;k<fits.size();++k) {
        const auto& w=fits[k];const double det=w.xx*w.zz-w.xz*w.xz,trace=w.xx+w.zz;
        if(det<=64*std::numeric_limits<double>::epsilon()*trace*trace)continue;
        result[k]={(w.zz*w.bx-w.xz*w.bz)/det,(w.xx*w.bz-w.xz*w.bx)/det,1.};
    }
    return result;
}
}
