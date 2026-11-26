#include "skyisle/island/local_watershed.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace skyisle::island {
namespace {
struct SurfaceCell {
    double area=0, x=0, z=0, mean_bed=0, low=std::numeric_limits<double>::infinity();
    double low_x=0, low_z=0, gx=0, gz=0, mean_depth=0;
    double flat_error=0, slope_error=0, downhill_drop=0;
    double outgoing_flux=0, outgoing_flux_drop=0;
    double transport_x=0, transport_z=0, outlet_bed=std::numeric_limits<double>::infinity();
    bool inflow=false, broken_exchange=false;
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
}

std::vector<WaterBedFace> local_flow_surface(const LocalMesh& m,const std::vector<double>& head,
        const std::vector<double>& volume,const std::vector<double>& flux) {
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
