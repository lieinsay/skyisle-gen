#include "skyisle/island/lake_storage.hpp"
#include <algorithm>
#include <cmath>
#include <queue>
#include <stdexcept>

namespace skyisle::island {
namespace {
struct Hypsometry {
    std::vector<double> z,volume;
    std::vector<double> area0,area1,area2;
    bool triangles=false;
    double cell,spill,full_area,full_volume,width;
    explicit Hypsometry(const LakeStorageGeometry& g):z(g.floor_z),cell(g.cell_m2),spill(g.spill_z),width(g.outlet_width_m) {
        for(const auto&e:g.outlet_edges)if(!(e.length_m>0) || !std::isfinite(e.z0+e.z1+e.length_m))
            throw std::invalid_argument("lake storage: invalid PL outlet edge");
        if(!g.triangles.empty()) {
            if(!(width>0) || !std::isfinite(spill+width)) throw std::invalid_argument("lake triangles: invalid outlet");
            triangles=true;z.clear();full_area=0;
            std::vector<LakeBedTriangle> sorted=g.triangles;
            for(auto& t:sorted) {
                if(!(t.area_m2>0) || !std::isfinite(t.area_m2+t.z[0]+t.z[1]+t.z[2]))
                    throw std::invalid_argument("lake triangles: invalid mapped face");
                std::sort(t.z.begin(),t.z.end());z.insert(z.end(),t.z.begin(),t.z.end());full_area+=t.area_m2;
            }
            std::sort(z.begin(),z.end());z.erase(std::unique(z.begin(),z.end()),z.end());
            if(!(z.front()<spill)) throw std::invalid_argument("lake triangles: no basin below spill");
            auto measure=[](const LakeBedTriangle& t,double level) {
                const double a=t.z[0],b=t.z[1],c=t.z[2],A=t.area_m2;
                if(level>=c) return std::array<double,4>{A,A*(level-(a+b+c)/3),0,0};
                if(level<=a) return std::array<double,4>{0,0,0,0};
                if(level<b) {
                    const double d=level-a,k=A/((b-a)*(c-a));
                    return std::array<double,4>{k*d*d,k*d*d*d/3,2*k*d,2*k};
                }
                const double ra=(level-a)/(c-a),rb=(level-b)/(c-b),wet=A*(rb+ra*(1-rb));
                const double V=A*(rb*(2*level-a-b)+ra*(1-rb)*(level-a))/3;
                const double k=A/((c-a)*(c-b));
                return std::array<double,4>{wet,V,2*k*(c-level),-2*k};
            };
            for(size_t j=0;j<z.size();++j) {
                double A=0,V=0,dA=0,d2A=0;
                const double mid=j+1<z.size() ? (z[j]+z[j+1])*.5 : z[j]+1;
                for(const auto& t:sorted) {
                    const auto at=measure(t,z[j]),inside=measure(t,mid);
                    A+=at[0];V+=at[1];dA+=inside[2];d2A+=inside[3];
                }
                volume.push_back(V);area0.push_back(A);area1.push_back(dA-d2A*(mid-z[j]));area2.push_back(d2A*.5);
            }
            full_volume=capacity(spill);return;
        }
        if(z.empty() || !(cell>0 && width>0) || !std::isfinite(cell+spill+width))
            throw std::invalid_argument("lake storage: invalid mapped geometry");
        std::sort(z.begin(),z.end());
        for(double v:z) if(!std::isfinite(v) || v>=spill)
            throw std::invalid_argument("lake storage: basin floor must lie below spill");
        z.push_back(spill); volume.assign(z.size(),0);
        for(size_t k=0;k+1<z.size();++k)
            volume[k+1]=volume[k]+(k+.5)*cell*(z[k+1]-z[k]);
        full_area=(z.size()-1)*cell; full_volume=volume.back();
    }
    // Same piecewise-linear area model as the annual lake contract.
    double area(double h) const {
        if(h<=z.front()) return 0;
        if(triangles) {
            const size_t j=std::upper_bound(z.begin(),z.end(),h)-z.begin()-1;
            const double d=h-z[j];return std::clamp(area0[j]+area1[j]*d+area2[j]*d*d,0.0,full_area);
        }
        if(h>=spill) return full_area;
        const size_t k=std::upper_bound(z.begin(),z.end(),h)-z.begin()-1;
        const double f=(h-z[k])/(z[k+1]-z[k]);
        return (k+f)*cell;
    }
    double capacity(double h) const {
        if(h<=z.front()) return 0;
        if(triangles) {
            const size_t j=std::upper_bound(z.begin(),z.end(),h)-z.begin()-1;
            const double d=h-z[j];return std::max(0.0,volume[j]+area0[j]*d+.5*area1[j]*d*d+area2[j]*d*d*d/3);
        }
        if(h>=spill) return full_volume+full_area*(h-spill);
        const size_t k=std::upper_bound(z.begin(),z.end(),h)-z.begin()-1;
        const double dh=h-z[k],slope=cell/(z[k+1]-z[k]);
        return volume[k]+k*cell*dh+.5*slope*dh*dh;
    }
};
}
LakeGeometryState lake_geometry_state(const LakeStorageGeometry& geometry,double level) {
    const Hypsometry h(geometry);return {h.area(level),h.capacity(level),h.full_area,h.z.front()};
}
LakeStorageNetwork lake_storage_network(const std::vector<LakeStorageGeometry>& geometry,
    const std::vector<LakeStorageForcing>& forcing,const std::vector<double>& initial,double day_seconds) {
    const size_t count=geometry.size();
    if(forcing.size()!=count || initial.size()!=count || !(day_seconds>0) || !std::isfinite(day_seconds))
        throw std::invalid_argument("lake storage: inconsistent network inputs");
    LakeStorageNetwork out; out.lakes.resize(count);
    if(!count) return out;
    const size_t days=forcing.front().inflow_m3.size();
    if(!days) throw std::invalid_argument("lake storage: empty forcing");
    std::vector<Hypsometry> curves; curves.reserve(count);
    std::vector<int> indegree(count),order;
    for(size_t k=0;k<count;++k) {
        curves.emplace_back(geometry[k]);
        const int d=geometry[k].down;
        if(d<-1 || d>=int(count) || d==int(k) || !(initial[k]>=0) || !std::isfinite(initial[k]))
            throw std::invalid_argument("lake storage: invalid downstream link or initial storage");
        if(d>=0) ++indegree[d];
        const auto& f=forcing[k];
        for(const auto* a:{&f.inflow_m3,&f.rain_m,&f.pet_m,&f.land_runoff_m,&f.seep_m}) {
            if(a->size()!=days) throw std::invalid_argument("lake storage: forcing lengths differ");
            for(double v:*a) if(!(v>=0) || !std::isfinite(v))
                throw std::invalid_argument("lake storage: invalid nonnegative forcing");
        }
        out.lakes[k].initial_m3=initial[k];
    }
    std::queue<int> ready;
    for(size_t k=0;k<count;++k) if(!indegree[k]) ready.push(int(k));
    while(!ready.empty()) {
        const int k=ready.front(); ready.pop(); order.push_back(k);
        const int d=geometry[k].down;
        if(d>=0 && !--indegree[d]) ready.push(d);
    }
    if(order.size()!=count) throw std::invalid_argument("lake storage: cyclic spill network");
    auto storage=initial;
    std::vector<double> upstream(count),stage(count),area(count),day_out(count),day_seep(count);
    for(size_t k=0;k<count;++k) {
        const auto& c=curves[k];
        double lo=c.z.front(),hi=c.spill+initial[k]/c.full_area+1;
        for(int it=0;it<80;++it) {const double mid=(lo+hi)*.5;if(c.capacity(mid)>initial[k]) hi=mid;else lo=mid;}
        stage[k]=(lo+hi)*.5;area[k]=c.area(stage[k]);
    }
    constexpr int substeps=24;
    for(size_t day=0;day<days;++day) {
      std::fill(day_out.begin(),day_out.end(),0);std::fill(day_seep.begin(),day_seep.end(),0);
      for(int step=0;step<substeps;++step) {
        std::fill(upstream.begin(),upstream.end(),0);
        for(int k:order) {
            const auto& c=curves[k]; const auto& f=forcing[k]; auto& r=out.lakes[k];
            const double incoming=f.inflow_m3[day]/substeps+upstream[k];
            const double rain=f.rain_m[day]*area[k]/substeps;
            const double land=f.land_runoff_m[day]*(c.full_area-area[k])/substeps;
            auto loss=[&](double h) {return (f.pet_m[day]+f.seep_m[day])*c.area(h)/substeps;};
            auto spill=[&](double h) {
                double opening=0;
                if(!geometry[k].outlet_edges.empty()) {
                    for(const auto& e:geometry[k].outlet_edges) {
                        const double a=std::max(0.0,h-e.z0),b=std::max(0.0,h-e.z1);
                        if(std::fabs(e.z1-e.z0)<1e-10)opening+=e.length_m*std::pow(a,1.5);
                        else opening+=2*e.length_m*(std::pow(a,2.5)-std::pow(b,2.5))/(5*(e.z1-e.z0));
                    }
                    return std::sqrt(9.81)*std::pow(2.0/3,1.5)*opening*day_seconds/substeps;
                }
                // Free broad-crested control from critical specific energy.
                return std::sqrt(9.81)*std::pow(2.0/3,1.5)*c.width
                     *std::pow(std::max(0.0,h-c.spill),1.5)*day_seconds/substeps;
            };
            // Backward Euler is positivity preserving and retains dry/filled
            // transitions without adding any arbitrary initial lake water.
            auto residual=[&](double h) {return c.capacity(h)-storage[k]-incoming
                    -rain-land+loss(h)+spill(h);};
            double low=c.z.front(),high=std::max(c.spill,low+1);
            while(residual(high)<0) high+=std::max(1.0,high-low);
            for(int it=0;it<80;++it) {
                const double mid=(low+high)*.5;
                if(residual(mid)>0) high=mid; else low=mid;
            }
            double h=(low+high)*.5,v=c.capacity(h),a=c.area(h);
            double evap=f.pet_m[day]*a/substeps,seep=f.seep_m[day]*a/substeps;
            const double qout=spill(h),available=std::max(0.0,storage[k]+incoming+rain+land-v-qout);
            // Flat bed terraces have a wet-area jump. Resolve drying by
            // limiting actual losses to available water, never adding a deficit.
            if(evap+seep>available && evap+seep>0) {const double factor=available/(evap+seep);evap*=factor;seep*=factor;}
            if(v<1e-10 && h<c.z.front()+1e-9) {v=0;h=c.z.front();a=0;}
            stage[k]=h;area[k]=a;day_out[k]+=qout;day_seep[k]+=seep;
            r.max_stage_excess_m=std::max(r.max_stage_excess_m,h-c.spill);
            r.inflow_m3+=incoming+land; r.precipitation_m3+=rain;
            r.evaporation_m3+=evap; r.seep_m3+=seep; r.outlet_m3+=qout;
            out.external_inflow_m3+=f.inflow_m3[day]/substeps+land;
            out.precipitation_m3+=rain; out.evaporation_m3+=evap; out.seep_m3+=seep;
            storage[k]=v;
            const int d=geometry[k].down;
            if(d>=0) upstream[d]+=qout; else out.external_outlet_m3+=qout;
        }
      }
      for(size_t k=0;k<count;++k) {
          auto& r=out.lakes[k];
          r.level_z.push_back(stage[k]);r.volume_m3.push_back(storage[k]);r.area_m2.push_back(area[k]);
          r.outflow_m3.push_back(day_out[k]);r.seepage_m3.push_back(day_seep[k]);
      }
    }
    for(size_t k=0;k<count;++k) {
        auto& r=out.lakes[k];r.final_m3=storage[k];
        r.residual_m3=r.initial_m3+r.inflow_m3+r.precipitation_m3-r.evaporation_m3-r.seep_m3-r.outlet_m3-r.final_m3;
        out.stored_change_m3+=r.final_m3-r.initial_m3;
    }
    out.residual_m3=out.external_inflow_m3+out.precipitation_m3-out.evaporation_m3-out.seep_m3
                  -out.external_outlet_m3-out.stored_change_m3;
    return out;
}
} // namespace skyisle::island
