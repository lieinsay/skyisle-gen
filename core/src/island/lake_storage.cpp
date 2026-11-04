#include "skyisle/island/lake_storage.hpp"
#include <algorithm>
#include <cmath>
#include <queue>
#include <stdexcept>

namespace skyisle::island {
namespace {
struct Hypsometry {
    std::vector<double> z,volume;
    double cell,spill,full_area,full_volume,width;
    explicit Hypsometry(const LakeStorageGeometry& g):z(g.floor_z),cell(g.cell_m2),spill(g.spill_z),width(g.outlet_width_m) {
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
        if(h>=spill) return full_area;
        const size_t k=std::upper_bound(z.begin(),z.end(),h)-z.begin()-1;
        const double f=(h-z[k])/(z[k+1]-z[k]);
        return (k+f)*cell;
    }
    double capacity(double h) const {
        if(h<=z.front()) return 0;
        if(h>=spill) return full_volume+full_area*(h-spill);
        const size_t k=std::upper_bound(z.begin(),z.end(),h)-z.begin()-1;
        const double dh=h-z[k],slope=cell/(z[k+1]-z[k]);
        return volume[k]+k*cell*dh+.5*slope*dh*dh;
    }
};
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
            const double h=(low+high)*.5,v=c.capacity(h),a=c.area(h);
            const double evap=f.pet_m[day]*a/substeps,seep=f.seep_m[day]*a/substeps,qout=spill(h);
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
