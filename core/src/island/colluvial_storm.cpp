#include "skyisle/island/colluvial_storm.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <queue>
#include <stdexcept>

namespace skyisle::island {
namespace {
constexpr double g=9.81,rho_water=1000.;

// Infinite-slope force balance, using a vertical soil thickness and the
// water-saturated fraction of that thickness above a parallel basal contact.
double excess_shear(double depth,double slope,double saturation,double porosity,const ColluvialMaterial& p) {
    if(depth<=0 || slope<=0)return -p.cohesion_pa;
    const double density=(1-porosity)*p.grain_density+saturation*porosity*rho_water;
    const double normal=g*depth/(1+slope*slope);
    return normal*(density*slope-(density-saturation*rho_water)*std::tan(p.friction_deg*3.14159265358979323846/180.))-p.cohesion_pa;
}
class SoilSlope {
    const LocalMesh& mesh;
    const ColluvialMaterial& p;
    ColluvialResponse& result;
    std::vector<double> saturation;
    std::queue<int> pending;
    std::vector<unsigned char> queued;
    void enqueue(int k){if(!queued[k]){queued[k]=1;pending.push(k);}}
    double relative_water(int k) const {
        const double capacity=p.specific_yield*mesh.nodes[k].area*result.soil[k];
        return capacity>0?std::min(1.,result.soil_water_m3[k]/capacity):0.;
    }
public:
    SoilSlope(const LocalMesh&m,const ColluvialMaterial& material,ColluvialResponse&r):
        mesh(m),p(material),result(r),saturation(m.nodes.size(),-1.),queued(m.nodes.size()){}
    double relax() {
        const size_t n=mesh.nodes.size();
        // A drop of pore pressure strengthens a fixed slope. A changed bed
        // enqueues its neighbours explicitly, even when their water did not rise.
        for(size_t k=0;k<n;++k){
            const double now=relative_water(int(k));
            if(now>saturation[k]+1e-10 && result.soil[k]>0)enqueue(int(k));
            saturation[k]=now;
            result.peak_saturation[k]=std::max(result.peak_saturation[k],now);
        }
        double moved=0.;size_t transfers=0;
        while(!pending.empty()){
            const int hi=pending.front();pending.pop();queued[hi]=0;
            const auto& a=mesh.nodes[hi];double& source=result.soil[hi];
            if(source<=0 || a.boundary)continue;
            for(int e=mesh.offsets[hi];e<mesh.offsets[hi+1] && source>0;++e){
                const int lo=mesh.adjacent[e];const auto& b=mesh.nodes[lo];
                const double length=mesh.edges[mesh.edge_index[e]].length;
                const double drop=a.rock+source-b.rock-result.soil[lo],sat=relative_water(hi);
                if(drop<=p.tolerance_m || excess_shear(source,(drop-p.tolerance_m)/length,sat,mesh.porosity,p)<=0)continue;
                const double store=source*a.area;
                const double response=1./a.area+(b.boundary?0.:1./b.area);
                double low=0.,high=std::min(store,drop/response);
                for(int it=0;it<26;++it){
                    const double mid=.5*(low+high);
                    const double stress=excess_shear(source-mid/a.area,(drop-mid*response)/length,sat,mesh.porosity,p);
                    if(stress>0)low=mid;else high=mid;
                }
                const double bulk=high,water=result.soil_water_m3[hi]*bulk/store;
                if(bulk==0)continue;
                source=std::max(0.,source-bulk/a.area);result.soil_water_m3[hi]-=water;
                result.moved_from_m3[hi]+=bulk*(1-mesh.porosity);moved+=bulk*(1-mesh.porosity);
                if(b.boundary){result.solid_export_m3+=bulk*(1-mesh.porosity);result.drainage_m3+=water;}
                else{
                    result.soil[lo]+=bulk/b.area;result.soil_water_m3[lo]+=water;result.moved_to_m3[lo]+=bulk*(1-mesh.porosity);
                    saturation[lo]=relative_water(lo);enqueue(lo);
                }
                saturation[hi]=relative_water(hi);enqueue(hi);
                for(int j=mesh.offsets[hi];j<mesh.offsets[hi+1];++j)enqueue(mesh.adjacent[j]);
                if(++transfers>128*mesh.edges.size())throw std::runtime_error("colluvium: slope relaxation failed to converge");
            }
        }
        return moved;
    }
};
}
ColluvialResponse colluvial_storm(const LocalMesh&m,const Config&cfg,const LocalWaterForcing&w,
                                  const ColluvialMaterial&p){
    if(m.nodes.empty() || w.rain_mm.size()!=w.temp_c.size() || !(w.climate_rain_mm>0 && w.day_seconds>0) ||
       !(p.cohesion_pa>=0 && p.friction_deg>0 && p.friction_deg<90 && p.conductivity_m_s>0 &&
         p.specific_yield>0 && p.specific_yield<=m.porosity && p.grain_density>rho_water &&
         p.tolerance_m>0 && p.recharge_scale>=0 && p.recharge_scale<=1 && p.subdivisions_per_day>=1 &&
         p.subdivisions_per_day<=48) || !std::isfinite(p.cohesion_pa+p.friction_deg+p.conductivity_m_s+
         p.specific_yield+p.grain_density+p.tolerance_m+p.recharge_scale))
        throw std::invalid_argument("colluvium: invalid source, material or forcing");
    const size_t n=m.nodes.size();const double dt=w.day_seconds/p.subdivisions_per_day;
    std::vector<double> rock(n),routing_water(n),memory(n),response(n),source_factor(n),temperature_offset(n);
    ColluvialResponse o;o.soil.resize(n);o.soil_water_m3.resize(n);o.snow_m3.resize(n);
    o.moved_from_m3.resize(n);o.moved_to_m3.resize(n);o.peak_saturation.resize(n);
    for(size_t k=0;k<n;++k){const auto& v=m.nodes[k];rock[k]=v.rock;o.soil[k]=v.soil;
        o.initial_soil_m3+=v.soil*v.area*(1-m.porosity);
        source_factor[k]=v.area*.001*std::min(v.rain_mm,std::max(0.,v.runoff_mm))*std::clamp(v.bfi,0.,1.)*p.recharge_scale/w.climate_rain_mm;
        temperature_offset[k]=w.lapse_c_km*(w.reference_height_m-v.rock-v.soil)*.001;}
    const auto route=local_routes(m,rock);
    for(size_t k=0;k<n;++k){
        const int j=route.receiver[k];const double length=j>=0?route.length[k]:std::sqrt(m.nodes[k].area);
        const double slope=j>=0 && length>0?std::max(0.,rock[k]-rock[j])/length:0.;
        const double sin_cos=slope/(1.+slope*slope);
        const double rate=p.conductivity_m_s*sin_cos/(p.specific_yield*std::max(length,1e-9));
        const double a=dt*rate;memory[k]=std::exp(-a);response[k]=a>1e-8?-std::expm1(-a)/a:1.-a*.5;
    }
    SoilSlope slope(m,p,o);o.dry_solid_transfer_m3=slope.relax();
    for(size_t d=0;d<w.rain_mm.size();++d){
        if(!(w.rain_mm[d]>=0) || !std::isfinite(w.rain_mm[d]+w.temp_c[d]))throw std::invalid_argument("colluvium: invalid weather day");
        double daily=0.;
        for(int sub=0;sub<p.subdivisions_per_day;++sub){
            std::fill(routing_water.begin(),routing_water.end(),0.);
            for(auto it=route.order.rbegin();it!=route.order.rend();++it){
                const int k=*it;const auto& v=m.nodes[k];const double temp=w.temp_c[d]+temperature_offset[k];
                double water=w.rain_mm[d]*source_factor[k]/p.subdivisions_per_day;o.rain_and_snow_m3+=water;
                if(temp<=cfg.get("rivers.snow_t_c")){o.snow_m3[k]+=water;water=0;}
                const double melt=std::min(o.snow_m3[k],std::max(0.,temp-cfg.get("rivers.melt_t_c"))*
                    cfg.get("rivers.ddf_mm")*source_factor[k]/p.subdivisions_per_day);
                o.snow_m3[k]-=melt;water+=melt;
                const double admitted=std::min(water,p.conductivity_m_s*dt*v.area);
                o.surface_excess_m3+=water-admitted;
                const double input=admitted+routing_water[k],previous=o.soil_water_m3[k];
                const double stored=previous*memory[k]+input*response[k];
                const double drained=std::max(0.,previous+input-stored),capacity=p.specific_yield*o.soil[k]*v.area;
                o.soil_water_m3[k]=std::min(stored,capacity);o.surface_excess_m3+=std::max(0.,stored-capacity);
                if(route.receiver[k]>=0)routing_water[route.receiver[k]]+=drained;else o.drainage_m3+=drained;
            }
            daily+=slope.relax();
        }
        o.daily_transfer_m3.push_back(daily);o.wet_solid_transfer_m3+=daily;
    }
    double stored=0.;for(size_t k=0;k<n;++k){o.final_soil_m3+=o.soil[k]*m.nodes[k].area*(1-m.porosity);stored+=o.soil_water_m3[k]+o.snow_m3[k];}
    o.solid_residual_m3=o.initial_soil_m3-o.final_soil_m3-o.solid_export_m3;
    o.water_residual_m3=o.rain_and_snow_m3-o.drainage_m3-o.surface_excess_m3-stored;
    return o;
}
}
