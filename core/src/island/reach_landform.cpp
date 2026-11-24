#include "skyisle/island/reach_landform.hpp"
#include "skyisle/island/local_bedload.hpp"
#include "section_rating.hpp"
#include "reach_lateral_load.hpp"
#include "reach_repose.hpp"
#include "reach_gravel_routing.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <queue>
#include <stdexcept>

namespace skyisle::island {
namespace {
using section_detail::Curve;
using section_detail::ShapeGeometry;
constexpr double g=9.81, calcite_density=2710., sediment_density=2650.;

void check_survey(const ReachLandformSurvey& s,const ReachLandformForcing& f,
                  double years,double step,double limit) {
    const size_t n=s.area.size(), nr=s.stations.size(), nx=s.lateral.size(), bins=nr*nx;
    if(!n || nr<3 || nx<3 || s.rock.size()!=n || s.soil.size()!=n || s.immobile.size()!=n ||
       s.carbonate.size()!=n || s.samples.size()!=bins || s.weights.size()!=bins ||
       s.offsets.size()!=bins+1 || s.owned_area.size()!=s.owners.size() || s.offsets.front()!=0 ||
       s.offsets.back()!=int(s.owners.size()))
        throw std::invalid_argument("reach formation: incomplete native survey");
    for(const auto* axis:{&s.stations,&s.lateral})
        for(size_t i=0;i<axis->size();++i)
            if(!std::isfinite((*axis)[i]) || (i && (*axis)[i]<=(*axis)[i-1]))
                throw std::invalid_argument("reach formation: unordered survey axis");
    if(f.discharge.empty() || f.discharge.size()!=f.frequency.size() ||
       std::abs(std::accumulate(f.frequency.begin(),f.frequency.end(),0.)-1.)>1e-8)
        throw std::invalid_argument("reach formation: invalid flow distribution");
    if(f.gravel_routing!=ReachGravelRouting::section_mean && (!f.area_sections || f.discharge.size()!=1))
        throw std::invalid_argument("reach gravel strips require native area sections and one chronological flow");
    if(f.integrate_strip_capacity && f.gravel_routing==ReachGravelRouting::section_mean)
        throw std::invalid_argument("local strip capacity requires a strip routing mode");
    if((!s.local_section.empty() && s.local_section.size()!=bins) ||
       (!f.local_discharge.empty() && f.local_discharge.size()!=nr*f.frequency.size()) ||
       (!f.downstream_stage.empty() && f.downstream_stage.size()!=f.frequency.size()))
        throw std::invalid_argument("reach formation: inconsistent measured reach boundary");
    for(double q:f.local_discharge)if(!(q>=0 && std::isfinite(q)))throw std::invalid_argument("reach formation: invalid station discharge");
    for(double h:f.downstream_stage)if(!std::isfinite(h))throw std::invalid_argument("reach formation: invalid measured downstream stage");
    if(!f.tributary_solid_m3yr.empty() && f.tributary_solid_m3yr.size()!=nr)throw std::invalid_argument("reach formation: wrong tributary count");
    for(double supply:f.tributary_solid_m3yr)if(!(supply>=0 && std::isfinite(supply)))throw std::invalid_argument("reach formation: invalid tributary supply");
    if(!s.curvature_per_m.empty()){
        if(s.curvature_per_m.size()!=nr || !(f.secondary_flow_factor>=0 && f.grain_friction_tangent>0) ||
           !std::isfinite(f.secondary_flow_factor+f.grain_friction_tangent))throw std::invalid_argument("reach formation: invalid transverse grain forcing");
        for(double k:s.curvature_per_m)if(!std::isfinite(k))throw std::invalid_argument("reach formation: nonfinite channel curvature");
    }
    for(size_t i=0;i<f.discharge.size();++i)
        if(!(f.discharge[i]>=0 && f.frequency[i]>0) || !std::isfinite(f.discharge[i]+f.frequency[i]))
            throw std::invalid_argument("reach formation: invalid flow regime");
    if(!(f.manning>0 && f.grain_m>0 && f.skin_fraction>=0 && f.skin_fraction<=1 &&
         f.gravel_porosity>=0 && f.gravel_porosity<1 && f.mineral_porosity>=0 && f.mineral_porosity<1 &&
         f.seconds_per_year>0 && f.bedload_supply_m3yr>=0 && f.carbonate_kg_m3>=0 &&
         f.equilibrium_kg_m3>=0 && f.mineral_transfer_m_s>=0 && f.upstream_activated_fraction>=0 &&
         f.upstream_activated_fraction<=1 && f.outlet_slope>0 && f.mineral_wear_m3_j>=0 &&
         years>=0 && step>0 && limit>0) ||
       !std::isfinite(f.manning+f.grain_m+f.skin_fraction+f.seconds_per_year+f.bedload_supply_m3yr+
                     f.carbonate_kg_m3+f.equilibrium_kg_m3+f.mineral_transfer_m_s+
                     f.upstream_activated_fraction+f.outlet_slope+f.mineral_wear_m3_j+years+step+limit))
        throw std::invalid_argument("reach formation: invalid material or time");
    std::vector<double> assigned(n);
    for(size_t k=0;k<bins;++k) {
        if(s.offsets[k]>s.offsets[k+1])throw std::invalid_argument("reach formation: invalid ownership offsets");
        double sum=0;
        for(int j=0;j<3;++j) {
            const int v=s.samples[k][j];const double w=s.weights[k][j];
            if(v<0 || size_t(v)>=n || !(w>=0 && std::isfinite(w)))
                throw std::invalid_argument("reach formation: invalid interpolation");
            sum+=w;
        }
        if(std::abs(sum-1.)>1e-8)throw std::invalid_argument("reach formation: nonunit interpolation");
        for(int j=s.offsets[k];j<s.offsets[k+1];++j) {
            const int v=s.owners[j];const double a=s.owned_area[j];
            if(v<0 || size_t(v)>=n || !(a>=0 && std::isfinite(a)))
                throw std::invalid_argument("reach formation: invalid owned area");
            assigned[v]+=a;
        }
    }
    for(size_t i=0;i<n;++i)
        if(!(s.area[i]>0 && s.immobile[i]>=0 && s.soil[i]>=s.immobile[i]-1e-9 && s.carbonate[i]>=0) ||
           !std::isfinite(s.area[i]+s.rock[i]+s.soil[i]+s.immobile[i]+s.carbonate[i]) ||
           assigned[i]>s.area[i]*(1.+1e-8)+1e-7)
            throw std::invalid_argument("reach formation: invalid native inventory");
}

double friction(const ShapeGeometry& a,double q,double manning) {
    if(q==0)return 0.;
    if(a.area<=0 || a.perimeter<=0)return std::numeric_limits<double>::infinity();
    return std::pow(manning*q/(a.area*std::pow(a.area/a.perimeter,2./3.)),2);
}
// Standard-step energy balance on the subcritical branch. If downstream water
// cannot drown a crest, critical flow at the upstream section is the control.
std::vector<double> water_profile(const std::vector<Curve>& curve,const std::vector<double>& station,
                                  double reference_q,double manning,double outlet_grade,
                                  const std::vector<double>& spill={},const double* local_q=nullptr,
                                  double tail_stage=std::numeric_limits<double>::quiet_NaN()) {
    std::vector<double> stage(station.size());
    auto discharge=[&](size_t i){return local_q?local_q[i]:reference_q;};
    const double last_q=discharge(stage.size()-1);
    stage.back()=std::isfinite(tail_stage)?std::max(tail_stage,curve.back().critical(last_q)):
                                          curve.back().normal(last_q,outlet_grade,manning);
    if(!spill.empty())stage.back()=std::max(stage.back(),spill.back());
    for(size_t end=stage.size()-1;end>0;--end) {
        const size_t i=end-1;const double distance=station[end]-station[i],q=discharge(i),q_down=discharge(end);
        const double minimum=spill.empty()?curve[i].floor():spill[i];
        if(q==0){stage[i]=std::max({curve[i].floor(),stage[end],minimum});continue;}
        const double critical=curve[i].critical(q);const auto tail=curve[end].at(stage[end]);
        const double target=stage[end]+(q_down>0?.5*std::pow(q_down/tail.area,2)/g:0.);
        const double downstream_friction=friction(tail,q_down,manning);
        auto residual=[&](double h){
            const auto upstream=curve[i].at(h);
            // Average conveyance avoids letting one almost-dry face set the
            // friction head of an entire pool.
            const double a=friction(upstream,q,manning);
            const double reach_friction=4./std::pow(1./std::sqrt(a)+1./std::sqrt(downstream_friction),2);
            return h+.5*std::pow(q/upstream.area,2)/g-target-distance*reach_friction;
        };
        if(residual(critical)>=0){stage[i]=std::max(critical,minimum);continue;}
        double lo=critical,hi=std::max(critical+1.,stage[end]+1.);
        while(residual(hi)<0)hi=critical+2.*(hi-critical);
        for(int it=0;it<26;++it){const double h=.5*(lo+hi);if(residual(h)>0)hi=h;else lo=h;}
        stage[i]=std::max(.5*(lo+hi),minimum);
    }
    return stage;
}

struct AnnualRates {
    std::vector<double> capacity,wet,settle,mineral,impact,side;
    std::vector<double> strip_water,strip_capacity;
    double mineral_in_kg=0,mineral_out_kg=0,lateral_ratio=0;
};
double native_bin_height(const ReachLandformSurvey& s,const std::vector<double>& z,const std::vector<double>& area,size_t k,bool area_sections){
    double h=0.;
    if(area_sections && area[k]>0){
        for(int j=s.offsets[k];j<s.offsets[k+1];++j)h+=z[s.owners[j]]*s.owned_area[j];
        return h/area[k];
    }
    for(int j=0;j<3;++j)h+=s.weights[k][j]*z[s.samples[k][j]];
    return h;
}
class SpillGraph {
    int outlet=-1;
    std::vector<std::vector<std::pair<int,double>>> adjacent;
public:
    SpillGraph(const ReachDrainageSupport& s,size_t changed):outlet(s.outlet) {
        if(s.edges.empty())return;
        if(s.outlet!=int(changed) || s.vertices<=s.outlet || s.edges.size()!=s.saddle.size())
            throw std::invalid_argument("reach drainage: invalid exterior support");
        adjacent.resize(s.vertices);
        for(size_t i=0;i<s.edges.size();++i){const auto [a,b]=s.edges[i];const double h=s.saddle[i];
            if(a<0 || b<0 || a>=s.vertices || b>=s.vertices || a==b || !std::isfinite(h))
                throw std::invalid_argument("reach drainage: invalid fixed saddle");
            adjacent[a].emplace_back(b,h);adjacent[b].emplace_back(a,h);}
    }
    std::vector<double> escape(const std::vector<double>& z) const {
        if(adjacent.empty())return {};
        using Entry=std::pair<double,int>;
        std::vector<double> best(adjacent.size(),std::numeric_limits<double>::infinity());
        std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> todo;
        best[outlet]=std::numeric_limits<double>::lowest();todo.emplace(best[outlet],outlet);
        while(!todo.empty()){
            const auto [level,k]=todo.top();todo.pop();if(level!=best[k])continue;
            for(const auto& [j,sill]:adjacent[k]){
                double h=std::max(level,sill);if(size_t(j)<z.size())h=std::max(z[j],h);
                if(h<best[j]){best[j]=h;todo.emplace(h,j);}
            }
        }
        best.resize(z.size());return best;
    }
};
AnnualRates rates(const ReachLandformSurvey& s,const ReachLandformForcing& f,
                  const std::vector<double>& bed,const std::vector<double>& bin_area,const std::vector<double>& escape,
                  ReachLandformResult* survey=nullptr) {
    const size_t nr=s.stations.size(),nx=s.lateral.size(),bins=nr*nx;
    AnnualRates r;r.capacity.resize(nr);r.wet.resize(bins);r.settle.resize(bins);r.mineral.resize(bins);r.impact.resize(nr);
    if(!s.curvature_per_m.empty())r.side.resize(bins);
    if(f.gravel_routing!=ReachGravelRouting::section_mean){r.strip_water.resize(bins);r.strip_capacity.resize(bins);}
    std::vector<Curve> curves;curves.reserve(nr);
    std::vector<size_t> first(nr,0),last(nr,nx-1);
    std::vector<double> spill(escape.empty()?0:nr);
    for(size_t i=0;i<nr;++i){
        const size_t off=i*nx;
        if(!s.local_section.empty()){
            size_t middle=std::min(size_t(std::lower_bound(s.lateral.begin(),s.lateral.end(),0.)-s.lateral.begin()),nx-1);
            size_t left=middle,right=middle;
            while(left>0 && s.local_section[off+left-1])--left;
            while(right+1<nx && s.local_section[off+right+1])++right;
            if(right-left<2)throw std::invalid_argument("reach formation: section does not own its flow axis");
            first[i]=left;last[i]=right;
        }
        const size_t left=first[i],right=last[i];
        if(f.area_sections){
            double ds=.5*(s.stations[std::min(i+1,nr-1)]-s.stations[i?i-1:0]);
            std::vector<double> x,w,h,p;
            for(size_t j=left;j<=right;++j){const size_t k=off+j;if(bin_area[k]<=0)continue;
                x.push_back(s.lateral[j]);w.push_back(bin_area[k]/ds);h.push_back(bed[k]);}
            for(size_t j=0;j<h.size();++j){const size_t l=j?j-1:0,r=std::min(j+1,h.size()-1);
                const double slope=l==r?0.:(h[r]-h[l])/(x[r]-x[l]);p.push_back(w[j]*std::hypot(1.,slope));}
            curves.emplace_back(Curve::AreaStrips{},w,h,p);
        }else curves.emplace_back(std::vector<double>(s.lateral.begin()+left,s.lateral.begin()+right+1),
                                  std::vector<double>(bed.begin()+off+left,bed.begin()+off+right+1),true);
        if(!escape.empty()){
            double lip=std::numeric_limits<double>::infinity();
            for(size_t j=left;j<=right;++j){
                const size_t k=off+j;
                if(f.area_sections){
                    for(int a=s.offsets[k];a<s.offsets[k+1];++a)if(s.owned_area[a]>0)lip=std::min(lip,std::max(bed[k],escape[s.owners[a]]));
                    continue;
                }
                const auto& v=s.samples[k];
                lip=std::min(lip,std::max(bed[off+j],std::min({escape[v[0]],escape[v[1]],escape[v[2]]})));
            }
            if(!std::isfinite(lip))throw std::runtime_error("reach drainage: section has no path to the island edge");
            spill[i]=lip;
        }
    }
    if(survey)survey->spill_controls=spill;
    std::vector<double> take(nx);
    for(size_t regime=0;regime<f.discharge.size();++regime) {
        const double* local=f.local_discharge.empty()?nullptr:f.local_discharge.data()+regime*nr;
        const double upstream=local?local[0]:f.discharge[regime],seconds=f.frequency[regime]*f.seconds_per_year;
        const double tail=f.downstream_stage.empty()?std::numeric_limits<double>::quiet_NaN():f.downstream_stage[regime];
        const auto stage=water_profile(curves,s.stations,upstream,f.manning,f.outlet_slope,spill,local,tail);
        if(survey)survey->stages.insert(survey->stages.end(),stage.begin(),stage.end());
        const double equilibrium=std::min(f.carbonate_kg_m3,f.equilibrium_kg_m3);
        const double excess=f.carbonate_kg_m3-equilibrium;
        double fresh=excess*upstream*(1.-f.upstream_activated_fraction),active=excess*upstream-fresh;
        double conservative=equilibrium*upstream,previous_q=upstream;
        r.mineral_in_kg+=seconds*upstream*f.carbonate_kg_m3;
        for(size_t i=0;i<nr;++i) {
            const double q=local?local[i]:upstream;
            if(q>previous_q){const double added=q-previous_q;
                // Lateral gains use the catchment source concentration. Treat
                // newly delivered excess as fresh until it exchanges gas.
                conservative+=equilibrium*added;fresh+=excess*added;r.mineral_in_kg+=seconds*f.carbonate_kg_m3*added;
            }else if(q<previous_q){const double remain=q/previous_q;
                r.mineral_out_kg+=seconds*(conservative+fresh+active)*(1-remain);
                conservative*=remain;fresh*=remain;active*=remain;
            }
            previous_q=q;const size_t off=i*nx;
            if(q<=0){
                // Gravel arriving at a losing reach can settle in its standing
                // pool, or at the lowest supported point of its dry bed.
                double toe=std::numeric_limits<double>::infinity();
                for(size_t j=first[i];j<=last[i];++j)if(bin_area[off+j]>0)toe=std::min(toe,bed[off+j]);
                for(size_t j=first[i];j<=last[i];++j)if(bed[off+j]<stage[i] || bed[off+j]==toe){
                    r.settle[off+j]+=f.frequency[regime];
                    if(!r.strip_water.empty())r.strip_water[off+j]=bin_area[off+j];
                }
                continue;
            }
            const auto h=curves[i].at(stage[i]);const double u=q/h.area;
            const double sf=friction(h,q,f.manning),rr=h.area/h.perimeter;
            if(r.side.empty())r.capacity[i]+=seconds*gravel_bedload_capacity(h.top,u,rr,f.grain_m,f.manning,f.skin_fraction);
            const double ds=(s.stations[std::min(i+1,nr-1)]-s.stations[i?i-1:0])*.5;
            r.impact[i]+=f.frequency[regime]*sf*ds;
            const double lateral=std::max(0.,stage[i]-std::min(bed[off+first[i]],bed[off+last[i]]));
            r.lateral_ratio=std::max(r.lateral_ratio,lateral/std::max(1e-8,stage[i]-curves[i].floor()));
            // Raymond et al. (2012), table 2, equation 5. A Schmidt-600
            // reference gas is an explicit proxy for stream CO2 exchange.
            const double gas=(2841.*u*sf+2.02)/86400.;
            const double activated=fresh*(-std::expm1(-gas*h.top*ds/q));
            fresh-=activated;active+=activated;
            double area_rate=0.,conveyance=0.;
            for(size_t j=first[i];j<=last[i];++j){
                const double width=f.area_sections?bin_area[off+j]/ds:.5*(s.lateral[std::min(j+1,nx-1)]-s.lateral[j?j-1:0]);
                const double depth=std::max(0.,stage[i]-bed[off+j]);
                take[j]=std::pow(depth,2./3.);conveyance+=width*depth*take[j];
            }
            if(!r.side.empty() && conveyance>0){
                if(f.area_sections)for(size_t j=first[i];j<=last[i];++j){const size_t k=off+j;
                    const double d=stage[i]-bed[k];if(d<=0 || bin_area[k]==0)continue;
                    const size_t l=j>first[i]?j-1:j,nj=j<last[i]?j+1:j;
                    const double slope=(bed[off+nj]-bed[off+l])/(s.lateral[nj]-s.lateral[l]);
                    const double t=f.secondary_flow_factor*d*s.curvature_per_m[i]-slope/f.grain_friction_tangent;
                    r.capacity[i]+=seconds*gravel_bedload_capacity(bin_area[k]/ds,q*std::pow(d,2./3.)/conveyance,d,f.grain_m,f.manning,f.skin_fraction)/std::hypot(1.,t);}
                for(size_t j=first[i];j<last[i];++j){
                    const size_t k=off+j;const double dx=s.lateral[j+1]-s.lateral[j];
                    const double d0=stage[i]-bed[k],d1=stage[i]-bed[k+1];
                    const double upper=std::max(d0,d1),lower=std::min(d0,d1);if(upper<=0)continue;
                    const double fraction=lower>=0?1.:upper/(upper-lower),depth=.5*(upper+std::max(0.,lower));
                    const double velocity=q*std::pow(depth,2./3.)/conveyance;
                    const double unit=gravel_bedload_capacity(1.,velocity,depth,f.grain_m,f.manning,f.skin_fraction);
                    // Near-bed inward secondary current against downslope grain
                    // weight (Engelund, 1974). Direction is normalized so that
                    // projecting the transport vector cannot increase its size.
                    const double sideways=f.secondary_flow_factor*depth*s.curvature_per_m[i]-(bed[k+1]-bed[k])/(dx*f.grain_friction_tangent);
                    const double norm=std::hypot(1.,sideways);
                    if(!f.area_sections)r.capacity[i]+=seconds*unit*dx*fraction/norm;
                    if(lower>0)r.side[k]+=seconds*unit*ds*sideways/norm;
                }
            }
            double integrated_capacity=0.;
            for(size_t j=first[i];j<=last[i];++j){
                const size_t k=off+j;const double d=std::max(0.,stage[i]-bed[k]);
                if(d<=0){take[j]=0.;continue;}
                const double local_u=conveyance>0?q*take[j]/conveyance:0.;
                r.wet[k]+=f.frequency[regime];r.settle[k]+=f.frequency[regime];
                if(!r.strip_water.empty()){
                    const double width=bin_area[k]/ds;
                    r.strip_water[k]=width*d*local_u;
                    // The width-weighted local radii average to the hydraulic radius,
                    // distributing the same section-average bed stress by local depth.
                    const double radius=rr*d/(h.area/h.top);
                    const double uniform_u=std::pow(radius,2./3.)*std::sqrt(sf)/f.manning;
                    r.strip_capacity[k]=seconds*gravel_bedload_capacity(width,uniform_u,radius,f.grain_m,f.manning,f.skin_fraction);
                    integrated_capacity+=r.strip_capacity[k];
                }
                // Field velocity range of the fast-water facies used as the
                // transfer analogue. Never extrapolate its growth above 2.25 m/s.
                take[j]=bin_area[k]*f.mineral_transfer_m_s*std::min(local_u,2.25)/1.575;
                area_rate+=take[j];
            }
            if(!r.strip_capacity.empty() && !f.integrate_strip_capacity && integrated_capacity>0.){
                const double scale=r.capacity[i]/integrated_capacity;
                for(size_t j=first[i];j<=last[i];++j)r.strip_capacity[off+j]*=scale;
            }
            const double precipitated=active*(-std::expm1(-area_rate/q));
            if(area_rate>0)for(size_t j=first[i];j<=last[i];++j)
                r.mineral[off+j]+=seconds*precipitated*take[j]/(area_rate*calcite_density);
            active-=precipitated;
        }
        r.mineral_out_kg+=seconds*(conservative+active+fresh);
    }
    return r;
}
}

ReachWaterSurvey survey_reach_water(const std::vector<double>& station,const std::vector<double>& lateral,
                                    const std::vector<double>& bed,double q,double manning,double slope) {
    if(station.size()<2 || lateral.size()<3 || bed.size()!=station.size()*lateral.size() ||
       !(q>0 && manning>0 && slope>0) || !std::isfinite(q+manning+slope))
        throw std::invalid_argument("reach water survey: invalid domain or flow");
    std::vector<Curve> curves;curves.reserve(station.size());
    for(size_t k=0;k<station.size();++k) {
        if(!std::isfinite(station[k]) || (k && station[k]<=station[k-1]))throw std::invalid_argument("reach water survey: unordered stations");
        auto start=bed.begin()+k*lateral.size();
        curves.emplace_back(lateral,std::vector<double>(start,start+lateral.size()));
    }
    ReachWaterSurvey result;result.stage=water_profile(curves,station,q,manning,slope);
    for(size_t k=0;k<station.size();++k){const auto geometry=curves[k].at(result.stage[k]);
        result.area.push_back(geometry.area);result.width.push_back(geometry.top);result.velocity.push_back(q/geometry.area);}
    return result;
}

ReachLandformResult form_reach_landform(const ReachLandformSurvey& s,const ReachLandformForcing& f,
                                       double years,double step_years,double max_change_m) {
    check_survey(s,f,years,step_years,max_change_m);
    const size_t n=s.area.size(),nr=s.stations.size(),nx=s.lateral.size(),bins=nr*nx;
    const double solid=1.-f.gravel_porosity,mineral_solid=1.-f.mineral_porosity;
    const SpillGraph drainage(s.drainage,n);
    ReachLandformResult out;out.soil=s.soil;out.carbonate=s.carbonate;
    std::unique_ptr<ReachRepose> stability;
    if(f.repose_degrees!=0){
        stability=std::make_unique<ReachRepose>(s,f);
        if(years>0){std::vector<int> supported=s.owners;std::sort(supported.begin(),supported.end());supported.erase(std::unique(supported.begin(),supported.end()),supported.end());stability->settle(s,out,supported);}
    }
    std::vector<double> bin_area(bins),bed(bins),mobile(bins),wear(n),coating(n),sand(n);
    std::optional<ReachGravelLoad> strips;
    if(f.gravel_routing!=ReachGravelRouting::section_mean && f.move_gravel)strips.emplace(nx);
    for(size_t k=0;k<bins;++k)
        for(int a=s.offsets[k];a<s.offsets[k+1];++a)bin_area[k]+=s.owned_area[a];
    while(out.years<years) {
        std::vector<double> z(n);
        for(size_t j=0;j<n;++j)z[j]=s.rock[j]+out.soil[j]+out.carbonate[j];
        for(size_t k=0;k<bins;++k){
            bed[k]=native_bin_height(s,z,bin_area,k,f.area_sections);mobile[k]=0.;
            for(int a=s.offsets[k];a<s.offsets[k+1];++a){
                const int v=s.owners[a];mobile[k]+=s.owned_area[a]*solid*std::max(0.,out.soil[v]-s.immobile[v]);
            }
        }
        const auto rate=rates(s,f,bed,bin_area,drainage.escape(z));
        out.wet_lateral_edge_ratio=std::max(out.wet_lateral_edge_ratio,rate.lateral_ratio);
        double dt=std::min(step_years,years-out.years),received=0.,tributaries=0.,exported=0.,max_dz=0.,transverse=0.;
        for(int attempt=0;;++attempt) {
            std::fill(sand.begin(),sand.end(),0.);std::fill(coating.begin(),coating.end(),0.);std::fill(wear.begin(),wear.end(),0.);
            // An external measured donor already supplies its own transport
            // limit. Its sediment settles here if the receiving reach slows.
            const double upstream=f.measured_solid_inflow?f.bedload_supply_m3yr:std::min(f.bedload_supply_m3yr,rate.capacity.front());
            received=f.move_gravel?upstream*dt:0.;tributaries=0.;
            if(strips)strips->reset(received);
            double incoming=received;
            for(size_t i=0;i<nr;++i){
                const double side=f.move_gravel && !f.tributary_solid_m3yr.empty()?dt*f.tributary_solid_m3yr[i]:0.;
                incoming+=side;tributaries+=side;
                const size_t off=i*nx;double available=0.,wetted=0.,cement=0.;
                for(size_t j=0;j<nx;++j){const size_t k=off+j;available+=mobile[k]*rate.wet[k];wetted+=bin_area[k]*rate.settle[k];
                    for(int a=s.offsets[k];a<s.offsets[k+1];++a)cement+=s.owned_area[a]*out.carbonate[s.owners[a]]*mineral_solid*rate.wet[k];}
                double passing=f.move_gravel?std::min(incoming+available,rate.capacity[i]*dt):0.;
                if(strips){
                    if(!strips->advance(off,rate.strip_water,rate.strip_capacity,mobile,side,dt,
                                        f.gravel_routing==ReachGravelRouting::stream_tubes)){
                        if(!f.checkpoint_on_migration)throw std::runtime_error("gravel stream left the surveyed cross section");
                        out.migration_station=int(i);break;
                    }
                    passing=strips->outflow;
                }
                const double exchange=incoming-passing;
                const double eroded=std::min(cement,passing*sediment_density*g*rate.impact[i]*f.mineral_wear_m3_j);
                for(size_t j=0;j<nx;++j){
                    const size_t k=off+j;if(bin_area[k]==0)continue;
                    for(int a=s.offsets[k];a<s.offsets[k+1];++a){
                        const int v=s.owners[a];const double area=s.owned_area[a],wet_area=area*rate.wet[k];
                        if(strips){
                            const double change=strips->exchange[j];
                            if(change>0.)sand[v]+=change*area/bin_area[k];
                            if(change<0.)sand[v]+=change*area*solid*std::max(0.,out.soil[v]-s.immobile[v])/mobile[k];
                        }else{
                            if(exchange>0 && wetted>0)sand[v]+=exchange*area*rate.settle[k]/wetted;
                            if(exchange<0 && available>0)sand[v]+=exchange*wet_area*solid*std::max(0.,out.soil[v]-s.immobile[v])/available;
                        }
                        coating[v]+=dt*rate.mineral[k]*area/bin_area[k];
                        if(cement>0)wear[v]+=eroded*wet_area*out.carbonate[v]*mineral_solid/cement;
                    }
                }
                if(exchange>0 && wetted==0){
                    if(!f.checkpoint_on_migration)throw std::runtime_error("reach formation: sediment left the surveyed strip at station "+std::to_string(s.stations[i])+" after "+std::to_string(out.years)+" years");
                    out.migration_station=int(i);break;
                }
                incoming=passing;
            }
            if(out.migration_station>=0)break;
            if(f.move_gravel)transverse=apply_lateral_bedload(s,out,rate.side,bin_area,solid,dt,sand);
            exported=incoming;max_dz=0.;
            for(size_t v=0;v<n;++v)max_dz=std::max(max_dz,(std::abs(sand[v])/solid+(coating[v]+wear[v])/mineral_solid)/s.area[v]);
            if(max_dz<=max_change_m*(1.+1e-9))break;
            if(attempt>=45)throw std::runtime_error("reach formation: could not limit material movement");
            dt*=std::clamp(.9*max_change_m/max_dz,.01,.8);
        }
        if(out.migration_station>=0)break;
        if(out.years+dt==out.years)throw std::runtime_error("reach formation: time stopped advancing");
        std::vector<int> disturbed;
        for(size_t v=0;v<n;++v){
            out.soil[v]+=sand[v]/(solid*s.area[v]);out.carbonate[v]+=(coating[v]-wear[v])/(mineral_solid*s.area[v]);
            if(stability && (sand[v]!=0 || coating[v]!=wear[v]))disturbed.push_back(int(v));
            if(out.soil[v]<s.immobile[v]-1e-8 || out.carbonate[v]<-1e-8)throw std::runtime_error("reach formation: material exhausted");
            out.mineral_precipitated_m3+=coating[v];out.mineral_eroded_m3+=wear[v];
        }
        if(stability)stability->settle(s,out,disturbed);
        out.gravel_in+=received+tributaries;out.gravel_from_tributaries_m3+=tributaries;
        out.gravel_out+=exported;out.transverse_solid_m3+=transverse;
        out.mineral_in_kg+=dt*rate.mineral_in_kg;out.mineral_out_kg+=dt*rate.mineral_out_kg;
        out.max_single_change=std::max(out.max_single_change,max_dz);out.years+=dt;++out.steps;
    }
    out.gravel_out+=out.gravity_export_m3;out.gravel_residual=out.gravel_in-out.gravel_out;
    out.mineral_residual=(out.mineral_in_kg-out.mineral_out_kg)/calcite_density-out.mineral_eroded_m3;
    for(size_t v=0;v<n;++v){
        out.gravel_residual-=(out.soil[v]-s.soil[v])*solid*s.area[v];
        out.mineral_residual-=(out.carbonate[v]-s.carbonate[v])*mineral_solid*s.area[v];
    }
    if(f.record_stages){
        std::vector<double> z(n);for(size_t v=0;v<n;++v)z[v]=s.rock[v]+out.soil[v]+out.carbonate[v];
        for(size_t k=0;k<bins;++k)bed[k]=native_bin_height(s,z,bin_area,k,f.area_sections);
        rates(s,f,bed,bin_area,drainage.escape(z),&out);
    }
    return out;
}
}
