#include "skyisle/island/local_passages.hpp"
#include "skyisle/island/build.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace skyisle::island {
std::vector<double> local_runoff_factors(const LocalMesh&m,const Config&c,const LocalWaterForcing&w){
    const size_t days=w.rain_mm.size();
    if(!days || days!=w.temp_c.size() || !(w.climate_rain_mm>0) || w.reference_temp_c.empty())
        throw std::invalid_argument("forming flow: missing actual climate history");
    for(size_t d=0;d<days;++d)if(!(w.rain_mm[d]>=0) || !std::isfinite(w.rain_mm[d]+w.temp_c[d]))
        throw std::invalid_argument("forming flow: invalid daily precipitation or temperature");
    const int bands=std::max(1,c.geti("rivers.bands"));
    struct Band {double annual=0,height=0,baseflow=0;};
    std::vector<Band> groups(LI_COUNT*bands);
    double low=INFINITY,high=-INFINITY,annual=0;
    for(const auto&n:m.nodes){low=std::min(low,n.rock+n.soil);high=std::max(high,n.rock+n.soil);}
    for(const auto&n:m.nodes){
        const double z=n.rock+n.soil,v=n.runoff_mm*.001*n.area;
        const int li=lith_at(n.rock,n.top,n.floor,m.strat);
        auto&g=groups[li*bands+std::min(bands-1,int(bands*(z-low)/std::max(1.,high-low)))];
        g.annual+=v;g.height+=v*z;g.baseflow+=v*n.bfi;annual+=v;
    }
    std::vector<double> factors(days);
    if(annual==0)return factors;
    const auto&recession=c.list("water.recession_days");
    const double fast_fraction=-std::expm1(-1/c.get("rivers.quick_min_days"));
    for(size_t i=0;i<groups.size();++i){
        const auto&g=groups[i];
        if(g.annual<=0)continue;
        const double z=g.height/g.annual,base=std::clamp(g.baseflow/g.annual,0.,1.);
        const double tau=recession[std::clamp(int(i)/bands-1,0,int(recession.size())-1)];
        const double slow_fraction=-std::expm1(-1/std::max(1.,tau));
        double snow=0,fast=0,slow=0;
        for(size_t day=0;day<days;++day){
            const double t=w.temp_c[day]+w.lapse_c_km*(w.reference_height_m-z)/1000;
            double liquid=w.rain_mm[day];
            if(t<=c.get("rivers.snow_t_c")){snow+=liquid;liquid=0;}
            const double melt=std::min(snow,c.get("rivers.ddf_mm")*std::max(0.,t-c.get("rivers.melt_t_c")));
            snow-=melt;liquid=(liquid+melt)/w.climate_rain_mm;
            fast+=(1-base)*liquid;slow+=base*liquid;
            const double delivered=fast_fraction*fast+slow_fraction*slow;
            fast*=1-fast_fraction;slow*=1-slow_fraction;
            factors[day]+=g.annual/annual*delivered*double(w.reference_temp_c.size());
        }
    }
    return factors;
}

LocalPassageRouting local_route_passages(const LocalMesh&m,const LocalRoute&r,
        const std::vector<uint8_t>&lith,const std::vector<double>&z,const Config&c,double rbar){
    const size_t n=m.nodes.size();
    const double side=c.get("local.passage_side_m"),roughness=c.get("local.passage_manning_n");
    const double year=c.get("local.seconds_per_year"),exponent=c.get("surface.spl_m");
    const auto&factors=c.list("local.forming_flow_factors");
    const auto&weights=c.list("local.forming_flow_weights");
    if(!(side>=0 && roughness>0 && rbar>0 && year>0) || !std::isfinite(side+roughness+rbar+year) ||
       factors.empty() || factors.size()!=weights.size() ||
       std::fabs(std::accumulate(weights.begin(),weights.end(),0.)-1.)>1e-10)
        throw std::invalid_argument("forming flow: invalid passage, calendar or weather classes");
    const double min_area=c.get("hydro.stream_min_km2")*1e6,tolerance=c.get("surface.lake_tol_m");
    std::vector<double> area(n),rain(n),length_to_exit(n),score(n,-1);
    std::vector<int> endpoint(n,-1),inlet(n,-1);
    std::vector<uint8_t> allogenic(n);
    for(size_t k=0;k<n;++k){area[k]=m.nodes[k].area;rain[k]=area[k]*m.nodes[k].runoff_mm/1000;}
    for(auto it=r.order.rbegin();it!=r.order.rend();++it)if(r.receiver[*it]>=0)area[r.receiver[*it]]+=area[*it];
    for(int k:r.order){
        if(lith[k]!=LI_LIME)continue;
        const int j=r.receiver[k];
        if(j<0){endpoint[k]=k;continue;}
        endpoint[k]=lith[j]==LI_LIME?endpoint[j]:j;
        length_to_exit[k]=std::hypot(r.length[k],z[k]-z[j])+(lith[j]==LI_LIME?length_to_exit[j]:0.);
    }
    auto offer=[&](int k,double supply,bool contact){
        const int e=endpoint[k];
        if(e<0 || e==k || z[k]<=z[e] || area[k]<min_area)return;
        // Prefer a resolved external stream entering the carbonate layer.
        // In its absence use an actual enclosed floor, not all carbonate cells.
        if((contact && !allogenic[e]) || (contact==bool(allogenic[e]) && supply>score[e])){
            inlet[e]=k;score[e]=supply;allogenic[e]=contact;
        }
    };
    for(int k:r.order){
        const int j=r.receiver[k];
        if(j>=0 && lith[k]!=LI_LIME && lith[j]==LI_LIME && area[k]>=min_area)offer(j,r.water[k],true);
        if(lith[k]==LI_LIME && r.filled[k]-z[k]>tolerance){
            bool floor=true;
            for(int p=m.offsets[k];p<m.offsets[k+1];++p)if(z[m.adjacent[p]]<z[k]){floor=false;break;}
            if(floor)offer(k,r.water[k],false);
        }
    }
    LocalPassageRouting o;
    o.destination.assign(n,-1);o.capacity_m3s.resize(n);o.length_m.resize(n);o.surface_m3yr.resize(n);
    o.captured_m3yr.resize(n);o.area_power.resize(n);
    for(size_t e=0;e<n;++e)if(inlet[e]>=0 && side>0){
        const int k=inlet[e];o.destination[k]=int(e);
        o.length_m[k]=length_to_exit[k];
        o.capacity_m3s[k]=side*side*std::pow(side/4,2./3)*std::sqrt((z[k]-z[e])/length_to_exit[k])/roughness;
        if(allogenic[e])++o.contacts;else ++o.depressions;
    }
    const double own=std::accumulate(rain.begin(),rain.end(),0.);
    std::vector<double> q(n);
    for(size_t b=0;b<factors.size();++b){
        if(!(weights[b]>=0 && factors[b]>=0) || !std::isfinite(weights[b]+factors[b]))
            throw std::invalid_argument("forming flow: nonfinite or negative flow class");
        double export_q=0;
        std::fill(q.begin(),q.end(),0.);
        for(auto it=r.order.rbegin();it!=r.order.rend();++it){
            const int k=*it,j=r.receiver[k];double available=q[k]+rain[k]*factors[b];
            if(o.destination[k]>=0){
                const double lost=std::min(available,o.capacity_m3s[k]*year);
                q[o.destination[k]]+=lost;o.captured_m3yr[k]+=weights[b]*lost;available-=lost;
            }
            if(j>=0)q[j]+=available;else export_q+=available;
            o.surface_m3yr[k]+=weights[b]*available;
            o.area_power[k]+=weights[b]*std::pow(available/rbar,exponent);
        }
        o.input_m3yr+=weights[b]*own*factors[b];o.exit_m3yr+=weights[b]*export_q;
        o.max_budget_difference_m3yr=std::max(o.max_budget_difference_m3yr,std::fabs(export_q-own*factors[b]));
    }
    return o;
}
}
