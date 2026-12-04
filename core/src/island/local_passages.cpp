#include "skyisle/island/local_passages.hpp"
#include "skyisle/island/build.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace skyisle::island {
LocalBankSurvey::LocalBankSurvey(const LocalMesh&m):ox(INFINITY),oz(INFINITY),spacing(m.source_res){
    double xmax=-INFINITY,zmax=-INFINITY;
    for(const auto&v:m.nodes){ox=std::min(ox,v.x);oz=std::min(oz,v.z);xmax=std::max(xmax,v.x);zmax=std::max(zmax,v.z);}
    columns=int(std::lround((xmax-ox)/spacing))+1;rows=int(std::lround((zmax-oz)/spacing))+1;
    nodes.assign(size_t(columns)*rows,-1);
    for(size_t k=0;k<m.nodes.size();++k){
        const double u=(m.nodes[k].x-ox)/spacing,v=(m.nodes[k].z-oz)/spacing;
        const int i=int(std::lround(u)),j=int(std::lround(v));
        if(std::fabs(i-u)<1e-7 && std::fabs(j-v)<1e-7)nodes[j*columns+i]=int(k);
    }
}
void LocalWaterForcing::validate_antecedent() const {
    if (antecedent_rain_mm.size() != antecedent_temp_c.size())
        throw std::invalid_argument("watershed antecedent rain and temperature counts differ");
    for (size_t i = 0; i < antecedent_rain_mm.size(); ++i)
        if (!(antecedent_rain_mm[i] >= 0.) || !std::isfinite(antecedent_rain_mm[i]) || !std::isfinite(antecedent_temp_c[i]))
            throw std::invalid_argument("watershed antecedent weather must have finite temperature and nonnegative finite rainfall");
}

double LocalBankSurvey::elevation(double x,double z,const std::vector<double>&ground)const{
    const double u=(x-ox)/spacing,v=(z-oz)/spacing;
    const int i=int(std::floor(u)),j=int(std::floor(v));
    if(i<0 || j<0 || i+1>=columns || j+1>=rows)return NAN;
    double h=0;
    for(int y=0;y<2;++y)for(int a=0;a<2;++a){
        const double w=(a?u-i:1-u+i)*(y?v-j:1-v+j);
        if(w==0)continue;
        const int k=nodes[(j+y)*columns+i+a];if(k<0)return NAN;h+=w*ground[k];
    }
    return h;
}
std::vector<double> local_runoff_factors(const LocalMesh&m,const Config&c,const LocalWaterForcing&w,
        std::vector<int>*node_bands,std::vector<std::vector<double>>*daily_band_response){
    const size_t days=w.rain_mm.size();
    w.validate_antecedent();
    if(!days || days!=w.temp_c.size() || !(w.climate_rain_mm>0) || w.reference_temp_c.empty())
        throw std::invalid_argument("forming flow: missing actual climate history");
    for(size_t d=0;d<days;++d)if(!(w.rain_mm[d]>=0) || !std::isfinite(w.rain_mm[d]+w.temp_c[d]))
        throw std::invalid_argument("forming flow: invalid daily precipitation or temperature");
    const int bands=std::max(1,c.geti("rivers.bands"));
    struct Band {double annual=0,height=0,baseflow=0;};
    std::vector<Band> groups(LI_COUNT*bands);
    if(node_bands){node_bands->clear();node_bands->reserve(m.nodes.size());}
    double low=INFINITY,high=-INFINITY,annual=0;
    for(const auto&n:m.nodes){low=std::min(low,n.rock+n.soil);high=std::max(high,n.rock+n.soil);}
    for(const auto&n:m.nodes){
        const double z=n.rock+n.soil,v=n.runoff_mm*.001*n.area;
        const int li=lith_at(n.rock,n.top,n.floor,m.strat);
        const int bin=li*bands+std::min(bands-1,int(bands*(z-low)/std::max(1.,high-low)));
        if(node_bands)node_bands->push_back(bin);
        auto&g=groups[bin];
        g.annual+=v;g.height+=v*z;g.baseflow+=v*n.bfi;annual+=v;
    }
    std::vector<double> factors(days);
    if(daily_band_response)daily_band_response->assign(groups.size(),std::vector<double>(days));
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
        auto advance = [&](double rain, double temperature) {
            const double t=temperature+w.lapse_c_km*(w.reference_height_m-z)/1000;
            double liquid=rain;
            if(t<=c.get("rivers.snow_t_c")){snow+=liquid;liquid=0;}
            const double melt=std::min(snow,c.get("rivers.ddf_mm")*std::max(0.,t-c.get("rivers.melt_t_c")));
            snow-=melt;liquid=(liquid+melt)/w.climate_rain_mm;
            fast+=(1-base)*liquid;slow+=base*liquid;
            const double delivered=fast_fraction*fast+slow_fraction*slow;
            fast*=1-fast_fraction;slow*=1-slow_fraction;
            return delivered;
        };
        for(size_t d=0;d<w.antecedent_rain_mm.size();++d)advance(w.antecedent_rain_mm[d],w.antecedent_temp_c[d]);
        for(size_t day=0;day<days;++day){
            const double delivered=advance(w.rain_mm[day],w.temp_c[day]);
            if(daily_band_response)(*daily_band_response)[i][day]=delivered;
            factors[day]+=g.annual/annual*delivered*double(w.reference_temp_c.size());
        }
    }
    return factors;
}

Config local_forming_weather(const LocalMesh& mesh, const Config& cfg, const LocalWaterForcing& weather,
                             int spinup_days) {
    if (spinup_days < 0 || static_cast<size_t>(spinup_days) >= weather.rain_mm.size() ||
            !(weather.day_seconds > 0) || !std::isfinite(weather.day_seconds)) {
        throw std::invalid_argument("forming flow: invalid weather evaluation interval");
    }
    const auto daily = local_runoff_factors(mesh, cfg, weather);
    std::vector<double> ordered(daily.begin() + spinup_days, daily.end());
    std::sort(ordered.begin(), ordered.end());

    // 既有成谷试验分档：洪水尾端用更细的分位，保留每档实测来水均值。
    constexpr std::array<double,9> edges{0, .25, .5, .75, .9, .97, .99, .997, 1};
    Config result = cfg;
    result.num["local.seconds_per_year"] = weather.reference_temp_c.size() * weather.day_seconds;
    if(cfg.get("watershed.recharge_weathering",0)!=0)
        result.num["local.forming_days_per_year"]=double(weather.reference_temp_c.size());
    if(cfg.get("watershed.lake_banks",0)!=0) {
        if(weather.wind_ms.size()!=weather.rain_mm.size() || weather.wind_from_deg.size()!=weather.wind_ms.size())
            throw std::invalid_argument("lake shore formation requires corresponding wind and temperature days");
        result.vec["local.shore_wind_ms"].assign(weather.wind_ms.begin()+spinup_days,weather.wind_ms.end());
        result.vec["local.shore_from_deg"].assign(weather.wind_from_deg.begin()+spinup_days,weather.wind_from_deg.end());
        result.vec["local.shore_temp_c"].assign(weather.temp_c.begin()+spinup_days,weather.temp_c.end());
        result.num["local.shore_reference_m"]=weather.reference_height_m;
        result.num["local.shore_lapse_c_km"]=weather.lapse_c_km;
    }
    auto& means = result.vec["local.forming_flow_factors"];
    auto& weights = result.vec["local.forming_flow_weights"];
    means.clear();
    weights.clear();
    for (size_t bin = 1; bin < edges.size(); ++bin) {
        const auto first = ordered.begin() + static_cast<std::ptrdiff_t>(ordered.size() * edges[bin - 1]);
        const auto last = ordered.begin() + static_cast<std::ptrdiff_t>(ordered.size() * edges[bin]);
        if (first == last) continue;
        const double count = static_cast<double>(last - first);
        means.push_back(std::accumulate(first, last, 0.) / count);
        weights.push_back(count / ordered.size());
    }
    return result;
}

LocalPassageRouting local_route_passages(const LocalMesh&m,const LocalRoute&r,
        const std::vector<uint8_t>&lith,const std::vector<double>&z,const Config&c,double rbar,const LocalBankSurvey*banks,bool layout_only){
    const size_t n=m.nodes.size();
    const double side=c.get("local.passage_side_m"),roughness=c.get("local.passage_manning_n");
    if(!(side>=0 && roughness>0 && rbar>0) || !std::isfinite(side+roughness+rbar))
        throw std::invalid_argument("forming flow: invalid passage properties");
    const double min_area=c.get("hydro.stream_min_km2")*1e6,tolerance=c.get("surface.lake_tol_m");
    std::vector<double> area(n),rain(n),length_to_exit(n),score(n,-1);
    std::vector<int> endpoint(n,-1),inlet(n,-1);
    std::vector<uint8_t> allogenic(n);
    for(size_t k=0;k<n;++k){area[k]=m.nodes[k].area;rain[k]=area[k]*m.nodes[k].runoff_mm/1000;}
    for(auto it=r.order.rbegin();it!=r.order.rend();++it)r.deliver(*it,area[*it],area);
    auto primary_length=[&](int k){const int j=r.receiver[k];return r.part(k)>0?std::hypot(m.nodes[j].x-m.nodes[k].x,m.nodes[j].z-m.nodes[k].z):r.length[k];};
    for(int k:r.order){
        if(lith[k]!=LI_LIME)continue;
        const int j=r.receiver[k];
        if(j<0){endpoint[k]=k;continue;}
        endpoint[k]=lith[j]==LI_LIME?endpoint[j]:j;
        length_to_exit[k]=std::hypot(primary_length(k),z[k]-z[j])+(lith[j]==LI_LIME?length_to_exit[j]:0.);
    }
    const double flux=c.get("local.covered_flux_m_s",0.);
    if(!(flux>=0) || !std::isfinite(flux))throw std::invalid_argument("forming flow: invalid bed infiltration rate");
    const double minimum_cover=flux>0?c.list("hydro.reach_lith_grain_mm").at(LI_LIME-1)*.001:0.;
    std::vector<double> resolved_bottom;
    if(banks && flux>0){
        resolved_bottom.assign(n,-INFINITY);
        for(const auto&t:m.triangles){
            const double low=std::min({z[t.a],z[t.b],z[t.c]});
            for(int k:{t.a,t.b,t.c})resolved_bottom[k]=std::max(resolved_bottom[k],low);
        }
    }
    int unresolved=0;
    auto offer=[&](int k,double supply,bool contact){
        const int e=endpoint[k];
        if(e<0 || e==k || z[k]<=z[e] || area[k]<min_area)return;
        if(!resolved_bottom.empty() && m.nodes[k].soil<minimum_cover && resolved_bottom[k]<=z[e]+tolerance){
            ++unresolved;return;
        }
        // Prefer a resolved external stream entering the carbonate layer.
        // In its absence use an actual enclosed floor, not all carbonate cells.
        if((contact && !allogenic[e]) || (contact==bool(allogenic[e]) && supply>score[e])){
            inlet[e]=k;score[e]=supply;allogenic[e]=contact;
        }
    };
    for(int k:r.order){
        if(lith[k]!=LI_LIME)r.receivers(k,[&](int j,double fraction){if(lith[j]==LI_LIME && area[k]*fraction>=min_area)offer(j,r.water[k]*fraction,true);});
        if(lith[k]==LI_LIME && r.filled[k]-z[k]>tolerance){
            bool floor=true;
            for(int p=m.offsets[k];p<m.offsets[k+1];++p)if(z[m.adjacent[p]]<z[k]){floor=false;break;}
            if(floor)offer(k,r.water[k],false);
        }
    }
    LocalPassageRouting o;
    o.destination.assign(n,-1);o.capacity_m3s.resize(n);o.length_m.resize(n);o.surface_m3yr.resize(n);
    o.covered_inlet.resize(n);o.cover_owner.assign(n,-1);
    o.captured_m3yr.resize(n);o.area_power.resize(n);
    o.unresolved_open_candidates=unresolved;
    for(size_t e=0;e<n;++e)if(inlet[e]>=0 && side>0){
        const int k=inlet[e];o.destination[k]=int(e);
        o.length_m[k]=length_to_exit[k];
        o.covered_inlet[k]=flux>0 && m.nodes[k].soil>=minimum_cover;
        if(!o.covered_inlet[k])o.capacity_m3s[k]=side*side*std::pow(side/4,2./3)*std::sqrt((z[k]-z[e])/length_to_exit[k])/roughness;
        if(allogenic[e])++o.contacts;else ++o.depressions;
    }
    if(flux>0)for(size_t k=0;k<n;++k)if(endpoint[k]>=0){
        const int portal=inlet[endpoint[k]];
        if(portal>=0 && o.covered_inlet[portal] && m.nodes[k].soil>=minimum_cover &&
           (area[k]>=min_area || r.filled[k]-z[k]>tolerance)){
            o.cover_owner[k]=portal;
            // Formation uses the entire control area as a conservative
            // possible wetted footprint; weather replay integrates wet area.
            o.capacity_m3s[k]=flux*m.nodes[k].area;
        }
    }
    // The completed bed fixes the portals and pore membership above. Formation
    // flow classes are only needed for the subsequent erosion/supply calculation.
    if(layout_only)return o;
    const double year=c.get("local.seconds_per_year"),exponent=c.get("surface.spl_m");
    const auto&factors=c.list("local.forming_flow_factors");
    const auto&weights=c.list("local.forming_flow_weights");
    if(!(year>0) || !std::isfinite(year) || factors.empty() || factors.size()!=weights.size() ||
       std::fabs(std::accumulate(weights.begin(),weights.end(),0.)-1.)>1e-10)
        throw std::invalid_argument("forming flow: invalid calendar or weather classes");
    std::vector<int>carrier;
    std::vector<double>width_coefficient,area_ceiling;
    if(banks && flux>0){
        carrier.assign(n,-1);width_coefficient.resize(n);area_ceiling.resize(n);
        std::vector<double> group_area(n);
        for(size_t i=0;i<n;++i)if(o.cover_owner[i]>=0)group_area[o.cover_owner[i]]+=m.nodes[i].area;
        for(size_t p=0;p<n;++p)if(o.covered_inlet[p]){
            const int e=o.destination[p];const double reach_slope=(z[p]-z[e])/length_to_exit[p];
            for(int k=int(p);k!=e;k=r.receiver[k]){
                const int j=r.receiver[k];if(j<0)throw std::logic_error("covered channel left before its return");
                if(o.cover_owner[k]!=int(p))continue;
                carrier[k]=int(p);
                const double dx=primary_length(k),offset=m.source_res;
                area_ceiling[k]=group_area[p]*dx/length_to_exit[p];
                const double nx=-(m.nodes[j].z-m.nodes[k].z)/dx,nz=(m.nodes[j].x-m.nodes[k].x)/dx;
                const double left=banks->elevation(m.nodes[k].x+offset*nx,m.nodes[k].z+offset*nz,z)-z[k];
                const double right=banks->elevation(m.nodes[k].x-offset*nx,m.nodes[k].z-offset*nz,z)-z[k];
                if(!(left>tolerance && right>tolerance)){++o.unconfined_bank_sections;continue;}
                const double l=offset/left,b=offset/right,top=l+b;
                const double perimeter=std::hypot(1.,l)+std::hypot(1.,b);
                const double K=.5*top*std::pow(.5*top/perimeter,2./3)*std::sqrt(reach_slope)/c.get("hydro.reach_manning_n");
                width_coefficient[k]=top*std::pow(1./K,3./8);
                ++o.bounded_bank_sections;
            }
        }
    }
    const double own=std::accumulate(rain.begin(),rain.end(),0.);
    std::vector<double> q(n);
    if(c.get("local.submerged_bedload",0)!=0)
        o.surface_class_m3s.assign(factors.size(),std::vector<double>(n));
    for(size_t b=0;b<factors.size();++b){
        if(!(weights[b]>=0 && factors[b]>=0) || !std::isfinite(weights[b]+factors[b]))
            throw std::invalid_argument("forming flow: nonfinite or negative flow class");
        double export_q=0;
        std::fill(q.begin(),q.end(),0.);
        for(auto it=r.order.rbegin();it!=r.order.rend();++it){
            const int k=*it,j=r.receiver[k];double available=q[k]+rain[k]*factors[b];
            const int covered=carrier.empty()?o.cover_owner[k]:carrier[k];
            const int target=covered>=0?o.destination[covered]:!o.covered_inlet[k]?o.destination[k]:-1;
            if(target>=0 && target!=k){
                double capacity=o.capacity_m3s[k];
                if(covered>=0 && !carrier.empty()){
                    const double wet=width_coefficient[k]>0?
                        width_coefficient[k]*std::pow(available/year,3./8)*primary_length(k):area_ceiling[k];
                    capacity=flux*std::min(wet,area_ceiling[k]);
                }
                const double lost=std::min(available,capacity*year);
                q[target]+=lost;o.captured_m3yr[k]+=weights[b]*lost;available-=lost;
            }
            if(j>=0)r.deliver(k,available,q);else export_q+=available;
            if(!o.surface_class_m3s.empty())o.surface_class_m3s[b][k]=available/year;
            o.surface_m3yr[k]+=weights[b]*available;
            o.area_power[k]+=weights[b]*std::pow(available/rbar,exponent);
        }
        o.input_m3yr+=weights[b]*own*factors[b];o.exit_m3yr+=weights[b]*export_q;
        o.max_budget_difference_m3yr=std::max(o.max_budget_difference_m3yr,std::fabs(export_q-own*factors[b]));
    }
    return o;
}

LocalPassageRouting local_route_passages(const LocalMesh& mesh, const Config& cfg,bool layout_only) {
    if (mesh.nodes.empty()) throw std::invalid_argument("forming flow: missing source terrain");
    std::vector<double> ground;
    std::vector<uint8_t> lithology;
    ground.reserve(mesh.nodes.size());
    lithology.reserve(mesh.nodes.size());
    double water = 0, area = 0;
    for (const auto& node : mesh.nodes) {
        ground.push_back(node.rock + node.soil);
        lithology.push_back(lith_at(node.rock, node.top, node.floor, mesh.strat));
        water += node.runoff_mm * .001 * node.area;
        area += node.area;
    }
    const auto route = cfg.get("local.facet_flow", 0) != 0 ? local_facet_routes(mesh, ground) : local_routes(mesh, ground);
    const double runoff = std::max(1e-6, water / area);
    if (cfg.get("local.survey_wetted_width", 0) != 0) {
        const LocalBankSurvey banks(mesh);
        return local_route_passages(mesh, route, lithology, ground, cfg, runoff, &banks,layout_only);
    }
    return local_route_passages(mesh, route, lithology, ground, cfg, runoff,nullptr,layout_only);
}

LocalMappedPassages local_map_passages(const LocalMesh& mesh, const Config& cfg,
                                      double specific_yield, double ground_speed_m_s) {
    if (!(specific_yield > 0 && specific_yield <= 1 && ground_speed_m_s > 0) || !std::isfinite(ground_speed_m_s)) {
        throw std::invalid_argument("local water: invalid covered passage properties");
    }
    const auto route = local_route_passages(mesh, cfg, true);
    LocalMappedPassages result;
    std::vector<int> pipe_index(route.destination.size(), -1);
    for (size_t inlet = 0; inlet < route.destination.size(); ++inlet) {
        if (route.destination[inlet] < 0) continue;
        LocalPipeSpec pipe;
        pipe.inlet_node = static_cast<int>(inlet);
        pipe.spring_node = route.destination[inlet];
        pipe.mapped_length_m = route.length_m[inlet];
        pipe.side_m = cfg.get("local.passage_side_m");
        pipe.manning_n = cfg.get("local.passage_manning_n");
        if (route.covered_inlet[inlet]) {
            pipe.covered_flux_m_s = cfg.get("local.covered_flux_m_s");
            pipe.specific_yield = specific_yield;
            pipe.ground_speed_m_s = ground_speed_m_s;
        }
        pipe_index[inlet] = static_cast<int>(result.pipes.size());
        result.portal_nodes.push_back(pipe.inlet_node);
        result.portal_nodes.push_back(pipe.spring_node);
        result.pipes.push_back(std::move(pipe));
    }
    for (size_t node = 0; node < route.cover_owner.size(); ++node) {
        const int owner = route.cover_owner[node];
        if (owner >= 0) {
            result.pipes.at(pipe_index[owner]).covered_nodes.push_back(static_cast<int>(node));
        }
    }
    std::sort(result.portal_nodes.begin(), result.portal_nodes.end());
    result.portal_nodes.erase(std::unique(result.portal_nodes.begin(), result.portal_nodes.end()), result.portal_nodes.end());
    return result;
}

LocalSupplySeries local_fast_supply(const LocalMesh&m,const Config&c,const LocalWaterForcing&w,const std::vector<int>&gauges,
        const std::vector<int>&lake_nodes,const std::vector<double>&lake_support_area){
    if(c.get("local.covered_flux_m_s",0)>0)throw std::invalid_argument("supply screen: diffuse bank stores require explicit wet areas");
    if(!(w.day_seconds>0) || !std::isfinite(w.day_seconds))throw std::invalid_argument("supply screen: invalid day");
    const size_t n=m.nodes.size(),days=w.rain_mm.size();const double dt=w.day_seconds;
    std::vector<double> z(n),area(n),pond(n);std::vector<uint8_t> lith(n),special(n),lake;
    if(!lake_nodes.empty() || !lake_support_area.empty()){
        if(lake_nodes.empty() || lake_support_area.size()!=n)throw std::invalid_argument("lake supply: incomplete basin footprint");
        lake.resize(n);
        for(int k:lake_nodes){if(k<0 || size_t(k)>=n || lake[k])throw std::invalid_argument("lake supply: invalid intake node");lake[k]=special[k]=1;}
        for(size_t k=0;k<n;++k)if(!(lake_support_area[k]>=0 && lake_support_area[k]<=m.nodes[k].area*(1+1e-12)))throw std::invalid_argument("lake supply: basin area exceeds terrain support");
    }
    double water=0,land=0;
    for(size_t k=0;k<n;++k){
        const auto&v=m.nodes[k];z[k]=v.rock+v.soil;area[k]=v.area;lith[k]=lith_at(v.rock,v.top,v.floor,m.strat);
        water+=v.runoff_mm*.001*v.area;land+=v.area;
    }
    const auto r=c.get("local.facet_flow",0)!=0?local_facet_routes(m,z):local_routes(m,z);
    const auto passages=local_route_passages(m,r,lith,z,c,std::max(1e-6,water/land));
    for(size_t k=0;k<n;++k){
        if(passages.destination[k]>=0){special[k]=1;special[passages.destination[k]]=1;}
        if(r.receiver[k]<0)special[k]=1;
        if(r.part(int(k))>0)special[k]=1;
        pond[k]=std::max(0.,r.filled[k]-z[k])*area[k];
    }
    for(int g:gauges){if(g<0 || size_t(g)>=n)throw std::invalid_argument("supply screen: gauge outside terrain");special[g]=1;}
    for(auto it=r.order.rbegin();it!=r.order.rend();++it){
        const int k=*it;r.deliver(k,area[k],area);r.deliver(k,pond[k],pond);
    }
    std::vector<int> index(n,-1),controls,bins;
    for(int k:r.order){
        if(special[k]){index[k]=int(controls.size());controls.push_back(k);}
        else index[k]=index[r.receiver[k]];
    }
    std::vector<std::vector<double>> climate;
    local_runoff_factors(m,c,w,&bins,&climate);
    std::vector<std::vector<double>> weights(controls.size(),std::vector<double>(climate.size()));
    std::vector<double> lake_band(climate.size());
    for(size_t k=0;k<n;++k){const auto& v=m.nodes[k];const double own=lake.empty()?0.:std::min(v.area,lake_support_area[k]);
        weights[index[k]][bins[k]]+=(v.area-own)*v.runoff_mm*.001;
        if(own>0)lake_band[bins[k]]+=own*v.runoff_mm*.001;
    }
    LocalSupplySeries out;out.graph_nodes=int(controls.size());out.flow_m3s.resize(gauges.size(),std::vector<double>(days));
    if(!lake.empty()){
        out.lake_in_m3.resize(days);out.lake_land_runoff_m3.resize(days);
        for(int k:lake_nodes)if(passages.destination[k]>=0)++out.lake_internal_conduits;
    }
    for(int g:gauges){out.geometric_pond_m3.push_back(pond[g]);out.topographic_area_m2.push_back(area[g]);}
    std::vector<double> routed(controls.size()),surface(controls.size()),stock(controls.size());
    const double side=c.get("local.passage_side_m");
    for(size_t day=0;day<days;++day){
        double inputs=0,exits=0;const double old=std::accumulate(stock.begin(),stock.end(),0.);
        for(size_t i=0;i<controls.size();++i){
            double v=0;for(size_t b=0;b<climate.size();++b)v+=weights[i][b]*climate[b][day];
            routed[i]=v;inputs+=v;
        }
        if(!lake.empty())for(size_t b=0;b<climate.size();++b)out.lake_land_runoff_m3[day]+=lake_band[b]*climate[b][day];
        double accepted_lake=0.;
        for(size_t p=controls.size();p-->0;){
            const int k=controls[p];double available=routed[p];
            if(!lake.empty() && lake[k]){accepted_lake+=available;available=0.;}
            if(passages.destination[k]>=0){
                const double rate=passages.capacity_m3s[k],maximum=side*side*passages.length_m[k];
                const double uptake=std::min(available,rate*dt);available-=uptake;
                const double tau=maximum/rate,decay=std::exp(-dt/tau);
                const double next=std::min(maximum,stock[p]*decay+uptake/dt*tau*(-std::expm1(-dt/tau)));
                routed[index[passages.destination[k]]]+=stock[p]+uptake-next;stock[p]=next;
            }
            surface[p]=available/dt;
            if(r.receiver[k]>=0)r.receivers(k,[&](int to,double fraction){routed[index[to]]+=available*fraction;});else exits+=available;
        }
        for(size_t g=0;g<gauges.size();++g)out.flow_m3s[g][day]=surface[index[gauges[g]]];
        const double end=std::accumulate(stock.begin(),stock.end(),0.);
        if(!lake.empty())out.lake_in_m3[day]=accepted_lake;
        out.max_day_residual_m3=std::max(out.max_day_residual_m3,std::fabs(old+inputs-exits-accepted_lake-end));
        out.input_m3+=inputs;out.exit_m3+=exits;out.final_pipe_m3=end;
    }
    return out;
}
}
