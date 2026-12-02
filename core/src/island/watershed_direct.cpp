#include "skyisle/island/watershed_formation.hpp"
#include "skyisle/island/local_passages.hpp"
#include "skyisle/island/strat.hpp"
#include "submerged_bedload.hpp"
#include "submerged_deposition.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace skyisle::island {
namespace {

// Read the material just inside the exposed column. Exhaust a real stratum
// before integrating the next one. The observation depth only selects the
// side of a contact; it never lowers the physical surface.
struct Layer { int lith; double bottom; };
Layer exposed(const LocalNode& v,const StratRec& s) {
    const double probe=v.rock-1e-8;
    const int lith=lith_at(probe,v.top,v.floor,s);
    if (!s.on || lith==LI_PUMICE) return {lith,v.floor};
    const double d=(v.top-probe)/s.scale;
    double end=s.t_cap;
    if (d>=s.t_cap && d<s.t_sed) {
        const double period=s.bed_lime+s.bed_marl;
        if (!(period>0)) throw std::invalid_argument("direct terrain: invalid bed sequence");
        double phase=std::fmod(d-s.t_cap+s.bed_phase,period);
        if (phase<0) phase+=period;
        end=std::min(s.t_sed,d+(phase<s.bed_lime?s.bed_lime:period)-phase);
    } else if (d>=s.t_sed) {
        if (d>=s.t_sed+s.t_gab) return {lith,v.floor};
        end=s.t_sed+s.t_gab;
    }
    return {lith,std::max(v.floor,v.top-end*s.scale)};
}

struct Material {
    double solid, soil_rate, weather_depth, lime_rate, lime_residue, loose_k, settling, runoff;
    std::array<double,LI_COUNT> k{}, fines{}, residue{};
};

void weather_column(LocalNode& v,const StratRec& strat,const Material& p,double years,LocalSolidLedger& ledger) {
    while (years>0 && v.rock>v.floor) {
        const auto layer=exposed(v,strat);
        if (layer.lith==LI_PUMICE) return;
        const bool lime=layer.lith==LI_LIME;
        const double residue=lime?p.lime_residue:p.residue[layer.lith];
        const double rate=lime?v.runoff_mm*.001*p.lime_rate:p.soil_rate*std::exp(-v.soil/p.weather_depth);
        if (!(rate>0)) return;
        const double a=lime?0.:residue/(p.solid*p.weather_depth);
        const double change=a>0?std::log1p(a*rate*years)/a:rate*years;
        const double depth=std::min(change,v.rock-layer.bottom);
        if (!(depth>0)) return;
        v.rock=depth<change?layer.bottom:v.rock-depth;
        v.soil+=depth*residue/p.solid;
        ledger.weather+=depth*v.area; ledger.dissolved+=depth*v.area*(1.-residue);
        if (depth>=change) return;
        years-=a>0?std::expm1(a*depth)/(a*rate):depth/rate;
    }
}

void integrate_epoch(LocalMesh& m,const Config& c,const Material& p,double years,LocalSolidLedger& ledger) {
    const bool creep=c.get("watershed.direct_creep",0)!=0;
    if (creep) transport_hillslope_soil(m,c,years*.5,ledger);
    const auto count=m.nodes.size();
    std::vector<double> ground(count), initial(count), source(count);
    for (size_t k=0;k<count;++k) ground[k]=m.nodes[k].rock+m.nodes[k].soil;
    const auto early_sill=local_escape_levels(m,ground);
    const double tolerance=c.get("surface.lake_tol_m");
    std::vector<uint8_t> lith(count);
    for (size_t k=0;k<count;++k) {
        auto& v=m.nodes[k];
        if (!v.boundary && early_sill[k]-ground[k]<=tolerance) weather_column(v,m.strat,p,years,ledger);
        lith[k]=exposed(v,m.strat).lith; ground[k]=v.rock+v.soil;
    }
    initial=ground;
    const auto route=local_facet_routes(m,ground);
    LocalBankSurvey banks(m);
    auto water=local_route_passages(m,route,lith,ground,c,p.runoff,&banks);
    // n=1 stream power on a stable reach: finite relief decays exponentially
    // towards the receiving bed. Solve downstream first. An exposed contact
    // spends only its own rock stock and its share of the formative interval.
    for (int k:route.order) {
        auto& v=m.nodes[k];
        if (v.boundary || route.receiver[k]<0 || water.area_power[k]<=0 || route.filled[k]-ground[k]>tolerance) continue;
        double base=0;
        route.receivers(k,[&](int j,double weight){
            base+=weight*(route.filled[j]-initial[j]>tolerance?route.filled[j]:ground[j]);
        });
        double drop=ground[k]-base;
        if (!(drop>0)) continue;
        const double power=water.area_power[k]/route.length[k];
        const double loose_rate=p.loose_k*power/p.solid;
        double remaining=years;
        if (v.soil>0) {
            // For exposed loose grains the stream power acts on the available
            // stock. Once exhausted it cannot be counted again as rock supply.
            const double demand=drop*(-std::expm1(-loose_rate*years));
            const double take=std::min(v.soil,demand);
            ledger.remove_alluvium(k,take,p.solid*v.area);
            v.soil-=take; source[k]+=take*v.area*p.solid;
            remaining=take<demand?std::max(0.,years+std::log1p(-take/drop)/loose_rate):0.;
            drop-=take;
        }
        while (remaining>0 && drop>0 && v.rock>v.floor) {
            const auto layer=exposed(v,m.strat);
            const double rate=p.k[layer.lith]*power;
            if (!(rate>0) || (layer.lith==LI_LIME && lith[k]!=LI_LIME)) break;
            const double demand=drop*(-std::expm1(-rate*remaining));
            const double take=std::min(demand,v.rock-layer.bottom);
            if (!(take>0)) break;
            v.rock=take<demand?layer.bottom:v.rock-take;
            const double eroded=take*v.area;
            ledger.fluvial+=eroded; ledger.fines_out+=eroded*p.fines[layer.lith];
            source[k]+=eroded*(1.-p.fines[layer.lith]);
            if (take>=demand) break;
            remaining+=std::log1p(-take/drop)/rate; drop-=take;
        }
        ground[k]=v.rock+v.soil;
    }
    // Cutting a divide or reaching a carbonate contact can change the whole
    // receiving path. Locate the new exits before delivering any of the load.
    const auto receivers=local_facet_routes(m,ground);
    for (size_t k=0;k<count;++k) lith[k]=exposed(m.nodes[k],m.strat).lith;
    water=local_route_passages(m,receivers,lith,ground,c,p.runoff,&banks);
    const auto sill=local_escape_levels(m,ground);
    std::vector<uint8_t> wet(count);
    for (size_t k=0;k<count;++k) wet[k]=sill[k]-ground[k]>tolerance;
    const auto tubes=submerged_stream_tubes(m,receivers,wet,lith,c.list("hydro.reach_lith_grain_mm"),
        water.surface_m3yr,water.surface_class_m3s,c.list("local.forming_flow_weights"),
        c.get("hydro.reach_manning_n"),c.get("local.seconds_per_year"));
    const SubmergedDeposition lake(m,wet,sill,ground);
    std::vector<double> fill(count),zero(count),donor(count,std::numeric_limits<double>::infinity());
    for (auto it=receivers.order.rbegin();it!=receivers.order.rend();++it) {
        const int k=*it; auto& v=m.nodes[k];
        if (receivers.receiver[k]<0) { ledger.bed_out+=source[k];continue; }
        const double solid_area=v.area*p.solid;
        double deposit=0.;
        if (wet[k]) {
            const auto result=tubes[k].exchange(lake.depth(k),0.,solid_area,source[k]/years,years);
            fill[k]=result.first; deposit=fill[k]*solid_area;
        } else if (std::isfinite(donor[k])) {
            const double settling=p.settling*v.area;
            const double fraction=settling>0?settling/(water.surface_m3yr[k]+settling):0.;
            deposit=std::min(source[k]*fraction,solid_area*std::max(0.,donor[k]-ground[k]));
            v.soil+=deposit/solid_area; ledger.direct_alluvium_m[k]+=deposit/solid_area;
        }
        const double outgoing=std::max(0.,source[k]-deposit);
        ledger.labeled_solid_added_m3+=deposit;
        receivers.receivers(k,[&](int next,double part){
            source[next]+=outgoing*part;
            if (outgoing*part>0) donor[next]=std::min(donor[next],ground[k]);
        });
    }
    auto distribution=lake.bed_increment(zero,fill);
    if (c.get("watershed.direct_formation",0)>=2)
        ledger.backwater_reassigned_solid_m3+=p.solid*place_backwater_load(m,wet,sill,ground,distribution.thickness);
    for (size_t k=0;k<count;++k) {
        m.nodes[k].soil+=distribution.thickness[k];
        ledger.direct_alluvium_m[k]+=distribution.thickness[k];
    }
    if (creep) transport_hillslope_soil(m,c,years*.5,ledger);
    if (c.get("local.loose_repose",0)!=0) local_relax_loose(m,c,ledger);
    ledger.max_forming_water_error_m3yr=std::max(ledger.max_forming_water_error_m3yr,water.max_budget_difference_m3yr);
}
}

LocalSolidLedger direct_watershed_bed(LocalMesh& m,const Config& c,const std::function<void(int,double)>& progress) {
    if (m.nodes.empty() || m.hydraulic) throw std::invalid_argument("direct terrain requires a solid mesh");
    const double years=c.get("surface.window_yr");
    m.porosity=c.get("surface.porosity");
    Material p{};
    p.solid=1.-m.porosity; p.soil_rate=c.get("surface.soil_p0_m_yr");p.weather_depth=c.get("surface.soil_h0_m");
    p.lime_rate=c.get("surface.lime_c_kg_m3")/c.get("surface.rho_rock");p.lime_residue=c.get("surface.lime_residue");
    p.loose_k=c.get("surface.k_ref")*c.get("surface.k_sed_ratio");
    if (!(years>0 && p.solid>0 && p.solid<=1 && p.weather_depth>0 && p.loose_k>0))
        throw std::invalid_argument("direct terrain: invalid physical configuration");
    for (int i=1;i<LI_COUNT;++i) {
        const double strength=c.list("surface.tensile_mpa").at(i-1);
        p.k[i]=strength>0?c.get("surface.k_ref")*std::pow(c.get("surface.tensile_ref_mpa")/strength,2):0;
        p.fines[i]=c.list("surface.fines").at(i-1);p.residue[i]=1.-c.list("surface.weather_cdf").at(i-1);
    }
    p.k[LI_PUMICE]=0;
    const auto* shift=c.has_list("local.fold_displacement_m")?&c.list("local.fold_displacement_m"):nullptr;
    const double growth=shift?c.get("local.fold_growth_years"):0.;
    if (shift && (shift->size()!=m.nodes.size() || !(growth>0 && growth<years)))
        throw std::invalid_argument("direct terrain: invalid regional fold history");
    LocalSolidLedger ledger; ledger.direct_alluvium_m.resize(m.nodes.size());
    double area=0,runoff=0;
    for (size_t k=0;k<m.nodes.size();++k) {
        auto& v=m.nodes[k];const double dz=shift?(*shift)[k]:0.;
        ledger.rock0+=(v.rock-dz)*v.area;ledger.soil0+=v.soil*v.area*p.solid;
        ledger.structural_shift_integral_m3+=dz*v.area;
        area+=v.area;runoff+=v.runoff_mm*.001*v.area;
        // Mean displacement during the source's linear growth epoch.
        v.rock-=.5*dz;v.top-=.5*dz;v.floor-=.5*dz;
    }
    p.runoff=std::max(1e-6,runoff/area);p.settling=c.get("surface.deposit_g")*p.runoff;
    if (shift) {
        integrate_epoch(m,c,p,growth,ledger);
        for(size_t k=0;k<m.nodes.size();++k) {
            const double dz=.5*(*shift)[k];auto& v=m.nodes[k];v.rock+=dz;v.top+=dz;v.floor+=dz;
        }
        ledger.structural_fraction=1.;++ledger.steps;
        if(progress)progress(ledger.steps,growth);
    }
    integrate_epoch(m,c,p,years-growth,ledger);
    for (size_t k=0;k<m.nodes.size();++k) {
        const auto& v=m.nodes[k];
        if (!std::isfinite(v.rock+v.soil) || v.soil<0 || v.rock<v.floor-1e-7 || ledger.direct_alluvium_m[k]>v.soil+1e-7)
            throw std::runtime_error("direct terrain: invalid rock or sediment stock");
        ledger.rock1+=v.rock*v.area;ledger.soil1+=v.soil*v.area*p.solid;
    }
    ledger.years=years;++ledger.steps;
    ledger.residual=ledger.fluvial+ledger.weather-ledger.bed_out-ledger.fines_out-ledger.dissolved-(ledger.soil1-ledger.soil0);
    if (std::fabs(ledger.residual)>1e-4+1e-8*(ledger.weather+ledger.fluvial+ledger.soil0))
        throw std::runtime_error("direct terrain: solid volume does not close");
    if(progress)progress(ledger.steps,years);
    return ledger;
}
} // namespace skyisle::island
