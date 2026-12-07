#include "skyisle/island/watershed_formation.hpp"
#include "skyisle/island/local_passages.hpp"
#include "skyisle/island/strat.hpp"
#include "skyisle/island/lateral_erosion.hpp"
#include "skyisle/island/lake_shore.hpp"
#include "submerged_bedload.hpp"
#include "submerged_deposition.hpp"
#include "inlet_delta.hpp"
#include "reach_base_history.hpp"
#include "shore_recharge.hpp"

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

void weather_column(LocalNode& v,const StratRec& strat,const Material& p,double years,LocalSolidLedger& ledger,
                    double dry_area=1.,double seep_m_yr=0.,ColumnRecharge surveyed={}) {
    while (years>0 && v.rock>v.floor) {
        const auto layer=exposed(v,strat);
        if (layer.lith==LI_PUMICE) return;
        const bool lime=layer.lith==LI_LIME;
        const double residue=lime?p.lime_residue:p.residue[layer.lith];
        const double runoff=v.runoff_mm*.001;
        const double wet_supply=std::min(runoff,seep_m_yr);
        const double contact=surveyed.metres_per_year>=0.?surveyed.metres_per_year:wet_supply+(runoff-wet_supply)*dry_area;
        const double wet_contact=surveyed.metres_per_year>=0.?surveyed.inundated_metres_per_year:(1.-dry_area)*wet_supply;
        const double rate=lime?contact*p.lime_rate:dry_area*p.soil_rate*std::exp(-v.soil/p.weather_depth);
        if (!(rate>0)) return;
        const double a=lime?0.:residue/(p.solid*p.weather_depth);
        const double change=a>0?std::log1p(a*rate*years)/a:rate*years;
        const double depth=std::min(change,v.rock-layer.bottom);
        if (!(depth>0)) return;
        v.rock=depth<change?layer.bottom:v.rock-depth;
        v.soil+=depth*residue/p.solid;
        ledger.weather+=depth*v.area; ledger.dissolved+=depth*v.area*(1.-residue);
        if(lime && wet_contact>0.) {
            // The same local water parcel has one chemical capacity. Count
            // only its inundated share and only while limestone is exposed.
            const double water=depth/rate*v.area*wet_contact;
            ledger.submerged_lime_recharge_m3+=water;
            ledger.submerged_lime_dissolved_m3+=water*p.lime_rate*(1.-residue);
        }
        if (depth>=change) return;
        years-=a>0?std::expm1(a*depth)/(a*rate):depth/rate;
    }
}

void submerged_areas(const LocalMesh& m,const std::vector<double>& h,const std::vector<double>& level,
                     double tolerance,std::vector<double>& submerged) {
    submerged.assign(h.size(),0.);
    for(const auto& t:m.triangles) {
        const std::array<int,3> id{t.a,t.b,t.c};
        const std::array<double,3> z{h[t.a],h[t.b],h[t.c]};
        const int low=int(std::min_element(z.begin(),z.end())-z.begin());
        if(level[id[low]]-z[low]<=tolerance)continue;
        const auto share=local_wet_vertex_areas(t,z,level[id[low]]);
        for(int j=0;j<3;++j)submerged[id[j]]+=share[j];
    }
}

// Integrate atmospheric exposure over the actual dry part of each PL
// element. Refresh the spill as rock weathers: a shoreline node must not
// spend an entire structural epoch in the state of one corner at its start.
void weather_shore(LocalMesh& m,const Material& p,const Config& c,double years,LocalSolidLedger& ledger) {
    const double cover_scale=c.get("surface.h_star_m"),tol=c.get("surface.lake_tol_m");
    if (!(cover_scale>0 && std::isfinite(cover_scale))) throw std::invalid_argument("shore weather: invalid cover scale");
    const bool recharge=c.get("watershed.recharge_weathering",0)!=0;
    double seep_m_yr=0.;
    if(recharge) {
        const auto& seep=c.list("local.seep_m_day");
        const double days=c.get("local.forming_days_per_year");
        if(seep.size()!=LI_COUNT || !(days>0.) || !(seep[LI_LIME]>=0.) || !std::isfinite(days*seep[LI_LIME]))
            throw std::invalid_argument("shore weather: invalid carbonate recharge or calendar");
        seep_m_yr=seep[LI_LIME]*days;
    }
    double rate=0.;
    for(int lith=1;lith<LI_COUNT;++lith)
        if(lith!=LI_LIME && lith!=LI_PUMICE)
            rate=std::max(rate,p.soil_rate*std::abs(1.-p.residue[lith]/p.solid));
    for(const auto& n:m.nodes)
        rate=std::max(rate,n.runoff_mm*.001*p.lime_rate*std::abs(1.-p.lime_residue/p.solid));
    const double needed=std::ceil(years*rate/cover_scale);
    if (!(needed<std::numeric_limits<int>::max())) throw std::length_error("shore weather: time resolution");
    const int steps=std::max(1,int(needed));
    std::vector<double> h(m.nodes.size()),submerged(m.nodes.size());
    std::vector<ColumnRecharge> surveyed;
    for(int step=0;step<steps;++step) {
        for(size_t i=0;i<h.size();++i)h[i]=m.nodes[i].rock+m.nodes[i].soil;
        const auto level=local_escape_levels(m,h);
        submerged_areas(m,h,level,tol,submerged);
        if(recharge && surveyed.empty()) {
            std::vector<int> strata(h.size(),-1);
            for(size_t i=0;i<h.size();++i){
                const auto& n=m.nodes[i];
                if(n.boundary || exposed(n,m.strat).lith!=LI_LIME)continue;
                const double depth=(n.top-n.rock+1e-8)/m.strat.scale;
                strata[i]=depth<m.strat.t_cap?0:1+int(std::floor((depth-m.strat.t_cap+m.strat.bed_phase)/
                                                                  (m.strat.bed_lime+m.strat.bed_marl)));
            }
            surveyed=survey_carbonate_recharge(m,strata,submerged,seep_m_yr,ledger);
        }
        for(size_t i=0;i<h.size();++i) {
            auto& n=m.nodes[i];
            const double dry=std::clamp(1.-submerged[i]/n.area,0.,1.);
            if(n.boundary)continue;
            if(recharge)weather_column(n,m.strat,p,years/steps,ledger,dry,seep_m_yr,surveyed[i]);
            else if(dry>0.)weather_column(n,m.strat,p,years/steps*dry,ledger);
        }
        ++ledger.shore_weather_steps;
    }
}

void transport_river_load(LocalMesh& m,const Config& c,const Material& p,double years,LocalSolidLedger& ledger) {
    const auto count=m.nodes.size();
    std::vector<double> ground(count), initial(count), source(count);
    const double tolerance=c.get("surface.lake_tol_m");
    std::vector<uint8_t> lith(count);
    for(size_t k=0;k<count;++k) {
        const auto& v=m.nodes[k];
        lith[k]=exposed(v,m.strat).lith;ground[k]=v.rock+v.soil;
    }
    initial=ground;
    const auto route=local_facet_routes(m,ground);
    LocalBankSurvey banks(m);
    auto water=local_route_passages(m,route,lith,ground,c,p.runoff,&banks);
    const bool moving_base=c.get("watershed.moving_base_incision",0)!=0;
    // n=1 stream power on a stable reach: finite relief decays exponentially
    // towards the receiving bed. Solve downstream first. An exposed contact
    // spends only its own rock stock and its share of the formative interval.
    for (int k:route.order) {
        auto& v=m.nodes[k];
        if (v.boundary || route.receiver[k]<0 || water.area_power[k]<=0 || route.filled[k]-ground[k]>tolerance) continue;
        double base=0.,old_base=0.;
        route.receivers(k,[&](int j,double weight){
            const bool pond=route.filled[j]-initial[j]>tolerance;
            base+=weight*(pond?route.filled[j]:ground[j]);
            if(moving_base)old_base+=weight*(pond?route.filled[j]:initial[j]);
        });
        double drop=ground[k]-base;
        if (!(drop>0)) continue;
        const double power=water.area_power[k]/route.length[k];
        const double loose_rate=p.loose_k*power/p.solid;
        double remaining=years;
        const double base_speed=moving_base?std::max(0.,old_base-base)/years:0.;
        auto demand_for=[&](double rate) {
            return moving_base?moving_base_cut(drop-base_speed*remaining,base_speed,rate,remaining):
                               drop*(-std::expm1(-rate*remaining));
        };
        auto contact_time=[&](double rate,double take) {
            return moving_base?moving_contact_time(drop-base_speed*remaining,base_speed,rate,take,remaining):
                               -std::log1p(-take/drop)/rate;
        };
        if (v.soil>0) {
            // For exposed loose grains the stream power acts on the available
            // stock. Once exhausted it cannot be counted again as rock supply.
            const double demand=demand_for(loose_rate);
            const double take=std::min(v.soil,demand);
            ledger.remove_alluvium(k,take,p.solid*v.area);
            v.soil-=take; source[k]+=take*v.area*p.solid;
            remaining=take<demand?std::max(0.,remaining-contact_time(loose_rate,take)):0.;
            drop-=take;
        }
        while (remaining>0 && drop>0 && v.rock>v.floor) {
            const auto layer=exposed(v,m.strat);
            const double rate=p.k[layer.lith]*power;
            if (!(rate>0) || (layer.lith==LI_LIME && lith[k]!=LI_LIME)) break;
            const double demand=demand_for(rate);
            const double take=std::min(demand,v.rock-layer.bottom);
            if (!(take>0)) break;
            v.rock=take<demand?layer.bottom:v.rock-take;
            const double eroded=take*v.area;
            ledger.fluvial+=eroded; ledger.fines_out+=eroded*p.fines[layer.lith];
            source[k]+=eroded*(1.-p.fines[layer.lith]);
            if (take>=demand) break;
            remaining=std::max(0.,remaining-contact_time(rate,take)); drop-=take;
        }
        ground[k]=v.rock+v.soil;
    }
    // Cutting a divide or reaching a carbonate contact can change the whole
    // receiving path. Locate the new exits before delivering any of the load.
    auto receivers=local_facet_routes(m,ground);
    for (size_t k=0;k<count;++k) lith[k]=exposed(m.nodes[k],m.strat).lith;
    water=local_route_passages(m,receivers,lith,ground,c,p.runoff,&banks);
    auto sill=local_escape_levels(m,ground);
    std::vector<uint8_t> wet(count);
    for (size_t k=0;k<count;++k) wet[k]=sill[k]-ground[k]>tolerance;
    LateralSupply lateral;
    std::vector<double> tagged,settled;
    const bool river_banks=c.get("watershed.river_banks",0)!=0;
    if(river_banks) {
        std::vector<double> rock(count),soil(count);
        std::vector<uint8_t> losing(count);
        for(size_t k=0;k<count;++k) {
            rock[k]=m.nodes[k].rock;soil[k]=m.nodes[k].soil;
            losing[k]=water.destination[k]>=0 && !water.covered_inlet[k] && water.surface_m3yr[k]==0;
        }
        lateral=LateralErosion(m,c).detach(receivers,water.surface_m3yr,wet,losing,p.k,p.fines,lith,p.runoff,
                                            years,rock,soil,ground,true,true);
        auto& record=ledger.river_banks;
        record.rock_m3+=lateral.rock_m3;record.loose_m3+=lateral.loose_m3;
        record.exported_m3+=lateral.fines_m3;record.contacts+=lateral.contacts;
        ledger.fluvial+=lateral.rock_m3;ledger.fines_out+=lateral.fines_m3;
        tagged.resize(count);settled.resize(count);
        for(size_t k=0;k<count;++k) {
            auto& v=m.nodes[k];record.observe_cut(v,(v.rock-rock[k])+(v.soil-soil[k]));
            ledger.remove_alluvium(int(k),v.soil-soil[k],p.solid*v.area);
            v.rock=rock[k];v.soil=soil[k];lith[k]=exposed(v,m.strat).lith;
            tagged[k]=lateral.feed[k]*years;source[k]+=tagged[k];
        }
        // A retreating bank may open a different receiving path. Route every
        // released grain on the changed bed, preserving its provenance.
        if(lateral.contacts) {
            receivers=local_facet_routes(m,ground);sill=local_escape_levels(m,ground);
            water=local_route_passages(m,receivers,lith,ground,c,p.runoff,&banks);
            for(size_t k=0;k<count;++k)wet[k]=sill[k]-ground[k]>tolerance;
        }
    }
    if (c.get("watershed.pool_conveyance",0)!=0) {
        route_flooded_conveyance(m,ground,sill,wet,receivers);
        water=local_route_passages(m,receivers,lith,ground,c,p.runoff,&banks);
    }
    const auto tubes=submerged_stream_tubes(m,receivers,wet,lith,c.list("hydro.reach_lith_grain_mm"),
        water.surface_m3yr,water.surface_class_m3s,c.list("local.forming_flow_weights"),
        c.get("hydro.reach_manning_n"),c.get("local.seconds_per_year"));
    const SubmergedDeposition lake(m,wet,sill,ground);
    std::vector<double> fill(count),zero(count),donor(count,std::numeric_limits<double>::infinity());
    const bool deltas=c.get("watershed.inlet_deltas",0)!=0.;
    std::vector<double> entry,retained;
    if(deltas){entry=source;retained.resize(count);}
    for (auto it=receivers.order.rbegin();it!=receivers.order.rend();++it) {
        const int k=*it; auto& v=m.nodes[k];
        if (receivers.receiver[k]<0) {
            ledger.bed_out+=source[k];
            if(river_banks)ledger.river_banks.exported_m3+=tagged[k];
            continue;
        }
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
            if(river_banks)settled[k]=deposit;
        }
        const double outgoing=std::max(0.,source[k]-deposit);
        if(deltas && wet[k] && source[k]>0.)retained[k]=std::min(1.,deposit/source[k]);
        ledger.labeled_solid_added_m3+=deposit;
        if(river_banks && tagged[k]>0.) {
            const double bypass=source[k]>0. ? tagged[k]*std::min(1.,outgoing/source[k]) : 0.;
            ledger.river_banks.settled_m3+=tagged[k]-bypass;
            receivers.deliver(k,bypass,tagged);
        }
        receivers.receivers(k,[&](int next,double part){
            source[next]+=outgoing*part;
            if(deltas && wet[next] && (!wet[k] || sill[next]!=sill[k]))entry[next]+=outgoing*part;
            if (outgoing*part>0) donor[next]=std::min(donor[next],ground[k]);
        });
    }
    auto distribution=lake.bed_increment(zero,fill);
    if(deltas) {
        // Probability of retention before the parcel leaves this particular
        // basin. Trace the accepted solids back to their real entry locations.
        for(int k:receivers.order)if(wet[k]) {
            double below=0.;
            receivers.receivers(k,[&](int j,double share){if(wet[j] && sill[j]==sill[k])below+=share*retained[j];});
            retained[k]+=(1.-retained[k])*below;
            entry[k]*=retained[k]/p.solid;
        }
        const double friction=std::tan(c.get("surface.slide_friction_deg")*3.14159265358979323846/180.);
        const auto audit=place_inlet_deltas(m,wet,sill,ground,entry,friction,distribution.thickness);
        ledger.delta_basins+=audit.basins;ledger.delta_inlets+=audit.inlets;
        ledger.delta_retained_solid_m3+=p.solid*audit.retained_bulk_m3;
        ledger.backwater_reassigned_solid_m3+=p.solid*audit.relocated_bulk_m3;
    } else if (c.get("watershed.direct_formation",0)>=2)
        ledger.backwater_reassigned_solid_m3+=p.solid*place_backwater_load(m,wet,sill,ground,distribution.thickness);
    for (size_t k=0;k<count;++k) {
        m.nodes[k].soil+=distribution.thickness[k];
        ledger.direct_alluvium_m[k]+=distribution.thickness[k];
    }
    if(river_banks) {
        for(const auto& bar:lateral.inner_banks) {
            auto& from=m.nodes[bar.channel];auto& to=m.nodes[bar.bank];
            if(wet[bar.channel] || wet[bar.bank] || settled[bar.channel]<=0.)continue;
            const double room=std::max(0.,bar.stage-to.rock-to.soil)*to.area*p.solid;
            const double amount=std::min(settled[bar.channel]*bar.wet_share,room);
            if(amount<=0.)continue;
            const double cut=std::min({amount/(from.area*p.solid),from.soil,ledger.direct_alluvium_m[bar.channel]});
            const double added=cut*from.area/to.area;
            from.soil-=cut;ledger.direct_alluvium_m[bar.channel]-=cut;
            to.soil+=added;ledger.direct_alluvium_m[bar.bank]+=added;
            ledger.river_banks.bar_m3+=cut*from.area*p.solid;
        }
    }
    ledger.max_forming_water_error_m3yr=std::max(ledger.max_forming_water_error_m3yr,water.max_budget_difference_m3yr);
}

void integrate_materials(LocalMesh& m,const Config& c,const Material& p,double years,LocalSolidLedger& ledger,
                         bool surveyed_exposure,int river_intervals) {
    const bool creep=c.get("watershed.direct_creep",0)!=0;
    if (creep) transport_hillslope_soil(m,c,years*.5,ledger);
    if (c.get("watershed.shore_weathering",0)!=0 || c.get("watershed.recharge_weathering",0)!=0) {
        weather_shore(m,p,c,years,ledger);
    } else {
        std::vector<double> ground(m.nodes.size());
        for(size_t k=0;k<ground.size();++k)ground[k]=m.nodes[k].rock+m.nodes[k].soil;
        const auto early_sill=local_escape_levels(m,ground);
        const double tolerance=c.get("surface.lake_tol_m");
        std::vector<double> submerged;
        if(surveyed_exposure)submerged_areas(m,ground,early_sill,tolerance,submerged);
        for(size_t k=0;k<ground.size();++k) {
            if(m.nodes[k].boundary)continue;
            const double dry=surveyed_exposure?std::clamp(1.-submerged[k]/m.nodes[k].area,0.,1.):
                    double(early_sill[k]-ground[k]<=tolerance);
            if(dry>0.)weather_column(m.nodes[k],m.strat,p,years*dry,ledger);
        }
    }
    // A filled pool may already drain as a channel later in the same
    // structural epoch. Remeasure the bed and its finite stocks each time.
    for(int i=0;i<river_intervals;++i)transport_river_load(m,c,p,years/river_intervals,ledger);
    if(c.get("watershed.lake_banks",0)!=0.)rework_lake_shores(m,c,years,ledger);
    if (creep) transport_hillslope_soil(m,c,years*.5,ledger);
    if (c.get("local.loose_repose",0)!=0) local_relax_loose(m,c,ledger);
}

void integrate_epoch(LocalMesh& m,const Config& c,const Material& p,double years,LocalSolidLedger& ledger,
                     bool surveyed_exposure=false) {
    const double requested=c.get("watershed.transport_intervals",1.);
    if(!(requested>=1. && requested<=std::numeric_limits<int>::max()) || std::floor(requested)!=requested)
        throw std::invalid_argument("direct terrain: transport intervals must be a positive integer");
    const int intervals=int(requested);
    if(c.get("watershed.coupled_transport",0)==0.) {
        integrate_materials(m,c,p,years,ledger,surveyed_exposure,intervals);
        return;
    }
    // Fresh colluvium delivered late in an epoch is available to the next
    // fluvial interval. Each process receives the original duration once.
    for(int i=0;i<intervals;++i)
        integrate_materials(m,c,p,years/intervals,ledger,surveyed_exposure,1);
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
        if(c.get("watershed.inherit_growth_bed",0)!=0) {
            // Keep the registered valley's tectonic growth history. New
            // shoreline processes act on the inherited post-growth material.
            Config history=c;
            if(c.get("watershed.growth_recharge",0)==0) {
                history.num["watershed.shore_weathering"]=0.;history.num["watershed.recharge_weathering"]=0.;
            }
            history.num["watershed.river_banks"]=0.;history.num["watershed.lake_banks"]=0.;
            integrate_epoch(m,history,p,growth,ledger,c.get("watershed.growth_area_exposure",0)!=0);
        }else integrate_epoch(m,c,p,growth,ledger);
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
    for(const ShoreExchange* b:{&ledger.river_banks,&ledger.lake_banks}) {
        const double removed=b->rock_m3+b->loose_m3;
        if(std::abs(removed-b->settled_m3-b->exported_m3)>1e-6+1e-9*removed)
            throw std::runtime_error("direct terrain: bank sediment ledger does not close");
    }
    ledger.residual=ledger.fluvial+ledger.weather-ledger.bed_out-ledger.fines_out-ledger.dissolved-(ledger.soil1-ledger.soil0);
    if (std::fabs(ledger.residual)>1e-4+1e-8*(ledger.weather+ledger.fluvial+ledger.soil0))
        throw std::runtime_error("direct terrain: solid volume does not close");
    if(progress)progress(ledger.steps,years);
    return ledger;
}
} // namespace skyisle::island
