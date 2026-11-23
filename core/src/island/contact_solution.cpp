#include "skyisle/island/contact_solution.hpp"
#include "skyisle/island/strat.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace skyisle::island {
double carbonate_remaining_deficit(double s,double exposure){
    if(!(s>=0 && s<=1 && exposure>=0) || !std::isfinite(s+exposure))throw std::invalid_argument("contact solution: invalid saturation deficit");
    if(s==0 || exposure==0)return s;
    // Kaufmann (2003), eqs 5-7. Match the linear and fourth-order
    // branches at 90% saturation and integrate the reaction along the area.
    constexpr double switch_deficit=.1;
    if(s>switch_deficit){const double x=std::log(s/switch_deficit);
        if(exposure<=x)return s*std::exp(-exposure);
        s=switch_deficit;exposure-=x;}
    return s/std::cbrt(1.+3.*exposure*std::pow(s/switch_deficit,3));
}
ContactSolution::ContactSolution(const LocalMesh& m,const Config& cfg):
        equilibrium(cfg.get("local.epikarst_equilibrium_kg_m3")),kinetic_flux(cfg.get("local.epikarst_flux_kg_m2_s")),
        year_seconds(cfg.get("local.seconds_per_year",336.*86400.)),hydraulic_flux(cfg.get("local.covered_flux_m_s")),
        density(cfg.get("surface.rho_rock")),residue(cfg.get("surface.lime_residue")){
    if(!(equilibrium>0 && kinetic_flux>0 && year_seconds>0 && hydraulic_flux>0 && density>0 && residue>=0 && residue<1) ||
       !std::isfinite(equilibrium+kinetic_flux+year_seconds+hydraulic_flux+density+residue))
        throw std::invalid_argument("contact solution: invalid carbonate or pore source");
    const auto q=cfg.list("local.forming_flow_factors"),f=cfg.list("local.forming_flow_weights");
    if(q.empty() || q.size()!=f.size())throw std::invalid_argument("contact solution: formative water distribution is missing");
    const double mean=std::inner_product(q.begin(),q.end(),f.begin(),0.);
    if(!(mean>=0 && std::isfinite(mean)))throw std::invalid_argument("contact solution: invalid formative water");
    for(const auto& v:m.nodes)local_water.push_back(v.area*.001*v.runoff_mm*mean);
}
void ContactSolution::advance(LocalMesh& m,const LocalRoute& r,const LocalPassageRouting& pass,
        const std::vector<double>& diffuse,double dt,LocalSolidLedger& ledger){
    const size_t n=m.nodes.size();if(diffuse.size()!=n || pass.cover_owner.size()!=n)throw std::invalid_argument("contact solution: inconsistent source mesh");
    water=local_water;solute=diffuse;const double original=std::accumulate(solute.begin(),solute.end(),0.);double extra=0,outlet=0.;
    for(auto it=r.order.rbegin();it!=r.order.rend();++it){
        const int i=*it,owner=pass.cover_owner[i];const int spring=owner>=0?pass.destination[owner]:pass.destination[i];
        auto& v=m.nodes[i];const double captured=spring>=0?std::min(pass.captured_m3yr[i],water[i]):0.;
        if(captured>0){
            const double input=solute[i]/water[i];double added=0.;
            if(owner>=0 && !v.boundary && input<equilibrium && lith_at(v.rock,v.top,v.floor,m.strat)==LI_LIME){
                // Minimum wetted footprint consistent with actual pore intake
                // and its bounded per-area flux, never the full catchment area.
                const double footprint=std::min(v.area,captured/(hydraulic_flux*year_seconds));
                const double deficit=1.-input/equilibrium;
                const double exposure=kinetic_flux*year_seconds*footprint/(captured*equilibrium);
                const double potential=captured*equilibrium*(deficit-carbonate_remaining_deficit(deficit,exposure));
                const double depth=(v.top-v.rock)/m.strat.scale,period=m.strat.bed_lime+m.strat.bed_marl;
                double limit=m.strat.t_cap;
                if(depth>=limit){double phase=std::fmod(depth-m.strat.t_cap+m.strat.bed_phase,period);if(phase<0)phase+=period;
                    limit=std::min(m.strat.t_sed,depth+m.strat.bed_lime-phase);}
                const double floor=std::min(v.rock,std::max(v.floor,std::nextafter(v.top-limit*m.strat.scale,-INFINITY)));
                const double old=v.rock,dz=std::min(std::max(0.,old-floor),potential*dt/(density*(1.-residue)*v.area));
                v.rock=std::max(floor,old-dz);const double removed=(old-v.rock)*v.area,dissolved=removed*(1.-residue);
                v.soil+=removed*residue/(v.area*(1.-m.porosity));added=dissolved*density/dt;
                ledger.weather+=removed;ledger.dissolved+=dissolved;ledger.contact_solution_dissolved_m3+=dissolved;
                ledger.contact_solution_captured_m3+=captured*dt;ledger.contact_solution_lowering_m[i]+=old-v.rock;
            }
            // A fully intercepted mixture sends its exact remaining mass.
            // Multiplying concentration by the same volume can otherwise
            // leave a tiny negative concentration at a nearly dry contact.
            const double carried=captured==water[i]?solute[i]:solute[i]*(captured/water[i]);
            water[i]-=captured;water[spring]+=captured;solute[i]-=carried;solute[spring]+=carried+added;extra+=added;
        }
        if(r.receiver[i]<0)outlet+=solute[i];else{r.deliver(i,water[i],water);r.deliver(i,solute[i],solute);}
    }
    const double residual=(original+extra-outlet)*dt;ledger.max_contact_solute_error_kg=std::max(ledger.max_contact_solute_error_kg,std::abs(residual));
    if(std::abs(residual)>1e-7*std::max(1.,(original+extra)*dt))throw std::runtime_error("contact solution: dissolved matter does not reach a registered exit");
}
}
