#include "skyisle/island/local_watershed.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace skyisle::island {

void transport_hillslope_soil(LocalMesh& mesh,const Config& config,double years,LocalSolidLedger& ledger) {
    const double diffusion=config.get("surface.creep_d_m2_yr");
    const double active_depth=config.get("surface.creep_h_m");
    const double critical=config.get("surface.creep_sc"),max_ratio=config.get("surface.creep_smax");
    const double wet_depth=config.get("surface.lake_tol_m");
    if (!(std::isfinite(years) && years>=0 && std::isfinite(diffusion) && diffusion>=0 &&
          active_depth>0 && critical>0 && max_ratio>0 && max_ratio<1 && wet_depth>=0) || mesh.hydraulic)
        throw std::invalid_argument("invalid soil creep material or solid mesh");
    if (years==0 || diffusion==0) return;

    const size_t n=mesh.nodes.size();
    struct Contact { int a,b; double length,conductance; };
    std::vector<Contact> contacts;
    contacts.reserve(mesh.edges.size());
    std::vector<double> diagonal(n),surface(n),area(n),rock(n),stock(n),mobility(n);
    for (size_t i=0;i<n;++i) {
        const auto& v=mesh.nodes[i];
        if (!(v.area>0 && v.soil>=0)) throw std::invalid_argument("invalid hillslope soil inventory");
        area[i]=v.area; rock[i]=v.rock; stock[i]=v.soil*v.area; surface[i]=v.rock+v.soil;
    }
    double max_rate=0.;
    for (const auto& e:mesh.edges) {
        if (mesh.nodes[e.a].boundary || mesh.nodes[e.b].boundary) continue;
        const double conductance=diffusion*e.width/e.length;
        contacts.push_back({e.a,e.b,e.length,conductance});
        for (int v:{e.a,e.b}) {
            diagonal[v]+=conductance/area[v];
            max_rate=std::max(max_rate,diagonal[v]);
        }
    }
    if (!(max_rate>0)) return;
    // With at most half of a site's area weight exchanged per substep the
    // diffusion update cannot overshoot a neighbouring grade, even at the
    // configured nonlinear transport cap. Time resolution follows the mesh.
    const double count=std::ceil(2.*years*max_rate/(1.-max_ratio*max_ratio));
    if (!(count<std::numeric_limits<int>::max())) throw std::length_error("soil creep time resolution");
    const int steps=std::max(1,int(count));
    const double dt=years/steps,solid=1.-mesh.porosity;
    auto sill=local_escape_levels(mesh,surface);
    for (size_t i=0;i<n;++i)
        if (sill[i]-surface[i]<=wet_depth) sill[i]=-std::numeric_limits<double>::infinity();

    std::vector<double> demand(n),incoming(n),fraction(n),exchange(contacts.size());
    for (int step=0;step<steps;++step) {
        std::fill(demand.begin(),demand.end(),0.);
        std::fill(incoming.begin(),incoming.end(),0.);
        for (size_t i=0;i<n;++i) {
            const double cover=stock[i]/area[i];
            surface[i]=rock[i]+cover;
            // Terrestrial soil can enter a pond, but its submerged bed is not
            // a source of hillslope creep. An aggraded shore can emerge.
            mobility[i]=sill[i]-surface[i]>wet_depth ? 0. : -std::expm1(-cover/active_depth);
        }
        for (size_t k=0;k<contacts.size();++k) {
            const auto& e=contacts[k];
            const double drop=surface[e.a]-surface[e.b];
            const int donor=drop>0 ? e.a : e.b;
            const double r=std::min(std::abs(drop)/(e.length*critical),max_ratio);
            exchange[k]=dt*e.conductance*mobility[donor]*drop/(1.-r*r);
            demand[donor]+=std::abs(exchange[k]);
        }
        for (size_t i=0;i<n;++i)
            fraction[i]=demand[i]>stock[i] ? stock[i]/demand[i] : 1.;
        for (size_t k=0;k<contacts.size();++k) {
            const auto& e=contacts[k];
            if (exchange[k]>0) incoming[e.b]+=exchange[k]*fraction[e.a];
            else incoming[e.a]-=exchange[k]*fraction[e.b];
        }
        double bulk=0.;
        for (size_t i=0;i<n;++i) {
            const double sent=std::min(stock[i],demand[i]);
            stock[i]=(stock[i]-sent)+incoming[i];
            ledger.remove_alluvium(int(i),sent/area[i],solid*area[i]);
            bulk+=sent;
        }
        ++ledger.creep_substeps;
        ledger.creep_solid_transfer_m3+=solid*bulk;
        if (bulk==0.) break;
    }
    for (size_t i=0;i<n;++i)
        if (!mesh.nodes[i].boundary) mesh.nodes[i].soil=stock[i]/area[i];
}

} // namespace skyisle::island
