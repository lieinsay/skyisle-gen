#pragma once
#include "skyisle/island/local_passages.hpp"

namespace skyisle::island {
// Remaining saturation deficit after a plug of water contacts a shallow
// limestone interface. Exposure is the dimensionless reaction-area / flux ratio.
double carbonate_remaining_deficit(double initial_deficit,double exposure);
class ContactSolution {
    std::vector<double> local_water,water,solute;
    double equilibrium,kinetic_flux,year_seconds,hydraulic_flux,density,residue;
public:
    ContactSolution(const LocalMesh&,const Config&);
    void advance(LocalMesh&,const LocalRoute&,const LocalPassageRouting&,const std::vector<double>& diffuse_kg_yr,
                 double dt,LocalSolidLedger&);
};
}
