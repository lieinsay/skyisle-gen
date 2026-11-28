#pragma once
#include "skyisle/island/terrain.hpp"
namespace skyisle::island {
// Kinematic initial-condition prior, not a tectonic-rate model.
LandformRec distributed_extension(Sculpt& terrain,const Shape& shape,Rng& rng,
    double equivalent_radius_m,double dome_relief_m,double friction_deg,bool linked=false);
double dome_extension(double radius_m,double relief_m);
LandformRec fold_regional_cover(GridD& ground,GridD& top,GridD& skeleton,const Shape& shape,
    double strike_rad,double phase_rad,double amplitude_m,double wavelength_km,
    bool match_relief=true,bool inherited_phase=false,GridD* displacement=nullptr);
}
