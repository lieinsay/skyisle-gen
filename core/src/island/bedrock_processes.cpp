#include "skyisle/island/bedrock_processes.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <limits>

namespace skyisle::island {
namespace {
constexpr double g=9.81, rho=1000, rock_density=2650, relative_density=1.65;
}
double grain_fall_velocity(double d) {
    if (!(d>0) || !std::isfinite(d)) throw std::invalid_argument("abrasion: invalid grain diameter");
    // Ferguson & Church (2004), C1=18 and C2=1 for natural grains.
    return relative_density*g*d*d/(18e-6+std::sqrt(.75*relative_density*g*d*d*d));
}
double saltation_abrasion(double shear, double d, double supply, double capacity,
                          const AbrasionMaterial& m) {
    if (!(shear>=0 && supply>=0 && capacity>=0 && m.young_pa>0
          && m.tensile_pa>0 && m.wear_coefficient>0)
        || !std::isfinite(shear+supply+capacity+m.young_pa+m.tensile_pa+m.wear_coefficient))
        throw std::invalid_argument("abrasion: invalid SI material or flux");
    const double fall=grain_fall_velocity(d), ustar2=shear/rho;
    const double excess=shear/((rock_density-rho)*g*d*.03)-1;
    if (!(supply>0 && capacity>supply && excess>0 && ustar2<fall*fall)) return 0;
    const double cover=1-supply/capacity;
    const double suspension=1-ustar2/(fall*fall);
    // Impact energy divided by hop length (Sklar & Dietrich 2004).
    // Pa throughout; the SI wear coefficient is of order 10^6.
    return .08*relative_density*g*m.young_pa/(m.wear_coefficient*m.tensile_pa*m.tensile_pa)
         * (rock_density*supply)*std::pow(excess,-.52)*cover*std::pow(suspension,1.5);
}
PluckingCheck plucking_check(double shear, double water_depth, double angle, const JointBlock& b) {
    PluckingCheck out;
    if (!b.geometry_known) { out.reason="missing_joint_geometry"; return out; }
    for(double v:{shear,water_depth,angle,b.length,b.width,b.height,b.protrusion,
                  b.sidewall_shear_pa,b.friction_deg,b.available_depth,b.clearance_seconds})
        if(!std::isfinite(v)) throw std::invalid_argument("plucking: non-finite input");
    if(!(shear>=0 && b.length>0 && b.width>0 && b.height>0 && b.protrusion>0
         && b.protrusion<=.5*b.height && b.sidewall_shear_pa>=0
         && b.friction_deg>=0 && b.friction_deg<90 && b.available_depth>=0
         && b.clearance_seconds>=0 && water_depth>=0 && std::fabs(angle)<1.5707963267948966))
        throw std::invalid_argument("plucking: invalid joint block");
    if(water_depth<=b.height) { out.reason="partly_emergent_block"; return out; }
    const double u=8.3*std::sqrt(shear/rho);
    if(std::sqrt(shear/rho)*b.protrusion/1e-6<=100) { out.reason="outside_rough_turbulent_domain"; return out; }
    const double weight=(rock_density-rho)*g*b.length*b.width*b.height;
    const double friction=std::tan(b.friction_deg*3.14159265358979323846/180);
    const double traction=shear*b.length*b.width;
    const double drag=.5*rho*u*u*b.protrusion*b.width; // CD=1
    const double lift=.85*(drag+traction);
    const double wall_vertical=2*b.sidewall_shear_pa*b.height*(b.length+b.width);
    out.lift_excess_n=lift-weight*std::cos(angle)-wall_vertical;
    out.slide_excess_n=weight*std::sin(angle)+traction+drag
       -std::max(0.0,weight*std::cos(angle)-lift)*friction
       -2*b.sidewall_shear_pa*b.length*b.height;
    out.lifting=out.lift_excess_n>0;
    out.sliding=b.downstream_free && out.slide_excess_n>0;
    out.supported=true;
    out.reason=(out.lifting||out.sliding) ? "force_threshold_exceeded" : "stable";
    return out;
}
double next_rock_boundary(double h, double top, double skeleton, const StratRec& s) {
    if(!s.on || !(s.scale>0 && s.bed_lime>0 && s.bed_marl>0
                  && s.t_cap>=0 && s.t_sed>=s.t_cap && s.t_gab>=0)
       || !std::isfinite(h+top+skeleton+s.scale+s.bed_lime+s.bed_marl
                        +s.t_cap+s.t_sed+s.t_gab+s.bed_phase))
        throw std::invalid_argument("rock: missing finite stratigraphic geometry");
    if(h<=skeleton) return skeleton;
    const double depth=std::nextafter((top-h)/s.scale,std::numeric_limits<double>::infinity());
    double end=0;
    if(depth<s.t_cap) end=s.t_cap;
    else if(depth<s.t_sed) {
        const double period=s.bed_lime+s.bed_marl;
        double phase=std::fmod(depth-s.t_cap+s.bed_phase,period);
        if(phase<0) phase+=period;
        end=std::min(s.t_sed,depth+(phase<s.bed_lime ? s.bed_lime-phase : period-phase));
    } else if(depth<s.t_sed+s.t_gab) end=s.t_sed+s.t_gab;
    else return skeleton;
    return std::max(skeleton,top-end*s.scale);
}
} // namespace skyisle::island
