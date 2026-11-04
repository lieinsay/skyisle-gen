#pragma once
#include <string>
#include "skyisle/island/strat.hpp"

namespace skyisle::island {

struct AbrasionMaterial {
    double young_pa = 0, tensile_pa = 0, wear_coefficient = 0;
};
double grain_fall_velocity(double diameter_m);
// Bedload rates are solid m³/s per metre width. The output is vertical m/s.
double saltation_abrasion(double shear_pa, double grain_m, double bedload,
                          double capacity, const AbrasionMaterial& material);

struct JointBlock {
    bool geometry_known = false, downstream_free = false, export_verified = false;
    double length = 0, width = 0, height = 0, protrusion = 0;
    double sidewall_shear_pa = 0, friction_deg = 0;
    // A force threshold alone supplies no removal rate. A caller must supply
    // finite jointed inventory, independently justified clearance time and a
    // verified block export boundary before the evolution kernel removes it.
    double available_depth = 0, clearance_seconds = 0;
};
struct PluckingCheck {
    bool supported = false, lifting = false, sliding = false;
    double lift_excess_n = 0, slide_excess_n = 0;
    std::string reason;
};
PluckingCheck plucking_check(double shear_pa, double water_depth, double bed_angle_rad,
                             const JointBlock& block);

struct RockSection {
    AbrasionMaterial abrasion;
    double minimum_rock_z = 0, max_top_width = 0, bank_coarse_fraction = 0;
    double bank_loose_depth = 0;
    bool relax_banks = false; // Homogeneous-bank gravity response, no lateral shear erosion.
    JointBlock joints;
};
double next_rock_boundary(double height, double top, double skeleton, const StratRec& layers);
} // namespace skyisle::island
