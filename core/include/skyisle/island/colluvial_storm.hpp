#pragma once
#include "skyisle/island/local_watershed.hpp"

namespace skyisle::island {
struct ColluvialMaterial {
    double cohesion_pa=0, friction_deg=0, conductivity_m_s=0, specific_yield=0;
    double grain_density=0, tolerance_m=0, recharge_scale=1;
    int subdivisions_per_day=1;
};
struct ColluvialResponse {
    std::vector<double> soil,soil_water_m3,snow_m3,peak_saturation,moved_from_m3,moved_to_m3;
    double initial_soil_m3=0,final_soil_m3=0,solid_export_m3=0,solid_residual_m3=0;
    double rain_and_snow_m3=0,drainage_m3=0,surface_excess_m3=0,water_residual_m3=0;
    double dry_solid_transfer_m3=0,wet_solid_transfer_m3=0;
    std::vector<double> daily_transfer_m3;
};
ColluvialResponse colluvial_storm(const LocalMesh&,const Config&,const LocalWaterForcing&,
                                  const ColluvialMaterial&);
}
