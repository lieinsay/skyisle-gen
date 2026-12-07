#pragma once
#include "skyisle/island/local_watershed.hpp"

namespace skyisle::island {
struct InletDeltaBalance {
    int basins=0,inlets=0;
    double retained_bulk_m3=0,relocated_bulk_m3=0,max_source_residual_m3=0;
};

// Reallocate only newly retained coarse material in each communicating basin.
// Input and accommodation are bulk volumes; the caller owns the solid fraction.
InletDeltaBalance place_inlet_deltas(const LocalMesh&,const std::vector<uint8_t>& wet,
    const std::vector<double>& spill,const std::vector<double>& bed,const std::vector<double>& retained_at_entry_m3,
    double friction,std::vector<double>& added);
}
