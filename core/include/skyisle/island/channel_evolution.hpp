#pragma once
#include <string>
#include <vector>
#include "skyisle/island/bedrock_processes.hpp"

namespace skyisle::island {

// A local non-cohesive bed experiment. Each source section supplies its
// geometry, available bed material and water discharge. Width is the bottom
// width; side_slope is horizontal/vertical. Bank edges and slope stay fixed,
// with the bottom narrowing during incision unless explicit RockSection
// inputs enable incision-driven bank relaxation. Distances are metres.
struct ChannelSection {
    double station, bed, rock, width, bank_top, side_slope, flow, grain;
};
struct ChannelProfile {
    std::vector<double> depth, friction, area, radius;
    int first = 0;
};
ChannelProfile channel_profile(const std::vector<ChannelSection>& sections, double manning);

struct ChannelEvolution {
    std::vector<ChannelSection> sections;
    double elapsed_seconds = 0, supply_m3 = 0, export_m3 = 0;
    double stored_change_m3 = 0, residual_m3 = 0;
    double abrasion_m3 = 0, plucked_m3 = 0, bank_eroded_m3 = 0, fines_export_m3 = 0;
    double bank_eroded_bulk_m3 = 0;
    int missing_joints = 0;
    int steps = 0;
    std::string status;
};
ChannelEvolution evolve_channel(const std::vector<ChannelSection>& sections, double manning,
                                double porosity, double supply_m3_s, double seconds,
                                double max_step_seconds,
                                const std::vector<RockSection>& rock = {});

struct ChannelFlow {
    std::vector<double> depth, discharge;
    double elapsed_seconds = 0, residual_m3 = 0, storage_change_m3 = 0;
    double inflow_m3 = 0, outflow_m3 = 0, lateral_m3 = 0, max_stage_rate = 0;
    int steps = 0;
    std::string status;
};
// Hydrostatic reconstruction on source sections, HLL flux and implicit
// Manning friction. The free outlet uses a critical-depth ghost section.
ChannelFlow channel_flow(const std::vector<ChannelSection>& sections, double manning,
                         const std::vector<double>& initial_depth,
                         double max_seconds, double stage_rate_tolerance,
                         double outlet_depth = -1);
} // namespace skyisle::island
