#pragma once
#include "skyisle/island/channel_evolution.hpp"
#include "skyisle/grid.hpp"
#include <limits>
namespace skyisle::island {
struct Group;
double sample_source_grid(const GridD& field,const Grid<int16_t>& island_id,
    double row,double col,int island,bool triangulated=false,bool quantize=false);
struct ShapeSection {
    double station=0,flow=0;
    std::vector<double> x,bed;
};
struct BudgetSection {
    std::vector<double> x,bed,rock;
    double rock_area_residual_m2=0,ground_area_residual_m2=0,max_slope_excess=0;
    std::string status;
};
// Conservative subgrid closure of an existing surface-window erosion budget.
// It adds no erosion years or rock volume. Loose material fills local bedrock
// accommodation and cannot be omitted to obtain an artificially deep slot.
BudgetSection channel_shape_budget(double mean_ground,double fluvial_cut,double loose,
    double width,double rock_floor,const std::vector<double>& discharge,double slope,double manning,
    double cohesion_pa,double friction_deg,double rock_density,int iterations=128,int points=61,
    const std::vector<double>& background={},const std::vector<double>& rock_floors={});
struct SourceShape:BudgetSection {
    int32_t cell=-1;
    double center_x=0,center_z=0,normal_x=0,normal_z=0;
    double source_cut_m=0,source_loose_m=0,source_ground_m=0,background_mean_m=0;
    int boundary_samples=0;
    std::vector<double> background;
};
std::vector<SourceShape> channel_shapes_from_source(const Group& source,
    const std::vector<int32_t>& cells,const std::vector<double>& flow,size_t days,
    const std::vector<double>& slopes,const Config& config,int iterations=128,int points=61);
struct ShapeFlow:ChannelFlow {std::vector<double> stage_z,area_m2,top_width_m;};
ShapeFlow channel_shape_flow(const std::vector<ShapeSection>& sections,double manning,
    const std::vector<double>& initial_depth,double max_seconds,double tolerance,
    double outlet_stage=std::numeric_limits<double>::quiet_NaN());
}
