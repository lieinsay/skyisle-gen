#pragma once
#include "skyisle/island/local_watershed.hpp"
#include "skyisle/island/local_passages.hpp"
#include "skyisle/island/bank_ribbon.hpp"

namespace skyisle::island {

enum class BankGuide { ChannelAxis, ChannelBank, LakeBank, PoolBank, OtherBank };
struct BankPoint { double x=0,z=0,height=0,cover=0,slope=0; bool fixed=false; double rock_allowance=0; };
struct BankPath {
    BankGuide role=BankGuide::OtherBank;
    bool closed=false;
    std::vector<BankPoint> points;
};
struct BankBend {
    BankGuide role;
    int path=0,knot=0;
    BankPoint a,control,b;
    double radius=0, half_span=0, sag=0, dx=0,dz=0;
};
struct BankCurvePlan {
    uint64_t source_geometry=0;
    std::vector<BankPath> paths;
    std::vector<BankBend> bends;
    size_t hard_knots=0;
    std::vector<int> fixed_nodes;
    struct RockProfile {int a,b;double midpoint_delta,withheld_error,linear_error;};
    std::vector<RockProfile> rock_profiles;
    std::vector<BankRibbon> ribbons;
    std::vector<BankSectionAxis> section_axes;
};
uint64_t bank_source_identity(const LocalMesh&);

// Observed negative/positive columns are used only to register the formative
// shoreline. Dry gaps, the island rim, confluences and exposed rock are anchors.
BankCurvePlan bank_curve_plan(const LocalMesh& mesh,const std::vector<double>& depth,
    const std::vector<int>& kind,const std::vector<int>& body,const std::vector<double>& lake_area,
    const std::vector<std::array<int,2>>& channels,const std::vector<std::array<double,4>>& windows,
    double tolerance,const std::vector<int>& protected_nodes={});

struct BankBedChange {
    LocalMesh mesh;
    std::vector<int> parent_face;
    double cut_m3=0,fill_m3=0,max_patch_residual_m3=0,max_change_m=0;
    size_t active_bends=0,refined_faces=0;
    std::vector<double> transferred_by_bend;
    size_t constrained_spans=0;
    size_t rock_faces=0;
    double max_rock_change_m=0,rock_residual_m3=0;
    std::vector<BankRibbonBudget> ribbon_budgets;
};
std::vector<BankCurvePlan::RockProfile> surveyed_rock_edges(const LocalMesh& source,const std::vector<uint8_t>& shoreline,
                                                          const std::vector<uint8_t>& protected_nodes);
void reconstruct_bank_rock(const LocalMesh& source,const BankCurvePlan& plan,BankBedChange& candidate);
// Preserve source rock and the finite bulk of cover at each bend. New bed
// triangles retain their hydraulic cell. Recalculate storage and apertures
// on this source before running the weather sequence.
BankBedChange realize_bank_curves(const LocalMesh& source,const BankCurvePlan& plan,int subdivisions);
LocalMappedPassages bank_curve_passages(const LocalMesh& solid,const LocalMesh& target,const std::vector<int>& parents,
                                        const Config& config,double specific_yield,double ground_speed_m_s);
LocalMesh bank_hydraulic_cells(const LocalMesh& refined,const BankCurvePlan* plan=nullptr,int resolution=8,
                               const std::vector<int>& portals={});

} // namespace skyisle::island
