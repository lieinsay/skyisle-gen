#pragma once
#include <array>
#include <vector>

namespace skyisle::island {
struct LocalMesh;
struct BankCurvePlan;
struct BankBedChange;
struct BankRibbon {
    struct Section {
        double s=0,observed=0,bank=0,tangent=0;
        std::vector<double> ground,rock,ground_tangent,rock_tangent;
    };
    double x=0,z=0,dx=1,dz=0,width=0,profile_width=0,spacing=0,datum=0,max_holdout_m=0,rise=0;
    int role=1;
    std::vector<Section> sections;
    std::array<double,4> bounds{};
    double bank(double s)const;
    std::array<double,2> position(double s,double offset)const;
    // Ground and rock inferred from the two neighbouring physical cross sections.
    std::array<double,2> profile(double s,double offset)const;
};
struct BankSectionAxis {
    int left=-1,right=-1;
    std::vector<std::array<double,3>> stations; // distance, fraction of wetted width, tangent
    std::array<double,2> position(const std::vector<BankRibbon>& ribbons,double s)const;
};
struct BankRibbonBudget {
    double rock_cut=0,rock_fill=0,soil_cut=0,soil_fill=0,max_rock_change=0,max_soil_change=0;
    int pinned=0;
    double rock_gain=1,soil_gain=1;
};
// Each survey specifies origin X/Z, tangent X/Z, length on either side, station
// interval, width on either side, crossing search range, transverse hint, sign
// of the bank slope, reference level and guide role.
void register_bank_ribbons(const LocalMesh&,BankCurvePlan&,const std::vector<std::array<double,12>>& surveys);
void realize_bank_ribbons(const LocalMesh&,const BankCurvePlan&,BankBedChange&);
}
