#pragma once
#include "skyisle/island/local_watershed.hpp"

namespace skyisle::island {
struct GravelReposeResult {std::vector<double> soil;double moved=0,out=0,residual=0,excess=0;};
GravelReposeResult settle_native_gravel(const LocalMesh&,const std::vector<double>& soil,const std::vector<double>& immobile,
                                       const std::vector<int>& disturbed,double friction,double tolerance);
double gravel_bedload_capacity(double width,double velocity,double radius,
                              double grain_m,double manning,double skin_fraction);
struct GravelFaceObservation {double signed_solid_m3s=0,froude=0;bool joined=false,free_overfall=false;};
GravelFaceObservation gravel_face_observation(double length,double bed_u,double bed_v,double head_a,double head_b,
    bool interior,double signed_water_m3s,double grain_m,double manning,double skin_fraction);
struct LocalReachOwnership {
    std::vector<int> offsets,vertices;
    std::vector<double> area;
};
LocalReachOwnership local_reach_ownership(const LocalMesh&,const std::vector<std::array<double,2>>& centers,
    const std::vector<double>&stations,const std::vector<double>&ordinates,double sampling_m);
struct LocalBedloadStep {
    double seconds=0,moved_m3=0,export_m3=0,bed_loss_m3=0,bed_gain_m3=0,residual_m3=0;
    double max_bed_change_m=0,max_relative_change=0,unjoined_water_m3s=0;
    int mobile_faces=0,limited_sources=0;
    std::vector<double> node_change_m;
};
LocalBedloadStep local_bedload_step(LocalMesh&,const std::vector<double>&stage,
    const std::vector<double>&volume,const std::vector<double>&face_flow,
    const std::vector<double>&immobile_soil_m,double seconds,double grain_m,double manning,
    double skin_fraction,double relative_limit);
}
