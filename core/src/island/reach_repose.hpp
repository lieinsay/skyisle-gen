#pragma once
#include "skyisle/island/reach_landform.hpp"
#include "skyisle/island/local_bedload.hpp"

namespace skyisle::island {
class ReachRepose {
    LocalMesh terrain;
    Config material;
public:
    ReachRepose(const ReachLandformSurvey&,const ReachLandformForcing&);
    void settle(const ReachLandformSurvey&,ReachLandformResult&,const std::vector<int>& changed);
};
}
