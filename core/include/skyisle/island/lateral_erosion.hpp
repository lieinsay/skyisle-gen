#pragma once
#include "skyisle/island/local_watershed.hpp"

namespace skyisle::island {
struct LateralSupply {
    struct InnerBank {int channel,bank;double wet_share,stage;};
    std::vector<double> feed;
    std::vector<double> fine_feed;
    std::vector<InnerBank> inner_banks;
    double rock_m3=0,loose_m3=0,fines_m3=0;
    int contacts=0;
};
class LateralErosion {
    const LocalMesh& mesh;
    std::vector<std::vector<int>> incident;
    double support,ratio,minimum_area,seconds_per_year,depth_moment;
    int mode;
public:
    LateralErosion(const LocalMesh&,const Config&);
    LateralSupply detach(const LocalRoute&,const std::vector<double>& discharge,
                         const std::vector<uint8_t>& submerged,const std::vector<uint8_t>& losing,
                         const std::array<double,LI_COUNT>& erodibility,const std::array<double,LI_COUNT>& fines,
                         const std::vector<uint8_t>& lithology,double runoff,double dt,
                         std::vector<double>& rock,std::vector<double>& soil,std::vector<double>& ground,
                         bool record_fines=false,bool survey_inner_banks=false) const;
};
}
