#pragma once
#include "skyisle/island/local_watershed.hpp"
#include <array>

namespace skyisle::island {

class LocalRunout {
public:
    LocalRunout(const LocalMesh&,const Config&,uint64_t seed);
    void advance(LocalMesh&,double time,double dt,LocalSolidLedger&);
    std::vector<LocalSlideRecord> events;
    double max_mass_error_m3=0,max_travel_m=0;
    int deposited_events=0,exported_events=0;
private:
    struct Site {int node=-1;std::array<int,8> next{};double hazard=-1;uint64_t draw=0;};
    struct Slope {int crest=-1;double ratio=0,distance=0,beta=0;};
    std::vector<Site> sites;
    std::vector<uint32_t> visited;
    uint32_t stamp=0;
    uint64_t seed=0;
    int group=0;
    double angle=0,friction=0,critical=0,recurrence=0,max_area=0,solid=0;
    bool record=false;
    Slope slope(const LocalMesh&,int site)const;
    double next_hazard(Site&,const LocalMesh&);
    void fail(LocalMesh&,int toe,const Slope&,double year,LocalSolidLedger&);
};
}
