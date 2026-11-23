#include "reach_lateral_load.hpp"
#include <algorithm>
#include <cmath>

namespace skyisle::island {
double apply_lateral_bedload(const ReachLandformSurvey& s,const ReachLandformResult& state,
        const std::vector<double>& flux,const std::vector<double>& area,double solid,double dt,
        std::vector<double>& change) {
    if(flux.empty())return 0.;
    const size_t nx=s.lateral.size(),bins=area.size();double moved=0.;
    std::vector<double> inventory(s.area.size()),wanted(bins),available(bins),removed(bins),received(bins);
    for(size_t v=0;v<inventory.size();++v)
        inventory[v]=std::max(0.,solid*(state.soil[v]-s.immobile[v])+change[v]/s.area[v]);
    for(size_t k=0;k<bins;++k){
        for(int e=s.offsets[k];e<s.offsets[k+1];++e)available[k]+=s.owned_area[e]*inventory[s.owners[e]];
        if(k%nx+1<nx && area[k]>0 && area[k+1]>0)wanted[flux[k]>=0?k:k+1]+=std::abs(flux[k])*dt;
    }
    for(size_t k=0;k<bins;++k){
        if(k%nx+1==nx || flux[k]==0 || area[k]==0 || area[k+1]==0)continue;
        const size_t donor=flux[k]>0?k:k+1,receiver=flux[k]>0?k+1:k;
        const double load=std::abs(flux[k])*dt*std::min(1.,available[donor]/wanted[donor]);
        removed[donor]+=load;received[receiver]+=load;moved+=load;
    }
    for(size_t k=0;k<bins;++k){
        if(removed[k]==0 && received[k]==0)continue;
        for(int e=s.offsets[k];e<s.offsets[k+1];++e){
            const int v=s.owners[e];const double a=s.owned_area[e];
            if(received[k]>0)change[v]+=received[k]*a/area[k];
            if(removed[k]>0)change[v]-=removed[k]*a*inventory[v]/available[k];
        }
    }
    return moved;
}
}
