#pragma once
#include "skyisle/island/local_bedload.hpp"
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace skyisle::island {

// Long-window, subcritical coarse-sediment transport through a flooded
// stream tube. Width is plan control area / represented stream length.
// Distinct formative discharges have already undergone karst division.
struct SubmergedBedload {
    struct Flow { double unit_discharge, minimum_depth, duration; };
    std::vector<Flow> flows;
    double width=0, grain=0, manning=0, skin=0;

    void add_flow(double q,double probability,double year_seconds) {
        if(q<=0 || probability==0)return;
        const double unit=q/width;
        // A lake / backwater approximation cannot supply supercritical flow.
        flows.push_back({unit,std::max(grain,std::cbrt(unit*unit/9.81)),probability*year_seconds});
    }

    double transport(double depth) const {
        double total=0;
        for(const auto& flow:flows) {
            const double h=std::max(depth,flow.minimum_depth);
            total+=flow.duration*gravel_bedload_capacity(width,flow.unit_discharge/h,h,grain,manning,skin);
        }
        return total;
    }

    // Implicit Exner balance: change in solids + exported solids = input.
    // Greater deposition leaves a shallower, more competent current. A
    // climatological routed flux can carry a share of arriving sediment.
    // It doesn't resolve the local near-bed shear needed to excavate a
    // buried lake fill. The weather-scale face solver has that observation.
    std::pair<double,double> exchange(double depth,double soil,double solid_area,
                                      double incoming,double years) const {
        if(incoming<=0)return {soil,0.};
        if(transport(depth)>=incoming)return {soil,incoming};
        const double maximum=std::min(depth,incoming*years/solid_area);
        const double bypass=std::max(0.,incoming-maximum*solid_area/years);
        if(transport(depth-maximum)<=bypass)return {soil+maximum,bypass};
        double lo=0.,hi=maximum;
        for(int i=0;i<44;++i) {
            const double change=(lo+hi)*.5;
            if(change*solid_area/years+transport(depth-change)>incoming)hi=change;
            else lo=change;
        }
        return {soil+lo,std::max(0.,incoming-lo*solid_area/years)};
    }
};

inline std::vector<SubmergedBedload> submerged_stream_tubes(const LocalMesh& mesh,const LocalRoute& route,
        const std::vector<uint8_t>& wet,const std::vector<uint8_t>& lith,
        const std::vector<double>& grain_mm,const std::vector<double>& annual,
        const std::vector<std::vector<double>>& classes,const std::vector<double>& weights,
        double resistance,double year) {
    const size_t count=mesh.nodes.size();
    std::vector<SubmergedBedload> tubes(count);
    for(size_t k=0;k<count;++k) {
        if(!wet[k] || annual[k]<=0 || mesh.nodes[k].boundary)continue;
        auto& tube=tubes[k];
        tube.width=mesh.nodes[k].area/route.length[k];tube.grain=.001*grain_mm.at(lith[k]-1);tube.manning=resistance;
        tube.skin=std::min(1.,std::pow(std::pow(tube.grain,1./6.)/(21.1*resistance),2));
        for(size_t j=0;j<weights.size();++j) {
            const double discharge=classes.empty()?annual[k]/year:classes[j][k];
            tube.add_flow(discharge,weights[j],year);
        }
    }
    return tubes;
}
}
