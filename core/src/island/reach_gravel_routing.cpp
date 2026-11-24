#include "reach_gravel_routing.hpp"
#include <algorithm>
#include <numeric>

namespace skyisle::island {
ReachGravelLoad::ReachGravelLoad(std::size_t bins):exchange(bins),previous_edges(bins),
    previous_cumulative(bins),incoming(bins) {}

void ReachGravelLoad::reset(double load) {first=true;outflow=load;}

bool ReachGravelLoad::advance(std::size_t offset,const std::vector<double>& share,
        const std::vector<double>& capacity,const std::vector<double>& mobile,
        double side_input,double dt,bool retain_lanes) {
    const std::size_t bins=exchange.size();
    double weight=0.;std::size_t last=0;
    for(std::size_t j=0;j<bins;++j)if(share[offset+j]>0.){weight+=share[offset+j];last=j;}
    std::fill(exchange.begin(),exchange.end(),0.);
    if(weight==0.){first=true;return outflow+side_input==0.;}

    // Intersect the old and new stream tubes in cumulative water discharge.
    // The final wet strip receives the exact remainder, including roundoff.
    std::size_t from=0;double edge=0.,taken=0.,distributed_side=0.;
    for(std::size_t j=0;j<bins;++j){
        incoming[j]=0.;const double fraction=share[offset+j]/weight;
        if(fraction==0.)continue;
        edge=j==last?1.:std::min(1.,edge+fraction);
        double cumulative=outflow*edge;
        if(retain_lanes && !first && j!=last){
            while(from+1<bins && previous_edges[from]<edge)++from;
            const double left=from?previous_edges[from-1]:0.;
            const double mass=from?previous_cumulative[from-1]:0.;
            const double width=previous_edges[from]-left;
            const double t=width>0.?std::clamp((edge-left)/width,0.,1.):0.;
            cumulative=std::clamp(mass+t*(previous_cumulative[from]-mass),taken,outflow);
        }
        const double side=j==last?side_input-distributed_side:std::min(side_input-distributed_side,side_input*fraction);
        incoming[j]=cumulative-taken+side;distributed_side+=side;taken=cumulative;
    }
    edge=0.;double passing=0.;
    for(std::size_t j=0;j<bins;++j){
        const std::size_t k=offset+j;
        const double moved=std::min(incoming[j]+mobile[k],capacity[k]*dt);
        exchange[j]=incoming[j]-moved;passing+=moved;
        edge=j>=last?1.:std::min(1.,edge+share[k]/weight);
        previous_edges[j]=edge;previous_cumulative[j]=passing;
    }
    outflow=passing;first=false;return true;
}
}
