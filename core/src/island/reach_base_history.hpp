#pragma once
#include <algorithm>
#include <cmath>

namespace skyisle::island {
// Linear stream power over a structural interval. The receiving bed moves
// between its two source elevations. A temporarily submerged station waits
// until the base falls past its actual bed.
inline double moving_base_cut(double initial_drop,double base_speed,double rate,double time) {
    if(!(time>0 && rate>0))return 0.;
    if(initial_drop<0.) {
        if(!(base_speed>0))return 0.;
        time+=initial_drop/base_speed;
        if(time<=0)return 0.;
        initial_drop=0.;
    }
    const double c=rate*time;
    const double fixed=-std::expm1(-c);
    const double retreat=c<1e-4?c*(.5+c*(-1./6+c*(1./24-c/120.))):1.-fixed/c;
    return initial_drop*fixed+base_speed*time*retreat;
}

inline double moving_contact_time(double initial_drop,double base_speed,double rate,double cut,double time) {
    if(base_speed==0.)return -std::log1p(-cut/initial_drop)/rate;
    double lo=0.,hi=time;
    for(int i=0;i<48;++i) {
        const double mid=.5*(lo+hi);
        if(moving_base_cut(initial_drop,base_speed,rate,mid)<cut)lo=mid;else hi=mid;
    }
    return .5*(lo+hi);
}
}
