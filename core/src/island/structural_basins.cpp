#include "skyisle/island/structural_basins.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace skyisle::island {
double dome_extension(double radius,double relief) {
    if(!(radius>0 && relief>=0) || !std::isfinite(radius+relief))
        throw std::invalid_argument("structure: invalid source dome");
    if(relief==0) return 0;
    const double a=2*relief/radius;
    return radius*(std::sqrt(1+a*a)+std::asinh(a)/a-2);
}
LandformRec distributed_extension(Sculpt& out,const Shape& shape,Rng& rng,
    double radius,double relief,double phi) {
    if(!out.strat.on || !(phi>0 && phi<60) || out.top.size()!=out.h.size()
       || out.skel.size()!=out.h.size() || shape.mask.size()!=out.h.size())
        throw std::invalid_argument("structure: needs source cover and layers");
    const double dip=(45+.5*phi)*PI/180;
    const double thickness=(out.strat.t_sed+out.strat.t_gab)*out.strat.scale;
    if(!(thickness>0)) throw std::invalid_argument("structure: invalid mechanical cover");
    // Conjugate planes reaching the cover base give the block scale. A 2:1
    // along-strike/down-dip aspect is an explicit geometric prior.
    const double spacing=2*thickness/std::tan(dip);
    const double trace_length=2*thickness/std::sin(dip);
    const int count=std::max(1,int(std::ceil(2*radius/spacing)));
    const double extension=dome_extension(radius,relief);
    const double throw_m=extension*std::tan(dip)/(2*count);
    const double angle=rng.uniform(0,2*PI),co=std::cos(angle),si=std::sin(angle);
    const double phase=rng.uniform(0,spacing);
    std::vector<double> centers(count);
    for(double& v:centers) v=rng.uniform(-radius*.5,radius*.5);
    std::vector<double> displacement(out.h.size(),0);
    double sum=0;size_t cells=0;
    for(size_t k=0;k<out.h.size();++k) if(shape.mask.v[k]) {
        const int i=int(k/out.h.W),j=int(k%out.h.W);
        const double xx=shape.X(i,j)*1000,yy=shape.Y(i,j)*1000;
        const double x=co*xx+si*yy,y=-si*xx+co*yy;
        const double position=(x+radius+phase)/spacing;
        const int b=int(std::floor(position));
        if(b>=0 && b<count) {
            const double along=2*(y-centers[b])/trace_length;
            const double radial=(xx*xx+yy*yy)/(radius*radius);
            if(std::fabs(along)<1 && radial<1)
                displacement[k]=throw_m*(position-b-.5)*std::sqrt(1-along*along)*(1-radial);
        }
        sum+=displacement[k];++cells;
    }
    const double offset=cells ? sum/cells : 0;
    double residual=0,maximum=0,minimum=0;
    for(size_t k=0;k<out.h.size();++k) if(shape.mask.v[k]) {
        const double dz=displacement[k]-offset;
        out.h.v[k]+=dz;out.top.v[k]+=dz;out.skel.v[k]+=dz;
        residual+=dz;maximum=std::max(maximum,dz);minimum=std::min(minimum,dz);
    }
    LandformRec rec;rec.kind="distributed_extension_prior";
    rec.r=shape.mask.H*.5;rec.c=shape.mask.W*.5;
    rec.attr.set("source","kinematic_initial_condition_not_measured_fault_history");
    rec.attr.set("extension_m",extension);rec.attr.set("mechanical_cover_m",thickness);
    rec.attr.set("dip_deg",dip*180/PI);rec.attr.set("block_spacing_m",spacing);
    rec.attr.set("trace_length_m",trace_length);rec.attr.set("throw_budget_per_pair_m",throw_m);
    rec.attr.set("blocks",count);rec.attr.set("max_up_m",maximum);rec.attr.set("max_down_m",-minimum);
    rec.attr.set("mean_displacement_residual_m",cells ? residual/cells : 0);
    return rec;
}
}
