#include "skyisle/island/local_rock_detail.hpp"
#include "skyisle/island/channel_shape.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace skyisle::island {
namespace {
double interpolate(const std::array<double,4>& v,double x,double y) {
    if(std::max(v[0],v[3])<=std::max(v[1],v[2]))
        return x>=y?(1-x)*v[0]+(x-y)*v[1]+y*v[3]:(1-y)*v[0]+(y-x)*v[2]+x*v[3];
    return x+y<=1?(1-x-y)*v[0]+x*v[1]+y*v[2]:(1-y)*v[1]+(1-x)*v[2]+(x+y-1)*v[3];
}
RockDetailLedger balance(LocalMesh& m,const std::vector<double>& dz,RockDetailLedger out,double area) {
    double positive=0,negative=0;
    for(size_t k=0;k<dz.size();++k){const double v=dz[k]*m.nodes[k].area;positive+=std::max(0.,v);negative+=std::max(0.,-v);}
    const double moved=std::min(positive,negative);
    const double pos=positive>0?moved/positive:0.,neg=negative>0?moved/negative:0.;
    out.redistributed_m3=moved;out.unused_positive_m3=positive-moved;out.unused_negative_m3=negative-moved;
    for(size_t k=0;k<m.nodes.size();++k){
        auto& v=m.nodes[k];const double before=v.rock;v.rock=std::max(v.floor,before+dz[k]*(dz[k]>0?pos:neg));
        const double change=v.rock-before;out.residual_m3+=v.area*change;out.area_weighted_rms_m+=v.area*change*change;
        out.maximum_cut_m=std::max(out.maximum_cut_m,-change);out.maximum_rise_m=std::max(out.maximum_rise_m,change);
        if(std::abs(change)>1e-8)++out.changed_nodes;
    }
    out.area_weighted_rms_m=std::sqrt(out.area_weighted_rms_m/std::max(1.,area));return out;
}
}
RockDetailLedger condition_early_rock(LocalMesh&m,const GridD& h,const GridD& t,const Grid<int16_t>& land,
    double fx,double fz,double step,double cx,double cz,bool erosion) {
    if(m.hydraulic || !(step>0 && step<m.source_res) || h.H!=t.H || h.W!=t.W || h.H!=land.H || h.W!=land.W ||
       !std::isfinite(step+fx+fz+cx+cz))throw std::invalid_argument("rock detail: inconsistent source grids");
    auto sample=[&](double x,double z){
        const double row=(z-fz)/step,col=(x-fx)/step;const int i=int(std::floor(row)),j=int(std::floor(col));
        for(int di=0;di<2;++di)for(int dj=0;dj<2;++dj)
            if(!land.in(i+di,j+dj) || land(i+di,j+dj)!=1)return std::array<double,2>{NAN,NAN};
        return std::array<double,2>{sample_source_grid(h,land,row,col,1,true,false),sample_source_grid(t,land,row,col,1,true,false)};
    };
    std::unordered_map<uint64_t,std::array<double,2>> corners;
    auto corner=[&](int i,int j){
        const auto key=(uint64_t(uint32_t(i))<<32)|uint32_t(j);
        auto it=corners.find(key);if(it!=corners.end())return it->second;
        const auto v=sample(cx+j*m.source_res,cz+i*m.source_res);corners.emplace(key,v);return v;
    };
    RockDetailLedger out;std::vector<double> dz(m.nodes.size());double area=0.;
    for(size_t k=0;k<m.nodes.size();++k){
        const auto& v=m.nodes[k];if(v.boundary)continue;
        double y=(v.z-cz)/m.source_res,x=(v.x-cx)/m.source_res;
        if(std::abs(y-std::round(y))<1e-9)y=std::round(y);
        if(std::abs(x-std::round(x))<1e-9)x=std::round(x);
        const int i=int(std::floor(y)),j=int(std::floor(x));x-=j;y-=i;
        if(x==0 && y==0)continue;
        const auto fine=sample(v.x,v.z);std::array<double,4> ch{},ct{};bool valid=std::isfinite(fine[0]+fine[1]);
        for(int n=0;n<4;++n){const auto c=corner(i+n/2,j+n%2);ch[n]=c[0];ct[n]=c[1];valid&=std::isfinite(c[0]+c[1]);}
        if(!valid){++out.missing_overlap_nodes;continue;}
        double d=fine[0]-interpolate(ch,x,y);
        if(erosion)d-=fine[1]-interpolate(ct,x,y);
        dz[k]=std::max(d,v.floor-v.rock);
        area+=v.area;
    }
    return balance(m,dz,out,area);
}
RockDetailLedger common_early_rock(LocalMesh& m,const std::vector<double>& first,const std::vector<double>& second){
    if(m.hydraulic || first.size()!=m.nodes.size() || second.size()!=first.size())throw std::invalid_argument("rock detail: mismatched supporting terrain");
    std::vector<double> dz(first.size());double area=0.;
    for(size_t i=0;i<dz.size();++i){const auto& n=m.nodes[i];const double a=first[i]-n.rock,b=second[i]-n.rock;
        if(!std::isfinite(a+b) || first[i]<n.floor-1e-8 || second[i]<n.floor-1e-8)throw std::invalid_argument("rock detail: invalid supporting rock");
        if(n.boundary)continue;
        // Minmod retains only direction and magnitude supported by both actual sources.
        if((a>0 && b>0)||(a<0 && b<0))dz[i]=std::copysign(std::min(std::abs(a),std::abs(b)),a);
        area+=n.area;
    }
    return balance(m,dz,{},area);
}
}
