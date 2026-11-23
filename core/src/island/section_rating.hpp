#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace skyisle::island::section_detail {
struct ShapeGeometry {double area=0,top=0,perimeter=0,pressure=0;};
inline ShapeGeometry integrate(const std::vector<double>& x,const std::vector<double>& bed,double eta) {
    ShapeGeometry g;
    for(size_t j=0;j+1<x.size();++j) {
        const double dx=x[j+1]-x[j],dz=bed[j+1]-bed[j];
        double a=eta-bed[j],b=eta-bed[j+1],length=dx;
        if(a<0 && b<0) continue;
        if(a<0 || b<0) {
            length=dx*std::max(a,b)/std::fabs(a-b);
            a=std::max(a,b);b=0;
        }
        g.area+=(a+b)*length*.5;g.top+=length;
        g.perimeter+=std::hypot(dx,dz)*(length/dx);
        g.pressure+=(a*a+a*b+b*b)*length/6;
    }
    g.perimeter+=std::max(0.0,eta-bed.front())+std::max(0.0,eta-bed.back());
    return g;
}
class Curve {
    std::vector<double> z,A,T,P,I,dT,dP;
    // The wet portion of an inclined PL segment increases linearly between
    // its endpoint heights. Sum positive slopes over dyadic ranges, avoiding
    // cancellation when two nearly level segments switch at the same height.
    void sweep(const std::vector<double>& x,const std::vector<double>& bed) {
        const size_t levels=z.size();size_t base=1;while(base<levels)base*=2;
        std::vector<double> widths(2*base),lengths(2*base),jump(levels),side(levels);
        auto index=[&](double h){return size_t(std::lower_bound(z.begin(),z.end(),h)-z.begin());};
        side[index(bed.front())]++;side[index(bed.back())]++;
        for(size_t i=1;i<x.size();++i){
            const double dx=x[i]-x[i-1],dz=std::abs(bed[i]-bed[i-1]);
            size_t lo=index(std::min(bed[i],bed[i-1])),hi=index(std::max(bed[i],bed[i-1]));
            if(lo==hi){jump[lo]+=dx;continue;}
            const double wt=dx/dz,wp=std::hypot(dx,dz)/dz;
            for(lo+=base,hi+=base;lo<hi;lo/=2,hi/=2){
                if(lo%2){widths[lo]+=wt;lengths[lo++]+=wp;}
                if(hi%2){--hi;widths[hi]+=wt;lengths[hi]+=wp;}
            }
        }
        for(size_t j=1;j<base;++j)for(size_t child:{2*j,2*j+1}){
            widths[child]+=widths[j];lengths[child]+=lengths[j];
        }
        double area=0.,width=0.,perimeter=0.,pressure=0.,walls=0.;
        for(size_t j=0;j<levels;++j){
            width+=jump[j];perimeter+=jump[j];walls+=side[j];
            const double wt=widths[base+j],wp=lengths[base+j]+walls;
            A.push_back(area);T.push_back(width);P.push_back(perimeter);I.push_back(pressure);
            dT.push_back(wt);dP.push_back(wp);
            if(j+1==levels)break;
            const double dh=z[j+1]-z[j];
            pressure+=area*dh+.5*width*dh*dh+wt*dh*dh*dh/6.;
            area+=width*dh+.5*wt*dh*dh;width+=wt*dh;perimeter+=wp*dh;
        }
    }
public:
    struct AreaStrips {};
    // Each ordinate represents a finite native area divided by the reach
    // length. This lumped hypsometry integrates volume and wet-area width
    // over exactly the same support that owns the bed material.
    Curve(AreaStrips,const std::vector<double>& widths,const std::vector<double>& beds,const std::vector<double>& wetted_lengths) {
        if(widths.empty() || widths.size()!=beds.size() || beds.size()!=wetted_lengths.size())throw std::invalid_argument("channel shape: invalid area strips");
        std::vector<size_t> order(widths.size());for(size_t i=0;i<order.size();++i)order[i]=i;
        std::sort(order.begin(),order.end(),[&](size_t a,size_t b){return beds[a]<beds[b];});
        double area=0,top=0,perimeter=0,pressure=0,sides=0,last=beds[order.front()];
        for(size_t i=0;i<order.size();){const double level=beds[order[i]],gap=level-last;
            pressure+=area*gap+.5*top*gap*gap;area+=top*gap;perimeter+=sides*gap;
            size_t j=i;
            for(;j<order.size() && beds[order[j]]==level;++j){const size_t k=order[j];
                if(!(widths[k]>0 && wetted_lengths[k]>=widths[k]) || !std::isfinite(level+widths[k]+wetted_lengths[k]))throw std::invalid_argument("channel shape: invalid area strip");
                top+=widths[k];perimeter+=wetted_lengths[k];if(k==0)++sides;if(k+1==beds.size())++sides;
            }
            z.push_back(level);A.push_back(area);T.push_back(top);P.push_back(perimeter);I.push_back(pressure);dT.push_back(0.);dP.push_back(sides);last=level;i=j;
        }
    }
    Curve(const std::vector<double>& x,const std::vector<double>& bed,bool fast=false):z(bed) {
        if(x.size()<3 || x.size()!=bed.size()) throw std::invalid_argument("channel shape: invalid section");
        for(size_t j=0;j<x.size();++j) if(!std::isfinite(x[j]+bed[j]) || (j && x[j]<=x[j-1]))
            throw std::invalid_argument("channel shape: invalid source ordinate");
        std::sort(z.begin(),z.end());z.erase(std::unique(z.begin(),z.end()),z.end());
        if(fast){sweep(x,bed);return;}
        for(size_t j=0;j<z.size();++j) {
            const auto g=integrate(x,bed,z[j]);A.push_back(g.area);T.push_back(g.top);P.push_back(g.perimeter);I.push_back(g.pressure);
            if(j+1<z.size()) {
                const double gap=z[j+1]-z[j];const auto mid=integrate(x,bed,(z[j]+z[j+1])*.5);
                dT.push_back(2*(mid.top-g.top)/gap);dP.push_back(2*(mid.perimeter-g.perimeter)/gap);
            } else {dT.push_back(0);dP.push_back(2);}
        }
    }
    double floor() const {return z.front();}
    ShapeGeometry at(double eta) const {
        if(eta<z.front()) return {};
        const size_t j=std::upper_bound(z.begin(),z.end(),eta)-z.begin()-1;
        const double h=eta-z[j];
        return {A[j]+T[j]*h+.5*dT[j]*h*h,T[j]+dT[j]*h,P[j]+dP[j]*h,
                I[j]+A[j]*h+.5*T[j]*h*h+dT[j]*h*h*h/6};
    }
    double stage(double area) const {
        if(area<=0) return floor();
        const size_t j=std::upper_bound(A.begin(),A.end(),area)-A.begin()-1;
        const double delta=area-A[j];
        const double dh=2*delta/(T[j]+std::sqrt(T[j]*T[j]+2*dT[j]*delta));
        return z[j]+dh;
    }
    double normal(double q,double slope,double n) const {
        if(q==0) return floor();
        auto discharge=[&](double eta) {const auto g=at(eta);return g.area*std::pow(g.area/g.perimeter,2.0/3)*std::sqrt(slope)/n;};
        double lo=floor(),hi=lo+1;
        while(discharge(hi)<q) hi=lo+2*(hi-lo);
        for(int j=0;j<55;++j) {const double m=(lo+hi)*.5;if(discharge(m)>q) hi=m;else lo=m;}
        return (lo+hi)*.5;
    }
    double critical(double q) const {
        if(q==0) return floor();
        auto fr2=[&](double eta) {const auto g=at(eta);return q*q*g.top/(9.81*g.area*g.area*g.area);};
        double lo=floor()+1e-9,hi=lo+1;
        while(fr2(hi)>1) hi=floor()+2*(hi-floor());
        for(int j=0;j<55;++j) {const double m=(lo+hi)*.5;if(fr2(m)>1) lo=m;else hi=m;}
        return (lo+hi)*.5;
    }
};
}
