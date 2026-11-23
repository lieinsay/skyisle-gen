#include "skyisle/island/local_bedload.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <map>
#include <stdexcept>

namespace skyisle::island {
using Weight=std::array<double,3>;
namespace { struct Transfer {int from,to;double rate;}; }

double gravel_bedload_capacity(double width,double velocity,double radius,double grain,double manning,double skin){
    if(width<=0 || radius<=0)return 0.;
    const double theta=skin*manning*manning*velocity*velocity/(std::cbrt(radius)*1.65*grain);
    return 3.97*width*std::sqrt(1.65*9.81*grain*grain*grain)*std::pow(std::max(0.,theta-.0495),1.5);
}

GravelFaceObservation gravel_face_observation(double length,double u,double v,double ha,double hb,
        bool interior,double q,double grain,double manning,double skin){
    if(!(length>0 && grain>0 && manning>0 && skin>=0 && skin<=1) || !std::isfinite(length+u+v+ha+hb+q+grain+manning+skin))
        throw std::invalid_argument("gravel face: invalid geometry, heads, discharge or material");
    GravelFaceObservation result;if(q==0 || (!interior && q<0))return result;
    const double low=std::min(u,v),high=std::max(u,v),head=q>0?ha:hb,tail=q>0?hb:ha;
    if(head<=low)return result;
    if(interior && tail<=low){result.free_overfall=true;return result;}
    const double fraction=head<high?(head-low)/(high-low):1.,width=length*fraction;
    const double area=.5*width*(head-low+std::max(0.,head-high));
    const double radius=area/(std::hypot(length,high-low)*fraction),velocity=std::abs(q)/area;
    result.joined=true;result.froude=velocity/std::sqrt(9.81*area/width);
    result.signed_solid_m3s=std::copysign(gravel_bedload_capacity(width,velocity,radius,grain,manning,skin),q);
    if(!std::isfinite(result.signed_solid_m3s))throw std::runtime_error("gravel face: nonfinite transport capacity");
    return result;
}

LocalReachOwnership local_reach_ownership(const LocalMesh&m,const std::vector<std::array<double,2>>&x,
        const std::vector<double>&s,const std::vector<double>&y,double resolution){
    if(x.size()<2 || x.size()!=s.size() || y.size()<2 || !(resolution>0) || !std::isfinite(resolution))
        throw std::invalid_argument("reach ownership: invalid sampling domain");
    std::vector<double> smid,ymid,dx(x.size()-1),dz(dx.size()),length2(dx.size());
    double xmin=INFINITY,xmax=-INFINITY,zmin=INFINITY,zmax=-INFINITY;
    for(size_t i=0;i<x.size();++i){
        if(!std::isfinite(x[i][0]+x[i][1]+s[i]) || (i && s[i]<=s[i-1]))throw std::invalid_argument("reach ownership: invalid station");
        xmin=std::min(xmin,x[i][0]);xmax=std::max(xmax,x[i][0]);zmin=std::min(zmin,x[i][1]);zmax=std::max(zmax,x[i][1]);
        if(i){dx[i-1]=x[i][0]-x[i-1][0];dz[i-1]=x[i][1]-x[i-1][1];length2[i-1]=dx[i-1]*dx[i-1]+dz[i-1]*dz[i-1];
            if(length2[i-1]<=0)throw std::invalid_argument("reach ownership: duplicate station position");
            smid.push_back(.5*(s[i]+s[i-1]));
        }
    }
    for(size_t j=0;j<y.size();++j){
        if(!std::isfinite(y[j]) || (j && y[j]<=y[j-1]))throw std::invalid_argument("reach ownership: invalid transverse ordinates");
        if(j)ymid.push_back(.5*(y[j]+y[j-1]));
    }
    const double radius=std::max(std::fabs(y.front()),std::fabs(y.back()));
    std::vector<std::map<int,double>> bins(x.size()*y.size());
    for(const auto&t:m.triangles){
        const auto&a=m.nodes[t.a];const auto&b=m.nodes[t.b];const auto&c=m.nodes[t.c];
        if(std::max({a.x,b.x,c.x})<xmin-radius || std::min({a.x,b.x,c.x})>xmax+radius ||
           std::max({a.z,b.z,c.z})<zmin-radius || std::min({a.z,b.z,c.z})>zmax+radius)continue;
        const double edge=std::max({std::hypot(b.x-a.x,b.z-a.z),std::hypot(c.x-b.x,c.z-b.z),std::hypot(a.x-c.x,a.z-c.z)});
        const int div=std::max(1,int(std::ceil(edge/resolution)));
        const double da=t.area/(double(div)*div);
        auto point=[&](double u,double v){
            const double px=a.x+u*(b.x-a.x)+v*(c.x-a.x),pz=a.z+u*(b.z-a.z)+v*(c.z-a.z);
            double nearest=INFINITY,along=0,cross=0;bool capped=false;
            for(size_t i=0;i<dx.size();++i){
                const double lx=px-x[i][0],lz=pz-x[i][1],raw=(lx*dx[i]+lz*dz[i])/length2[i];
                const double alpha=std::clamp(raw,0.,1.),ex=lx-alpha*dx[i],ez=lz-alpha*dz[i],d2=ex*ex+ez*ez;
                if(d2>=nearest)continue;
                nearest=d2;along=s[i]+alpha*(s[i+1]-s[i]);cross=dx[i]*lz-dz[i]*lx;
                capped=(i==0 && raw<0) || (i+1==dx.size() && raw>1);
            }
            if(capped || nearest>radius*radius)return;
            const double lateral=std::copysign(std::sqrt(nearest),cross);
            if(lateral<y.front() || lateral>y.back())return;
            const auto i=std::upper_bound(smid.begin(),smid.end(),along)-smid.begin();
            const auto j=std::upper_bound(ymid.begin(),ymid.end(),lateral)-ymid.begin();
            auto&bin=bins[size_t(i)*y.size()+size_t(j)];
            bin[t.a]+=da*(1-u-v);bin[t.b]+=da*u;bin[t.c]+=da*v;
        };
        for(int i=0;i<div;++i)for(int j=0;j<div-i;++j){
            point((i+1./3)/div,(j+1./3)/div);
            if(i+j+1<div)point((i+2./3)/div,(j+2./3)/div);
        }
    }
    LocalReachOwnership o;o.offsets.push_back(0);
    for(const auto&bin:bins){
        for(const auto&[id,area]:bin)if(area>0){o.vertices.push_back(id);o.area.push_back(area);}
        o.offsets.push_back(int(o.vertices.size()));
    }
    return o;
}

LocalBedloadStep local_bedload_step(LocalMesh&m,const std::vector<double>&stage,
        const std::vector<double>&volume,const std::vector<double>&face_flow,
        const std::vector<double>&immobile,double seconds,double grain,double manning,
        double skin,double limit){
    const size_t nc=m.cells.size(),nn=m.nodes.size();
    if(!m.hydraulic || stage.size()!=nc || volume.size()!=nc || face_flow.size()!=m.faces.size() ||
       immobile.size()!=nn || !(seconds>0 && grain>0 && manning>0 && skin>=0 && skin<=1 && limit>0) ||
       !std::isfinite(seconds+grain+manning+skin+limit))
        throw std::invalid_argument("mobile bed: invalid grid, physical interval or material");
    const double solid=1-m.porosity;
    std::vector<double>bed(nn),mobile(nn),water_depth(nn),wet_area(nc),available(nc),demand(nc);
    for(size_t k=0;k<nn;++k){
        const auto&v=m.nodes[k];
        if(!(immobile[k]>=0 && immobile[k]<=v.soil+1e-10 && solid>0))
            throw std::invalid_argument("mobile bed: invalid immobile cover or porosity");
        bed[k]=v.rock+v.soil;mobile[k]=v.boundary?0.:std::max(0.,v.soil-immobile[k]);
    }
    std::vector<Weight>wet(m.triangles.size());
    std::vector<size_t>wet_triangles;
    for(size_t k=0;k<nc;++k)if(!std::isfinite(stage[k]+volume[k]) || volume[k]<0)
        throw std::invalid_argument("mobile bed: invalid surface state");
    for(size_t i=0;i<m.triangles.size();++i){
        const auto&t=m.triangles[i];const int c=t.cell;
        if(volume[c]<=0)continue;
        const std::array<int,3> ids{t.a,t.b,t.c};
        wet[i]=local_wet_vertex_areas(t,{bed[t.a],bed[t.b],bed[t.c]},stage[c]);
        wet_triangles.push_back(i);
        for(int j=0;j<3;++j){
            const int k=ids[j];const double a=m.nodes[k].boundary?0.:wet[i][j];
            wet_area[c]+=a;available[c]+=a*mobile[k]*solid;
            if(a>0)water_depth[k]=std::max(water_depth[k],stage[c]-bed[k]);
        }
    }
    LocalBedloadStep out;
    std::vector<Transfer>transfers;
    for(size_t i=0;i<m.faces.size();++i){
        const auto&f=m.faces[i];const double q=face_flow[i];
        if(!std::isfinite(q))throw std::invalid_argument("mobile bed: nonfinite water flux");
        const int from=q>=0?f.a:f.b,to=q>=0?f.b:f.a;
        if(q==0 || from<0 || volume[from]<=0 || wet_area[from]<=0)continue;
        const double lo=std::min(bed[f.u],bed[f.v]),hi=std::max(bed[f.u],bed[f.v]);
        if(to>=0 && (volume[to]<=0 || wet_area[to]<=0 || std::min(stage[from],stage[to])<=lo)){
            out.unjoined_water_m3s+=std::fabs(q);continue;
        }
        const double depth=stage[from]-lo;
        if(depth<=0)continue;
        const double wet_fraction=stage[from]<hi?depth/(hi-lo):1.;
        const double width=f.length*wet_fraction;
        const double area=.5*width*(depth+std::max(0.,stage[from]-hi));
        const double radius=area/(std::hypot(f.length,hi-lo)*wet_fraction);
        const double rate=gravel_bedload_capacity(width,q/area,radius,grain,manning,skin);
        if(!std::isfinite(rate))throw std::runtime_error("mobile bed: nonfinite transport capacity");
        if(rate>0){transfers.push_back({from,to,rate});demand[from]+=rate;}
    }
    out.mobile_faces=int(transfers.size());out.seconds=seconds;
    std::vector<double>change(nn),net(nc),scale(nc);
    for(int attempt=0;;++attempt){
        std::fill(change.begin(),change.end(),0.);std::fill(net.begin(),net.end(),0.);
        out.limited_sources=0;out.export_m3=0;out.moved_m3=0;
        for(size_t k=0;k<nc;++k){
            scale[k]=demand[k]>0?std::min(out.seconds,available[k]/demand[k]):0.;
            if(demand[k]>0 && scale[k]<out.seconds)++out.limited_sources;
        }
        for(const auto&f:transfers){
            const double amount=f.rate*scale[f.from];net[f.from]-=amount;out.moved_m3+=amount;
            if(f.to<0)out.export_m3+=amount;else net[f.to]+=amount;
        }
        for(size_t i:wet_triangles){
            const auto&t=m.triangles[i];const int c=t.cell;const std::array<int,3>ids{t.a,t.b,t.c};
            if(net[c]==0)continue;
            for(int j=0;j<3;++j){
                const int k=ids[j];if(m.nodes[k].boundary)continue;
                const double weight=net[c]>0?wet[i][j]/wet_area[c]:wet[i][j]*mobile[k]*solid/available[c];
                change[k]+=net[c]*weight/(solid*m.nodes[k].area);
            }
        }
        out.max_relative_change=0;
        for(size_t k=0;k<nn;++k)out.max_relative_change=std::max(out.max_relative_change,std::fabs(change[k])/std::max(grain,water_depth[k]));
        if(out.max_relative_change<=limit*(1+1e-10))break;
        if(attempt>=40)throw std::runtime_error("mobile bed: time subdivision did not control bed change");
        out.seconds*=.9*limit/out.max_relative_change;
    }
    for(size_t k=0;k<nn;++k)if(change[k]!=0.){
        auto&v=m.nodes[k];const double old=v.soil;
        v.soil=std::max(immobile[k],old+change[k]);
        const double delta=(v.soil-old)*v.area*solid;
        out.bed_loss_m3+=std::max(0.,-delta);out.bed_gain_m3+=std::max(0.,delta);
        out.max_bed_change_m=std::max(out.max_bed_change_m,std::fabs(v.soil-old));
        change[k]=v.soil-old;
    }
    out.residual_m3=out.bed_loss_m3-out.bed_gain_m3-out.export_m3;
    out.node_change_m=std::move(change);
    if(out.max_bed_change_m>0)m.hydraulic=false;
    return out;
}
}
