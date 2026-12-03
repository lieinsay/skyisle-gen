#include "skyisle/island/lateral_erosion.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace skyisle::island {
namespace {
struct Point {double x,y,h;};
Point point(const LocalNode& v,double h){return {v.x,v.z,h};}
double det(double ax,double ay,double bx,double by){return ax*by-ay*bx;}
bool survey(const LocalMesh& m,const std::vector<int>& next,const std::vector<double>& height,
            int start,double length,Point& out) {
    int i=start;double used=0.;
    while(next[i]>=0){
        const int j=next[i];const auto& a=m.nodes[i];const auto& b=m.nodes[j];
        const double dx=b.x-a.x,dy=b.z-a.z,ds=std::hypot(dx,dy);
        if(used+ds>=length){
            const double f=(length-used)/ds;out={a.x+f*dx,a.z+f*dy,height[i]+f*(height[j]-height[i])};return true;
        }
        used+=ds;i=j;
    }
    return false;
}
double layer_floor(const LocalNode& v,const StratRec& s,double rock) {
    if(!s.on)return v.floor;
    const double d=(v.top-rock)/s.scale,period=s.bed_lime+s.bed_marl;
    double next=0.;
    if(d<s.t_cap)next=s.t_cap;
    else if(d<s.t_sed && period>0){
        double phase=std::fmod(d-s.t_cap+s.bed_phase,period);
        if(phase<0)phase+=period;
        next=std::min(s.t_sed,d+(phase<s.bed_lime?s.bed_lime:period)-phase);
    }else if(d<s.t_sed+s.t_gab)next=s.t_sed+s.t_gab;
    else return v.floor;
    return std::max(v.floor,std::nextafter(v.top-next*s.scale,-INFINITY));
}
}
LateralErosion::LateralErosion(const LocalMesh& m,const Config& c):
    mesh(m),incident(m.nodes.size()),support(c.get("local.lateral_support_m",m.source_res)),
    ratio(c.get("local.lateral_ratio",1.)),minimum_area(c.get("hydro.stream_min_km2")*1e6),
    seconds_per_year(c.get("local.seconds_per_year",336.*86400.)),depth_moment(1.),mode(c.geti("local.lateral_mode")){
    if(!(support>0 && ratio>=0 && minimum_area>0 && seconds_per_year>0) ||
       !std::isfinite(support+ratio+minimum_area+seconds_per_year) || (mode!=1 && mode!=2) ||
       std::fabs(c.get("surface.spl_m")-.5)>1e-9)
        throw std::invalid_argument("lateral erosion: incompatible stream power or material");
    for(size_t i=0;i<m.triangles.size();++i){const auto& t=m.triangles[i];for(int k:{t.a,t.b,t.c})incident[k].push_back(int(i));}
    // The shore sample measures the flow-weighted bank contact. Previously
    // released formation profiles use the representative mean discharge.
    if(c.get("watershed.river_banks",0)!=0 && c.has_list("local.forming_flow_factors")){
        const auto factors=c.list("local.forming_flow_factors"),weights=c.list("local.forming_flow_weights");
        if(factors.empty() || weights.size()!=factors.size())throw std::invalid_argument("lateral erosion: flow classes missing");
        double mean=0.,moment=0.;for(size_t k=0;k<factors.size();++k){mean+=weights[k]*factors[k];moment+=weights[k]*std::pow(factors[k],1.35);}
        if(mean>0)depth_moment=moment/std::pow(mean,1.35);
    }
}
LateralSupply LateralErosion::detach(const LocalRoute&r,const std::vector<double>&Q,
    const std::vector<uint8_t>& wet,const std::vector<uint8_t>& losing,const std::array<double,LI_COUNT>& kr,
    const std::array<double,LI_COUNT>& fines,const std::vector<uint8_t>& lith,double runoff,double dt,
        std::vector<double>& rock,std::vector<double>& soil,std::vector<double>& z,bool record_fines,bool survey_inner_banks) const {
    const auto& m=mesh;const size_t n=m.nodes.size();const double solid=1-m.porosity;
    std::vector<int> donor(n,-1);std::vector<double> incoming(n);
    for(size_t k=0;k<n;++k)r.receivers(int(k),[&](int j,double fraction){
        if(fraction*Q[k]>incoming[j]){incoming[j]=fraction*Q[k];donor[j]=int(k);}
    });
    struct Contact {int bank,channel;double bulk;};
    LateralSupply result;
    std::vector<Contact> contact;std::vector<double> demand(n),toe(n,-INFINITY);
    for(size_t k=0;k<n;++k){
        if(m.nodes[k].boundary || wet[k] || losing[k] || Q[k]<minimum_area*runoff || r.receiver[k]<0 || donor[k]<0)continue;
        Point up{},down{};if(!survey(m,donor,z,int(k),support,up) || !survey(m,r.receiver,z,int(k),support,down))continue;
        const double slope=(up.h-down.h)/(2*support);if(slope<=0)continue;
        const auto ch=point(m.nodes[k],z[k]);const double ax=ch.x-up.x,ay=ch.y-up.y,bx=down.x-ch.x,by=down.y-ch.y;
        const double center=std::hypot(ax+bx,ay+by),product=std::hypot(ax,ay)*std::hypot(bx,by)*center;
        if(product<=0)continue;
        const double curvature=2*det(ax,ay,bx,by)/product;if(std::abs(curvature)<1e-12)continue;
        const double dx=std::copysign(1.,curvature)*(ay+by)/center,dy=-std::copysign(1.,curvature)*(ax+bx)/center;
        const double depth=.4*std::pow(Q[k]/seconds_per_year,.35)*depth_moment;
        const double contact_length=.5*(r.length[k]+r.length[donor[k]]);
        auto section=[&](double nx,double ny,auto visit) {
          for(int ti:incident[k]){
            const auto& t=m.triangles[ti];const int u=t.a==int(k)?t.b:t.a,v=t.c==int(k)?t.b:t.c;
            const auto& a=m.nodes[u];const auto& b=m.nodes[v];const double ex=b.x-a.x,ey=b.z-a.z,den=det(nx,ny,ex,ey);
            if(std::abs(den)<1e-14)continue;
            const double x=a.x-ch.x,y=a.z-ch.y,travel=det(x,y,ex,ey)/den,w=det(x,y,nx,ny)/den;
            if(travel<=0 || w < -1e-9 || w>1.+1e-9)continue;
            for(auto [j,weight]:{std::pair<int,double>{u,1.-std::clamp(w,0.,1.)},{v,std::clamp(w,0.,1.)}}){
                if(weight>0 && !m.nodes[j].boundary && Q[j]<Q[k])visit(j,weight);
            }
            break;
          }
        };
        section(dx,dy,[&](int j,double weight){
                if(z[j]<=ch.h || kr[lith[j]]<=0)return;
                const double bank=z[j]-ch.h;
                // Langston & Tucker (2018), eq. 13b. The weak-bank
                // undercutting endmember can release the overlying column;
                // resistant material requires work against the whole block.
                const bool slump=mode==2 && (lith[j]==LI_MARL || lith[j]==LI_SERP);
                const double height=slump?bank:std::min(bank,depth);
                const double bulk=weight*ratio*kr[lith[j]]*(Q[k]/runoff)*slope*std::abs(curvature)*dt*contact_length*height;
                if(bulk>0){demand[j]+=bulk;toe[j]=std::max(toe[j],ch.h);contact.push_back({j,int(k),bulk});}
        });
        if(survey_inner_banks && depth>0.)section(-dx,-dy,[&](int j,double weight){
            const double submerged=ch.h+depth-z[j];
            if (!wet[j] && z[j]>=ch.h && submerged>0.)
                result.inner_banks.push_back({int(k),j,weight*std::min(1.,submerged/depth),ch.h+depth});
        });
    }
    result.feed.assign(n,0.);
    std::vector<double> coarse(n),fine(record_fines?n:0);if(record_fines)result.fine_feed.resize(n);
    for(size_t j=0;j<n;++j)if(demand[j]>0){
        const double a=m.nodes[j].area,cut=std::min(demand[j]/a,std::max(0.,z[j]-toe[j]));
        const double ds=std::min(cut,soil[j]),dr=std::min(cut-ds,std::max(0.,rock[j]-layer_floor(m.nodes[j],m.strat,rock[j])));
        const double old_rock=rock[j],old_soil=soil[j];rock[j]=std::max(m.nodes[j].floor,rock[j]-dr);soil[j]=std::max(0.,soil[j]-ds);z[j]=rock[j]+soil[j];
        const double rock_volume=(old_rock-rock[j])*a,soil_volume=(old_soil-soil[j])*a*solid;
        result.rock_m3+=rock_volume;result.loose_m3+=soil_volume;result.fines_m3+=fines[lith[j]]*rock_volume;
        coarse[j]=soil_volume+(1.-fines[lith[j]])*rock_volume;
        if(record_fines)fine[j]=fines[lith[j]]*rock_volume;
    }
    for(const auto& c:contact){const double part=c.bulk/demand[c.bank];
        result.feed[c.channel]+=coarse[c.bank]*part/dt;
        if(record_fines)result.fine_feed[c.channel]+=fine[c.bank]*part/dt;}
    result.contacts=int(contact.size());return result;
}
}
