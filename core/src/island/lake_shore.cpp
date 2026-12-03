#include "skyisle/island/lake_shore.hpp"
#include "skyisle/island/strat.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>

namespace skyisle::island {
namespace {
constexpr double gravity=9.81, submerged_density=1.65, pi=3.14159265358979323846;
using V=std::array<double,2>;
V sub(V a,V b){return {a[0]-b[0],a[1]-b[1]};}
double dot(V a,V b){return a[0]*b[0]+a[1]*b[1];}
double cross(V a,V b){return a[0]*b[1]-a[1]*b[0];}
V point(const LocalNode& n){return {n.x,n.z};}
struct Rim {
    V a,b,mid,gradient;
    std::array<int,3> ids;
    std::array<double,3> weights;
    int low;
    double length,depth;
};
struct Basin {double level=0,area=0,volume=0;std::vector<Rim> shore;};
struct Wind {V upwind{};std::vector<std::array<double,2>> days;};
std::array<Wind,16> wind_rose(const Config& c) {
    const auto& speed=c.list("local.shore_wind_ms");
    const auto& bearing=c.list("local.shore_from_deg");
    const auto& temperature=c.list("local.shore_temp_c");
    if(speed.empty() || speed.size()!=bearing.size() || speed.size()!=temperature.size())
        throw std::invalid_argument("lake shore: missing joint formative weather");
    std::array<Wind,16> rose;
    for(size_t i=0;i<speed.size();++i) {
        if(!(speed[i]>=0 && std::isfinite(speed[i]+bearing[i]+temperature[i])))throw std::invalid_argument("lake shore: invalid wind");
        if(speed[i]==0.)continue;
        const double angle=bearing[i]*pi/180.;
        int sector=int(std::lround(std::remainder(bearing[i],360.)*(16./360.)));
        auto& w=rose[(sector+16)%16];w.days.push_back({speed[i],temperature[i]});
        w.upwind[0]+=speed[i]*std::sin(angle);w.upwind[1]-=speed[i]*std::cos(angle);
    }
    for(auto& w:rose)if(!w.days.empty()){
        const double d=std::hypot(w.upwind[0],w.upwind[1]);w.upwind={w.upwind[0]/d,w.upwind[1]/d};
        std::sort(w.days.rbegin(),w.days.rend());
    }
    return rose;
}
struct Wave {double height=0,period=0;};
Wave wave(double wind,double fetch,double depth) {
    // Finite-depth, fetch-limited SMB equations. The two depth limits are
    // for the fetch path; shoaling at the bank uses its own observed depth.
    const double u=.71*std::pow(wind,1.23),length=u*u/gravity;
    const double dh=std::tanh(.53*std::pow(depth/length,.75));
    const double dt=std::tanh(.833*std::pow(depth/length,.375));
    return {.283*length*dh*std::tanh(.0125*std::pow(fetch/length,.42)/dh),
            2.4*pi*u/gravity*dt*std::tanh(.077*std::pow(fetch/length,.25)/dt)};
}
double shields(Wave w,double depth,double grain) {
    const double omega=2*pi/w.period,kh0=omega*omega*depth/gravity;
    double kh=std::max(kh0,std::sqrt(kh0));
    for(int i=0;i<5;++i){const double t=std::tanh(kh);kh-=(kh*t-kh0)/(t+kh*(1.-t*t));}
    const double velocity=omega*std::min(w.height,.78*depth)*std::exp(-kh)/(-std::expm1(-2*kh));
    if(!(velocity>0.))return 0.;
    const double excursion=velocity/omega,roughness=2.5*grain;
    const double fw=excursion<=1.57*roughness ? .3 : std::exp(5.213*std::pow(roughness/excursion,.194)-5.977);
    return .5*fw*velocity*velocity/(submerged_density*gravity*grain);
}
double net_gravel(double peak,double slope,double friction,double grain) {
    // Same plane-bed gravel capacity and threshold as gravel_bedload_capacity.
    // The component of submerged grain weight along the slope assists the
    // offshore half-cycle and opposes the onshore half-cycle.
    const double cosine=1./std::hypot(1.,slope),ratio=std::min(1.,slope/friction);
    const double down=.0495*cosine*(1.-ratio),up=.0495*cosine*(1.+ratio);
    if(peak<=down)return 0.;
    double total=0.;
    for(int i=0;i<8;++i) {
        const double s=std::sin((i+.5)*pi/16),theta=peak*s*s;
        total+=std::pow(std::max(0.,theta-down),1.5)-std::pow(std::max(0.,theta-up),1.5);
    }
    return 3.97*std::sqrt(submerged_density*gravity*grain*grain*grain)*total/16.;
}
std::vector<Basin> survey(const LocalMesh& m,const std::vector<double>& z,const std::vector<double>& sill) {
    std::vector<int> owner(z.size(),-1),stack;std::vector<Basin> pools;
    for(size_t i=0;i<z.size();++i) {
        if(owner[i]>=0 || sill[i]<=z[i])continue;
        const int id=int(pools.size());pools.emplace_back();pools.back().level=sill[i];owner[i]=id;stack.push_back(int(i));
        while(!stack.empty()) {
            const int k=stack.back();stack.pop_back();
            for(int e=m.offsets[k];e<m.offsets[k+1];++e){int j=m.adjacent[e];
                if(owner[j]<0 && sill[j]==sill[i] && z[j]<sill[i]){owner[j]=id;stack.push_back(j);}
            }
        }
    }
    for(const auto& t:m.triangles) {
        std::array<int,3> id{t.a,t.b,t.c};std::array<double,3> h{z[t.a],z[t.b],z[t.c]};
        const int lo=int(std::min_element(h.begin(),h.end())-h.begin()),body=owner[id[lo]];
        if(body<0)continue;
        auto& p=pools[body];const auto parts=local_wet_vertex_areas(t,h,p.level);
        double wet=0.,volume=0.;
        for(int j=0;j<3;++j){wet+=parts[j];volume+=parts[j]*(p.level-h[j]);}
        p.area+=wet;p.volume+=volume;
        if(!(wet>0.) || *std::max_element(h.begin(),h.end())<p.level)continue;
        Rim rim{};rim.ids=id;rim.low=id[lo];rim.depth=volume/wet;
        int n=0;
        for(int j=0;j<3;++j){int k=(j+1)%3;
            if((h[j]<p.level)==(h[k]<p.level))continue;
            const double f=(p.level-h[j])/(h[k]-h[j]);V a=point(m.nodes[id[j]]),d=sub(point(m.nodes[id[k]]),a);
            (n++==0 ? rim.a:rim.b)={a[0]+f*d[0],a[1]+f*d[1]};
            rim.weights[j]+=.5*(1-f);rim.weights[k]+=.5*f;
        }
        V edge=sub(rim.b,rim.a);rim.length=std::hypot(edge[0],edge[1]);
        if(n!=2 || rim.length<=1e-8 || !(rim.depth>0))continue;
        rim.mid={(rim.a[0]+rim.b[0])*.5,(rim.a[1]+rim.b[1])*.5};
        V a=point(m.nodes[id[0]]),b=sub(point(m.nodes[id[1]]),a),c=sub(point(m.nodes[id[2]]),a);
        const double det=cross(b,c);
        rim.gradient={((h[1]-h[0])*c[1]-(h[2]-h[0])*b[1])/det,(b[0]*(h[2]-h[0])-c[0]*(h[1]-h[0]))/det};
        p.shore.push_back(rim);
    }
    return pools;
}
}

void rework_lake_shores(LocalMesh& m,const Config& c,double years,LocalSolidLedger& ledger) {
    if(ledger.direct_alluvium_m.size()!=m.nodes.size() || m.hydraulic || !(years>0.))
        throw std::invalid_argument("lake shore: expected a formed solid mesh with deposited stock");
    const auto rose=wind_rose(c);const auto& grain_mm=c.list("hydro.reach_lith_grain_mm");
    const double seconds=years*c.get("local.seconds_per_year")/c.list("local.shore_wind_ms").size();
    const double friction=std::tan(c.get("surface.slide_friction_deg")*pi/180.);
    if(!(friction>0.) || grain_mm.size()!=LI_COUNT-1)throw std::invalid_argument("lake shore: invalid grain material");
    const size_t n=m.nodes.size();std::vector<double> z(n),grain(n);
    for(size_t i=0;i<n;++i) {
        auto& v=m.nodes[i];z[i]=v.rock+v.soil;
        grain[i]=.001*grain_mm.at(lith_at(v.rock,v.top,v.floor,m.strat)-1);
        if(!(grain[i]>0.))throw std::invalid_argument("lake shore: invalid sediment diameter");
    }
    const auto sill=local_escape_levels(m,z);const auto pools=survey(m,z,sill);
    struct Transfer {int donor,receiver;double solid;};
    std::vector<Transfer> links;
    std::vector<double> wanted(n),incoming(n),supply(n,INFINITY),room(n,INFINITY),wave_limit(n);
    const double solid=1.-m.porosity;
    for(const auto& pool:pools) {
        if(pool.shore.empty() || !(pool.area>0 && pool.volume>0))continue;
        const double avg_depth=pool.volume/pool.area;
        const double lapse=(c.get("local.shore_reference_m")-pool.level)*c.get("local.shore_lapse_c_km")*.001;
        struct Impulse {Wave wave;double slope,width_time,initial_rate;};
        std::vector<std::array<std::vector<Impulse>,3>> driven(pool.shore.size());
        for(const auto& wind:rose) {
            if(wind.days.empty())continue;
            const V dir=wind.upwind,across{-dir[1],dir[0]};
            std::map<int,std::vector<int>> strips;
            auto bin=[&](double y){return int(std::floor(y/m.source_res));};
            for(int j=0;j<int(pool.shore.size());++j){const auto& e=pool.shore[j];
                const double a=dot(e.a,across),b=dot(e.b,across);
                for(int y=bin(std::min(a,b));y<=bin(std::max(a,b));++y)strips[y].push_back(j);
            }
            for(int i=0;i<int(pool.shore.size());++i){
                const auto& e=pool.shore[i];const double slope=-dot(e.gradient,dir);
                if(!(slope>0. && slope<friction))continue;
                const double y=dot(e.mid,across);double fetch=INFINITY;
                for(int j:strips[bin(y)])if(j!=i){
                    const auto& wall=pool.shore[j];const double a=dot(wall.a,across),b=dot(wall.b,across);
                    if((a<=y)==(b<=y))continue;
                    const double f=(y-a)/(b-a);
                    const double t=dot(sub(wall.a,e.mid),dir)+f*dot(sub(wall.b,wall.a),dir);
                    if(t>1e-7)fetch=std::min(fetch,t);
                }
                if(!std::isfinite(fetch))continue;
                ledger.lake_max_fetch_m=std::max(ledger.lake_max_fetch_m,fetch);
                const double width=e.length*slope/std::hypot(e.gradient[0],e.gradient[1]);
                for(int j=0;j<3;++j) {
                    const int k=e.ids[j];
                    if(k==e.low || m.nodes[k].boundary || e.weights[j]<=0. || ledger.direct_alluvium_m[k]<=0.)continue;
                    const double depth=std::max(e.depth,pool.level-z[k]);
                    for(const auto& day:wind.days){
                        if(day[1]+lapse<=0.)continue;
                        const auto w=wave(day[0],fetch,avg_depth);
                        if(z[k]>pool.level+.5*std::min(w.height,.78*e.depth))break;
                        const double theta=shields(w,depth,grain[k]);
                        ledger.lake_max_shields=std::max(ledger.lake_max_shields,theta);
                        const double rate=net_gravel(theta,slope,friction,grain[k]);
                        if(rate==0.)break; // remaining open-water winds in this sector are weaker
                        driven[i][j].push_back({w,slope,width*e.weights[j]*seconds,rate});
                    }
                }
            }
        }
        for(size_t i=0;i<pool.shore.size();++i)for(int j=0;j<3;++j) {
            const auto& e=pool.shore[i];int a=e.ids[j],b=e.low;
            const auto& impulses=driven[i][j];
            if(impulses.empty() || z[a]<=z[b] || m.nodes[b].boundary)continue;
            const double aa=m.nodes[a].area,ab=m.nodes[b].area;
            const double equal=z[b]+(z[a]-z[b])*aa/(aa+ab);
            const double balance=solid*aa*(z[a]-equal);
            const double available=std::min(solid*aa*ledger.direct_alluvium_m[a],balance);
            const double space=solid*ab*(std::min(pool.level,equal)-z[b]);
            double lo=0.,hi=std::min(available,space);
            if(!(hi>0.))continue;
            // Backward step for finite work on a deepening toe and flattening bed.
            // Counting the end-of-step rate avoids spending the initial shallow-water
            // stress on stock that will become immobile during this interval.
            auto supports=[&](double volume){
                const double depth=std::max(e.depth,pool.level-z[a]+volume/(solid*aa));
                const double grade=std::max(0.,1.-volume/balance);
                double work=0.;
                for(const auto& pulse:impulses){
                    const double rate=net_gravel(shields(pulse.wave,depth,grain[a]),pulse.slope*grade,friction,grain[a]);
                    work+=std::min(rate,pulse.initial_rate)*pulse.width_time;
                    if(work>=volume)return true;
                }
                return false;
            };
            if(supports(hi))lo=hi;
            else for(int step=0;step<32;++step){
                const double mid=.5*(lo+hi);
                if(supports(mid))lo=mid;else hi=mid;
            }
            if(lo<=0.)continue;
            supply[a]=std::min(supply[a],available);room[b]=std::min(room[b],space);
            wave_limit[a]=std::max(wave_limit[a],lo);
            links.push_back({a,b,lo});wanted[a]+=lo;incoming[b]+=lo;
        }
    }
    std::vector<double> removed(n),placed(n);
    for(const auto& e:links){
        const double available=std::min(supply[e.donor],wave_limit[e.donor]);
        const double mass=e.solid*std::clamp(std::min(available/wanted[e.donor],room[e.receiver]/incoming[e.receiver]),0.,1.);
        if(mass<=0.)continue;
        removed[e.donor]+=mass;placed[e.receiver]+=mass;++ledger.lake_banks.contacts;
    }
    for(size_t i=0;i<n;++i)if(removed[i]>0. || placed[i]>0.) {
        auto& v=m.nodes[i];const double area=solid*v.area,cut=removed[i]/area;
        if(cut>v.soil+1e-10 || cut>ledger.direct_alluvium_m[i]+1e-10)throw std::runtime_error("lake shore: exhausted donor");
        ledger.remove_alluvium(int(i),cut,area);v.soil=std::max(0.,v.soil-cut)+placed[i]/area;
        ledger.lake_banks.observe_cut(v,cut);
        ledger.lake_banks.loose_m3+=removed[i];ledger.lake_banks.settled_m3+=placed[i];
    }
}
} // namespace skyisle::island
