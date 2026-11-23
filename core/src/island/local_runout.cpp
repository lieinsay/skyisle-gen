#include "skyisle/island/local_runout.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace skyisle::island {
namespace {
double elevation(const LocalNode&n){return n.rock+n.soil;}
double distance(const LocalNode&a,const LocalNode&b){return std::hypot(a.x-b.x,a.z-b.z);}
}

LocalRunout::LocalRunout(const LocalMesh&m,const Config&c,uint64_t source_seed):
    visited(m.nodes.size()),seed(source_seed),group(c.geti("local.source_group")),
    angle(c.get("surface.slide_friction_deg")*PI/180),friction(std::tan(angle)),
    critical(4*c.get("surface.slide_cohesion_kpa")*1000/(c.get("surface.rho_rock")*9.81)),
    recurrence(c.get("surface.slide_return_yr")),max_area(c.get("surface.slide_max_km2")*1e6),
    solid(1-c.get("surface.porosity")),record(c.get("local.record_runout",0)!=0){
    if(!(critical>0 && recurrence>=0 && max_area>0 && solid>0 && angle>0 && angle<PI/2))
        throw std::invalid_argument("local runout: invalid slope materials or recurrence");
    double xmin=INFINITY,zmin=INFINITY,xmax=-INFINITY,zmax=-INFINITY;
    for(const auto&v:m.nodes){xmin=std::min(xmin,v.x);xmax=std::max(xmax,v.x);zmin=std::min(zmin,v.z);zmax=std::max(zmax,v.z);}
    const int w=int(std::lround((xmax-xmin)/m.source_res))+1,h=int(std::lround((zmax-zmin)/m.source_res))+1;
    std::vector<int> lattice(size_t(w)*h,-1),indices;
    for(size_t k=0;k<m.nodes.size();++k){
        const auto&v=m.nodes[k];const double x=(v.x-xmin)/m.source_res,z=(v.z-zmin)/m.source_res;
        const int i=int(std::lround(x)),j=int(std::lround(z));
        if(std::fabs(x-i)>1e-7 || std::fabs(z-j)>1e-7 || v.boundary)continue;
        lattice[j*w+i]=int(sites.size());Site s;s.node=int(k);s.next.fill(-1);
        sites.push_back(s);indices.push_back(j*w+i);
    }
    const std::array<int,8> dx{1,1,0,-1,-1,-1,0,1},dz{0,1,1,1,0,-1,-1,-1};
    for(size_t k=0;k<sites.size();++k){
        const int i=indices[k]%w,j=indices[k]/w;
        for(int d=0;d<8;++d){const int x=i+dx[d],z=j+dz[d];if(x>=0 && x<w && z>=0 && z<h)sites[k].next[d]=lattice[z*w+x];}
    }
}

LocalRunout::Slope LocalRunout::slope(const LocalMesh&m,int site)const{
    const auto&toe=m.nodes[sites[site].node];Slope best;
    const double horizon=std::sqrt(max_area);
    for(int d=0;d<8;++d){
        int p=sites[site].next[d];double previous=elevation(toe);
        while(p>=0){
            const auto&v=m.nodes[sites[p].node];const double z=elevation(v),dx=distance(toe,v),height=z-elevation(toe);
            if(z<=previous || dx>horizon || height<=dx*friction)break;
            const double beta=std::atan2(height,dx);
            const double ratio=height*(1-std::cos(beta-angle))/(critical*std::sin(beta)*std::cos(angle));
            if(ratio>best.ratio)best={sites[p].node,ratio,dx,beta};
            previous=z;p=sites[p].next[d];
        }
    }
    return best;
}

double LocalRunout::next_hazard(Site&s,const LocalMesh&m){
    const std::string key="rock-slope:"+std::to_string(group)+":"+std::to_string(m.island)+":"+
        std::to_string(m.nodes[s.node].source_cell)+":"+std::to_string(s.draw++);
    auto random=entity_rng(seed,ISLAND_STREAM,key);
    return -std::log(std::max(random.random(),std::numeric_limits<double>::min()));
}

void LocalRunout::advance(LocalMesh&m,double time,double dt,LocalSolidLedger&ledger){
    if(recurrence==0)return;
    std::vector<std::pair<double,int>> triggers;
    for(size_t k=0;k<sites.size();++k){
        auto&s=sites[k];const auto geometry=slope(m,int(k));
        if(geometry.ratio<=1)continue;
        if(s.hazard<0)s.hazard=next_hazard(s,m);
        const double rate=geometry.ratio/recurrence;
        double exposure=dt*rate;
        while(s.hazard<=exposure){
            exposure-=s.hazard;
            triggers.emplace_back(time+dt-exposure/rate,int(k));
            s.hazard=next_hazard(s,m);
        }
        s.hazard-=exposure;
    }
    std::sort(triggers.begin(),triggers.end());
    for(auto[year,k]:triggers){
        const auto checked=slope(m,k);
        if(checked.ratio>1)fail(m,sites[k].node,checked,year,ledger);
    }
}

void LocalRunout::fail(LocalMesh&m,int toe_id,const Slope&s,double year,LocalSolidLedger&ledger){
    const auto&toe=m.nodes[toe_id];const auto&crest=m.nodes[s.crest];
    const double origin_z=elevation(toe),slip=std::tan(.5*(angle+s.beta));
    const double ux=(toe.x-crest.x)/s.distance,uz=(toe.z-crest.z)/s.distance;
    struct Cut {int id;double soil,rock;};
    std::vector<Cut> scar;std::vector<int> visit{s.crest};++stamp;visited[s.crest]=stamp;
    double footprint=0,wanted=0,source_top=-INFINITY;int top_node=s.crest;
    while(!visit.empty()){
        const int k=visit.back();visit.pop_back();const auto&v=m.nodes[k];
        if(v.boundary || (v.x-toe.x)*ux+(v.z-toe.z)*uz>=0)continue;
        const double cut=elevation(v)-origin_z-slip*distance(v,toe);
        if(cut<=0 || footprint+v.area>max_area)continue;
        const double soil=std::min(v.soil,cut),rock=std::min(std::max(0.,v.rock-v.floor),cut-soil);
        if(soil+rock<=0)continue;
        scar.push_back({k,soil,rock});footprint+=v.area;wanted+=(soil*solid+rock)*v.area;
        if(elevation(v)>source_top){source_top=elevation(v);top_node=k;}
        for(int p=m.offsets[k];p<m.offsets[k+1];++p){const int j=m.adjacent[p];if(visited[j]!=stamp){visited[j]=stamp;visit.push_back(j);}}
    }
    if(scar.empty())return;
    // Dry friction sets the available energy head. Travel starts in the
    // measured downslope direction; it can cross a valley and climb its far
    // wall only while the original gravitational head pays the friction loss.
    int end=toe_id;
    double travelled=distance(m.nodes[top_node],toe);
    std::vector<std::pair<int,double>> track{{end,travelled}};
    while(!m.nodes[end].boundary){
        int best=-1;double alignment=0;
        const auto&v=m.nodes[end];
        for(int p=m.offsets[end];p<m.offsets[end+1];++p){
            const int j=m.adjacent[p];const auto&next=m.nodes[j];const double length=distance(next,v);
            const double towards=((next.x-v.x)*ux+(next.z-v.z)*uz)/length;
            if(towards>alignment && elevation(next)<source_top-friction*(travelled+length)){best=j;alignment=towards;}
        }
        if(best<0)break;
        travelled+=distance(m.nodes[end],m.nodes[best]);end=best;track.emplace_back(end,travelled);
    }
    struct Foot {int id;double base,top;};
    std::vector<Foot> deposit;double room=0,low=INFINITY,high=-INFINITY;
    const bool outside=m.nodes[end].boundary;
    if(!outside){
        const auto&last=m.nodes[end];const double radius=std::sqrt(footprint/PI);
        ++stamp;visit={end};visited[end]=stamp;
        while(!visit.empty()){
            const int k=visit.back();visit.pop_back();const auto&v=m.nodes[k];
            const double base=elevation(v),along=(v.x-toe.x)*ux+(v.z-toe.z)*uz;
            if(v.boundary || along<0 || distance(v,last)>radius)continue;
            double top=-INFINITY;
            for(auto it=track.rbegin();it!=track.rend();++it){
                if(travelled-it->second>2*radius)break;
                top=std::max(top,source_top-friction*(it->second+distance(v,m.nodes[it->first])));
            }
            if(top<=base)continue;
            deposit.push_back({k,base,top});room+=(top-base)*v.area*solid;
            low=std::min(low,base);high=std::max(high,top);
            for(int p=m.offsets[k];p<m.offsets[k+1];++p){const int j=m.adjacent[p];if(visited[j]!=stamp){visited[j]=stamp;visit.push_back(j);}}
        }
    }
    const double fraction=outside?1.:std::min(1.,room/wanted);
    if(fraction<=0)return;
    LocalSlideRecord e;e.year=year;e.toe_x=toe.x;e.toe_z=toe.z;e.deposit_x=m.nodes[end].x;e.deposit_z=m.nodes[end].z;
    e.distance_m=distance(toe,m.nodes[end]);e.scar_m2=footprint;
    for(const auto&cut:scar){
        auto&v=m.nodes[cut.id];const double before=v.rock,soil=v.soil;
        v.rock=std::max(v.floor,before-fraction*cut.rock);v.soil=std::max(0.,soil-fraction*cut.soil);
        ledger.remove_alluvium(cut.id,soil-v.soil,solid*v.area);
        e.rock_m3+=(before-v.rock)*v.area;e.loose_solid_m3+=(soil-v.soil)*v.area*solid;
    }
    const double moved=e.rock_m3+e.loose_solid_m3;
    if(outside){ledger.bed_out+=moved;e.export_m3=moved;++exported_events;}
    else{
        for(int i=0;i<53;++i){
            const double z=.5*(low+high);double volume=0;
            for(const auto&f:deposit)volume+=std::max(0.,std::min(z,f.top)-f.base)*m.nodes[f.id].area*solid;
            if(volume<moved)low=z;else high=z;
        }
        for(const auto&f:deposit){
            auto&v=m.nodes[f.id];const double old=v.soil;
            v.soil+=std::max(0.,std::min(high,f.top)-f.base);
            e.deposit_m3+=(v.soil-old)*v.area*solid;
        }
        ++deposited_events;
    }
    ledger.failed+=e.rock_m3;++ledger.bank_events;
    max_travel_m=std::max(max_travel_m,e.distance_m);
    max_mass_error_m3=std::max(max_mass_error_m3,std::fabs(moved-e.deposit_m3-e.export_m3));
    if(record)events.push_back(e);
}
}
