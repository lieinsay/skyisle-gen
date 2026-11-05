#include "skyisle/island/local_watershed.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
#include <numeric>
#include <queue>
#include <map>
#include <iostream>
#include <stdexcept>
namespace skyisle::island {
namespace {
struct VolumeCurve {
    std::vector<double> z,V,A,B,C;
    double total_area=0;
    struct Tri {double a,b,c,area;};
    explicit VolumeCurve(std::vector<Tri> triangles) {
        for(auto&t:triangles){std::array<double,3> h{t.a,t.b,t.c};std::sort(h.begin(),h.end());t.a=h[0];t.b=h[1];t.c=h[2];z.insert(z.end(),h.begin(),h.end());total_area+=t.area;}
        std::sort(z.begin(),z.end());z.erase(std::unique(z.begin(),z.end()),z.end());
        auto measure=[](const Tri&t,double h) {
            const double a=t.a,b=t.b,c=t.c,s=t.area;
            if(h>=c)return std::array<double,4>{s,s*(h-(a+b+c)/3),0,0};
            if(h<=a)return std::array<double,4>{0,0,0,0};
            if(h<b){const double d=h-a,k=s/((b-a)*(c-a));return std::array<double,4>{k*d*d,k*d*d*d/3,2*k*d,2*k};}
            const double u=(h-a)/(c-a),v=(h-b)/(c-b),k=s/((c-a)*(c-b));
            return std::array<double,4>{s*(v+u*(1-v)),s*(v*(2*h-a-b)+u*(1-v)*(h-a))/3,2*k*(c-h),-2*k};
        };
        for(size_t j=0;j<z.size();++j) {
            const double middle=j+1<z.size()?(z[j]+z[j+1])*.5:z[j]+1;double area=0,volume=0,b=0,c=0;
            for(const auto&t:triangles){const auto at=measure(t,z[j]),mid=measure(t,middle);area+=at[0];volume+=at[1];b+=mid[2]-mid[3]*(middle-z[j]);c+=mid[3]*.5;}
            A.push_back(area);V.push_back(volume);B.push_back(b);C.push_back(c);
        }
    }
    std::array<double,3> at(double h)const {
        if(h<=z.front())return {0,0,0};const size_t j=std::upper_bound(z.begin(),z.end(),h)-z.begin()-1;const double d=h-z[j];
        return {std::max(0.0,V[j]+A[j]*d+.5*B[j]*d*d+C[j]*d*d*d/3),std::clamp(A[j]+B[j]*d+C[j]*d*d,0.0,total_area),std::max(0.0,B[j]+2*C[j]*d)};
    }
    double level(double volume)const {
        if(volume<=0)return z.front();if(volume>=V.back())return z.back()+(volume-V.back())/total_area;
        const size_t j=std::upper_bound(V.begin(),V.end(),volume)-V.begin()-1;double lo=z[j],hi=z[j+1],h=(lo+hi)*.5;
        double best=h,error=INFINITY;
        for(int k=0;k<60;++k){const auto f=at(h);const double residual=std::fabs(f[0]-volume);if(residual<error){error=residual;best=h;}if(residual<=1e-13*std::max(1.0,volume)+4*f[1]*(std::nextafter(h,INFINITY)-h))return h;if(f[0]>volume)hi=h;else lo=h;const double next=f[1]>0?h+(volume-f[0])/f[1]:(lo+hi)*.5;if(next==h)return best;h=next>lo && next<hi?next:(lo+hi)*.5;}
        return best;
    }
};
struct EdgeCurve {
    double lo,hi,length,perimeter,distance,n;
    std::pair<double,double> conveyance(double h)const {
        if(h<=lo)return {0,0};double area,wet;
        if(h<hi){const double d=h-lo;area=.5*length*d*d/(hi-lo);wet=perimeter*d/(hi-lo);}
        else {area=length*(h-(lo+hi)*.5);wet=perimeter;}
        const double K=area*std::cbrt((area/wet)*(area/wet))/n;
        return {K,(h<hi?8.0/3:5.0/3)*K/(h<hi?h-lo:h-(lo+hi)*.5)};
    }
    std::pair<double,double> outlet(double h)const {
        const double a=std::max(0.0,h-lo),b=std::max(0.0,h-hi),co=std::sqrt(9.81)*std::pow(2.0/3,1.5);
        if(a==0)return {0,0};
        if(hi-lo<1e-9)return {co*length*a*std::sqrt(a),1.5*co*length*std::sqrt(a)};
        return {co*2*length*(a*a*std::sqrt(a)-b*b*std::sqrt(b))/(5*(hi-lo)),co*length*(a*std::sqrt(a)-b*std::sqrt(b))/(hi-lo)};
    }
    std::array<double,3> flux(double a,double b,bool one_way=false)const {
        if(one_way && a<b)return {0,0,0};
        if(a==b){const double derivative=one_way?0:conveyance(a).first/std::sqrt(distance*1e-5);return {0,derivative,-derivative};}
        const bool forward=a>b;const double up=forward?a:b,down=std::max(lo,forward?b:a),drop=up-down;
        if(drop<=0)return {0,0,0};const auto[K,dK]=conveyance(up);
        // Micrometre-scale smoothing regularizes zero-gradient lake faces;
        // it changes no terrain or storage geometry and has no depth target.
        constexpr double regularization=1e-5;
        const double gradient=std::hypot(drop,regularization),root=std::sqrt(distance*gradient);
        double speed=drop/root,derivative=(1-.5*(drop/gradient)*(drop/gradient))/root;
        // A blocked one-way entrance has zero tangent on its dry side.
        // Match that tangent continuously within the same micrometre head
        // regularization, avoiding a fictitious negative pipe flux in Newton.
        if(one_way){const double gate=drop/gradient;derivative=derivative*gate+speed*regularization*regularization/(gradient*gradient*gradient);speed*=gate;}
        const double qu=dK*speed+K*derivative,qd=(forward?b:a)>lo?-K*derivative:0;
        return forward?std::array<double,3>{K*speed,qu,qd}:std::array<double,3>{-K*speed,-qd,-qu};
    }
};
struct FlowEdge {int a,b,face;bool one_way=false;double invert=-1e100;};
std::array<double,3> edge_flux(const FlowEdge&e,const EdgeCurve&g,double a,double b) {
    if(e.b<0 && e.invert<-1e90){const auto q=g.outlet(a);return {q.first,q.second,0};}
    auto q=g.flux(a,std::max(e.invert,b),e.one_way);if(e.b>=0 && b<e.invert)q[2]=0;return q;
}
struct ILU {
    std::vector<int> offsets,columns,diagonal;
    std::vector<double> values,fallback;
    std::vector<int> group;
    std::vector<double> coarse_diagonal,matrix_a,matrix_b;
    const std::vector<FlowEdge>*graph=nullptr;
    bool valid=true;
    ILU(size_t n,const std::vector<FlowEdge>&edges):offsets(n+1),diagonal(n) {
        // Two symbolic fill levels retain the lake-face coupling lost by
        // ILU(0), without a new hydrological parameter or dense factorization.
        std::vector<std::map<int,int>>row(n);for(size_t k=0;k<n;++k)row[k][int(k)]=0;
        for(const auto&e:edges)if(e.b>=0){row[e.a][e.b]=0;row[e.b][e.a]=0;}
        for(size_t k=0;k<n;++k){auto&v=row[k];for(auto p=v.begin();p!=v.end() && p->first<int(k);++p){const int j=p->first;for(auto q=row[j].upper_bound(j);q!=row[j].end();++q){const int level=p->second+q->second+1;if(level<=2){auto found=v.find(q->first);if(found==v.end())v[q->first]=level;else found->second=std::min(found->second,level);}}}for(const auto&p:v)columns.push_back(p.first);offsets[k+1]=int(columns.size());}
        for(size_t k=0;k<n;++k)diagonal[k]=find(int(k),int(k));values.resize(columns.size());
    }
    int find(int row,int col)const {const auto start=columns.begin()+offsets[row],end=columns.begin()+offsets[row+1];const auto p=std::lower_bound(start,end,col);return p!=end && *p==col?int(p-columns.begin()):-1;}
    void factor(const std::vector<double>&diag,const std::vector<double>&capacity,const std::vector<FlowEdge>&edges,const std::vector<double>&qa,const std::vector<double>&qb) {
        std::fill(values.begin(),values.end(),0);fallback=diag;valid=true;
        graph=&edges;matrix_a=qa;matrix_b=qb;group.resize(diag.size());std::iota(group.begin(),group.end(),0);
        auto root=[&](int k){while(group[k]!=k){group[k]=group[group[k]];k=group[k];}return k;};
        for(size_t k=0;k<edges.size();++k){const auto&e=edges[k];if(e.b>=0 && std::min(qa[k],-qb[k])>.05*std::sqrt(diag[e.a]*diag[e.b])){const int a=root(e.a),b=root(e.b);if(a!=b)group[b]=a;}}
        for(size_t k=0;k<group.size();++k)group[k]=root(int(k));
        coarse_diagonal.assign(diag.size(),0);
        for(size_t k=0;k<diag.size();++k)coarse_diagonal[group[k]]+=std::max(1e-9,capacity[k]);
        for(size_t k=0;k<edges.size();++k){const auto&e=edges[k];if(e.b<0)coarse_diagonal[group[e.a]]+=qa[k];else if(group[e.a]!=group[e.b]){coarse_diagonal[group[e.a]]+=qa[k];coarse_diagonal[group[e.b]]-=qb[k];}}
        for(size_t k=0;k<diag.size();++k)values[diagonal[k]]=diag[k];
        for(size_t k=0;k<edges.size();++k){const auto&e=edges[k];if(e.b>=0){values[find(e.a,e.b)]+=qb[k];values[find(e.b,e.a)]-=qa[k];}}
        for(size_t i=0;i<diag.size();++i){
            for(int p=offsets[i];p<diagonal[i];++p){const int j=columns[p];const double pivot=values[diagonal[j]];if(!(pivot>1e-30)){valid=false;return;}const double l=values[p]/pivot;values[p]=l;
                for(int q=diagonal[j]+1;q<offsets[j+1];++q){const int dest=find(int(i),columns[q]);if(dest>=0)values[dest]-=l*values[q];}}
            if(!(values[diagonal[i]]>1e-30)){valid=false;return;}
        }
    }
    void fine_solve(const std::vector<double>&b,std::vector<double>&x)const {
        if(!valid){for(size_t k=0;k<b.size();++k)x[k]=b[k]/fallback[k];return;}
        x=b;for(size_t k=0;k<b.size();++k)for(int p=offsets[k];p<diagonal[k];++p)x[k]-=values[p]*x[columns[p]];
        for(size_t kk=b.size();kk>0;--kk){const size_t k=kk-1;for(int p=diagonal[k]+1;p<offsets[k+1];++p)x[k]-=values[p]*x[columns[p]];x[k]/=values[diagonal[k]];}
    }
    void multiply(const std::vector<double>&x,std::vector<double>&y)const {
        y.resize(x.size());for(size_t k=0;k<x.size();++k)y[k]=fallback[k]*x[k];
        for(size_t k=0;k<graph->size();++k){const auto&e=(*graph)[k];if(e.b>=0){y[e.a]+=matrix_b[k]*x[e.b];y[e.b]-=matrix_a[k]*x[e.a];}}
    }
    void coarse(const std::vector<double>&b,std::vector<double>&x)const {
        std::vector<double>sum(b.size());for(size_t k=0;k<b.size();++k)sum[group[k]]+=b[k];
        x.resize(b.size());for(size_t k=0;k<b.size();++k)x[k]=sum[group[k]]/coarse_diagonal[group[k]];
    }
    void solve(const std::vector<double>&b,std::vector<double>&x)const {
        // The almost constant stage of a connected lake is a slow linear
        // mode. Aggregate strongly coupled faces and correct that mode by its
        // exact summed storage/boundary Jacobian before and after ILU.
        std::vector<double>r=b,y,z;coarse(r,x);multiply(x,y);
        for(size_t k=0;k<b.size();++k)r[k]=b[k]-y[k];fine_solve(r,z);
        for(size_t k=0;k<b.size();++k)x[k]+=z[k];multiply(x,y);
        for(size_t k=0;k<b.size();++k)r[k]=b[k]-y[k];coarse(r,z);
        for(size_t k=0;k<b.size();++k)x[k]+=z[k];
    }
};
double dot(const std::vector<double>&a,const std::vector<double>&b){double s=0;for(size_t k=0;k<a.size();++k)s+=a[k]*b[k];return s;}
}

LocalWaterResult local_water(const LocalMesh&m,const LocalWaterForcing&w,const Config&c,const std::vector<int>&snapshots,double initial_depth,double max_step,const std::function<void(int,double)>&progress,const std::function<void(int,const std::vector<double>&,const std::vector<double>&,const std::vector<int>&,double)>&day_frame) {
    const size_t nc=m.cells.size(),nd=w.rain_mm.size();
    if(!nc || nd!=w.temp_c.size() || w.reference_temp_c.empty() || !(w.climate_rain_mm>0 && w.day_seconds>0 && max_step>0 && initial_depth>=0) || w.seep_m_day.size()!=LI_COUNT)
        throw std::invalid_argument("local water: invalid source forcing or material scenarios");
    for(double v:w.rain_mm)if(!(v>=0) || !std::isfinite(v))throw std::invalid_argument("local water: invalid rainfall");
    for(int day:snapshots)if(day<0 || day>=int(nd))throw std::invalid_argument("local water: snapshot day outside forcing");
    const double manning=c.get("hydro.reach_manning_n"),lapse=w.lapse_c_km;
    std::vector<std::unique_ptr<VolumeCurve>> geometry(nc);
    auto curve=[&](int cell)->const VolumeCurve& {
        if(!geometry[cell]){std::vector<VolumeCurve::Tri>triangles;for(int k:m.cells[cell].triangles){const auto&t=m.triangles[k];triangles.push_back({m.nodes[t.a].rock+m.nodes[t.a].soil,m.nodes[t.b].rock+m.nodes[t.b].soil,m.nodes[t.c].rock+m.nodes[t.c].soil,t.area});}geometry[cell]=std::make_unique<VolumeCurve>(std::move(triangles));}
        return *geometry[cell];
    };
    std::vector<EdgeCurve> face_geometry;std::vector<std::vector<int>> incident(nc);
    for(size_t k=0;k<m.faces.size();++k){const auto&f=m.faces[k];const double a=m.nodes[f.u].rock+m.nodes[f.u].soil,b=m.nodes[f.v].rock+m.nodes[f.v].soil;face_geometry.push_back({std::min(a,b),std::max(a,b),f.length,std::hypot(f.length,b-a),std::max(1e-3,f.distance),manning});incident[f.a].push_back(int(k));if(f.b>=0)incident[f.b].push_back(int(k));}
    std::vector<double>bottom(nc),annual(nc),rain(nc),pet(nc),height(nc),bfi(nc),seep(nc);std::vector<int>lith(nc),receiver(nc,-1),spring(nc,-1),bin(nc);std::vector<uint8_t>sink(nc),active(nc),visited(nc);
    double minheight=1e100,maxheight=-1e100,mean_ro=0,total_area=0;
    for(size_t k=0;k<nc;++k) {
        const auto&cell=m.cells[k];bottom[k]=curve(int(k)).z.front();
        for(int j:cell.triangles){const auto&t=m.triangles[j];for(int node:{t.a,t.b,t.c}){const auto&v=m.nodes[node];const double a=t.area/3;annual[k]+=a*v.runoff_mm/1000;rain[k]+=a*v.rain_mm/cell.area/1000;pet[k]+=a*v.pet_mm/cell.area/1000;height[k]+=a*(v.rock+v.soil)/cell.area;bfi[k]+=a*v.bfi/cell.area;const int li=lith_at(v.rock,v.top,v.floor,m.strat);seep[k]+=a*w.seep_m_day[li]/cell.area;}}
        const int center=m.triangles[cell.triangles[0]].a;const auto&v=m.nodes[center];lith[k]=lith_at(v.rock,v.top,v.floor,m.strat);
        // Inherit the source's conceptual karst receivers, with no surface
        // storage in an exposed conduit cell. Entrance and return fluxes are
        // one shared transfer; return head can block it. No conduit is invented.
        sink[k]=c.get("surface.karst",0)!=0;
        for(int node:cell.vertices)sink[k]&=lith_at(m.nodes[node].rock,m.nodes[node].top,m.nodes[node].floor,m.strat)==LI_LIME;
        minheight=std::min(minheight,height[k]);maxheight=std::max(maxheight,height[k]);mean_ro+=annual[k];total_area+=cell.area;
    }
    std::vector<double>filled(nc,1e100),acc=annual;std::vector<int>order;using Item=std::pair<double,int>;std::priority_queue<Item,std::vector<Item>,std::greater<Item>>heap;
    for(size_t j=0;j<m.faces.size();++j){const auto&f=m.faces[j];if(f.b<0 && face_geometry[j].lo<filled[f.a]){filled[f.a]=std::max(bottom[f.a],face_geometry[j].lo);heap.push({filled[f.a],f.a});}}
    while(!heap.empty()){const auto[h,k]=heap.top();heap.pop();if(visited[k])continue;visited[k]=1;order.push_back(k);for(int fi:incident[k]){const auto&f=m.faces[fi];const int j=f.a==k?f.b:f.a;if(j<0 || visited[j])continue;const double next=std::max({bottom[j],h+1e-8*f.distance,face_geometry[fi].lo});if(next<filled[j]){filled[j]=next;receiver[j]=k;heap.push({filled[j],j});}}}
    if(order.size()!=nc)throw std::runtime_error("local water: disconnected computational domain");
    for(auto it=order.rbegin();it!=order.rend();++it)if(receiver[*it]>=0)acc[receiver[*it]]+=acc[*it];
    const double rbar=mean_ro/total_area,channel_area=c.get("hydro.stream_min_km2",.3)*1e6;
    for(int k:order){const int r=receiver[k];spring[k]=sink[k]?(r<0?-1:(sink[r]?spring[r]:r)):-1;active[k]=!sink[k] && (acc[k]/std::max(1e-9,rbar)>=channel_area || filled[k]-bottom[k]>1e-3);}
    const auto initial_active=active;for(const auto&f:m.faces)if(f.b>=0){if(initial_active[f.a] && !sink[f.b])active[f.b]=1;if(initial_active[f.b] && !sink[f.a])active[f.a]=1;}
    const int bands=std::max(1,c.geti("rivers.bands")),nb=LI_COUNT*bands;std::vector<double>weight(nb),hsum(nb),bsum(nb);
    for(size_t k=0;k<nc;++k){bin[k]=lith[k]*bands+std::min(bands-1,int(bands*(height[k]-minheight)/std::max(1.0,maxheight-minheight)));weight[bin[k]]+=annual[k];hsum[bin[k]]+=annual[k]*height[k];bsum[bin[k]]+=annual[k]*bfi[k];}
    std::vector<std::vector<double>> response(nb,std::vector<double>(nd));const auto recession=c.list("water.recession_days");
    for(int b=0;b<nb;++b)if(weight[b]>0){const double bh=hsum[b]/weight[b],bf=std::clamp(bsum[b]/weight[b],0.0,1.0),tau=recession[std::clamp(b/bands-1,0,int(recession.size())-1)],af=1-std::exp(-1/c.get("rivers.quick_min_days")),as=1-std::exp(-1/std::max(1.0,tau));double snow=0,fast=0,slow=0;
        for(size_t d=0;d<nd;++d){const double t=w.temp_c[d]+lapse*(w.reference_height_m-bh)/1000;double liquid=t<=c.get("rivers.snow_t_c")?0:w.rain_mm[d];if(t<=c.get("rivers.snow_t_c"))snow+=w.rain_mm[d];const double melt=std::min(snow,c.get("rivers.ddf_mm")*std::max(0.0,t-c.get("rivers.melt_t_c")));snow-=melt;liquid+=melt;fast+=(1-bf)*liquid/w.climate_rain_mm;slow+=bf*liquid/w.climate_rain_mm;response[b][d]=af*fast+as*slow;fast*=1-af;slow*=1-as;}}
    std::vector<double>heat(nc);for(size_t k=0;k<nc;++k)for(double t:w.reference_temp_c)heat[k]+=std::pow(std::max(0.0,t+lapse*(w.reference_height_m-height[k])/1000),1.514);
    LocalWaterResult result;result.snapshot_days=snapshots;std::sort(result.snapshot_days.begin(),result.snapshot_days.end());result.snapshot_days.erase(std::unique(result.snapshot_days.begin(),result.snapshot_days.end()),result.snapshot_days.end());
    if(w.start_day<0 || w.start_day>=int(nd) || (!w.initial_volumes.empty() && w.initial_volumes.size()!=nc))throw std::invalid_argument("local water: invalid restart date or inventory size");
    std::vector<double>volume(nc),level=bottom;
    for(int k:w.initial_active){if(k<0 || k>=int(nc) || sink[k])throw std::invalid_argument("local water: invalid restart active cell");active[k]=1;}
    for(size_t k=0;k<nc;++k){
        if(!w.initial_volumes.empty()){
            if(!(w.initial_volumes[k]>=0) || !std::isfinite(w.initial_volumes[k]) || (sink[k] && w.initial_volumes[k]>0))throw std::invalid_argument("local water: invalid restart volume");
            volume[k]=w.initial_volumes[k];level[k]=curve(int(k)).level(volume[k]);if(volume[k]>0)active[k]=1;
        }else if(active[k] && (initial_depth>0 || std::isfinite(w.initial_level_z))){level[k]=std::isfinite(w.initial_level_z)?std::max(bottom[k],w.initial_level_z):bottom[k]+initial_depth;volume[k]=curve(int(k)).at(level[k])[0];}
        result.initial+=volume[k];
    }
    result.mean_transfer_m3s.assign(m.faces.size(),0);result.face_from.resize(m.faces.size());result.face_to.resize(m.faces.size());
    for(size_t k=0;k<m.faces.size();++k){const auto&f=m.faces[k];result.face_from[k]=sink[f.a]?spring[f.a]:f.a;result.face_to[k]=f.b<0?-1:(sink[f.b]?spring[f.b]:f.b);}
    std::vector<int>ids,index(nc,-1),owner(nc,-1);std::vector<FlowEdge>edges;std::vector<std::vector<double>>upstream;
    auto rebuild=[&]() {
        ids.clear();std::fill(index.begin(),index.end(),-1);for(size_t k=0;k<nc;++k)if(active[k]){index[k]=int(ids.size());ids.push_back(int(k));}
        for(int k:order){const int r=sink[k]?spring[k]:receiver[k];owner[k]=active[k]?index[k]:(r>=0?owner[r]:-1);}
        upstream.assign(ids.size(),std::vector<double>(nb,0));
        for(size_t k=0;k<nc;++k)if(!active[k] && owner[k]>=0)upstream[owner[k]][bin[k]]+=annual[k];
        edges.clear();
        for(size_t j=0;j<m.faces.size();++j){const auto&f=m.faces[j];if(f.b<0){if(active[f.a])edges.push_back({index[f.a],-1,int(j),true,-1e100});continue;}
            if(active[f.a] && active[f.b])edges.push_back({index[f.a],index[f.b],int(j),false,-1e100});
            else if(active[f.a] && sink[f.b])edges.push_back({index[f.a],owner[f.b],int(j),true,bottom[f.b]});
            else if(active[f.b] && sink[f.a])edges.push_back({index[f.b],owner[f.a],int(j),true,bottom[f.a]});}
        edges.erase(std::remove_if(edges.begin(),edges.end(),[](const FlowEdge&e){return e.a==e.b;}),edges.end());
    };rebuild();
    const bool trace=c.get("local.water_trace",0)!=0;
    if(trace)std::cerr<<"local-water setup cells="<<nc<<" active="<<ids.size()<<" edges="<<edges.size()<<std::endl;
    std::vector<double>guess=level;
    double step=w.initial_step_seconds>0?std::min(max_step,w.initial_step_seconds):std::min(max_step,w.day_seconds);
    for(size_t day=size_t(w.start_day);day<nd;++day) {
        double elapsed=0,day_input=0,day_evap=0,day_seep=0,day_out=0;
        std::map<int,double>face_out;
        while(elapsed<w.day_seconds-1e-6) {
            const double dt=std::min(step,w.day_seconds-elapsed),fraction=dt/w.day_seconds;const size_t n=ids.size();
            std::vector<double>old(n),h(n),input(n),et(n),ep(n),sk(n),loss(n);
            double bypass=0;
            for(size_t k=0;k<nc;++k)if(!active[k] && owner[k]<0)bypass+=annual[k]*response[bin[k]][day]*fraction;
            for(size_t j=0;j<n;++j){const int k=ids[j];const auto&g=curve(k);old[j]=volume[k];const double wet=g.at(level[k])[1];double land=annual[k]*response[bin[k]][day];for(int b=0;b<nb;++b)input[j]+=upstream[j][b]*response[b][day];input[j]+=(land*(1-wet/m.cells[k].area)+rain[k]*w.rain_mm[day]/w.climate_rain_mm*wet);input[j]*=fraction;
                ep[j]=heat[k]>0?pet[k]*std::pow(std::max(0.0,w.temp_c[day]+lapse*(w.reference_height_m-height[k])/1000),1.514)/heat[k]*fraction:0;sk[j]=seep[k]*fraction;et[j]=ep[j]+sk[j];loss[j]=std::min(et[j]*wet,old[j]+input[j]);h[j]=guess[k];}
            std::vector<std::vector<int>>node_edges(n);for(size_t j=0;j<edges.size();++j){node_edges[edges[j].a].push_back(int(j));if(edges[j].b>=0)node_edges[edges[j].b].push_back(int(j));}
            auto scalar=[&](int j,double head) {
                const auto v=curve(ids[j]).at(head);double f=v[0]-old[j]-input[j]+loss[j],derivative=v[1];
                for(int ei:node_edges[j]){const auto&e=edges[ei];const auto&fg=face_geometry[e.face];const double a=e.a==j?head:h[e.a],b=e.b==j?head:(e.b>=0?h[e.b]:e.invert);std::array<double,3>q_;
                    if(e.b<0 && e.invert<-1e90){const auto q=fg.outlet(a);q_={q.first,q.second,0};}
                    else {q_=fg.flux(a,std::max(e.invert,b),e.one_way);if(e.b>=0 && b<e.invert)q_[2]=0;}
                    if(e.a==j){f+=dt*q_[0];derivative+=dt*q_[1];}else{f-=dt*q_[0];derivative-=dt*q_[2];}}
                return std::pair<double,double>{f,derivative};
            };
            auto local_root=[&](int j) {
                const double bottom_=bottom[ids[j]];double lo=bottom_,hi=std::max(h[j],bottom_+1);
                if(scalar(j,lo).first>=0){h[j]=lo;return;}
                while(scalar(j,hi).first<0)hi=lo+2*(hi-lo);
                double x=std::clamp(h[j],lo,hi),best=x,error=INFINITY;
                for(int k=0;k<60;++k){const auto[f,derivative]=scalar(j,x);if(std::fabs(f)<error){best=x;error=std::fabs(f);}if(std::fabs(f)<=1e-8*std::max(1.0,old[j]+input[j])+4*derivative*(std::nextafter(x,INFINITY)-x))break;if(f>0)hi=x;else lo=x;const double next=derivative>0?x-f/derivative:(lo+hi)*.5;if(next==x)break;x=next>lo && next<hi?next:(lo+hi)*.5;}
                h[j]=best;
            };
            // Warm-start along the receiving graph. Storing a whole step's
            // throughflow as the initial guess made a nearly steady river look
            // like a new flood on every step, forcing unnecessary tiny steps.
            for(auto it=order.rbegin();it!=order.rend();++it)if(active[*it])local_root(index[*it]);
            std::vector<double>res(n),diag(n),capacity(n),qa(edges.size()),qb(edges.size()),q(edges.size()),scaling(n);
            double merit=0;
            auto evaluate=[&](const std::vector<double>&x,bool jacobian) {
                for(size_t j=0;j<n;++j){const auto f=curve(ids[j]).at(x[j]);res[j]=f[0]-old[j]-input[j]+loss[j];if(jacobian){scaling[j]=std::max(1.0,old[j]+input[j]);capacity[j]=f[1];diag[j]=std::max(1e-9,f[1]);}}
                for(size_t j=0;j<edges.size();++j){const auto&e=edges[j];const auto&fg=face_geometry[e.face];std::array<double,3>f;
                    if(e.b<0 && e.invert<-1e90){const auto z=fg.outlet(x[e.a]);f={z.first,z.second,0};}
                    else {const double downstream=e.b>=0?std::max(e.invert,x[e.b]):e.invert;f=fg.flux(x[e.a],downstream,e.one_way);if(e.b>=0 && x[e.b]<e.invert)f[2]=0;}
                    q[j]=f[0];res[e.a]+=dt*f[0];if(jacobian)scaling[e.a]+=dt*std::fabs(f[0]);if(e.b>=0){res[e.b]-=dt*f[0];if(jacobian)scaling[e.b]+=dt*std::fabs(f[0]);}
                    if(jacobian){qa[j]=dt*f[1];qb[j]=dt*f[2];diag[e.a]+=qa[j];if(e.b>=0)diag[e.b]-=qb[j];}
                }
                double norm=0;merit=0;for(size_t j=0;j<n;++j){const double r=res[j]/scaling[j];norm=std::max(norm,std::fabs(r));merit+=r*r;}return norm;
            };
            bool converged=false;ILU preconditioner(n,edges);
            for(int nonlinear=0;nonlinear<80;++nonlinear) {
                // Nonlinear smoothing moves a dry front by solving monotone
                // local storage/flux equations before the global correction.
                // It changes only the iterate, never the accepted inventory.
                if(nonlinear%5==0){for(auto it=order.rbegin();it!=order.rend();++it)if(active[*it])local_root(index[*it]);for(int k:order)if(active[k])local_root(index[k]);}
                const double norm=evaluate(h,true),old_merit=merit;++result.iterations;
                if(trace && nonlinear%10==0){size_t worst=0;for(size_t j=1;j<n;++j)if(std::fabs(res[j])/scaling[j]>std::fabs(res[worst])/scaling[worst])worst=j;const double eps=1e-6;const double numerical=(scalar(int(worst),h[worst]+eps).first-scalar(int(worst),h[worst]-eps).first)/(2*eps);std::cerr<<"local-water day="<<day<<" elapsed="<<elapsed<<" dt="<<dt<<" active="<<n<<" iteration="<<nonlinear<<" residual="<<norm<<" cell="<<ids[worst]<<" head="<<h[worst]<<" bottom="<<bottom[ids[worst]]<<" F="<<res[worst]<<" old="<<old[worst]<<" input="<<input[worst]<<" diagonal="<<diag[worst]<<" numerical="<<numerical<<" scalar_delta="<<scalar(int(worst),h[worst]).first-res[worst]<<std::endl;}
                // Absolute world elevations lose roughly one ulp when heads
                // are added/subtracted. Near a level lake the face Jacobian
                // can amplify that representation error above 1e-8 m3 even
                // for an exact solution. Bound its propagated roundoff, rather
                // than shrinking physical timesteps to fit an impossible
                // residual. Accepted volumes still use each shared flux once;
                // the independent conservative stage check below is unchanged.
                std::vector<double>roundoff(n);
                for(size_t j=0;j<n;++j)roundoff[j]=diag[j]*(std::nextafter(h[j],INFINITY)-h[j]);
                for(size_t j=0;j<edges.size();++j){const auto&e=edges[j];if(e.b>=0){roundoff[e.a]+=std::fabs(qb[j])*(std::nextafter(h[e.b],INFINITY)-h[e.b]);roundoff[e.b]+=std::fabs(qa[j])*(std::nextafter(h[e.a],INFINITY)-h[e.a]);}}
                bool representable=true;for(size_t j=0;j<n;++j)if(std::fabs(res[j])>1e-8*scaling[j]+4*roundoff[j]){representable=false;break;}
                if(representable){converged=true;break;}
                bool seeded=false;
                for(auto it=order.rbegin();it!=order.rend();++it)if(active[*it]){const int j=index[*it];if(h[j]<=bottom[*it]+1e-10 && res[j]<-1e-8){local_root(j);seeded=true;}}
                if(seeded)continue;
                std::vector<double>rhs(n),delta(n,0);for(size_t j=0;j<n;++j)rhs[j]=-res[j]/scaling[j];
                preconditioner.factor(diag,capacity,edges,qa,qb);
                auto multiply=[&](const std::vector<double>&x,std::vector<double>&out){for(size_t j=0;j<n;++j)out[j]=diag[j]*x[j];for(size_t j=0;j<edges.size();++j){const auto&e=edges[j];if(e.b>=0){out[e.a]+=qb[j]*x[e.b];out[e.b]-=qa[j]*x[e.a];}}for(size_t j=0;j<n;++j)out[j]/=scaling[j];};
                // The Krylov tolerance must use the same cell residual units
                // as nonlinear convergence/line search. Otherwise a large
                // lake's absolute m3 residual hides errors in a small stream.
                std::vector<double>unscaled(n);
                auto apply_preconditioner=[&](const std::vector<double>&b,std::vector<double>&x){for(size_t j=0;j<n;++j)unscaled[j]=b[j]*scaling[j];preconditioner.solve(unscaled,x);};
                std::vector<double>r=rhs,r0=r,p(n),v(n),s(n),t(n),ph(n),sh(n);double rho_old=1,alpha=1,omega=1;const double initial=std::sqrt(dot(rhs,rhs));
                for(int linear=0;linear<400 && initial>0;++linear) {
                    const double rho=dot(r0,r);if(std::fabs(rho)<1e-100)break;const double beta=(rho/rho_old)*(alpha/omega);
                    for(size_t j=0;j<n;++j)p[j]=r[j]+beta*(p[j]-omega*v[j]);apply_preconditioner(p,ph);multiply(ph,v);
                    const double denominator=dot(r0,v);if(std::fabs(denominator)<1e-100)break;alpha=rho/denominator;
                    for(size_t j=0;j<n;++j)s[j]=r[j]-alpha*v[j];
                    if(std::sqrt(dot(s,s))<1e-7*initial){for(size_t j=0;j<n;++j)delta[j]+=alpha*ph[j];break;}
                    apply_preconditioner(s,sh);multiply(sh,t);const double tt=dot(t,t);if(tt<1e-100)break;omega=dot(t,s)/tt;
                    for(size_t j=0;j<n;++j){delta[j]+=alpha*ph[j]+omega*sh[j];r[j]=s[j]-omega*t[j];}
                    if(std::sqrt(dot(r,r))<1e-7*initial || std::fabs(omega)<1e-30)break;rho_old=rho;
                }
                if(trace && nonlinear%10==0){std::vector<double>check(n);multiply(delta,check);for(size_t j=0;j<n;++j)check[j]-=rhs[j];size_t dry_negative=0,below=0;double ratio=0;for(size_t j=0;j<n;++j){const double depth=h[j]-bottom[ids[j]];dry_negative+=depth<1e-10 && delta[j]<-1e-10;below+=delta[j]<-depth;ratio=std::max(ratio,std::fabs(delta[j])/std::max(1e-10,depth));}std::cerr<<"local-water linear relative="<<std::sqrt(dot(check,check))/std::max(1e-100,initial)<<" ilu="<<preconditioner.valid<<" dry_negative="<<dry_negative<<" below="<<below<<" relative_step="<<ratio<<std::endl;}
                double scale=1;bool accepted=false;std::vector<double>candidate(n);
                for(int line=0;line<18;++line){for(size_t j=0;j<n;++j){
                    candidate[j]=std::max(bottom[ids[j]],h[j]+scale*delta[j]);
                }evaluate(candidate,false);if(merit<old_merit){h.swap(candidate);accepted=true;break;}scale*=.5;}
                if(trace && nonlinear%10==0)std::cerr<<"local-water line scale="<<scale<<" accepted="<<accepted<<std::endl;
                if(!accepted)break;
            }
            if(!converged){if(trace)std::cerr<<"local-water retry nonlinear"<<std::endl;step=dt*.5;++result.retries;if(step<.25)throw std::runtime_error("local water: implicit storage/face solve failed");continue;}
            // Activate an actual wetted neighbour before accepting a transfer;
            // the new dry cell starts at zero volume and the step is re-solved.
            bool expanded=false;std::vector<int>add;
            for(const auto&f:m.faces)if(f.b>=0 && active[f.a]!=active[f.b]){const int a=active[f.a]?f.a:f.b,b=active[f.a]?f.b:f.a;if(!sink[b] && h[index[a]]>face_geometry[&f-m.faces.data()].lo+1e-7)add.push_back(b);}
            for(int k:add){active[k]=1;expanded=true;}
            if(expanded){for(size_t j=0;j<n;++j)guess[ids[j]]=h[j];rebuild();if(trace)std::cerr<<"local-water expanded="<<ids.size()<<std::endl;continue;}
            evaluate(h,false);std::vector<double>next=old;
            for(size_t j=0;j<n;++j)next[j]+=input[j];
            double trial_out=0;
            for(size_t j=0;j<edges.size();++j){const auto&e=edges[j];const double transfer=q[j]*dt;next[e.a]-=transfer;if(e.b>=0)next[e.b]+=transfer;else trial_out+=transfer;}
            bool positive=true;for(size_t j=0;j<n;++j)if(next[j]<-1e-6)positive=false;
            if(!positive){step=dt*.5;++result.retries;if(step<.25)throw std::runtime_error("local water: negative accepted availability");continue;}
            std::vector<double>new_level(n),new_loss(n);double correction=0;
            for(size_t j=0;j<n;++j){new_loss[j]=std::min(std::max(0.0,next[j]),loss[j]);new_level[j]=curve(ids[j]).level(std::max(0.0,next[j]-new_loss[j]));correction=std::max(correction,std::fabs(new_level[j]-h[j]));}
            if(correction>c.get("surface.gs_tol_m")){if(trace)std::cerr<<"local-water retry correction="<<correction<<std::endl;step=dt*.5;++result.retries;if(step<.25)throw std::runtime_error("local water: conservative volume/stage correction exceeds tolerance");continue;}
            day_out+=trial_out;
            if(day>=size_t(std::max(w.start_day,w.evaluation_start_day)))for(size_t j=0;j<edges.size();++j){const auto&e=edges[j];result.mean_transfer_m3s[e.face]+=q[j]*dt*(ids[e.a]==m.faces[e.face].a?1:-1);}
            for(size_t j=0;j<edges.size();++j)if(edges[j].b<0)face_out[edges[j].face]+=q[j]*dt;
            for(size_t j=0;j<n;++j){const int k=ids[j];const double actual_loss=new_loss[j],evap=et[j]>0?actual_loss*ep[j]/et[j]:0;next[j]=std::max(0.0,next[j]-actual_loss);volume[k]=next[j];level[k]=new_level[j];result.max_local_residual=std::max(result.max_local_residual,std::fabs(res[j]));result.max_surface_jump=std::max(result.max_surface_jump,std::fabs(level[k]-h[j]));day_input+=input[j];day_evap+=evap;day_seep+=actual_loss-evap;}
            guess=level;day_input+=bypass;day_out+=bypass;elapsed+=dt;++result.substeps;step=std::min(max_step,dt*1.5);
        }
        double storage=std::accumulate(volume.begin(),volume.end(),0.0);result.total_storage.push_back(storage);result.exit_m3.push_back(day_out);result.input_m3.push_back(day_input);result.evap_m3.push_back(day_evap);result.seep_m3.push_back(day_seep);
        result.input+=day_input;result.evap+=day_evap;result.seep+=day_seep;result.outlet+=day_out;
        result.outlet_faces.emplace_back();result.outlet_volumes.emplace_back();for(const auto&[face,value]:face_out){result.outlet_faces.back().push_back(face);result.outlet_volumes.back().push_back(value);}
        if(std::find(snapshots.begin(),snapshots.end(),int(day))!=snapshots.end()){result.stages.push_back(level);result.volumes.push_back(volume);}
        if(progress)progress(int(day),storage);
        if(day_frame && (day>=size_t(std::max(0,w.evaluation_start_day)) || day%20==0 || day+1==nd))day_frame(int(day),level,volume,ids,step);
    }
    const double duration=(int(nd)-std::max(w.start_day,w.evaluation_start_day))*w.day_seconds;
    for(auto&v:result.mean_transfer_m3s)v/=std::max(1.0,duration);
    result.final=std::accumulate(volume.begin(),volume.end(),0.0);result.residual=result.initial+result.input-result.evap-result.seep-result.outlet-result.final;return result;
}
}
