#include "skyisle/island/local_watershed.hpp"
#include "skyisle/island/build.hpp"
#include "accepted_bedload.hpp"
#include "skyisle/island/local_bedload.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <numeric>
#include <queue>
#include <map>
#include <set>
#include <iostream>
#include <sstream>
#include <limits>
#include <chrono>
#include <cstring>
#include <stdexcept>
#define EIGEN_MPL2_ONLY
#include <Eigen/SparseLU>
#include <Eigen/LU>
namespace skyisle::island {
namespace {
struct Head {
    double hi=0,lo=0;
    Head()=default;
    Head(double a,double b=0){const double s=a+b,v=s-a;hi=s;lo=(a-(s-v))+(b-v);}
    Head shifted(double change)const {const double s=hi+change,v=s-hi,e=(hi-(s-v))+(change-v);return Head(s,lo+e);}
    double difference(Head b)const {const double s=hi-b.hi,v=s-hi,e=(hi-(s-v))+(-b.hi-v);return s+(e+(lo-b.lo));}
    friend bool operator<(Head a,Head b){return a.difference(b)<0;}
    friend bool operator>(Head a,Head b){return b<a;}
    friend bool operator<=(Head a,Head b){return !(b<a);}
    friend bool operator>=(Head a,Head b){return !(a<b);}
    friend bool operator==(Head a,Head b){return a.hi==b.hi && a.lo==b.lo;}
    friend bool operator!=(Head a,Head b){return !(a==b);}
    friend Head operator+(Head a,double b){return a.shifted(b);}
    friend Head operator-(Head a,double b){return a.shifted(-b);}
    friend double operator-(Head a,Head b){return a.difference(b);}
    friend std::ostream& operator<<(std::ostream&o,Head a){return o<<a.hi;}
};
Head max_head(Head a,Head b){return a<b?b:a;}
struct VolumeCurve {
    std::vector<double> z,V,A,B,C;
    double total_area=0;
    struct Tri {double a,b,c,area;};
    explicit VolumeCurve(std::vector<Tri> triangles) {
        for(auto&t:triangles){std::array<double,3> h{t.a,t.b,t.c};std::sort(h.begin(),h.end());t.a=h[0];t.b=h[1];t.c=h[2];z.insert(z.end(),h.begin(),h.end());total_area+=t.area;}
        std::sort(z.begin(),z.end());z.erase(std::unique(z.begin(),z.end()),z.end());
        auto measure=[](const Tri&t,double h) {
            const double a=t.a,b=t.b,c=t.c,s=t.area;
            if(h>=c)return std::array<double,3>{s,0,0};
            if(h<a)return std::array<double,3>{0,0,0};
            if(h<b){const double d=h-a,k=s/((b-a)*(c-a));return std::array<double,3>{k*d*d,2*k*d,k};}
            const double u=(h-a)/(c-a),v=(h-b)/(c-b),k=s/((c-a)*(c-b));
            return std::array<double,3>{s*(v+u*(1-v)),2*k*(c-h),-k};
        };
        for(size_t j=0;j<z.size();++j) {
            double area=0,volume=0,b=0,c=0;
            for(const auto&t:triangles){const auto at=measure(t,z[j]);area+=at[0];b+=at[1];c+=at[2];}
            // Integrate continuous wet-area polynomials from a zero dry stock.
            // Absolute-height averages introduce artificial stock/jumps on a
            // nearly flat bed; rounded absolute midpoints can skip an interval.
            if(j){const double d=z[j]-z[j-1];volume=std::max(V.back(),V.back()+A.back()*d+.5*B.back()*d*d+C.back()*d*d*d/3);}
            A.push_back(area);V.push_back(volume);B.push_back(b);C.push_back(c);
        }
    }
    std::array<double,3> at(Head h,bool storage_tangent=false)const {
        if(h<=Head(z.front())){
            // The dry footprint supplies no evaporation. For a positive Newton
            // displacement a flat bottom accepts dV/dh equal to its actual area.
            if(storage_tangent && h==Head(z.front()))return {0,A.front(),B.front()};
            return {0,0,0};
        }
        const size_t j=std::upper_bound(z.begin(),z.end(),h)-z.begin()-1;const double d=h.difference(Head(z[j]));
        return {std::max(0.0,V[j]+A[j]*d+.5*B[j]*d*d+C[j]*d*d*d/3),std::clamp(A[j]+B[j]*d+C[j]*d*d,0.0,total_area),std::max(0.0,B[j]+2*C[j]*d)};
    }
    Head level(double volume)const {
        if(volume<=0)return Head(z.front());if(volume>=V.back())return Head(z.back())+(volume-V.back())/total_area;
        const size_t j=std::upper_bound(V.begin(),V.end(),volume)-V.begin()-1;Head lo(z[j]),hi(z[j+1]),h=lo+(hi-lo)*.5,best=h;
        double error=INFINITY;
        for(int k=0;k<60;++k){const auto f=at(h);const double residual=std::fabs(f[0]-volume);if(residual<error){error=residual;best=h;}if(residual<=1e-13*std::max(1.0,volume))return h;if(f[0]>volume)hi=h;else lo=h;const Head next=f[1]>0?h+(volume-f[0])/f[1]:lo+(hi-lo)*.5;if(next==h)return best;h=next>lo && next<hi?next:lo+(hi-lo)*.5;}
        return best;
    }
};

// Integrate a square tunnel of constant section along a linearly sloping
// invert. At a horizontal head, the free area is width times the length
// between the two roof/floor intersections. Above the crown storage is fixed.
std::unique_ptr<VolumeCurve> passage_storage(const LocalPipeRecord& p) {
    auto curve=std::make_unique<VolumeCurve>(std::vector<VolumeCurve::Tri>{});
    const double lo=p.spring_z,hi=p.inlet_z,side=p.side_m;
    curve->z={lo,lo+side,hi,hi+side};
    std::sort(curve->z.begin(),curve->z.end());
    curve->z.erase(std::unique(curve->z.begin(),curve->z.end()),curve->z.end());
    curve->total_area=p.length_m*side;
    const double scale=curve->total_area/(hi-lo);
    double stock=0;
    for(size_t i=0;i<curve->z.size();++i){
        const double z=curve->z[i];
        if(i>0){
            const double dz=z-curve->z[i-1];
            stock+=dz*(curve->A.back()+.5*dz*curve->B.back());
        }
        const double a=std::clamp(z-lo,0.,side),b=std::clamp(z-hi,0.,side);
        curve->V.push_back(i+1==curve->z.size()?p.capacity_m3:stock);
        curve->A.push_back(scale*(a-b));
        curve->B.push_back(scale*(int(z>=lo && z<lo+side)-int(z>=hi && z<hi+side)));
        curve->C.push_back(0.);
    }
    return curve;
}
struct MaterialTriangle {VolumeCurve::Tri bed;int lith;};
std::vector<MaterialTriangle> material_triangles(const LocalMesh&m,int cell) {
    struct Vertex {double x,y,d,h;};std::vector<MaterialTriangle>out;
    const auto&s=m.strat;
    for(int ti:m.cells[cell].triangles){const auto&t=m.triangles[ti];const auto&a=m.nodes[t.a];const auto&b=m.nodes[t.b];const auto&c=m.nodes[t.c];
        const double ha=a.rock+a.soil,hb=b.rock+b.soil,hc=c.rock+c.soil;
        if(a.rock<=a.floor && b.rock<=b.floor && c.rock<=c.floor){out.push_back({{ha,hb,hc,t.area},LI_PUMICE});continue;}
        if(!s.on){out.push_back({{ha,hb,hc,t.area},LI_GABBRO});continue;}
        const double da=(a.top-a.rock)/s.scale,db=(b.top-b.rock)/s.scale,dc=(c.top-c.rock)/s.scale,low=std::min({da,db,dc}),high=std::max({da,db,dc});
        auto lith=[&](double d){return int(lith_at(-d*s.scale,0,-1e100,s));};
        if(low==high){out.push_back({{ha,hb,hc,t.area},lith(low)});continue;}
        std::vector<double>bounds{low,high};auto add=[&](double value){if(value>low && value<high)bounds.push_back(value);};
        add(0);add(s.t_cap);add(s.t_sed);add(s.t_sed+s.t_gab);
        const double period=s.bed_lime+s.bed_marl;
        if(period>0 && high>s.t_cap && low<s.t_sed){const int first=int(std::floor((std::max(low,s.t_cap)-s.t_cap+s.bed_phase)/period))-1,last=int(std::ceil((std::min(high,s.t_sed)-s.t_cap+s.bed_phase)/period))+1;for(int k=first;k<=last;++k){const double base=s.t_cap-s.bed_phase+k*period;for(double value:{base,base+s.bed_lime})if(value>s.t_cap && value<s.t_sed)add(value);}}
        std::sort(bounds.begin(),bounds.end());bounds.erase(std::unique(bounds.begin(),bounds.end()),bounds.end());
        auto clip=[](const std::vector<Vertex>&polygon,double bound,bool greater){std::vector<Vertex>result;if(polygon.empty())return result;auto inside=[&](const Vertex&v){return greater?v.d>=bound:v.d<=bound;};Vertex previous=polygon.back();bool pin=inside(previous);for(const auto&next:polygon){const bool nin=inside(next);if(pin!=nin){const double f=(bound-previous.d)/(next.d-previous.d);result.push_back({previous.x+f*(next.x-previous.x),previous.y+f*(next.y-previous.y),bound,previous.h+f*(next.h-previous.h)});}if(nin)result.push_back(next);previous=next;pin=nin;}return result;};
        for(size_t k=0;k+1<bounds.size();++k){auto polygon=clip({{0,0,da,ha},{1,0,db,hb},{0,1,dc,hc}},bounds[k],true);polygon=clip(polygon,bounds[k+1],false);const int li=lith((bounds[k]+bounds[k+1])*.5);for(size_t j=1;j+1<polygon.size();++j){const auto&p=polygon[0];const auto&q=polygon[j];const auto&r=polygon[j+1];const double area=t.area*std::fabs((q.x-p.x)*(r.y-p.y)-(q.y-p.y)*(r.x-p.x));if(area>0)out.push_back({{p.h,q.h,r.h,area},li});}}
    }
    return out;
}
struct EdgeCurve {
    double lo,hi,length,perimeter,distance,n;
    double pipe_side=0;
    std::pair<double,double> conveyance(Head h)const {
        if(pipe_side>0){
            const double y=std::clamp(h.difference(Head(lo)),0.,pipe_side);
            if(y<=0)return {0,0};
            const double a=pipe_side*y,wp=pipe_side+2*y;
            const double free=a*std::pow(a/wp,2./3)/n;
            const double full=pipe_side*pipe_side*std::pow(pipe_side/4,2./3)/n;
            // The full section bounds this screening model even near the
            // crown, where an open-channel Manning curve can exceed full flow.
            if(free>=full)return {full,0};
            return {free,free*(5./(3*y)-4./(3*wp))};
        }
        if(h<=lo)return {0,0};double area,wet;
        const double depth=h.difference(Head(lo)),full=(depth+h.difference(Head(hi)))*.5;
        if(h<hi){area=.5*length*depth*depth/(hi-lo);wet=perimeter*depth/(hi-lo);}
        else {area=length*full;wet=perimeter;}
        const double K=area*std::cbrt((area/wet)*(area/wet))/n;
        return {K,(h<hi?8.0/3:5.0/3)*K/(h<hi?depth:full)};
    }
    std::pair<double,double> outlet(Head h)const {
        const double a=std::max(0.0,h.difference(Head(lo))),b=std::max(0.0,h.difference(Head(hi))),co=std::sqrt(9.81)*std::pow(2.0/3,1.5);
        if(a==0)return {0,0};
        if(hi==lo)return {co*length*a*std::sqrt(a),1.5*co*length*std::sqrt(a)};
        const double delta=hi-lo;
        auto power_difference=[&](double exponent){return b>delta?std::pow(b,exponent)*std::expm1(exponent*std::log1p(delta/b)):std::pow(a,exponent)-std::pow(b,exponent);};
        return {co*2*length*power_difference(2.5)/(5*delta),co*length*power_difference(1.5)/delta};
    }
    std::array<double,3> flux(Head a,Head b,bool one_way=false)const {
        if(one_way && a<b)return {0,0,0};
        if(a==b){const double derivative=one_way?0:conveyance(a).first/std::sqrt(distance*1e-5);return {0,derivative,-derivative};}
        const bool forward=a>b;const Head up=forward?a:b,down=max_head(Head(lo),forward?b:a);const double drop=up-down;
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
struct FlowEdge {int a,b,face;bool one_way=false;double invert=-1e100;int orientation=1;};
struct CoveredPatch {
    int cell=-1;double area=0,soil_m3=0,request_m3=0;int log_edge=-1;
    double base_z=0,capacity=0,stock=0,tau=0,release=0;
    std::vector<std::pair<int,std::array<double,3>>> polygons;
};
struct CoveredStore {
    LocalPipeRecord record;
    std::vector<CoveredPatch> patches;
    double flux_m_s=0,yield=0,stock=0,release=0;
    int log_return=-1;
};
std::array<double,3> edge_flux(const FlowEdge&e,const EdgeCurve&g,Head a,Head b) {
    if(e.b<0 && e.invert<-1e90){const auto q=g.outlet(a);return {q.first,q.second,0};}
    auto q=g.flux(a,max_head(Head(e.invert),b),e.one_way);if(e.b>=0 && b<e.invert)q[2]=0;return q;
}
struct CompositeStorage {
    const std::vector<std::unique_ptr<VolumeCurve>>&geometry;
    const std::vector<std::vector<int>>&members;
    const std::vector<double>&bottom;
    const std::vector<std::vector<double>>&block_minimum;
    bool exact_cache=false;
    mutable std::atomic<int64_t>dry_member_queries{0};
    static constexpr size_t block_size=64;
    std::array<double,3> measure(const std::vector<int>&cells,Head h,const std::vector<double>*blocks=nullptr,bool storage_tangent=false)const {
        if(cells.size()==1)return geometry[cells[0]]->at(h,storage_tangent);
        std::array<double,3>sum{},error{};
        auto add=[&](const std::array<double,3>&v){for(int i=0;i<3;++i){const double y=v[i]-error[i],t=sum[i]+y;error[i]=(t-sum[i])-y;sum[i]=t;}};
        if(blocks && !blocks->empty()){
            int64_t skipped=0;
            for(size_t first=0;first<cells.size();first+=block_size){const size_t last=std::min(first+block_size,cells.size());
                if(h<(*blocks)[first/block_size]){
                    // Below every actual bed in this block, every curve returns
                    // exactly {0,0,0}. Preserve Kahan's original zero additions
                    // until its full bit pattern is a fixed point, then omit
                    // only identical repetitions. No approximation or cutoff.
                    for(size_t p=first;p<last;++p){const auto before_sum=sum,before_error=error;add({});if(std::memcmp(sum.data(),before_sum.data(),sizeof(double)*3)==0 && std::memcmp(error.data(),before_error.data(),sizeof(double)*3)==0)break;}
                    skipped+=int64_t(last-first);
                }else for(size_t p=first;p<last;++p)add(geometry[cells[p]]->at(h,storage_tangent));
            }dry_member_queries.fetch_add(skipped,std::memory_order_relaxed);
        }else for(int k:cells)add(geometry[k]->at(h,storage_tangent));
        return sum;
    }
    std::array<double,3> at(int owner,Head h,bool storage_tangent=false)const {return measure(members[owner],h,exact_cache?&block_minimum[owner]:nullptr,storage_tangent);}
    Head inverse(const std::vector<int>&cells,double lower,double volume,Head hint,const std::vector<double>*blocks=nullptr)const {
        if(volume<=0)return Head(lower);
        if(cells.size()==1)return geometry[cells[0]]->level(volume);
        Head lo(lower),hi=max_head(hint,lo+1);while(measure(cells,hi,blocks)[0]<volume)hi=lo+2*(hi-lo);
        Head h=std::clamp(hint,lo,hi),best=h;double error=INFINITY;
        for(int i=0;i<70;++i){const auto v=measure(cells,h,blocks);const double f=v[0]-volume;if(std::fabs(f)<error){error=std::fabs(f);best=h;}if(std::fabs(f)<=1e-13*std::max(1.0,volume))return h;if(f>0)hi=h;else lo=h;const Head next=v[1]>0?h-f/v[1]:lo+(hi-lo)*.5;if(next==h)break;h=next>lo && next<hi?next:lo+(hi-lo)*.5;}
        return best;
    }
    Head level(int owner,double volume,Head hint)const {return inverse(members[owner],bottom[owner],volume,hint,exact_cache?&block_minimum[owner]:nullptr);}
    bool scatter(int owner,Head h,double stock,std::vector<double>&volumes,std::vector<Head>&heads,double&maximum_error)const {
        const auto&cells=members[owner];double sum=0,compensation=0;int largest=cells.front();
        for(int k:cells){heads[k]=h;volumes[k]=geometry[k]->at(h)[0];if(volumes[k]>volumes[largest])largest=k;const double y=volumes[k]-compensation,t=sum+y;compensation=(t-sum)-y;sum=t;}
        const double difference=stock-sum;maximum_error=std::max(maximum_error,std::fabs(difference));
        if(std::fabs(difference)>std::max(1e-6,1e-9*stock))return false;
        if (stock == 0) {
            // 守恒校正排空了整个控制体。各物理单元应从自己的干床水头续算。
            for (int k : cells) {
                volumes[k] = 0.;
                heads[k] = Head(geometry[k]->z.front());
            }
            return true;
        }
        if(volumes[largest]+difference<0){const double ratio=sum>0?stock/sum:0;sum=0;for(int k:cells){volumes[k]*=ratio;sum+=volumes[k];}volumes[largest]+=stock-sum;}
        else volumes[largest]+=difference;
        return volumes[largest]>=0;
    }
};
struct ILU {
    std::vector<int> offsets,columns,diagonal;
    std::vector<int> edge_a,edge_b,update_offsets,update_destination,update_source;
    std::vector<double> values,fallback;
    mutable std::vector<double>scratch_r,scratch_y,scratch_z,scratch_sum;
    std::vector<int> group;
    std::vector<double> coarse_diagonal,matrix_a,matrix_b,base_diagonal;
    const std::vector<FlowEdge>*graph=nullptr;
    bool valid=true;
    using DirectMatrix=Eigen::SparseMatrix<double,Eigen::ColMajor,int>;
    DirectMatrix direct_matrix;
    Eigen::SparseLU<DirectMatrix,Eigen::COLAMDOrdering<int>>direct_solver;
    std::vector<int>direct_diagonal,direct_a,direct_b;
    std::vector<uint8_t>direct_pattern;
    mutable Eigen::VectorXd direct_rhs;
    bool direct_valid=false;
    ILU(size_t n,const std::vector<FlowEdge>&edges):offsets(n+1),diagonal(n) {
        // Two symbolic fill levels retain the lake-face coupling lost by
        // ILU(0), without a new hydrological parameter or dense factorization.
        std::vector<std::map<int,int>>row(n);for(size_t k=0;k<n;++k)row[k][int(k)]=0;
        for(const auto&e:edges)if(e.b>=0){row[e.a][e.b]=0;row[e.b][e.a]=0;}
        for(size_t k=0;k<n;++k){auto&v=row[k];for(auto p=v.begin();p!=v.end() && p->first<int(k);++p){const int j=p->first;for(auto q=row[j].upper_bound(j);q!=row[j].end();++q){const int level=p->second+q->second+1;if(level<=2){auto found=v.find(q->first);if(found==v.end())v[q->first]=level;else found->second=std::min(found->second,level);}}}for(const auto&p:v)columns.push_back(p.first);offsets[k+1]=int(columns.size());}
        for(size_t k=0;k<n;++k)diagonal[k]=find(int(k),int(k));values.resize(columns.size());
        edge_a.assign(edges.size(),-1);edge_b=edge_a;for(size_t k=0;k<edges.size();++k)if(edges[k].b>=0){edge_a[k]=find(edges[k].a,edges[k].b);edge_b[k]=find(edges[k].b,edges[k].a);}
        update_offsets.resize(columns.size()+1);
        for(size_t i=0;i<n;++i)for(int p=offsets[i];p<offsets[i+1];++p){update_offsets[p]=int(update_source.size());if(p<diagonal[i]){const int j=columns[p];for(int q=diagonal[j]+1;q<offsets[j+1];++q){const int dest=find(int(i),columns[q]);if(dest>=0){update_destination.push_back(dest);update_source.push_back(q);}}}}
        update_offsets.back()=int(update_source.size());
        direct_matrix.resize(int(n),int(n));
    }
    int find(int row,int col)const {const auto start=columns.begin()+offsets[row],end=columns.begin()+offsets[row+1];const auto p=std::lower_bound(start,end,col);return p!=end && *p==col?int(p-columns.begin()):-1;}
    void factor(const std::vector<double>&diag,const std::vector<double>&capacity,const std::vector<FlowEdge>&edges,const std::vector<double>&qa,const std::vector<double>&qb) {
        std::fill(values.begin(),values.end(),0);fallback=diag;valid=true;
        graph=&edges;matrix_a=qa;matrix_b=qb;base_diagonal.resize(capacity.size());for(size_t k=0;k<capacity.size();++k)base_diagonal[k]=std::max(1e-9,capacity[k]);group.resize(diag.size());std::iota(group.begin(),group.end(),0);
        auto root=[&](int k){while(group[k]!=k){group[k]=group[group[k]];k=group[k];}return k;};
        for(size_t k=0;k<edges.size();++k){const auto&e=edges[k];if(e.b>=0 && std::min(qa[k],-qb[k])>.05*std::sqrt(diag[e.a]*diag[e.b])){const int a=root(e.a),b=root(e.b);if(a!=b)group[b]=a;}}
        for(size_t k=0;k<group.size();++k)group[k]=root(int(k));
        coarse_diagonal.assign(diag.size(),0);
        for(size_t k=0;k<diag.size();++k)coarse_diagonal[group[k]]+=std::max(1e-9,capacity[k]);
        for(size_t k=0;k<edges.size();++k){const auto&e=edges[k];if(e.b<0)coarse_diagonal[group[e.a]]+=qa[k];else if(group[e.a]!=group[e.b]){coarse_diagonal[group[e.a]]+=qa[k];coarse_diagonal[group[e.b]]-=qb[k];}}
        for(size_t k=0;k<diag.size();++k)values[diagonal[k]]=diag[k];
        for(size_t k=0;k<edges.size();++k)if(edge_a[k]>=0){values[edge_a[k]]+=qb[k];values[edge_b[k]]-=qa[k];}
        // Dry/blocked faces have exactly zero tangent. Their potential edges
        // must not create fill in a direct factorization of the wet system.
        std::vector<uint8_t>pattern(edges.size());for(size_t k=0;k<edges.size();++k)if(edges[k].b>=0)pattern[k]=uint8_t((qb[k]!=0?1:0)|(qa[k]!=0?2:0));
        if(direct_diagonal.empty() || pattern!=direct_pattern){direct_pattern=pattern;std::vector<Eigen::Triplet<double,int>>entries;entries.reserve(diag.size()+2*edges.size());for(size_t k=0;k<diag.size();++k)entries.emplace_back(int(k),int(k),1);
            for(size_t k=0;k<edges.size();++k){if(pattern[k]&1)entries.emplace_back(edges[k].a,edges[k].b,1);if(pattern[k]&2)entries.emplace_back(edges[k].b,edges[k].a,1);}
            direct_matrix.setZero();direct_matrix.setFromTriplets(entries.begin(),entries.end());direct_matrix.makeCompressed();
            auto position=[&](int row,int col){const int first=direct_matrix.outerIndexPtr()[col],last=direct_matrix.outerIndexPtr()[col+1];return int(std::lower_bound(direct_matrix.innerIndexPtr()+first,direct_matrix.innerIndexPtr()+last,row)-direct_matrix.innerIndexPtr());};
            direct_diagonal.resize(diag.size());for(size_t k=0;k<diag.size();++k)direct_diagonal[k]=position(int(k),int(k));direct_a.assign(edges.size(),-1);direct_b=direct_a;
            for(size_t k=0;k<edges.size();++k){if(pattern[k]&1)direct_a[k]=position(edges[k].a,edges[k].b);if(pattern[k]&2)direct_b[k]=position(edges[k].b,edges[k].a);}
            direct_solver.analyzePattern(direct_matrix);
        }
        // Row scaling is purely algebraic. The final residual is checked with
        // the conservative, unscaled storage/edge operator below.
        std::fill(direct_matrix.valuePtr(),direct_matrix.valuePtr()+direct_matrix.nonZeros(),0.);
        for(size_t k=0;k<diag.size();++k)direct_matrix.valuePtr()[direct_diagonal[k]]=1;
        for(size_t k=0;k<edges.size();++k){if(direct_a[k]>=0)direct_matrix.valuePtr()[direct_a[k]]+=qb[k]/diag[edges[k].a];if(direct_b[k]>=0)direct_matrix.valuePtr()[direct_b[k]]-=qa[k]/diag[edges[k].b];}
        direct_solver.factorize(direct_matrix);direct_valid=direct_solver.info()==Eigen::Success;
        if(direct_valid)return;
        for(size_t i=0;i<diag.size();++i){
            for(int p=offsets[i];p<diagonal[i];++p){const int j=columns[p];const double pivot=values[diagonal[j]];if(!(pivot>1e-30)){valid=false;return;}const double l=values[p]/pivot;values[p]=l;
                for(int q=update_offsets[p];q<update_offsets[p+1];++q)values[update_destination[q]]-=l*values[update_source[q]];}
            if(!(values[diagonal[i]]>1e-30)){valid=false;return;}
        }
    }
    void fine_solve(const std::vector<double>&b,std::vector<double>&x)const {
        x.resize(b.size());
        if(direct_valid){direct_rhs.resize(Eigen::Index(b.size()));for(size_t k=0;k<b.size();++k)direct_rhs[Eigen::Index(k)]=b[k]/fallback[k];Eigen::Map<Eigen::VectorXd>output(x.data(),Eigen::Index(x.size()));output=direct_solver.solve(direct_rhs);if(!output.allFinite())throw std::runtime_error("local water: nonfinite sparse direct solution");return;}
        if(!valid){for(size_t k=0;k<b.size();++k)x[k]=b[k]/fallback[k];return;}
        x=b;for(size_t k=0;k<b.size();++k)for(int p=offsets[k];p<diagonal[k];++p)x[k]-=values[p]*x[columns[p]];
        for(size_t kk=b.size();kk>0;--kk){const size_t k=kk-1;for(int p=diagonal[k]+1;p<offsets[k+1];++p)x[k]-=values[p]*x[columns[p]];x[k]/=values[diagonal[k]];}
    }
    void multiply(const std::vector<double>&x,std::vector<double>&y)const {
        y.resize(x.size());for(size_t k=0;k<x.size();++k)y[k]=base_diagonal[k]*x[k];
        for(size_t k=0;k<graph->size();++k){const auto&e=(*graph)[k];const double transfer=matrix_a[k]*x[e.a]+(e.b>=0?matrix_b[k]*x[e.b]:0);y[e.a]+=transfer;if(e.b>=0)y[e.b]-=transfer;}
    }
    void coarse(const std::vector<double>&b,std::vector<double>&x)const {
        scratch_sum.assign(b.size(),0);for(size_t k=0;k<b.size();++k)scratch_sum[group[k]]+=b[k];
        x.resize(b.size());for(size_t k=0;k<b.size();++k)x[k]=scratch_sum[group[k]]/coarse_diagonal[group[k]];
    }
    void solve(const std::vector<double>&b,std::vector<double>&x)const {
        // The almost constant stage of a connected lake is a slow linear
        // mode. Aggregate strongly coupled faces and correct that mode by its
        // exact summed storage/boundary Jacobian before and after ILU.
        auto&r=scratch_r;auto&y=scratch_y;auto&z=scratch_z;r.resize(b.size());coarse(b,x);multiply(x,y);
        for(size_t k=0;k<b.size();++k)r[k]=b[k]-y[k];fine_solve(r,z);
        for(size_t k=0;k<b.size();++k)x[k]+=z[k];multiply(x,y);
        for(size_t k=0;k<b.size();++k)r[k]=b[k]-y[k];coarse(r,z);
        for(size_t k=0;k<b.size();++k)x[k]+=z[k];
    }
};
struct StorageDependencyOrder {std::vector<int>offsets,rows,position;};
StorageDependencyOrder storage_dependency_order(size_t n,const std::vector<FlowEdge>&edges,const std::vector<double>&qa,const std::vector<double>&qb,bool trace) {
    // Condense the actual Jacobian dependency graph in source-to-sink order.
    // Nonlinear block prediction leaves every row in the final global check.
    // Both DFS passes are iterative to avoid terrain-size recursion depth.
    std::vector<std::vector<int>>forward(n),reverse(n);
    auto arc=[&](int from,int to){forward[from].push_back(to);reverse[to].push_back(from);};
    for(size_t k=0;k<edges.size();++k){const auto&e=edges[k];if(e.b<0)continue;if(qa[k]!=0)arc(e.a,e.b);if(qb[k]!=0)arc(e.b,e.a);}
    std::vector<uint8_t>seen(n);std::vector<int>finish;finish.reserve(n);
    std::vector<std::pair<int,size_t>>stack;stack.reserve(n);
    for(size_t start=0;start<n;++start)if(!seen[start]){
        seen[start]=1;stack.push_back({int(start),0});
        while(!stack.empty()){
            const int k=stack.back().first;auto&next=stack.back().second;
            if(next<forward[k].size()){const int j=forward[k][next++];if(!seen[j]){seen[j]=1;stack.push_back({j,0});}}
            else {finish.push_back(k);stack.pop_back();}
        }
    }
    std::vector<int>component(n,-1),sizes,work;work.reserve(n);
    for(auto it=finish.rbegin();it!=finish.rend();++it)if(component[*it]<0){
        const int id=int(sizes.size());sizes.push_back(0);component[*it]=id;work.push_back(*it);
        while(!work.empty()){const int k=work.back();work.pop_back();++sizes[id];for(int j:reverse[k])if(component[j]<0){component[j]=id;work.push_back(j);}}
    }
    if(trace){size_t small=0,large=0;int biggest=0;for(int size:sizes){if(size<=8)small+=size;else large+=size;biggest=std::max(biggest,size);}std::cerr<<"local-water dependency components="<<sizes.size()<<" rows_in_size_le8="<<small<<" other_rows="<<large<<" biggest="<<biggest<<std::endl;}
    StorageDependencyOrder result;result.offsets.push_back(0);for(int size:sizes)result.offsets.push_back(result.offsets.back()+size);result.rows.resize(n);auto cursor=result.offsets;
    for(size_t k=0;k<n;++k)result.rows[cursor[component[k]]++]=int(k);result.position.resize(n);for(size_t k=0;k<n;++k)result.position[result.rows[k]]=int(k);return result;
}
double dot(const std::vector<double>&a,const std::vector<double>&b){double s=0;for(size_t k=0;k<a.size();++k)s+=a[k]*b[k];return s;}

bool dependency_linear_solve(const std::vector<double>&diagonal,const std::vector<FlowEdge>&edges,
        const std::vector<double>&qa,const std::vector<double>&qb,const std::vector<std::vector<int>>&incident,
        const std::vector<double>&residual,std::vector<double>&delta) {
    const auto dependency=storage_dependency_order(diagonal.size(),edges,qa,qb,false);
    delta.assign(diagonal.size(),0.);bool valid=true;
    auto row_rhs=[&](int j,int first,int last,auto&&add) {
        if(!(diagonal[j]>0) || !std::isfinite(diagonal[j])){valid=false;return 0.;}
        double value=-residual[j];
        for(int ei:incident[j]){const auto&e=edges[ei];const int other=e.a==j?e.b:e.a;
            const double coefficient=e.a==j?qb[ei]:-qa[ei];if(other<0 || coefficient==0)continue;
            const int position=dependency.position[other];
            if(position<first)value-=coefficient*delta[other];
            else if(position>=last){valid=false;return 0.;}
            else add(position-first,coefficient/diagonal[j]);
        }
        return value/diagonal[j];
    };
    for(size_t block=1;block<dependency.offsets.size();++block){
        const int first=dependency.offsets[block-1],last=dependency.offsets[block],size=last-first;
        if(size==1){const int j=dependency.rows[first];double own=1;const double value=row_rhs(j,first,last,[&](int,double a){own+=a;});if(!valid || own==0)return false;delta[j]=value/own;if(!std::isfinite(delta[j]))return false;continue;}
        if(size<=8){using Matrix=Eigen::Matrix<double,8,8>;using Vector=Eigen::Matrix<double,8,1>;Matrix matrix=Matrix::Identity();Vector rhs=Vector::Zero();
            for(int row=0;row<size;++row)rhs[row]=row_rhs(dependency.rows[first+row],first,last,[&](int col,double a){matrix(row,col)+=a;});
            if(!valid)return false;const Vector answer=matrix.partialPivLu().solve(rhs);if(!answer.allFinite())return false;
            for(int row=0;row<size;++row)delta[dependency.rows[first+row]]=answer[row];
        }else{using Sparse=Eigen::SparseMatrix<double,Eigen::ColMajor,int>;std::vector<Eigen::Triplet<double,int>>entries;Eigen::VectorXd rhs(size);
            for(int row=0;row<size;++row){entries.emplace_back(row,row,1);rhs[row]=row_rhs(dependency.rows[first+row],first,last,[&](int col,double a){entries.emplace_back(row,col,a);});}
            if(!valid)return false;Sparse matrix(size,size);matrix.setFromTriplets(entries.begin(),entries.end());matrix.makeCompressed();Eigen::SparseLU<Sparse,Eigen::COLAMDOrdering<int>>solver;
            solver.analyzePattern(matrix);solver.factorize(matrix);if(solver.info()!=Eigen::Success)return false;const Eigen::VectorXd answer=solver.solve(rhs);if(solver.info()!=Eigen::Success || !answer.allFinite())return false;
            for(int row=0;row<size;++row)delta[dependency.rows[first+row]]=answer[row];
        }
    }
    return true;
}
}

std::array<double,3> local_water_block_linear_probe(){
    std::array<double,3>result{0,0,1};
    for(int sample=0;sample<2;++sample){const int n=sample?12:6;std::vector<FlowEdge>edges;std::vector<double>qa,qb;Eigen::MatrixXd matrix=Eigen::MatrixXd::Zero(n,n);Eigen::VectorXd known(n);
        if(!sample){for(auto pair:{std::pair<int,int>{0,1},{1,2},{2,3},{3,4},{4,5},{5,-1}})edges.push_back({pair.first,pair.second,-1,false,0,1});qa={2,3,4,5,2,1.5};qb={0,-2,0,-6,0,0};
            matrix(0,0)=2.001;matrix(1,0)=-2;matrix(1,1)=13;matrix(1,2)=-2;matrix(2,1)=-3;matrix(2,2)=6.2;matrix(3,2)=-4;matrix(3,3)=10005;matrix(3,4)=-6;matrix(4,3)=-5;matrix(4,4)=8.05;matrix(5,4)=-2;matrix(5,5)=4.5;known<<2,-.3,4.2,7,-.2,3.1;
        }else{for(int j=0;j<n;++j){matrix(j,j)=.05+.1*j+(j>0?.8:0)+(j+1<n?1.7:0);known[j]=std::sin(.7*j)+.2*j;if(j+1<n){edges.push_back({j,j+1,-1,false,0,1});qa.push_back(1.7);qb.push_back(-.8);matrix(j,j+1)=-.8;matrix(j+1,j)=-1.7;}}}
        const Eigen::VectorXd rhs=-(matrix*known);std::vector<double>diagonal(n),residual(n),answer;std::vector<std::vector<int>>incident(n);
        for(int j=0;j<n;++j){diagonal[j]=matrix(j,j);residual[j]=rhs[j];}for(size_t ei=0;ei<edges.size();++ei){incident[edges[ei].a].push_back(int(ei));if(edges[ei].b>=0)incident[edges[ei].b].push_back(int(ei));}
        if(!dependency_linear_solve(diagonal,edges,qa,qb,incident,residual,answer)){result[sample]=INFINITY;result[2]=0;continue;}
        for(int j=0;j<n;++j)result[sample]=std::max(result[sample],std::fabs(answer[j]-known[j]));
    }
    return result;
}

std::array<double,3> local_water_precision_probe(double datum){return EdgeCurve{datum-1,datum-1,100,100,50,.035}.flux(Head(datum,1e-12),Head(datum));}
std::array<double,3> local_water_empty_storage_probe() {
    std::vector<std::unique_ptr<VolumeCurve>> geometry;
    geometry.push_back(std::make_unique<VolumeCurve>(std::vector<VolumeCurve::Tri>{{100., 101., 102., 1.}}));
    geometry.push_back(std::make_unique<VolumeCurve>(std::vector<VolumeCurve::Tri>{{100.001, 101., 102., 1.}}));
    const std::vector<std::vector<int>> members{{0, 1}, {}};
    const std::vector<std::vector<double>> minima(2);
    const std::vector<double> bottom{100., 100.001};
    const CompositeStorage storage{geometry, members, bottom, minima};
    std::vector<Head> heads(2);
    std::vector<double> volumes(2);
    double error = 0;
    if (!storage.scatter(0, Head(100.002), 0., volumes, heads, error)) {
        throw std::runtime_error("test dry scatter below the accepted volume tolerance");
    }
    return {heads[0] - Head(bottom[0]), heads[1] - Head(bottom[1]), volumes[0] + volumes[1]};
}
std::array<double,3> local_face_flux(const LocalMesh&m,int face,double ah,double al,double bh,double bl,double n){
    if(face<0 || face>=int(m.faces.size()) || !(n>0) || !std::isfinite(ah+al+bh+bl))throw std::invalid_argument("local face flux: invalid physical face or heads");
    const auto&f=m.faces[face];const double a=m.nodes[f.u].rock+m.nodes[f.u].soil,b=m.nodes[f.v].rock+m.nodes[f.v].soil;
    const EdgeCurve geometry{std::min(a,b),std::max(a,b),f.length,std::hypot(f.length,a-b),std::max(1e-3,f.distance),n};if(f.b<0){const auto q=geometry.outlet(Head(ah,al));return {q.first,q.second,0};}return geometry.flux(Head(ah,al),Head(bh,bl));
}
std::vector<int> local_portal_cells(const LocalMesh& m,const std::vector<double>& bottom) {
    std::vector<int> cell_at(m.nodes.size(),-1);
    std::vector<double> best_floor(m.nodes.size(),-INFINITY),best_dist(m.nodes.size(),INFINITY);
    for(const auto&t:m.triangles)for(int k:{t.a,t.b,t.c}){
        const auto&node=m.nodes[k];const auto&cell=m.cells[t.cell];
        const double distance=std::hypot(node.x-cell.x,node.z-cell.z);
        if(bottom[t.cell]>best_floor[k] || (bottom[t.cell]==best_floor[k] && distance<best_dist[k])){
            cell_at[k]=t.cell;best_floor[k]=bottom[t.cell];best_dist[k]=distance;
        }
    }
    return cell_at;
}

LocalWaterResult local_water(const LocalMesh&m,const LocalWaterForcing&w,const Config&c,const std::vector<int>&snapshots,double initial_depth,double max_step,const std::function<void(int,double,double)>&progress,const std::function<void(int,const std::vector<double>&,const std::vector<double>&,const std::vector<int>&,double,const std::vector<double>&,double)>&day_frame,const std::atomic<bool>* cancel) {
    if(cancel && cancel->load(std::memory_order_relaxed))return {};
    const auto setup_start=std::chrono::steady_clock::now();
    const size_t nc=m.cells.size(),nd=w.rain_mm.size();
    if(!m.hydraulic)throw std::invalid_argument("local water: build hydraulic_mesh() after terrain evolution");
    if(!nc || nd!=w.temp_c.size() || w.reference_temp_c.empty() || !(w.climate_rain_mm>0 && w.day_seconds>0 && max_step>0 && initial_depth>=0) || w.seep_m_day.size()!=LI_COUNT)
        throw std::invalid_argument("local water: invalid source forcing or material scenarios");
    if(c.has("local.passage_side_m") && !w.source_passages)
        throw std::invalid_argument("local water: finite formation requires its source passage network");
    w.validate_antecedent();
    for(double v:w.rain_mm)if(!(v>=0) || !std::isfinite(v))throw std::invalid_argument("local water: invalid rainfall");
    for(int day:snapshots)if(day<0 || day>=int(nd))throw std::invalid_argument("local water: snapshot day outside forcing");
    if(!(w.duration_seconds>=0) || !std::isfinite(w.duration_seconds) || (w.duration_seconds>0 && !snapshots.empty()))throw std::invalid_argument("local water: bounded interval requires finite duration and no end-of-day snapshots");
    const double solve_start=w.start_day*w.day_seconds+w.start_seconds;
    double solve_stop=w.duration_seconds>0?std::min(nd*w.day_seconds,solve_start+w.duration_seconds):nd*w.day_seconds;
    if (w.end_at_moment) {
        solve_stop=w.moment_day*w.day_seconds+w.moment_seconds;
        if (w.moment_day<0 || size_t(w.moment_day)>=nd || !(w.moment_seconds>=0 && w.moment_seconds<w.day_seconds) ||
                solve_stop<solve_start || w.duration_seconds!=0 || !snapshots.empty()) {
            throw std::invalid_argument("local water: invalid absolute replay endpoint");
        }
    }
    const bool scc_linear=c.get("local.water_scc_linear",LOCAL_WATER_SCC_LINEAR_DEFAULT)!=0;
    const bool resolve_wetting_front=c.get("watershed.direct_formation",0)>=2;
    const bool exact_cache=c.get("local.water_exact_evaluation_cache",LOCAL_WATER_EXACT_CACHE_DEFAULT)!=0;
    const int evaluation_threads=std::clamp(int(c.get("local.water_threads",1)),1,32);
    auto independent=[&](size_t count,auto&&fn){
        if(evaluation_threads==1 || count<64){fn(size_t(0),count);return;}
        const int chunks=evaluation_threads*8;
        parallel_for(chunks,evaluation_threads,[&](int chunk){fn(count*size_t(chunk)/size_t(chunks),count*size_t(chunk+1)/size_t(chunks));});
    };
    const double manning=c.get("hydro.reach_manning_n"),lapse=w.lapse_c_km;
    std::vector<std::unique_ptr<VolumeCurve>> geometry(nc);
    auto curve=[&](int cell)->const VolumeCurve& {
        if(!geometry[cell]){std::vector<VolumeCurve::Tri>triangles;for(int k:m.cells[cell].triangles){const auto&t=m.triangles[k];triangles.push_back({m.nodes[t.a].rock+m.nodes[t.a].soil,m.nodes[t.b].rock+m.nodes[t.b].soil,m.nodes[t.c].rock+m.nodes[t.c].soil,t.area});}geometry[cell]=std::make_unique<VolumeCurve>(std::move(triangles));}
        return *geometry[cell];
    };
    std::vector<EdgeCurve> face_geometry;std::vector<std::vector<int>> incident(nc);
    for(size_t k=0;k<m.faces.size();++k){const auto&f=m.faces[k];const double a=m.nodes[f.u].rock+m.nodes[f.u].soil,b=m.nodes[f.v].rock+m.nodes[f.v].soil;face_geometry.push_back({std::min(a,b),std::max(a,b),f.length,std::hypot(f.length,b-a),std::max(1e-3,f.distance),manning});incident[f.a].push_back(int(k));if(f.b>=0)incident[f.b].push_back(int(k));}
    std::vector<double>bottom(nc),annual(nc),rain(nc),pet(nc),height(nc),bfi(nc);std::vector<int>lith(nc),pure_lith(nc,-1),receiver(nc,-1),spring(nc,-1),bin(nc);std::vector<uint8_t>sink(nc),active(nc),visited(nc);
    std::vector<std::array<std::unique_ptr<VolumeCurve>,LI_COUNT>>wet_material(nc);std::vector<uint8_t>material_ready(nc);
    auto seep_area=[&](int k,Head head){const double area=curve(k).at(head)[1];if(area<=0)return 0.;if(pure_lith[k]>=0)return w.seep_m_day[pure_lith[k]]*area;
        if(!material_ready[k]){std::array<std::vector<VolumeCurve::Tri>,LI_COUNT>triangles;for(const auto&p:material_triangles(m,k))triangles[p.lith].push_back(p.bed);for(int li=0;li<LI_COUNT;++li)if(!triangles[li].empty())wet_material[k][li]=std::make_unique<VolumeCurve>(std::move(triangles[li]));material_ready[k]=1;}
        double loss=0;for(int li=0;li<LI_COUNT;++li)if(wet_material[k][li])loss+=w.seep_m_day[li]*wet_material[k][li]->at(head)[1];return loss;};
    double minheight=1e100,maxheight=-1e100,mean_ro=0,total_area=0;
    independent(nc,[&](size_t first,size_t last){for(size_t k=first;k<last;++k) {
        const auto&cell=m.cells[k];bottom[k]=curve(int(k)).z.front();sink[k]=!w.source_passages && c.get("surface.karst",0)!=0;
        for(int j:cell.triangles){const auto&t=m.triangles[j];for(int node:{t.a,t.b,t.c}){const auto&v=m.nodes[node];const double a=t.area/3;annual[k]+=a*v.runoff_mm/1000;rain[k]+=a*v.rain_mm/cell.area/1000;pet[k]+=a*v.pet_mm/cell.area/1000;height[k]+=a*(v.rock+v.soil)/cell.area;bfi[k]+=a*v.bfi/cell.area;}}
        const auto pieces=material_triangles(m,int(k));std::array<double,LI_COUNT>areas{};int count=0,only=-1;for(const auto&p:pieces)areas[p.lith]+=p.bed.area;
        const double area_roundoff=64*std::numeric_limits<double>::epsilon()*std::max(size_t(1),pieces.size())*cell.area;
        double other=0;for(int li=0;li<LI_COUNT;++li)if(li!=LI_LIME)other+=areas[li];sink[k]&=other<=area_roundoff;
        lith[k]=int(std::max_element(areas.begin(),areas.end())-areas.begin());for(int li=0;li<LI_COUNT;++li)if(areas[li]>area_roundoff){++count;only=li;}if(count==1)pure_lith[k]=only;
        // Inherit the source's conceptual fast-path classification. Surface
        // capacity at these openings is assembled with the return constraint
        // below; underground conduit volume and finite resistance are unresolved.
    }});
    for(size_t k=0;k<nc;++k){minheight=std::min(minheight,height[k]);maxheight=std::max(maxheight,height[k]);mean_ro+=annual[k];total_area+=m.cells[k].area;}
    auto specs=w.finite_pipes;
    std::vector<std::vector<CoveredPatch>> source_cover;
    const bool with_cover=std::any_of(specs.begin(),specs.end(),[](const auto&p){return p.covered_flux_m_s!=0;});
    if(with_cover)source_cover.resize(specs.size());
    if(w.source_passages){
        if(!w.closed_return_cells.empty())throw std::invalid_argument("local water: source passages and legacy closures cannot share a run");
        const auto cell_at=local_portal_cells(m,bottom);
        std::set<std::pair<int,int>> seen;
        for(auto&spec:specs){
            const int a=spec.inlet_node,b=spec.spring_node;
            if(a<0 || b<0 || size_t(a)>=cell_at.size() || size_t(b)>=cell_at.size() || a==b || !seen.emplace(a,b).second)
                throw std::invalid_argument("local water: invalid source passage endpoints");
            spec.inlet=cell_at[a];spec.spring=cell_at[b];
            const auto&u=m.nodes[a];const auto&v=m.nodes[b];
            if(spec.inlet<0 || spec.spring<0 || (spec.inlet==spec.spring && spec.covered_flux_m_s==0) ||
               !(spec.mapped_length_m+1e-7>=std::hypot(u.x-v.x,u.z-v.z,u.rock+u.soil-v.rock-v.soil)))
                throw std::invalid_argument("local water: source conduit needs distinct resolved controls and a valid length");
        }
        if(with_cover){
            struct Membership {int owner,next;double weight,soil;};
            std::vector<int> first(m.nodes.size(),-1);std::vector<Membership> membership;
            std::vector<std::map<int,CoveredPatch>> shares(specs.size());
            for(size_t i=0;i<specs.size();++i){const auto& spec=specs[i];const size_t count=spec.covered_nodes.size();
                if((!spec.covered_weights.empty() && spec.covered_weights.size()!=count) ||
                   (!spec.covered_soil_per_area.empty() && spec.covered_soil_per_area.size()!=count))
                    throw std::invalid_argument("local water: inconsistent source cover weights");
                for(size_t j=0;j<count;++j){const int k=spec.covered_nodes[j];
                    if(k<0 || size_t(k)>=first.size() || spec.covered_flux_m_s<=0)throw std::invalid_argument("local water: invalid source cover node");
                    const double weight=spec.covered_weights.empty()?1.:spec.covered_weights[j];
                    const double soil=spec.covered_soil_per_area.empty()?weight*m.nodes[k].soil:spec.covered_soil_per_area[j];
                    if(!(weight>0 && weight<=1 && soil>=0 && std::isfinite(soil)))throw std::invalid_argument("local water: invalid source cover weight or sediment");
                    double total=weight,stock=soil;
                    for(int p=first[k];p>=0;p=membership[p].next){
                        if(membership[p].owner==int(i))throw std::invalid_argument("local water: duplicate source cover node");
                        total+=membership[p].weight;stock+=membership[p].soil;
                    }
                    if(total>1.+1e-12 || stock>m.nodes[k].soil+1e-11*std::max(1.,m.nodes[k].soil))
                        throw std::invalid_argument("local water: source cover exceeds physical area or sediment inventory");
                    membership.push_back({int(i),first[k],weight,soil});first[k]=int(membership.size()-1);
                }
            }
            for(size_t ti=0;ti<m.triangles.size();++ti){
                const auto&t=m.triangles[ti];const int vertex[]={t.a,t.b,t.c};
                for(int j=0;j<3;++j){
                    for(int p=first[vertex[j]];p>=0;p=membership[p].next){const auto& share=membership[p];
                        auto&part=shares[share.owner][t.cell];part.cell=t.cell;part.area+=t.area*share.weight/3;part.soil_m3+=t.area*share.soil/3;
                        if(part.polygons.empty() || part.polygons.back().first!=int(ti))part.polygons.emplace_back(int(ti),std::array<double,3>{});
                        part.polygons.back().second[j]=share.weight;
                    }
                }
            }
            for(size_t i=0;i<specs.size();++i)for(auto& item:shares[i]){
                auto&part=item.second;
                if(std::fabs(part.area-m.cells[part.cell].area)<=1e-12*m.cells[part.cell].area)part.polygons.clear();
                source_cover[i].push_back(std::move(part));
            }
        }
    }
    std::vector<double>filled(nc,1e100),acc=annual;std::vector<int>order;using Item=std::pair<double,int>;std::priority_queue<Item,std::vector<Item>,std::greater<Item>>heap;
    for(size_t j=0;j<m.faces.size();++j){const auto&f=m.faces[j];if(f.b<0 && face_geometry[j].lo<filled[f.a]){filled[f.a]=std::max(bottom[f.a],face_geometry[j].lo);heap.push({filled[f.a],f.a});}}
    while(!heap.empty()){const auto[h,k]=heap.top();heap.pop();if(visited[k])continue;visited[k]=1;order.push_back(k);for(int fi:incident[k]){const auto&f=m.faces[fi];const int j=f.a==k?f.b:f.a;if(j<0 || visited[j])continue;const double next=std::max({bottom[j],h+1e-8*f.distance,face_geometry[fi].lo});if(next<filled[j]){filled[j]=next;receiver[j]=k;heap.push({filled[j],j});}}}
    if(order.size()!=nc)throw std::runtime_error("local water: disconnected computational domain");
    for(auto it=order.rbegin();it!=order.rend();++it)if(receiver[*it]>=0)acc[receiver[*it]]+=acc[*it];
    const double rbar=mean_ro/total_area,channel_area=c.get("hydro.stream_min_km2",.3)*1e6;
    for(int k:order){const int r=receiver[k];spring[k]=sink[k]?(r<0?-1:(sink[r]?spring[r]:r)):-1;active[k]=!sink[k] && (acc[k]/std::max(1e-9,rbar)>=channel_area || filled[k]-bottom[k]>1e-3);}
    // Every actual return spring owns a surface inventory, including springs
    // below the river-classification threshold. Do not bypass their storage.
    for(size_t k=0;k<nc;++k)if(sink[k] && spring[k]>=0)active[spring[k]]=1;
    if(w.source_passages)for(const auto&p:specs){active[p.inlet]=1;active[p.spring]=1;}
    std::vector<int>basin(nc);for(int k:order)basin[k]=receiver[k]>=0?basin[receiver[k]]:k;
    std::set<int>selected;std::vector<uint8_t>included(nc,1);
    if(!w.study_points.empty()) {
        if(w.study_points.size()%2)throw std::invalid_argument("local water: invalid study points");
        auto delivered=annual;for(auto it=order.rbegin();it!=order.rend();++it){const int k=*it,r=sink[k]?spring[k]:receiver[k];if(r>=0)delivered[r]+=delivered[k];if(sink[k])delivered[k]=0;}
        int main=-1;for(size_t k=0;k<nc;++k)if(receiver[k]<0 && !sink[k] && (main<0 || delivered[k]>delivered[main]))main=int(k);
        if(main>=0 && w.include_largest_surface_basin)selected.insert(basin[main]);
        for(size_t p=0;p<w.study_points.size();p+=2){const double x=w.study_points[p],z=w.study_points[p+1];int best=-1;double distance=1e100;
            for(size_t k=0;k<nc;++k){const auto&cell=m.cells[k];const double d=std::hypot(cell.x-x,cell.z-z);bool inside=false;
                for(int ti:cell.triangles){const auto&t=m.triangles[ti];const auto&a=m.nodes[t.a];const auto&b=m.nodes[t.b];const auto&c=m.nodes[t.c];auto cross=[&](const LocalNode&p,const LocalNode&q){return(q.x-p.x)*(z-p.z)-(q.z-p.z)*(x-p.x);};const double ca=cross(a,b),cb=cross(b,c),cc=cross(c,a),eps=1e-8*t.area;if(std::min({ca,cb,cc})>=-eps || std::max({ca,cb,cc})<=eps){inside=true;break;}}
                if(inside){best=int(k);break;}if(d<distance){distance=d;best=int(k);}}
            if(best>=0)selected.insert(basin[best]);}
        for(int root:w.extra_basins){if(root<0 || root>=int(nc) || basin[root]!=root)throw std::invalid_argument("local water: invalid extra basin");selected.insert(root);}
        bool changed=true;while(changed){changed=false;for(size_t k=0;k<nc;++k)if(sink[k] && spring[k]>=0 && selected.count(basin[k])!=selected.count(basin[spring[k]])){changed|=selected.insert(basin[k]).second;changed|=selected.insert(basin[spring[k]]).second;}
            if(w.source_passages)for(const auto&p:specs)if(selected.count(basin[p.inlet])!=selected.count(basin[p.spring])){
                changed|=selected.insert(basin[p.inlet]).second;changed|=selected.insert(basin[p.spring]).second;
            }
            if(w.source_passages && with_cover)for(size_t i=0;i<specs.size();++i)for(const auto&p:source_cover[i]){
                if(selected.count(basin[p.cell])!=selected.count(basin[specs[i].spring])){
                    changed|=selected.insert(basin[p.cell]).second;changed|=selected.insert(basin[specs[i].spring]).second;
                }
            }
        }
        for(size_t k=0;k<nc;++k)included[k]=selected.count(basin[k])!=0;
    }else for(size_t k=0;k<nc;++k)if(receiver[k]<0)selected.insert(int(k));
    for(size_t k=0;k<nc;++k)active[k]&=included[k];
    const auto initial_active=active;for(const auto&f:m.faces)if(f.b>=0 && included[f.a] && included[f.b]){if(initial_active[f.a] && !sink[f.b])active[f.b]=1;if(initial_active[f.b] && !sink[f.a])active[f.a]=1;}
    // The existing catchment-response inputs belong to the geometrical stream,
    // basin and spring inlets. Activating a dry storage cell must not move its
    // catchment input, nor turn an unresolved hillslope into a new water source.
    // Freeze this source contract BEFORE any restart/numerical active-set hints.
    std::vector<int>runoff_inlet(nc,-1),source_offsets(nc+1),source_cells;
    for(int k:order)if(included[k]){runoff_inlet[k]=(active[k] || sink[k])?k:(receiver[k]>=0?runoff_inlet[receiver[k]]:-1);if(runoff_inlet[k]>=0)++source_offsets[runoff_inlet[k]+1];}
    std::vector<LocalPipeRecord> pipes;
    std::vector<CoveredStore> covered;
    std::vector<std::pair<int,double>> restart_excess;
    if(!w.closed_return_cells.empty() || !specs.empty()){
        std::set<int> pending(w.closed_return_cells.begin(),w.closed_return_cells.end());
        if(pending.size()!=w.closed_return_cells.size())
            throw std::invalid_argument("local water: duplicate fast-path return control");
        for(size_t si=0;si<specs.size();++si){
            const auto&spec=specs[si];
            const int s=spec.spring;
            if(w.source_passages && !included[s])continue;
            if(s<0 || s>=int(nc) || !included[s] || (!w.source_passages && !pending.insert(s).second) ||
               !(spec.side_m>0 && spec.manning_n>0 && spec.length_factor>=1 && spec.initial_m3>=0) ||
               !std::isfinite(spec.side_m+spec.manning_n+spec.length_factor+spec.initial_m3))
                throw std::invalid_argument("local water: invalid or repeated finite passage");
            int inlet=spec.inlet;
            if(inlet==-1){
                double best=-1;
                for(size_t k=0;k<nc;++k){
                    const int r=receiver[k];
                    if(r>=0 && spring[r]==s && spring[k]!=s && bottom[r]>bottom[s] && acc[k]>best){
                        inlet=r;best=acc[k];
                    }
                }
            }
            if(inlet<0 || inlet>=int(nc) || !included[inlet] || (!w.source_passages && spring[inlet]!=s) ||
               (spec.covered_flux_m_s==0 && !(bottom[inlet]>bottom[s])))
                throw std::invalid_argument("local water: finite passage requires a descending mapped intake");
            double length=w.source_passages?spec.mapped_length_m:0;
            for(int k=inlet;!w.source_passages && k!=s;){
                const int r=receiver[k];
                if(r<0)throw std::logic_error("local water: mapped passage does not reach its spring");
                const auto&a=m.cells[k];const auto&b=m.cells[r];
                length+=std::hypot(a.x-b.x,a.z-b.z,bottom[k]-bottom[r]);k=r;
            }
            LocalPipeRecord p;
            p.inlet=inlet;p.spring=s;p.order_index=int(si);p.inlet_z=bottom[inlet];p.spring_z=bottom[s];
            p.manning_n=spec.manning_n;
            if(w.source_passages){
                const auto&a=m.nodes[spec.inlet_node];const auto&b=m.nodes[spec.spring_node];
                p.inlet_node=spec.inlet_node;p.spring_node=spec.spring_node;
                p.inlet_to_cell_floor_m=a.rock+a.soil-p.inlet_z;p.spring_to_cell_floor_m=b.rock+b.soil-p.spring_z;
            }
            p.length_m=length*spec.length_factor;p.side_m=spec.side_m;p.capacity_m3=p.side_m*p.side_m*p.length_m;
            p.initial_m3=spec.initial_m3;
            if(spec.covered_flux_m_s!=0){
                if(!(spec.covered_flux_m_s>0 && spec.specific_yield>0 && spec.specific_yield<=m.porosity &&
                     spec.ground_speed_m_s>0) || !std::isfinite(spec.covered_flux_m_s+spec.specific_yield+spec.ground_speed_m_s))
                    throw std::invalid_argument("local water: invalid covered streambed material");
                CoveredStore store;store.flux_m_s=spec.covered_flux_m_s;store.yield=spec.specific_yield;
                if(w.source_passages)store.patches=std::move(source_cover[si]);
                else for(size_t k=0;k<nc;++k)if(sink[k] && spring[k]==s){
                    double soil=0;for(int ti:m.cells[k].triangles){const auto&t=m.triangles[ti];soil+=t.area*(m.nodes[t.a].soil+m.nodes[t.b].soil+m.nodes[t.c].soil)/3;}
                    if(soil>0)store.patches.push_back({int(k),m.cells[k].area,soil});
                }
                double stock_space=0;for(const auto&patch:store.patches){p.recharge_area_m2+=patch.area;stock_space+=patch.soil_m3;}
                if(!(stock_space>0 && p.recharge_area_m2>0))throw std::invalid_argument("local water: covered reach has no sediment inventory");
                p.covered=true;p.mean_cover_m=stock_space/p.recharge_area_m2;p.capacity_m3=0.;
                if((!spec.initial_patch_m3.empty() && spec.initial_patch_m3.size()!=store.patches.size()) ||
                   (p.initial_m3>0 && spec.initial_patch_m3.empty()))
                    throw std::invalid_argument("local water: covered restart needs the individual sediment pore inventories");
                for(size_t pi=0;pi<store.patches.size();++pi){
                    auto&part=store.patches[pi];const double thickness=part.soil_m3/part.area;
                    const auto&site=m.cells[part.cell];const auto&outlet=m.cells[s];
                    part.base_z=bottom[part.cell]-thickness;part.capacity=store.yield*part.soil_m3;
                    p.capacity_m3+=part.capacity;p.patch_capacity_m3.push_back(part.capacity);
                    part.tau=store.yield*thickness/store.flux_m_s+std::hypot(site.x-outlet.x,site.z-outlet.z)/spec.ground_speed_m_s;
                    if(!(part.tau>0))throw std::invalid_argument("local water: empty or zero-length covered store");
                    part.stock=spec.initial_patch_m3.empty()?0.:spec.initial_patch_m3[pi];
                    if(!(part.stock>=0 && part.stock<=part.capacity))throw std::invalid_argument("local water: invalid patch inventory");
                    store.stock+=part.stock;p.residence_s+=part.tau*part.area/p.recharge_area_m2;p.covered_cells.push_back(part.cell);
                }
                if(!std::isfinite(p.residence_s) || !(p.initial_m3>=0 && std::isfinite(p.initial_m3)) || (w.initial_volumes.empty() && p.initial_m3!=0))
                    throw std::invalid_argument("local water: invalid covered groundwater stock");
                if(std::fabs(store.stock-p.initial_m3)>std::max(1e-7,p.initial_m3*1e-10))
                    throw std::invalid_argument("local water: covered patch stocks differ from supplied total");
                // Capacity and filled stock use the same positive patch sums,
                // including at saturation. Each physical patch was validated.
                p.initial_m3=store.stock;store.record=p;covered.push_back(std::move(store));
                continue;
            }
            const double excess=p.initial_m3-p.capacity_m3;
            if(!(p.length_m>0 && excess<=std::max(1e-8,p.capacity_m3*1e-12)) || !std::isfinite(p.capacity_m3) ||
               (w.initial_volumes.empty() && p.initial_m3!=0.))
                throw std::invalid_argument("local water: invalid finite passage inventory or length");
            if(excess>0){restart_excess.emplace_back(inlet,excess);p.initial_m3=p.capacity_m3;}
            pipes.push_back(p);
        }
        std::set<int> found;
        for(size_t k=0;k<nc;++k){
            if(included[k] && sink[k] && spring[k]>=0 && pending.count(spring[k])){
                found.insert(spring[k]);
                sink[k]=0;
                spring[k]=-1;
                active[k]=1;
            }
        }
        if(found!=pending)throw std::invalid_argument("local water: unknown or unmodeled fast-path return control");
    }
    for(size_t k=0;k<nc;++k)source_offsets[k+1]+=source_offsets[k];
    source_cells.resize(source_offsets.back());auto source_cursor=source_offsets;
    for(size_t k=0;k<nc;++k)if(runoff_inlet[k]>=0)source_cells[source_cursor[runoff_inlet[k]]++]=int(k);
    std::vector<int>divide_faces;for(size_t k=0;k<m.faces.size();++k){const auto&f=m.faces[k];if(f.b>=0 && included[f.a]!=included[f.b])divide_faces.push_back(int(k));}
    const int bands=std::max(1,c.geti("rivers.bands")),nb=LI_COUNT*bands;std::vector<double>weight(nb),hsum(nb),bsum(nb);
    for(size_t k=0;k<nc;++k){bin[k]=lith[k]*bands+std::min(bands-1,int(bands*(height[k]-minheight)/std::max(1.0,maxheight-minheight)));weight[bin[k]]+=annual[k];hsum[bin[k]]+=annual[k]*height[k];bsum[bin[k]]+=annual[k]*bfi[k];}
    std::vector<std::vector<double>> response(nb,std::vector<double>(nd));const auto recession=c.list("water.recession_days");
    for(int b=0;b<nb;++b)if(weight[b]>0){const double bh=hsum[b]/weight[b],bf=std::clamp(bsum[b]/weight[b],0.0,1.0),tau=recession[std::clamp(b/bands-1,0,int(recession.size())-1)],af=1-std::exp(-1/c.get("rivers.quick_min_days")),as=1-std::exp(-1/std::max(1.0,tau));double snow=0,fast=0,slow=0;
        auto advance = [&](double rain_mm, double temperature) {
            const double t=temperature+lapse*(w.reference_height_m-bh)/1000;
            double liquid=rain_mm;
            if(t<=c.get("rivers.snow_t_c")){snow+=rain_mm;liquid=0.;}
            const double melt=std::min(snow,c.get("rivers.ddf_mm")*std::max(0.0,t-c.get("rivers.melt_t_c")));
            snow-=melt;liquid+=melt;
            fast+=(1-bf)*liquid/w.climate_rain_mm;slow+=bf*liquid/w.climate_rain_mm;
            const double released=af*fast+as*slow;
            fast*=1-af;slow*=1-as;
            return released;
        };
        for(size_t d=0;d<w.antecedent_rain_mm.size();++d)advance(w.antecedent_rain_mm[d],w.antecedent_temp_c[d]);
        for(size_t d=0;d<nd;++d)response[b][d]=advance(w.rain_mm[d],w.temp_c[d]);
    }
    std::vector<double>heat(nc);independent(nc,[&](size_t first,size_t last){for(size_t k=first;k<last;++k)for(double t:w.reference_temp_c)heat[k]+=std::pow(std::max(0.0,t+lapse*(w.reference_height_m-height[k])/1000),1.514);});
    LocalWaterResult result;result.snapshot_days=snapshots;std::sort(result.snapshot_days.begin(),result.snapshot_days.end());result.snapshot_days.erase(std::unique(result.snapshot_days.begin(),result.snapshot_days.end()),result.snapshot_days.end());
    std::unique_ptr<AcceptedBedload> sediment;
    if(!w.sediment_cells.empty())sediment=std::make_unique<AcceptedBedload>(m,w,result,manning);
    std::vector<int8_t> gauge;
    if(!w.bedload_gauge_faces.empty()){
        if(w.bedload_gauge_faces.size()!=w.bedload_gauge_signs.size() || !(w.grain_m>0 && w.skin_fraction>=0 && w.skin_fraction<=1))throw std::invalid_argument("bedload gauge: invalid material or orientation");
        gauge.resize(m.faces.size());for(size_t i=0;i<w.bedload_gauge_faces.size();++i){const int f=w.bedload_gauge_faces[i],sign=w.bedload_gauge_signs[i];
            if(f<0 || size_t(f)>=gauge.size() || gauge[f] || (sign!=1 && sign!=-1))throw std::invalid_argument("bedload gauge: invalid or repeated face");gauge[f]=int8_t(sign);}
    }
    result.full_domain_area_m2=total_area;result.selected_basins.assign(selected.begin(),selected.end());
    for(size_t k=0;k<nc;++k)if(included[k]){result.model_cells.push_back(int(k));result.modeled_area_m2+=m.cells[k].area;}
    if(w.start_day<0 || w.start_day>=int(nd) || (!w.initial_volumes.empty() && w.initial_volumes.size()!=nc))throw std::invalid_argument("local water: invalid restart date or inventory size");
    if((!w.initial_head_hi.empty() || !w.initial_head_lo.empty()) && (w.initial_head_hi.size()!=nc || w.initial_head_lo.size()!=nc))throw std::invalid_argument("local water: invalid compensated restart head size");
    if(!(w.start_seconds>=0 && w.start_seconds<w.day_seconds) || (w.start_seconds>0 && w.initial_volumes.empty()))
        throw std::invalid_argument("local water: fractional restart requires its physical inventory and an in-day time");
    result.runoff_inlet=runoff_inlet;
    auto& audit=result.region_audit;audit.cells=w.audit_cells;
    std::sort(audit.cells.begin(),audit.cells.end());
    if(std::adjacent_find(audit.cells.begin(),audit.cells.end())!=audit.cells.end())throw std::invalid_argument("local water: duplicate audit-region cell");
    std::vector<uint8_t>audit_member;
    if(!audit.cells.empty()){
        audit_member.resize(nc);
        for(int k:audit.cells){if(k<0 || k>=int(nc) || !included[k])throw std::invalid_argument("local water: audit region outside the physical solve domain");audit_member[k]=1;}
    }
    const auto physical_bottom=bottom;auto normal_active=active;
    std::vector<std::vector<int>>ground_members(nc),members(nc);
    std::vector<std::vector<double>>member_minimum(exact_cache?nc:0);
    std::vector<int>ground_rep(nc,-1),junction(nc,-1),ground_edge(nc,-1),spring_edge(nc,-1),storage_rep(nc,-1);
    std::vector<uint8_t>joined(nc);
    for(size_t k=0;k<nc;++k)if(included[k] && sink[k] && spring[k]>=0){const int s=spring[k];if(!included[s])throw std::runtime_error("local water: incomplete conduit domain");ground_members[s].push_back(int(k));if(ground_rep[s]<0)ground_rep[s]=int(k);normal_active[s]=1;}
    CompositeStorage storage{geometry,members,bottom,member_minimum,exact_cache};
    auto sum_cells=[](const std::vector<int>&cells,const std::vector<double>&values){double sum=0,error=0;for(int k:cells){const double y=values[k]-error,t=sum+y;error=(t-sum)-y;sum=t;}return sum;};
    auto group_minimum=[&](const std::vector<int>&cells){double h=INFINITY;for(int k:cells)h=std::min(h,physical_bottom[k]);return h;};
    std::vector<double>volume(nc,0);std::vector<Head>level;for(double h:physical_bottom)level.emplace_back(h);
    for(size_t i=0;i<pipes.size();++i){
        const auto&p=pipes[i];
        geometry.push_back(passage_storage(p));
        volume.push_back(p.initial_m3);level.emplace_back(p.spring_z);
        normal_active[p.inlet]=1;normal_active[p.spring]=1;
        face_geometry.push_back({p.spring_z,p.spring_z,p.side_m,p.side_m,p.length_m,p.manning_n,p.side_m});
    }
    for(const auto&store:covered)normal_active[store.record.spring]=1;
    if(!w.initial_volumes.empty())for(size_t k=0;k<nc;++k){const double v=w.initial_volumes[k];if(!(v>=0) || !std::isfinite(v) || (!included[k] && v>0) || (sink[k] && spring[k]<0 && v>0))throw std::invalid_argument("local water: invalid restart surface inventory");volume[k]=v;if(v>0 && !sink[k])normal_active[k]=1;}
    for(const auto&entry:restart_excess)volume[entry.first]+=entry.second;
    std::vector<uint8_t>checkpoint_active(nc);
    for(int k:w.initial_active){if(k<0 || k>=int(nc) || !included[k] || (sink[k] && (spring[k]<0 || ground_rep[spring[k]]!=k)))throw std::invalid_argument("local water: invalid storage-control representative");checkpoint_active[k]=1;if(!sink[k])normal_active[k]=1;}
    if(w.resolve_surface)for(size_t k=0;k<nc;++k)if(included[k] && !sink[k])normal_active[k]=1;
    for(size_t s=0;s<nc;++s)if(ground_rep[s]>=0){
        const int g=ground_rep[s];const double low=group_minimum(ground_members[s]);
        if(!w.initial_active.empty()){if(!checkpoint_active[s])throw std::invalid_argument("local water: return-spring control missing in checkpoint");joined[s]=!checkpoint_active[g];}
        else if(!w.initial_volumes.empty()){
            const double vg=sum_cells(ground_members[s],volume);const Head hg=w.initial_head_hi.empty()?storage.inverse(ground_members[s],low,vg,Head(low)):Head(w.initial_head_hi[g],w.initial_head_lo[g]);
            const Head hs=w.initial_head_hi.empty()?curve(int(s)).level(volume[s]):Head(w.initial_head_hi[s],w.initial_head_lo[s]);
            if(vg>1e-6 && hg-hs>1e-8)throw std::invalid_argument("local water: initial heads violate the one-way spring constraint");
            joined[s]=(vg==0 && hg>hs) || std::fabs(hg-hs)<=1e-8;
        }else joined[s]=low>=physical_bottom[s];
    }
    auto configure=[&](){
        members.assign(nc,{});bottom=physical_bottom;active=normal_active;std::fill(storage_rep.begin(),storage_rep.end(),-1);
        for(size_t s=0;s<nc;++s)if(ground_rep[s]>=0){active[s]=1;active[ground_rep[s]]=!joined[s];}
        for(size_t k=0;k<nc;++k)if(included[k]){const int rep=sink[k]?(spring[k]>=0?(joined[spring[k]]?spring[k]:ground_rep[spring[k]]):-1):int(k);storage_rep[k]=rep;if(rep>=0)members[rep].push_back(int(k));}
        for(size_t k=0;k<nc;++k){active[k]&=included[k];if(!members[k].empty())bottom[k]=group_minimum(members[k]);
            if(exact_cache){auto&blocks=member_minimum[k];blocks.clear();if(members[k].size()>=CompositeStorage::block_size){blocks.assign((members[k].size()+CompositeStorage::block_size-1)/CompositeStorage::block_size,INFINITY);for(size_t p=0;p<members[k].size();++p)blocks[p/CompositeStorage::block_size]=std::min(blocks[p/CompositeStorage::block_size],physical_bottom[members[k][p]]);}}
        }
        for(size_t i=0;i<pipes.size();++i){
            const auto&p=pipes[i];
            members[p.inlet].push_back(int(nc+i));
            bottom[p.inlet]=std::min(bottom[p.inlet],p.spring_z);
        }
    };configure();
    for(size_t r=0;r<nc;++r)if(active[r]){
        double stock=sum_cells(members[r],volume);Head h(bottom[r]);
        if(!w.initial_volumes.empty())h=w.initial_head_hi.empty()?storage.level(int(r),stock,h):Head(w.initial_head_hi[r],w.initial_head_lo[r]);
        else if(initial_depth>0 || std::isfinite(w.initial_level_z))h=std::isfinite(w.initial_level_z)?Head(std::max(bottom[r],w.initial_level_z)):Head(bottom[r])+initial_depth;
        if(!std::isfinite(h.hi+h.lo) || h<bottom[r])throw std::invalid_argument("local water: invalid initial control head");
        const bool dry_checkpoint=stock==0. && !w.initial_head_hi.empty();
        for(int k:members[r]){
            Head member=h;
            // 排空后入口的干床可以高于地下通道。按保存的各地表水头及通道干底恢复，和 scatter 的接受态相同。
            if(dry_checkpoint) member=size_t(k)<nc ? Head(w.initial_head_hi[k],w.initial_head_lo[k]) : Head(curve(k).z.front());
            if(!std::isfinite(member.hi+member.lo) || member<bottom[r]) throw std::invalid_argument("local water: invalid restart member head");
            const double geometric=curve(k).at(member)[0];
            if(!w.initial_volumes.empty() && std::fabs(geometric-volume[k])>std::max(1e-6,volume[k]*1e-8))
                throw std::invalid_argument("local water: restart head/surface-volume mismatch at control "+std::to_string(r)+", member "+std::to_string(k));
            if(w.initial_volumes.empty()) volume[k]=geometric;
            level[k]=member;
        }
    }
    auto covered_stock=[&](){double sum=0;for(const auto&s:covered)sum+=s.stock;return sum;};
    result.initial=std::accumulate(volume.begin(),volume.end(),0.0)+covered_stock();
    for(size_t i=0;i<pipes.size();++i)pipes[i].initial_m3=volume[nc+i];
    if(!audit.cells.empty())audit.initial=sum_cells(audit.cells,volume);
    result.conduit_return.assign(nc,-2);int next_junction=int(nc);
    for(size_t s=0;s<nc;++s)if(ground_rep[s]>=0)junction[s]=next_junction++;
    for(size_t k=0;k<nc;++k)if(included[k] && sink[k]){result.conduit_return[k]=spring[k];ground_edge[k]=int(result.ground_from.size());result.ground_from.push_back(int(k));result.ground_to.push_back(spring[k]>=0?junction[spring[k]]:-1);}
    for(size_t s=0;s<nc;++s)if(junction[s]>=0){spring_edge[s]=int(result.ground_from.size());result.ground_from.push_back(junction[s]);result.ground_to.push_back(int(s));}
    std::vector<int>finite_intake_edges,finite_return_edges;
    for(const auto&p:pipes){
        const int tank=next_junction++;
        finite_intake_edges.push_back(int(result.ground_from.size()));result.ground_from.push_back(p.inlet);result.ground_to.push_back(tank);
        finite_return_edges.push_back(int(result.ground_from.size()));result.ground_from.push_back(tank);result.ground_to.push_back(p.spring);
    }
    for(auto&store:covered){
        const int tank=next_junction++;
        for(auto&part:store.patches){
            part.log_edge=int(result.ground_from.size());result.ground_from.push_back(part.cell);result.ground_to.push_back(tank);
        }
        store.log_return=int(result.ground_from.size());result.ground_from.push_back(tank);result.ground_to.push_back(store.record.spring);
    }
    result.mean_ground_transfer_m3s.assign(result.ground_from.size(),0);
    result.mean_transfer_m3s.assign(m.faces.size(),0);result.mean_absolute_transfer_m3s.assign(m.faces.size(),0);result.face_from.resize(m.faces.size());result.face_to.resize(m.faces.size());
    for(size_t k=0;k<m.faces.size();++k){result.face_from[k]=m.faces[k].a;result.face_to[k]=m.faces[k].b;}
    std::vector<int>ids,index(nc,-1),cell_index(nc,-1),active_order;
    std::vector<FlowEdge>edges;std::vector<std::vector<int>>node_edges;
    std::unique_ptr<ILU>linear_solver;std::vector<Head>guess=level;
    auto rebuild=[&](){
        linear_solver.reset();configure();
        for(size_t r=0;r<nc;++r)if(active[r]){const auto&cells=members[r];Head h=guess[cells.front()];bool same=true;double v=0;for(int k:cells){same&=guess[k]==h;v+=curve(k).at(guess[k])[0];}if(!same)h=storage.level(int(r),v,guess[r]);for(int k:cells)guess[k]=h;}
        ids.clear();std::fill(index.begin(),index.end(),-1);for(size_t k=0;k<nc;++k)if(active[k]){index[k]=int(ids.size());ids.push_back(int(k));}
        for(size_t k=0;k<nc;++k)cell_index[k]=storage_rep[k]>=0?index[storage_rep[k]]:-1;
        edges.clear();for(size_t fi=0;fi<m.faces.size();++fi){const auto&f=m.faces[fi];const int a=cell_index[f.a],b=f.b>=0?cell_index[f.b]:-1;if(f.b<0){if(a>=0)edges.push_back({a,-1,int(fi),true,-1e100,1});continue;}if(!included[f.a] || !included[f.b])continue;
            if(a>=0 && b>=0){if(a!=b)edges.push_back({a,b,int(fi),false,-1e100,1});}
            else if(a>=0 && sink[f.b] && spring[f.b]<0)edges.push_back({a,-1,int(fi),false,physical_bottom[f.b],1});
            else if(b>=0 && sink[f.a] && spring[f.a]<0)edges.push_back({b,-1,int(fi),false,physical_bottom[f.a],-1});
        }
        for(size_t i=0;i<pipes.size();++i){
            const auto&p=pipes[i];
            edges.push_back({cell_index[p.inlet],cell_index[p.spring],int(m.faces.size()+i),true,p.spring_z,1});
        }
        node_edges.assign(ids.size(),{});for(size_t k=0;k<edges.size();++k){node_edges[edges[k].a].push_back(int(k));if(edges[k].b>=0)node_edges[edges[k].b].push_back(int(k));}
        active_order.clear();std::vector<uint8_t>seen(ids.size());for(int k:order)if(cell_index[k]>=0 && !seen[cell_index[k]]){seen[cell_index[k]]=1;active_order.push_back(cell_index[k]);}
    };rebuild();
    const bool trace_all=c.get("local.water_trace",0)!=0;
    const double trace_step=c.get("local.water_trace_max_dt_s",0);
    if(trace_all)std::cerr<<"local-water V4 cells="<<nc<<" controls="<<ids.size()<<" surface_faces="<<edges.size()<<" conduit_junctions="<<next_junction-int(nc)<<std::endl;
    using Clock=std::chrono::steady_clock;auto progress_time=Clock::now();
    double step=w.initial_step_seconds>0?std::min(max_step,w.initial_step_seconds):std::min(max_step,w.day_seconds);
    auto capture_moment=[&](int day){
        result.moment_day=day;result.moment_seconds=w.moment_seconds;
        result.moment_active=ids;result.moment_next_step_seconds=step;
        result.moment_volume.assign(volume.begin(),volume.begin()+nc);
        result.moment_stage.resize(nc);result.moment_low.resize(nc);
        for(size_t k=0;k<nc;++k){result.moment_stage[k]=level[k].hi;result.moment_low[k]=level[k].lo;}
        result.moment_flow.assign(m.faces.size(),0);
        for(const auto&e:edges){
            const auto q=edge_flux(e,face_geometry[e.face],level[ids[e.a]],e.b>=0?level[ids[e.b]]:Head(e.invert));
            if(size_t(e.face)<m.faces.size())result.moment_flow[e.face]=q[0]*e.orientation;
            else{
                const size_t i=size_t(e.face)-m.faces.size();
                pipes[i].moment_return_m3s=q[0];pipes[i].moment_m3=volume[nc+i];
            }
        }
        for(auto&store:covered){
            auto&p=store.record;
            p.moment_m3=store.stock;p.moment_return_m3s=0;p.moment_patch_m3.clear();
            for(const auto&part:store.patches){
                const double back=std::clamp((level[p.spring]-Head(part.base_z))*store.yield*part.area,0.,part.capacity);
                p.moment_return_m3s+=std::max(0.,part.stock-back)/part.tau;p.moment_patch_m3.push_back(part.stock);
            }
        }
    };
    auto minimum_sample=[&](){
        if(result.minimum_volume.empty()){result.minimum_volume.assign(volume.begin(),volume.begin()+nc);result.minimum_stage.resize(nc);result.minimum_low.resize(nc);for(size_t k=0;k<nc;++k){result.minimum_stage[k]=level[k].hi;result.minimum_low[k]=level[k].lo;}}
        else for(size_t k=0;k<nc;++k){result.minimum_volume[k]=std::min(result.minimum_volume[k],volume[k]);if(level[k]<Head(result.minimum_stage[k],result.minimum_low[k])){result.minimum_stage[k]=level[k].hi;result.minimum_low[k]=level[k].lo;}}
        ++result.minimum_sampled_states;
    };
    auto emit_frame=[&](int day,const std::vector<double>&high,const std::vector<int>&controls,double next_step,const std::vector<double>&low,double elapsed){
        if(pipes.empty())day_frame(day,high,volume,controls,next_step,low,elapsed);
        else day_frame(day,high,std::vector<double>(volume.begin(),volume.begin()+nc),controls,next_step,low,elapsed);
    };
    result.setup_seconds=std::chrono::duration<double>(Clock::now()-setup_start).count();
    for(size_t day=size_t(w.start_day);day<nd && day*w.day_seconds<solve_stop-1e-6;++day){
        std::array<double,9> gauge_day{};
        double elapsed=day==size_t(w.start_day)?w.start_seconds:0.,day_input=0,day_evap=0,day_seep=0,day_surface_out=0,day_ground_out=0,day_direct_out=0;int mode_rounds=0;
        const double interval_stop=std::min(w.day_seconds,solve_stop-day*w.day_seconds);
        if(result.minimum_sampled_states==0 && day>=size_t(std::max(0,w.evaluation_start_day)))minimum_sample();
        bool midday_saved=false;if(int(day)==w.moment_day && w.moment_seconds==elapsed)capture_moment(int(day));std::map<int,double>face_out;
        std::vector<double>evap_depth(nc);
        independent(nc,[&](size_t first,size_t last){for(size_t k=first;k<last;++k)if(included[k] && heat[k]>0)evap_depth[k]=pet[k]*std::pow(std::max(0.0,w.temp_c[day]+lapse*(w.reference_height_m-height[k])/1000),1.514)/heat[k];});
        while(elapsed<interval_stop-1e-6){
            if(cancel && cancel->load(std::memory_order_relaxed))return {};
            if(progress && std::chrono::duration<double>(Clock::now()-progress_time).count()>30){progress(int(day),std::accumulate(volume.begin(),volume.end(),0.0),elapsed);progress_time=Clock::now();}
            double stop=interval_stop;if(day>=size_t(std::max(0,w.evaluation_start_day)) && elapsed<w.day_seconds*.5-1e-6)stop=std::min(stop,w.day_seconds*.5);if(int(day)==w.moment_day && elapsed<w.moment_seconds-1e-6)stop=std::min(stop,w.moment_seconds);
            const double dt=std::min(step,stop-elapsed),fraction=dt/w.day_seconds;const size_t n=ids.size();
            const bool trace=trace_all || (trace_step>0. && dt<=trace_step);
            std::vector<double>old(n),input(n),loss(n),requested_loss(n),physical_input(nc),requested_evap(nc),requested_seep(nc);std::vector<Head>h(n);
            std::vector<double>runoff_source(nc);
            independent(nc,[&](size_t first,size_t last){for(size_t k=first;k<last;++k)if(included[k]){
                const double wet=curve(int(k)).at(level[k])[1],dry=std::clamp(1-wet/m.cells[k].area,0.0,1.0);
                runoff_source[k]=annual[k]*response[bin[k]][day]*dry*fraction;
                physical_input[k]=rain[k]*w.rain_mm[day]/w.climate_rain_mm*wet*fraction;
                requested_evap[k]=evap_depth[k]*fraction*wet;requested_seep[k]=seep_area(int(k),level[k])*fraction;
            }});
            const double generated_runoff=sum_cells(order,runoff_source),direct_precip=sum_cells(order,physical_input);
            // Each destination sums sources in ascending source-cell order,
            // independent of the number/order of worker threads and controls.
            independent(nc,[&](size_t first,size_t last){for(size_t k=first;k<last;++k)for(int p=source_offsets[k];p<source_offsets[k+1];++p)physical_input[k]+=runoff_source[source_cells[p]];});
            double direct=0,open_input=0;
            for(size_t k=0;k<nc;++k)if(included[k]){if(runoff_inlet[k]<0)direct+=runoff_source[k];if(sink[k] && spring[k]<0)open_input+=physical_input[k];}
            const double source_error=std::fabs(generated_runoff+direct_precip-sum_cells(order,physical_input)-direct);
            std::vector<double>cover_loss,cover_credit,cover_ratio;
            double returned_from_cover=0;
            if(!covered.empty()){
                cover_loss.resize(nc);cover_credit.resize(nc);cover_ratio.resize(nc);
                for(auto&store:covered){
                    const auto&p=store.record;
                    store.release=0;
                    for(auto&part:store.patches){
                        const int k=part.cell;const double thickness=part.soil_m3/part.area;
                        const double back=std::clamp((level[p.spring]-Head(part.base_z))*store.yield*part.area,0.,part.capacity);
                        part.release=std::max(0.,part.stock-back)*(-std::expm1(-dt/part.tau));
                        store.release+=part.release;
                        const Head underside(part.base_z),aquifer=underside+part.stock/(store.yield*part.area);
                        const double gate=thickness>0?std::clamp((level[k]-max_head(underside,aquifer))/thickness,0.,1.):0.;
                        const double cell_wet=curve(k).at(level[k])[1];
                        double wet_contact=cell_wet;
                        if(cell_wet>0 && !part.polygons.empty()){
                            wet_contact=0;
                            for(const auto& [ti,weights]:part.polygons){
                                const auto&t=m.triangles[ti];const auto&a=m.nodes[t.a];const auto&b=m.nodes[t.b];const auto&v=m.nodes[t.c];
                                const auto area=local_wet_vertex_areas(t,{a.rock+a.soil,b.rock+b.soil,v.rock+v.soil},level[k].hi+level[k].lo);
                                for(int j=0;j<3;++j)if(weights[j]>0)wet_contact+=area[j]*weights[j];
                            }
                        }
                        const double fraction=cell_wet>0?std::clamp(wet_contact/cell_wet,0.,1.):0.;
                        // Basal seepage already pays for part of the observed
                        // vertical flux; only the remaining rate feeds this store.
                        const double request=gate*std::max(0.,store.flux_m_s*dt*wet_contact-fraction*requested_seep[k]);
                        part.request_m3=std::min(request,std::max(0.,part.capacity-part.stock+part.release));
                        cover_loss[k]+=part.request_m3;
                    }
                    cover_credit[p.spring]+=store.release;returned_from_cover+=store.release;
                }
            }
            independent(n,[&](size_t first,size_t last){for(size_t j=first;j<last;++j){const int rep=ids[j];old[j]=sum_cells(members[rep],volume);h[j]=guess[rep];
                for(int k:members[rep])if(size_t(k)<nc){input[j]+=physical_input[k];requested_loss[j]+=requested_evap[k]+requested_seep[k];}
                if(!covered.empty())for(int k:members[rep])if(size_t(k)<nc){input[j]+=cover_credit[k];requested_loss[j]+=cover_loss[k];}
                loss[j]=std::min(requested_loss[j],old[j]+input[j]);
            }});
            if(dt>1 && std::accumulate(old.begin(),old.end(),0.0)==0 && std::accumulate(input.begin(),input.end(),0.0)>0){step=1;continue;}
            auto scalar=[&](int j,Head head) {
                const auto v=storage.at(ids[j],head,resolve_wetting_front);double f=v[0]-old[j]-input[j]+loss[j],derivative=v[1],gross=v[0]+old[j]+input[j]+loss[j];
                for(int ei:node_edges[j]){const auto&e=edges[ei];const auto&fg=face_geometry[e.face];const Head a=e.a==j?head:h[e.a],b=e.b==j?head:(e.b>=0?h[e.b]:Head(e.invert));const auto q_=edge_flux(e,fg,a,b);
                    gross+=dt*std::fabs(q_[0]);if(e.a==j){f+=dt*q_[0];derivative+=dt*q_[1];}else{f-=dt*q_[0];derivative-=dt*q_[2];}}
                return std::array<double,3>{f,derivative,gross};
            };
            auto local_root=[&](int j) {
                const double bottom_=bottom[ids[j]];Head lo(bottom_),hi=max_head(h[j],Head(bottom_)+1);
                if(scalar(j,lo)[0]>=0){h[j]=lo;return;}
                while(scalar(j,hi)[0]<0)hi=lo+2*(hi-lo);
                Head x=std::clamp(h[j],lo,hi),best=x;double error=INFINITY;
                for(int k=0;k<60;++k){const auto f=scalar(j,x);if(std::fabs(f[0])<error){best=x;error=std::fabs(f[0]);}if(std::fabs(f[0])<=1e-13*std::max(1.0,old[j]+input[j])+32*std::numeric_limits<double>::epsilon()*f[2])break;if(f[0]>0)hi=x;else lo=x;const Head next=f[1]>0?x-f[0]/f[1]:lo+(hi-lo)*.5;if(next==x)break;x=next>lo && next<hi?next:lo+(hi-lo)*.5;}
                h[j]=best;
            };
            // Warm-start along the receiving graph. Storing a whole step's
            // throughflow as the initial guess made a nearly steady river look
            // like a new flood on every step, forcing unnecessary tiny steps.
            auto smoothing_start=Clock::now();
            for(auto it=active_order.rbegin();it!=active_order.rend();++it)if(old[*it]<=0 || h[*it]<=bottom[ids[*it]]+1e-10)local_root(*it);
            result.smoothing_seconds+=std::chrono::duration<double>(Clock::now()-smoothing_start).count();
            std::vector<double>res(n),diag(n),capacity(n),qa(edges.size()),qb(edges.size()),q(edges.size()),scaling(n),evaluated_volume(exact_cache?n:0);
            std::vector<Head>evaluated_head(exact_cache?n:0);
            double merit=0;
            auto evaluate=[&](const std::vector<Head>&x,bool jacobian) {
                independent(edges.size(),[&](size_t first,size_t last){for(size_t j=first;j<last;++j){const auto&e=edges[j];const auto f=edge_flux(e,face_geometry[e.face],x[e.a],e.b>=0?x[e.b]:Head(e.invert));q[j]=f[0];if(jacobian){qa[j]=dt*f[1];qb[j]=dt*f[2];}}});
                independent(n,[&](size_t first,size_t last){for(size_t j=first;j<last;++j){const auto f=storage.at(ids[j],x[j],jacobian && resolve_wetting_front);double value=f[0]-old[j]-input[j]+loss[j],diagonal=std::max(1e-9,f[1]),scale=std::max(1.0,old[j]+input[j]);
                    // Incident edges retain the original ascending edge order.
                    // Rows are independent; every addition and the final norm
                    // reduction keep their serial floating-point order.
                    for(int ei:node_edges[j]){const auto&e=edges[ei];if(e.a==int(j)){value+=dt*q[ei];if(jacobian)diagonal+=qa[ei];}else{value-=dt*q[ei];if(jacobian)diagonal-=qb[ei];}if(jacobian)scale+=dt*std::fabs(q[ei]);}
                    res[j]=value;if(jacobian){capacity[j]=f[1];diag[j]=diagonal;scaling[j]=scale;if(exact_cache){evaluated_volume[j]=f[0];evaluated_head[j]=x[j];}}
                }});
                double norm=0;merit=0;for(size_t j=0;j<n;++j){const double r=res[j]/scaling[j];norm=std::max(norm,std::fabs(r));merit+=r*r;}return norm;
            };
            auto within_roundoff=[&](){for(size_t j=0;j<n;++j){const double v=exact_cache?evaluated_volume[j]:storage.at(ids[j],h[j])[0],tolerance_=1e-12*std::max(1.0,old[j]+input[j]+v)+64*std::numeric_limits<double>::epsilon()*scaling[j];if(exact_cache)++result.cached_storage_checks;if(std::fabs(res[j])>tolerance_)return false;}return true;};
            auto correct_dependency_block=[&](const StorageDependencyOrder&dependency,int first,int last){
                const int size=last-first;
                // Use sufficient subsets of the existing scalar/block stopping
                // rules below; the omitted gross-roundoff terms are nonnegative.
                // Every involved compensated head must be exactly unchanged.
                if(exact_cache){bool satisfied=true;
                    for(int p=first;p<last && satisfied;++p){const int j=dependency.rows[p];const double tolerance_=size==1?1e-13*std::max(1.0,old[j]+input[j]):1e-12*std::max(1.0,old[j]+input[j]+evaluated_volume[j]);
                        if(!(std::fabs(res[j])<=tolerance_) || h[j]!=evaluated_head[j]){satisfied=false;break;}
                        for(int ei:node_edges[j]){const auto&e=edges[ei];const int other=e.a==j?e.b:e.a;if(other>=0 && h[other]!=evaluated_head[other]){satisfied=false;break;}}
                    }
                    if(satisfied){result.cached_satisfied_smoother_rows+=size;return;}
                }
                if(size==1){const int j=dependency.rows[first];
                    const auto f=scalar(j,h[j]);if(std::fabs(f[0])>1e-13*std::max(1.0,old[j]+input[j])+32*std::numeric_limits<double>::epsilon()*f[2])local_root(j);return;}
                // Small feedback systems use stack-sized dense algebra; all
                // larger systems use the existing sparse algebra. This switch
                // bounds computational cost, not hydraulic size or storage.
                using Matrix=Eigen::Matrix<double,8,8>;using Vector=Eigen::Matrix<double,8,1>;
                std::vector<double>weight(size),diagonal(size);std::vector<Head>before(size);Eigen::VectorXd rhs(size),delta(size);
                for(int iteration=0;iteration<8;++iteration){
                    Matrix matrix=Matrix::Zero();Vector dense_rhs=Vector::Zero();std::vector<Eigen::Triplet<double,int>>entries;bool solved=true,valid=true;double old_merit=0;
                    for(int row=0;row<size;++row){const int j=dependency.rows[first+row];const auto f=scalar(j,h[j]);before[row]=h[j];diagonal[row]=f[1];weight[row]=std::max(1.0,f[2]);rhs[row]=-f[0];const double r=f[0]/weight[row];old_merit+=r*r;const double v=storage.at(ids[j],h[j])[0];solved&=std::fabs(f[0])<=1e-12*std::max(1.0,old[j]+input[j]+v)+64*std::numeric_limits<double>::epsilon()*f[2];valid&=f[1]>0;}
                    if(solved || !valid)return;
                    for(int row=0;row<size;++row){const int j=dependency.rows[first+row];if(size<=8)matrix(row,row)=1;else entries.emplace_back(row,row,1);
                        for(int ei:node_edges[j]){const auto&e=edges[ei];const int other=e.a==j?e.b:e.a;if(other<0)continue;const int position=dependency.position[other];if(position<first || position>=last)continue;const int column=position-first;
                            const auto f=edge_flux(e,face_geometry[e.face],h[e.a],e.b>=0?h[e.b]:Head(e.invert));const double value=dt*(e.a==j?f[2]:-f[1])/diagonal[row];if(size<=8)matrix(row,column)+=value;else if(value!=0)entries.emplace_back(row,column,value);}
                        rhs[row]/=diagonal[row];if(size<=8)dense_rhs[row]=rhs[row];}
                    if(size<=8){for(int row=size;row<8;++row)matrix(row,row)=1;const Vector answer=matrix.partialPivLu().solve(dense_rhs);delta=answer.head(size);}
                    else {using Sparse=Eigen::SparseMatrix<double,Eigen::ColMajor,int>;Sparse matrix_(size,size);matrix_.setFromTriplets(entries.begin(),entries.end());matrix_.makeCompressed();Eigen::SparseLU<Sparse,Eigen::COLAMDOrdering<int>>solver;solver.analyzePattern(matrix_);solver.factorize(matrix_);if(solver.info()!=Eigen::Success)return;delta=solver.solve(rhs);if(solver.info()!=Eigen::Success)return;}
                    if(!delta.allFinite())return;
                    bool accepted=false;double scale=1;
                    for(int line=0;line<18;++line){
                        for(int row=0;row<size;++row){const int j=dependency.rows[first+row];h[j]=max_head(Head(bottom[ids[j]]),before[row]+scale*delta[row]);}
                        double merit=0;for(int row=0;row<size;++row){const int j=dependency.rows[first+row];const double r=scalar(j,h[j])[0]/weight[row];merit+=r*r;}
                        if(merit<old_merit*(1-.1*scale)){accepted=true;break;}scale*=.5;
                    }
                    if(!accepted){for(int row=0;row<size;++row)h[dependency.rows[first+row]]=before[row];return;}
                }
            };
            bool converged=false;
            for(int nonlinear=0;nonlinear<80;++nonlinear) {
                // Nonlinear smoothing moves a dry front by solving monotone
                // local storage/flux equations before the global correction.
                // It changes only the iterate, never the accepted inventory.
                evaluate(h,true);++result.iterations;if(within_roundoff()){converged=true;break;}
                smoothing_start=Clock::now();const auto dependency=storage_dependency_order(n,edges,qa,qb,trace && nonlinear==0);
                for(size_t block=1;block<dependency.offsets.size();++block)correct_dependency_block(dependency,dependency.offsets[block-1],dependency.offsets[block]);
                result.smoothing_seconds+=std::chrono::duration<double>(Clock::now()-smoothing_start).count();
                const double norm=evaluate(h,true),old_merit=merit;
                if(trace && n>0 && nonlinear%10==0){size_t worst=0;for(size_t j=1;j<n;++j)if(std::fabs(res[j])/scaling[j]>std::fabs(res[worst])/scaling[worst])worst=j;const double eps=1e-6;const double numerical=(scalar(int(worst),h[worst]+eps)[0]-scalar(int(worst),h[worst]-eps)[0])/(2*eps);std::cerr<<"local-water day="<<day<<" elapsed="<<elapsed<<" dt="<<dt<<" active="<<n<<" iteration="<<nonlinear<<" residual="<<norm<<" cell="<<ids[worst]<<" head="<<h[worst]<<" low="<<h[worst].lo<<" bottom="<<bottom[ids[worst]]<<" F="<<res[worst]<<" old="<<old[worst]<<" input="<<input[worst]<<" diagonal="<<diag[worst]<<" numerical="<<numerical<<" scalar_delta="<<scalar(int(worst),h[worst])[0]-res[worst]<<std::endl;}
                // Heads retain the sub-ulp pressure difference explicitly.
                // Only ordinary volume/flux arithmetic roundoff enters the
                // residual bound; absolute-elevation ulps are not a waiver.
                if(within_roundoff()){converged=true;break;}
                bool seeded=false;
                smoothing_start=Clock::now();
                for(auto it=active_order.rbegin();it!=active_order.rend();++it){
                    const int j=*it;
                    const double depth=h[j]-Head(bottom[ids[j]]);
                    // At a newly wetted triangular toe the storage area grows
                    // quadratically with depth. A tangent step larger than the
                    // entire wet column extrapolates that small area too far.
                    if(res[j]<-1e-12 && (h[j]<=bottom[ids[j]]+1e-10 || (resolve_wetting_front && -res[j]>diag[j]*depth))){
                        const Head before=h[j];local_root(j);seeded|=before!=h[j];
                    }
                }
                result.smoothing_seconds+=std::chrono::duration<double>(Clock::now()-smoothing_start).count();
                if(seeded)continue;
                const auto linear_start=Clock::now();
                std::vector<double>rhs(n),delta(n,0);for(size_t j=0;j<n;++j)rhs[j]=-res[j]/scaling[j];
                auto multiply=[&](const std::vector<double>&x,std::vector<double>&out){for(size_t j=0;j<n;++j)out[j]=std::max(1e-9,capacity[j])*x[j];for(size_t j=0;j<edges.size();++j){const auto&e=edges[j];const double transfer=qa[j]*x[e.a]+(e.b>=0?qb[j]*x[e.b]:0);out[e.a]+=transfer;if(e.b>=0)out[e.b]-=transfer;}for(size_t j=0;j<n;++j)out[j]/=scaling[j];};
                const double initial=std::sqrt(dot(rhs,rhs));bool block_solved=false;
                if(scc_linear){
                    if(dependency_linear_solve(diag,edges,qa,qb,node_edges,res,delta)){std::vector<double>check(n);multiply(delta,check);for(size_t j=0;j<n;++j)check[j]-=rhs[j];const double error=std::sqrt(dot(check,check));block_solved=std::isfinite(error) && error<=1e-7*std::max(1e-100,initial);}
                    if(block_solved)++result.scc_linear_solves;else ++result.scc_linear_fallbacks;
                }
                if(!block_solved){
                std::fill(delta.begin(),delta.end(),0.);
                if(!linear_solver)linear_solver=std::make_unique<ILU>(n,edges);auto&preconditioner=*linear_solver;
                preconditioner.factor(diag,capacity,edges,qa,qb);
                ++result.direct_factorizations;if(!preconditioner.direct_valid)++result.direct_failures;
                // The Krylov tolerance must use the same cell residual units
                // as nonlinear convergence/line search. Otherwise a large
                // lake's absolute m3 residual hides errors in a small stream.
                std::vector<double>unscaled(n);
                auto apply_preconditioner=[&](const std::vector<double>&b,std::vector<double>&x){for(size_t j=0;j<n;++j)unscaled[j]=b[j]*scaling[j];preconditioner.solve(unscaled,x);};
                std::vector<double>r=rhs,r0=r,p(n),v(n),s(n),t(n),ph(n),sh(n);double rho_old=1,alpha=1,omega=1;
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
                if(trace && nonlinear%10==0){std::vector<double>check(n);multiply(delta,check);for(size_t j=0;j<n;++j)check[j]-=rhs[j];std::cerr<<"local-water linear relative="<<std::sqrt(dot(check,check))/std::max(1e-100,initial)<<" ilu="<<preconditioner.valid<<std::endl;}
                }else if(trace && nonlinear%10==0)std::cerr<<"local-water linear solved in dependency blocks"<<std::endl;
                result.linear_seconds+=std::chrono::duration<double>(Clock::now()-linear_start).count();const auto line_start=Clock::now();
                // A dry face has zero tangent, so the current Jacobian can
                // contain independent wet systems. Give each its own damping
                // factor while retaining the same global residual acceptance.
                std::vector<int>block(n);std::iota(block.begin(),block.end(),0);auto root=[&](int k){while(block[k]!=k){block[k]=block[block[k]];k=block[k];}return k;};
                for(size_t k=0;k<edges.size();++k){const auto&e=edges[k];if(e.b>=0 && (qa[k]!=0 || qb[k]!=0)){const int a=root(e.a),b=root(e.b);if(a!=b)block[b]=a;}}
                std::vector<double>block_merit(n),scale(n,1);for(size_t j=0;j<n;++j){block[j]=root(int(j));block_merit[block[j]]+=rhs[j]*rhs[j];}
                bool accepted=false;std::vector<Head>candidate(n);std::vector<double>displacement(n),linear_prediction(n);
                for(int line=0;line<18;++line){
                    for(size_t j=0;j<n;++j){candidate[j]=max_head(Head(bottom[ids[j]]),h[j]+scale[block[j]]*delta[j]);displacement[j]=candidate[j]-h[j];}
                    // Near equal heads, the square-root friction law can make
                    // a full Newton step reflect the head drop with almost no
                    // reduction. Require Armijo sufficient decrease using the
                    // actual projected, block-damped displacement and the old
                    // Jacobian/scaling. This changes the solve, not its roots
                    // or the physical inventory acceptance tolerance.
                    multiply(displacement,linear_prediction);
                    const double predicted_decrease=2*dot(rhs,linear_prediction);
                    evaluate(candidate,false);if(merit<old_merit-.05*std::max(0.0,predicted_decrease)){h.swap(candidate);accepted=true;break;}
                    if(trace && line==0 && nonlinear%10==0 && n){size_t worst=0;for(size_t j=1;j<n;++j)if(std::fabs(res[j])/scaling[j]>std::fabs(res[worst])/scaling[worst])worst=j;std::cerr<<"local-water rejected full step cell="<<ids[worst]<<" residual="<<res[worst]<<" old_head="<<h[worst]<<" trial_head="<<candidate[worst]<<" bottom="<<bottom[ids[worst]]<<std::endl;std::vector<std::pair<double,int>>changed;for(int ei:node_edges[worst]){const auto&e=edges[ei];const auto previous=edge_flux(e,face_geometry[e.face],h[e.a],e.b>=0?h[e.b]:Head(e.invert));changed.push_back({std::fabs(q[ei]-previous[0]),ei});}std::sort(changed.rbegin(),changed.rend());for(size_t rank=0;rank<std::min(size_t(3),changed.size());++rank){const int ei=changed[rank].second;const auto&e=edges[ei];const auto&g=face_geometry[e.face];const Head old_b=e.b>=0?h[e.b]:Head(e.invert),trial_b=e.b>=0?candidate[e.b]:Head(e.invert);const auto previous=edge_flux(e,g,h[e.a],old_b);std::cerr<<"local-water rejected face="<<e.face<<" one_way="<<e.one_way<<" old_flow="<<previous[0]<<" trial_flow="<<q[ei]<<" old_drop="<<h[e.a]-max_head(Head(g.lo),max_head(Head(e.invert),old_b))<<" trial_drop="<<candidate[e.a]-max_head(Head(g.lo),max_head(Head(e.invert),trial_b))<<std::endl;}}
                    std::vector<double>next_merit(n);std::vector<uint8_t>bad(n);bool any=false;for(size_t j=0;j<n;++j){const double r=res[j]/scaling[j];next_merit[block[j]]+=r*r;}
                    for(size_t j=0;j<n;++j)if(block[j]==int(j) && next_merit[j]>block_merit[j]){bad[j]=1;any=true;}
                    // A trial can wet a formerly dry contact. Dampen both
                    // sides of such a new connection when either side fails.
                    for(size_t k=0;k<edges.size();++k){const auto&e=edges[k];if(e.b>=0 && q[k]!=0 && block[e.a]!=block[e.b] && (bad[block[e.a]] || bad[block[e.b]])){bad[block[e.a]]=1;bad[block[e.b]]=1;}}
                    for(size_t j=0;j<n;++j)if(block[j]==int(j) && (!any || bad[j]))scale[j]*=.5;
                }
                result.line_search_seconds+=std::chrono::duration<double>(Clock::now()-line_start).count();
                if(trace && nonlinear%10==0)std::cerr<<"local-water minimum line scale="<<*std::min_element(scale.begin(),scale.end())<<" accepted="<<accepted<<std::endl;
                if(!accepted){
                    smoothing_start=Clock::now();
                    auto correct_row=[&](int j){
                        if(!resolve_wetting_front){local_root(j);return;}
                        const auto f=scalar(j,h[j]);
                        if(std::abs(f[0])>1e-13*std::max(1.,old[j]+input[j])+32*std::numeric_limits<double>::epsilon()*f[2])local_root(j);
                    };
                    for(auto it=active_order.rbegin();it!=active_order.rend();++it)correct_row(*it);
                    for(int j:active_order)correct_row(j);
                    result.smoothing_seconds+=std::chrono::duration<double>(Clock::now()-smoothing_start).count();
                    evaluate(h,resolve_wetting_front);
                    if(resolve_wetting_front && within_roundoff()){converged=true;break;}
                    if(merit<old_merit)continue;
                    break;
                }
            }
            if(!converged){
                guess=level;step=dt*.5;++result.retries;
                if(step<.25){
                    evaluate(h,true);
                    size_t worst=0;
                    for(size_t j=1;j<n;++j) if(std::abs(res[j]/scaling[j])>std::abs(res[worst]/scaling[worst])) worst=j;
                    std::ostringstream message;
                    message.precision(17);
                    message<<"local water: implicit surface/conduit solve failed at day "<<day<<" seconds "<<elapsed<<" dt "<<dt;
                    if(n) message<<" cell "<<ids[worst]<<" residual_m3 "<<res[worst]<<" head "<<h[worst].hi<<" + "<<h[worst].lo
                                 <<" bottom "<<bottom[ids[worst]]<<" stock_m3 "<<old[worst]<<" input_m3 "<<input[worst]<<" loss_m3 "<<loss[worst];
                    throw std::runtime_error(message.str());
                }
                continue;
            }
            evaluate(h,false);std::vector<double>next=old,divergence(nc);double surface_out=0;
            for(size_t j=0;j<n;++j)next[j]+=input[j];
            const size_t surface_edges=edges.size()-pipes.size();
            for(size_t j=0;j<edges.size();++j){const auto&e=edges[j];const double transfer=q[j]*dt;next[e.a]-=transfer;if(e.b>=0)next[e.b]+=transfer;if(j<surface_edges){const auto&f=m.faces[e.face];const double physical=transfer*e.orientation;divergence[f.a]+=physical;if(f.b>=0)divergence[f.b]-=physical;else surface_out+=physical;}}
            bool positive=true;for(size_t j=0;j<n;++j)if(next[j]<-1e-6)positive=false;
            if(!positive){guess=level;step=dt*.5;++result.retries;if(step<.25)throw std::runtime_error("local water: negative availability");continue;}
            std::vector<double>candidate_volume(volume.size()),physical_loss(nc),actual_evap(nc),actual_seep(nc);std::vector<Head>candidate_level;for(double value:physical_bottom)candidate_level.emplace_back(value);
            for(const auto&p:pipes)candidate_level.emplace_back(p.spring_z);
            double correction=0,scatter_error=0;
            for(size_t j=0;j<n;++j){const int rep=ids[j];const double actual_loss=std::min(std::max(0.0,next[j]),loss[j]);next[j]=std::max(0.0,next[j]-actual_loss);const Head inverse=storage.level(rep,next[j],h[j]);correction=std::max(correction,std::fabs(inverse-h[j]));positive&=storage.scatter(rep,h[j],next[j],candidate_volume,candidate_level,scatter_error);const double ratio=requested_loss[j]>0?actual_loss/requested_loss[j]:0;for(int k:members[rep])if(size_t(k)<nc){actual_evap[k]=ratio*requested_evap[k];actual_seep[k]=ratio*requested_seep[k];physical_loss[k]=actual_evap[k]+actual_seep[k];if(!cover_ratio.empty())cover_ratio[k]=ratio;}}
            for(size_t i=0;i<pipes.size();++i){
                const auto&p=pipes[i];const double excess=candidate_volume[nc+i]-p.capacity_m3;
                if(excess>0){
                    // Scatter's conservative roundoff belongs on the wet
                    // surface once the buried space reaches its physical cap.
                    if(excess>std::max(1e-6,p.capacity_m3*1e-9))positive=false;
                    candidate_volume[nc+i]=p.capacity_m3;candidate_volume[p.inlet]+=excess;
                }
            }
            if(!positive || correction>c.get("surface.gs_tol_m")){guess=level;step=dt*.5;++result.retries;if(step<.25)throw std::runtime_error("local water: surface stock/geometry mismatch");continue;}
            std::vector<double>ground_transfer(nc),spring_transfer(nc);double ground_out=0;
            for(size_t k=0;k<nc;++k)if(included[k] && sink[k]){ground_transfer[k]=volume[k]+physical_input[k]-physical_loss[k]-divergence[k]-candidate_volume[k];if(spring[k]<0)ground_out+=ground_transfer[k];else spring_transfer[spring[k]]+=ground_transfer[k];}
            bool switched=false;double junction_error=0,head_violation=0;
            for(size_t s=0;s<nc;++s)if(ground_rep[s]>=0){const int g=ground_rep[s];double gross=0;for(int k:ground_members[s])gross+=volume[k]+physical_input[k]+physical_loss[k]+std::fabs(divergence[k])+candidate_volume[k];const double roundoff=4e-12*std::max(1.0,gross);
                if(joined[s]){if(spring_transfer[s]<-roundoff){joined[s]=0;switched=true;++result.spring_mode_changes;}else{if(spring_transfer[s]<0)junction_error=std::max(junction_error,-spring_transfer[s]);spring_transfer[s]=std::max(0.0,spring_transfer[s]);}}
                else {const double excess=candidate_level[g]-candidate_level[s];if(excess>1e-10){joined[s]=1;switched=true;++result.spring_mode_changes;}else head_violation=std::max(head_violation,std::max(0.0,excess));junction_error=std::max(junction_error,std::fabs(spring_transfer[s]));spring_transfer[s]=0;}
            }
            if(switched){guess=candidate_level;rebuild();if(++mode_rounds>128){guess=level;step=dt*.5;++result.retries;mode_rounds=0;if(step<.25)throw std::runtime_error("local water: spring active set did not converge");}continue;}
            // Admit the connected dry area below an advancing head together.
            // This only constructs unknowns for the next implicit solve. No
            // neighbour receives water until its own stock/flux equation closes.
            std::priority_queue<std::pair<Head,int>> front;
            auto admit=[&](int cell,Head donor,int face){
                if(cell>=0 && included[cell] && cell_index[cell]<0 && !sink[cell] && donor>face_geometry[face].lo+1e-7)
                    front.emplace(donor,cell);
            };
            for(size_t fi=0;fi<m.faces.size();++fi){
                const auto& f=m.faces[fi];
                if(f.b<0 || !included[f.a] || !included[f.b])continue;
                if(cell_index[f.a]>=0)admit(f.b,candidate_level[f.a],int(fi));
                if(cell_index[f.b]>=0)admit(f.a,candidate_level[f.b],int(fi));
            }
            const bool expanded=!front.empty();
            while(!front.empty()){
                const auto [driving,cell]=front.top();front.pop();
                if(normal_active[cell])continue;
                normal_active[cell]=1;
                if(!resolve_wetting_front)continue;
                for(int fi:incident[cell]){
                    const auto& f=m.faces[fi];const int other=f.a==cell?f.b:f.a;
                    if(other>=0 && !normal_active[other])admit(other,driving,fi);
                }
            }
            if(expanded){guess=candidate_level;rebuild();continue;}
            std::set<int>expand_basins;for(int fi:divide_faces){const auto&f=m.faces[fi];const int a=included[f.a]?f.a:f.b,b=included[f.a]?f.b:f.a;if(candidate_volume[a]<=1e-10)continue;const double freeboard=Head(face_geometry[fi].lo)-candidate_level[a];if(freeboard<-1e-7)expand_basins.insert(basin[b]);result.minimum_divide_freeboard_m=std::min(result.minimum_divide_freeboard_m,freeboard);++result.divide_tests;}
            if(!expand_basins.empty()){std::string error="local water: expand_basins=";for(int root:expand_basins)error+=std::to_string(root)+",";throw std::runtime_error(error);}
            for(size_t i=0;i<pipes.size();++i){
                auto&p=pipes[i];
                const double returned=q[surface_edges+i]*dt;
                const double intake=candidate_volume[nc+i]-volume[nc+i]+returned;
                ground_transfer[p.inlet]+=intake;spring_transfer[p.spring]+=returned;
                p.intake_m3+=intake;p.return_m3+=returned;
                if(day>=size_t(std::max(w.start_day,w.evaluation_start_day))){
                    result.mean_ground_transfer_m3s[finite_intake_edges[i]]+=intake;
                    result.mean_ground_transfer_m3s[finite_return_edges[i]]+=returned;
                }
            }
            for(auto&store:covered){
                auto&p=store.record;double eaten=0,stock=0;
                for(auto&part:store.patches){
                    const double actual=part.request_m3*cover_ratio[part.cell];
                    part.stock=std::clamp(part.stock+actual-part.release,0.,part.capacity);stock+=part.stock;
                    eaten+=actual;ground_transfer[part.cell]+=actual;
                    if(day>=size_t(std::max(w.start_day,w.evaluation_start_day)))result.mean_ground_transfer_m3s[part.log_edge]+=actual;
                }
                if(std::fabs(store.stock+eaten-store.release-stock)>std::max(1e-7,p.capacity_m3*1e-12))
                    throw std::runtime_error("local water: covered groundwater exceeded its finite inventory");
                store.stock=stock;
                spring_transfer[p.spring]+=store.release;p.intake_m3+=eaten;p.return_m3+=store.release;
                if(day>=size_t(std::max(w.start_day,w.evaluation_start_day)))result.mean_ground_transfer_m3s[store.log_return]+=store.release;
            }
            for(size_t k=0;k<nc;++k)if(included[k]){double residual=volume[k]+physical_input[k]-physical_loss[k]-divergence[k]-candidate_volume[k];residual+=spring_transfer[k]-ground_transfer[k];if(cell_index[k]>=0 || sink[k])result.max_surface_balance_error=std::max(result.max_surface_balance_error,std::fabs(residual));}
            result.max_junction_balance_error=std::max(result.max_junction_balance_error,junction_error);result.max_spring_head_violation=std::max(result.max_spring_head_violation,head_violation);result.max_storage_scatter_error=std::max(result.max_storage_scatter_error,scatter_error);result.max_surface_jump=std::max(result.max_surface_jump,correction);
            // Observe ONLY accepted transfers. Rejected nonlinear/spring/front
            // attempts never enter this passive physical-surface ledger.
            if(!gauge.empty() && int(day)>=w.evaluation_start_day){
                gauge_day[0]+=dt;
                for(size_t j=0;j<surface_edges;++j){const auto& e=edges[j];if(!gauge[e.face])continue;
                    const auto& f=m.faces[e.face];const auto& u=m.nodes[f.u];const auto& v=m.nodes[f.v];const double physical=q[j]*e.orientation;
                    const double directed=physical*gauge[e.face];gauge_day[1]+=dt*directed;
                    const auto obs=gravel_face_observation(f.length,u.rock+u.soil,v.rock+v.soil,candidate_level[f.a].hi,f.b>=0?candidate_level[f.b].hi:0.,f.b>=0,physical,w.grain_m,manning,w.skin_fraction);
                    if(obs.free_overfall)gauge_day[4]+=dt*std::abs(physical);
                    if(!obs.joined || candidate_volume[f.a]<=0 || (f.b>=0 && candidate_volume[f.b]<=0))continue;
                    const double load=obs.signed_solid_m3s*gauge[e.face];gauge_day[2]+=dt*std::max(0.,load);gauge_day[3]+=dt*std::max(0.,-load);
                    gauge_day[5]+=dt*std::abs(physical);if(obs.froude>1.)gauge_day[6]+=dt*std::abs(physical);
                    gauge_day[7]=std::max(gauge_day[7],obs.froude);if(physical!=0)gauge_day[8]=std::max(gauge_day[8],std::abs(load/physical));
                }
            }
            if(sediment && int(day)>=w.evaluation_start_day){
                for(size_t j=0;j<surface_edges;++j){const auto& e=edges[j];const auto& f=m.faces[e.face];
                    sediment->face(e.face,q[j]*e.orientation,candidate_level[f.a].hi,f.b>=0?candidate_level[f.b].hi:0.,dt);}
                sediment->advance();
            }
            if(!audit.cells.empty()){
                const double old_stock=sum_cells(audit.cells,volume),new_stock=sum_cells(audit.cells,candidate_volume);
                const double incoming=sum_cells(audit.cells,physical_input),evap=sum_cells(audit.cells,actual_evap),seep=sum_cells(audit.cells,actual_seep);
                double surface_in=0,surface_out_=0,ground_in=0,ground_out_=0;
                for(size_t j=0;j<surface_edges;++j){const auto&e=edges[j];const auto&f=m.faces[e.face];const bool a=audit_member[f.a],b=f.b>=0 && audit_member[f.b];if(a==b)continue;const double outward=q[j]*dt*e.orientation*(a?1:-1);surface_out_+=std::max(0.0,outward);surface_in+=std::max(0.0,-outward);}
                for(int k:audit.cells){
                    ground_out_+=std::max(0.0,ground_transfer[k]);ground_in+=std::max(0.0,-ground_transfer[k])+spring_transfer[k];
                }
                const double residual=old_stock+incoming-evap-seep+surface_in-surface_out_+ground_in-ground_out_-new_stock;
                audit.input+=incoming;audit.evap+=evap;audit.seep+=seep;audit.surface_in+=surface_in;audit.surface_out+=surface_out_;audit.ground_in+=ground_in;audit.ground_out+=ground_out_;audit.max_step_residual=std::max(audit.max_step_residual,std::fabs(residual));
                audit.final=new_stock;audit.residual=audit.initial+audit.input-audit.evap-audit.seep+audit.surface_in-audit.surface_out+audit.ground_in-audit.ground_out-audit.final;
            }
            result.generated_runoff_m3+=generated_runoff;result.direct_precip_m3+=direct_precip;result.max_source_balance_error_m3=std::max(result.max_source_balance_error_m3,source_error);
            for(size_t j=0;j<n;++j)result.max_local_residual=std::max(result.max_local_residual,std::fabs(res[j]));
            if(day>=size_t(std::max(w.start_day,w.evaluation_start_day))){
                for(size_t k=0;k<nc;++k)if(ground_edge[k]>=0)result.mean_ground_transfer_m3s[ground_edge[k]]+=ground_transfer[k];for(size_t s=0;s<nc;++s)if(spring_edge[s]>=0)result.mean_ground_transfer_m3s[spring_edge[s]]+=spring_transfer[s];
                for(size_t j=0;j<surface_edges;++j){const auto&e=edges[j];const double transfer=std::fabs(q[j])*dt;result.mean_transfer_m3s[e.face]+=q[j]*dt*e.orientation;result.mean_absolute_transfer_m3s[e.face]+=transfer;if(e.b>=0 && !e.one_way && transfer>0){const auto&fg=face_geometry[e.face];const Head head=q[j]>0?h[e.a]:h[e.b];const double d=head.difference(Head(fg.lo));if(d>0){const bool partial=head<fg.hi;const double width=partial?fg.length*d/(fg.hi-fg.lo):fg.length,area=partial?.5*width*d:fg.length*(d+head.difference(Head(fg.hi)))*.5;if(area>0 && width>0){const double froude=std::fabs(q[j])/(area*std::sqrt(9.81*area/width));result.maximum_surface_froude=std::max(result.maximum_surface_froude,froude);result.surface_face_transfer_m3+=transfer;if(froude>1)result.supercritical_face_transfer_m3+=transfer;}}}}
            }
            for(size_t j=0;j<surface_edges;++j)if(m.faces[edges[j].face].b<0)face_out[edges[j].face]+=q[j]*dt*edges[j].orientation;
            day_input+=std::accumulate(input.begin(),input.end(),0.0)+open_input+direct-returned_from_cover;day_evap+=std::accumulate(actual_evap.begin(),actual_evap.end(),0.0);day_seep+=std::accumulate(actual_seep.begin(),actual_seep.end(),0.0);day_surface_out+=surface_out;day_ground_out+=ground_out;day_direct_out+=direct;
            volume.swap(candidate_volume);level.swap(candidate_level);guess=level;elapsed+=dt;result.simulated_seconds+=dt;++result.substeps;step=std::min(max_step,dt*1.5);mode_rounds=0;
            if(day>=size_t(std::max(0,w.evaluation_start_day)))minimum_sample();
            if(int(day)==w.moment_day && result.moment_day<0 && std::fabs(elapsed-w.moment_seconds)<1e-6)capture_moment(int(day));
            if(day_frame && day>=size_t(std::max(0,w.evaluation_start_day)) && !midday_saved && std::fabs(elapsed-w.day_seconds*.5)<1e-6){std::vector<double>high(nc),low(nc);for(size_t k=0;k<nc;++k){high[k]=level[k].hi;low[k]=level[k].lo;}emit_frame(int(day),high,ids,step,low,elapsed);midday_saved=true;}
        }
        if(gauge_day[0]>0){result.bedload_gauge_days.push_back(int(day));result.bedload_gauge_totals.push_back(gauge_day);}
        if(w.audit_daily && !audit.cells.empty())audit.daily_cumulative.push_back({audit.final,audit.input,audit.evap,audit.seep,audit.surface_in,audit.surface_out,audit.ground_in,audit.ground_out});
        const double stock=std::accumulate(volume.begin(),volume.end(),0.0)+covered_stock(),day_out=day_surface_out+day_ground_out+day_direct_out;
        result.total_storage.push_back(stock);result.exit_m3.push_back(day_out);result.input_m3.push_back(day_input);result.evap_m3.push_back(day_evap);result.seep_m3.push_back(day_seep);result.ground_external_m3.push_back(day_ground_out);result.direct_runoff_outlet_m3.push_back(day_direct_out);
        result.input+=day_input;result.evap+=day_evap;result.seep+=day_seep;result.outlet+=day_out;result.outlet_faces.emplace_back();result.outlet_volumes.emplace_back();for(const auto&entry:face_out){result.outlet_faces.back().push_back(entry.first);result.outlet_volumes.back().push_back(entry.second);}
        const bool snapshot=std::find(snapshots.begin(),snapshots.end(),int(day))!=snapshots.end(),frame=day_frame && (day>=size_t(std::max(0,w.evaluation_start_day)) || day%20==0 || day+1==nd);
        if(snapshot || frame){std::vector<double>high(nc),low(nc);for(size_t k=0;k<nc;++k){high[k]=level[k].hi;low[k]=level[k].lo;}if(snapshot){result.stages.push_back(high);result.stages_low.push_back(low);result.volumes.emplace_back(volume.begin(),volume.begin()+nc);}if(frame)emit_frame(int(day),high,ids,step,low,elapsed);}
        if(progress)progress(int(day),stock,elapsed);
        for(size_t i=0;i<pipes.size();++i)pipes[i].day_end_m3.push_back(volume[nc+i]);
        for(auto&store:covered)store.record.day_end_m3.push_back(store.stock);
    }
    // A bounded replay ending at midnight does not enter the next day's loop.
    if (result.moment_day < 0 && w.moment_day >= 0 && size_t(w.moment_day) < nd &&
            w.moment_seconds == 0 && std::abs(w.moment_day * w.day_seconds - solve_stop) < 1e-6) {
        capture_moment(w.moment_day);
    }
    for(size_t i=0;i<pipes.size();++i)pipes[i].final_m3=volume[nc+i];
    result.finite_pipes=std::move(pipes);
    for(auto&store:covered){
        store.record.final_m3=store.stock;
        for(const auto&part:store.patches)store.record.final_patch_m3.push_back(part.stock);
        result.finite_pipes.push_back(std::move(store.record));
    }
    std::sort(result.finite_pipes.begin(),result.finite_pipes.end(),[](const auto&a,const auto&b){return a.order_index<b.order_index;});
    result.cached_dry_member_queries=storage.dry_member_queries.load(std::memory_order_relaxed);
    const double duration=solve_stop-std::max(solve_start,w.evaluation_start_day*w.day_seconds);
    for(auto&v:result.mean_transfer_m3s)v/=std::max(1.0,duration);for(auto&v:result.mean_absolute_transfer_m3s)v/=std::max(1.0,duration);for(auto&v:result.mean_ground_transfer_m3s)v/=std::max(1.0,duration);
    if(sediment)sediment->finish();
    result.final=std::accumulate(volume.begin(),volume.end(),0.0)+covered_stock();result.residual=result.initial+result.input-result.evap-result.seep-result.outlet-result.final;return result;
}
}
