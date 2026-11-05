#include "skyisle/island/local_watershed.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
#include <numeric>
#include <queue>
#include <map>
#include <set>
#include <iostream>
#include <limits>
#include <chrono>
#include <stdexcept>
#define EIGEN_MPL2_ONLY
#include <Eigen/SparseLU>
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
    std::array<double,3> at(Head h)const {
        if(h<=Head(z.front()))return {0,0,0};const size_t j=std::upper_bound(z.begin(),z.end(),h)-z.begin()-1;const double d=h.difference(Head(z[j]));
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
    std::pair<double,double> conveyance(Head h)const {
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
struct FlowEdge {int a,b,face;bool one_way=false;double invert=-1e100;};
std::array<double,3> edge_flux(const FlowEdge&e,const EdgeCurve&g,Head a,Head b) {
    if(e.b<0 && e.invert<-1e90){const auto q=g.outlet(a);return {q.first,q.second,0};}
    auto q=g.flux(a,max_head(Head(e.invert),b),e.one_way);if(e.b>=0 && b<e.invert)q[2]=0;return q;
}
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
double dot(const std::vector<double>&a,const std::vector<double>&b){double s=0;for(size_t k=0;k<a.size();++k)s+=a[k]*b[k];return s;}
}

std::array<double,3> local_water_precision_probe(double datum){return EdgeCurve{datum-1,datum-1,100,100,50,.035}.flux(Head(datum,1e-12),Head(datum));}
std::array<double,3> local_face_flux(const LocalMesh&m,int face,double ah,double al,double bh,double bl,double n){
    if(face<0 || face>=int(m.faces.size()) || !(n>0) || !std::isfinite(ah+al+bh+bl))throw std::invalid_argument("local face flux: invalid physical face or heads");
    const auto&f=m.faces[face];const double a=m.nodes[f.u].rock+m.nodes[f.u].soil,b=m.nodes[f.v].rock+m.nodes[f.v].soil;
    const EdgeCurve geometry{std::min(a,b),std::max(a,b),f.length,std::hypot(f.length,a-b),std::max(1e-3,f.distance),n};if(f.b<0){const auto q=geometry.outlet(Head(ah,al));return {q.first,q.second,0};}return geometry.flux(Head(ah,al),Head(bh,bl));
}
LocalWaterResult local_water(const LocalMesh&m,const LocalWaterForcing&w,const Config&c,const std::vector<int>&snapshots,double initial_depth,double max_step,const std::function<void(int,double,double)>&progress,const std::function<void(int,const std::vector<double>&,const std::vector<double>&,const std::vector<int>&,double,const std::vector<double>&,double)>&day_frame) {
    const size_t nc=m.cells.size(),nd=w.rain_mm.size();
    if(!m.hydraulic)throw std::invalid_argument("local water: build hydraulic_mesh() after terrain evolution");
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
    std::vector<double>bottom(nc),annual(nc),rain(nc),pet(nc),height(nc),bfi(nc);std::vector<int>lith(nc),pure_lith(nc,-1),receiver(nc,-1),spring(nc,-1),bin(nc);std::vector<uint8_t>sink(nc),active(nc),visited(nc);
    std::vector<std::array<std::unique_ptr<VolumeCurve>,LI_COUNT>>wet_material(nc);std::vector<uint8_t>material_ready(nc);
    auto seep_area=[&](int k,Head head){const double area=curve(k).at(head)[1];if(pure_lith[k]>=0)return w.seep_m_day[pure_lith[k]]*area;
        if(!material_ready[k]){std::array<std::vector<VolumeCurve::Tri>,LI_COUNT>triangles;for(const auto&p:material_triangles(m,k))triangles[p.lith].push_back(p.bed);for(int li=0;li<LI_COUNT;++li)if(!triangles[li].empty())wet_material[k][li]=std::make_unique<VolumeCurve>(std::move(triangles[li]));material_ready[k]=1;}
        double loss=0;for(int li=0;li<LI_COUNT;++li)if(wet_material[k][li])loss+=w.seep_m_day[li]*wet_material[k][li]->at(head)[1];return loss;};
    double minheight=1e100,maxheight=-1e100,mean_ro=0,total_area=0;
    for(size_t k=0;k<nc;++k) {
        const auto&cell=m.cells[k];bottom[k]=curve(int(k)).z.front();sink[k]=c.get("surface.karst",0)!=0;
        for(int j:cell.triangles){const auto&t=m.triangles[j];for(int node:{t.a,t.b,t.c}){const auto&v=m.nodes[node];const double a=t.area/3;annual[k]+=a*v.runoff_mm/1000;rain[k]+=a*v.rain_mm/cell.area/1000;pet[k]+=a*v.pet_mm/cell.area/1000;height[k]+=a*(v.rock+v.soil)/cell.area;bfi[k]+=a*v.bfi/cell.area;}}
        const auto pieces=material_triangles(m,int(k));std::array<double,LI_COUNT>areas{};int count=0,only=-1;for(const auto&p:pieces)areas[p.lith]+=p.bed.area;
        const double area_roundoff=64*std::numeric_limits<double>::epsilon()*std::max(size_t(1),pieces.size())*cell.area;
        double other=0;for(int li=0;li<LI_COUNT;++li)if(li!=LI_LIME)other+=areas[li];sink[k]&=other<=area_roundoff;
        lith[k]=int(std::max_element(areas.begin(),areas.end())-areas.begin());for(int li=0;li<LI_COUNT;++li)if(areas[li]>area_roundoff){++count;only=li;}if(count==1)pure_lith[k]=only;
        // Inherit the source's conceptual karst receivers, with no surface
        // storage in an exposed conduit cell. Entrance and return fluxes are
        // one shared transfer; return head can block it. No conduit is invented.
        minheight=std::min(minheight,height[k]);maxheight=std::max(maxheight,height[k]);mean_ro+=annual[k];total_area+=cell.area;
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
    std::vector<int>basin(nc);for(int k:order)basin[k]=receiver[k]>=0?basin[receiver[k]]:k;
    std::set<int>selected;std::vector<uint8_t>included(nc,1);
    if(!w.study_points.empty()) {
        if(w.study_points.size()%2)throw std::invalid_argument("local water: invalid study points");
        auto delivered=annual;for(auto it=order.rbegin();it!=order.rend();++it){const int k=*it,r=sink[k]?spring[k]:receiver[k];if(r>=0)delivered[r]+=delivered[k];if(sink[k])delivered[k]=0;}
        int main=-1;for(size_t k=0;k<nc;++k)if(receiver[k]<0 && !sink[k] && (main<0 || delivered[k]>delivered[main]))main=int(k);
        if(main>=0)selected.insert(basin[main]);
        for(size_t p=0;p<w.study_points.size();p+=2){const double x=w.study_points[p],z=w.study_points[p+1];int best=-1;double distance=1e100;
            for(size_t k=0;k<nc;++k){const auto&cell=m.cells[k];const double d=std::hypot(cell.x-x,cell.z-z);bool inside=false;
                for(int ti:cell.triangles){const auto&t=m.triangles[ti];const auto&a=m.nodes[t.a];const auto&b=m.nodes[t.b];const auto&c=m.nodes[t.c];auto cross=[&](const LocalNode&p,const LocalNode&q){return(q.x-p.x)*(z-p.z)-(q.z-p.z)*(x-p.x);};const double ca=cross(a,b),cb=cross(b,c),cc=cross(c,a),eps=1e-8*t.area;if(std::min({ca,cb,cc})>=-eps || std::max({ca,cb,cc})<=eps){inside=true;break;}}
                if(inside){best=int(k);break;}if(d<distance){distance=d;best=int(k);}}
            if(best>=0)selected.insert(basin[best]);}
        for(int root:w.extra_basins){if(root<0 || root>=int(nc) || basin[root]!=root)throw std::invalid_argument("local water: invalid extra basin");selected.insert(root);}
        bool changed=true;while(changed){changed=false;for(size_t k=0;k<nc;++k)if(sink[k] && spring[k]>=0 && selected.count(basin[k])!=selected.count(basin[spring[k]])){changed|=selected.insert(basin[k]).second;changed|=selected.insert(basin[spring[k]]).second;}}
        for(size_t k=0;k<nc;++k)included[k]=selected.count(basin[k])!=0;
    }else for(size_t k=0;k<nc;++k)if(receiver[k]<0)selected.insert(int(k));
    for(size_t k=0;k<nc;++k)active[k]&=included[k];
    const auto initial_active=active;for(const auto&f:m.faces)if(f.b>=0 && included[f.a] && included[f.b]){if(initial_active[f.a] && !sink[f.b])active[f.b]=1;if(initial_active[f.b] && !sink[f.a])active[f.a]=1;}
    std::vector<int>divide_faces;for(size_t k=0;k<m.faces.size();++k){const auto&f=m.faces[k];if(f.b>=0 && included[f.a]!=included[f.b])divide_faces.push_back(int(k));}
    const int bands=std::max(1,c.geti("rivers.bands")),nb=LI_COUNT*bands;std::vector<double>weight(nb),hsum(nb),bsum(nb);
    for(size_t k=0;k<nc;++k){bin[k]=lith[k]*bands+std::min(bands-1,int(bands*(height[k]-minheight)/std::max(1.0,maxheight-minheight)));weight[bin[k]]+=annual[k];hsum[bin[k]]+=annual[k]*height[k];bsum[bin[k]]+=annual[k]*bfi[k];}
    std::vector<std::vector<double>> response(nb,std::vector<double>(nd));const auto recession=c.list("water.recession_days");
    for(int b=0;b<nb;++b)if(weight[b]>0){const double bh=hsum[b]/weight[b],bf=std::clamp(bsum[b]/weight[b],0.0,1.0),tau=recession[std::clamp(b/bands-1,0,int(recession.size())-1)],af=1-std::exp(-1/c.get("rivers.quick_min_days")),as=1-std::exp(-1/std::max(1.0,tau));double snow=0,fast=0,slow=0;
        for(size_t d=0;d<nd;++d){const double t=w.temp_c[d]+lapse*(w.reference_height_m-bh)/1000;double liquid=t<=c.get("rivers.snow_t_c")?0:w.rain_mm[d];if(t<=c.get("rivers.snow_t_c"))snow+=w.rain_mm[d];const double melt=std::min(snow,c.get("rivers.ddf_mm")*std::max(0.0,t-c.get("rivers.melt_t_c")));snow-=melt;liquid+=melt;fast+=(1-bf)*liquid/w.climate_rain_mm;slow+=bf*liquid/w.climate_rain_mm;response[b][d]=af*fast+as*slow;fast*=1-af;slow*=1-as;}}
    std::vector<double>heat(nc);for(size_t k=0;k<nc;++k)for(double t:w.reference_temp_c)heat[k]+=std::pow(std::max(0.0,t+lapse*(w.reference_height_m-height[k])/1000),1.514);
    LocalWaterResult result;result.snapshot_days=snapshots;std::sort(result.snapshot_days.begin(),result.snapshot_days.end());result.snapshot_days.erase(std::unique(result.snapshot_days.begin(),result.snapshot_days.end()),result.snapshot_days.end());
    result.full_domain_area_m2=total_area;result.selected_basins.assign(selected.begin(),selected.end());
    for(size_t k=0;k<nc;++k)if(included[k]){result.model_cells.push_back(int(k));result.modeled_area_m2+=m.cells[k].area;}
    if(w.start_day<0 || w.start_day>=int(nd) || (!w.initial_volumes.empty() && w.initial_volumes.size()!=nc))throw std::invalid_argument("local water: invalid restart date or inventory size");
    if((!w.initial_head_hi.empty() || !w.initial_head_lo.empty()) && (w.initial_head_hi.size()!=nc || w.initial_head_lo.size()!=nc))throw std::invalid_argument("local water: invalid compensated restart head size");
    std::vector<double>volume(nc);std::vector<Head>level;for(double h:bottom)level.emplace_back(h);
    for(int k:w.initial_active){if(k<0 || k>=int(nc) || sink[k] || !included[k])throw std::invalid_argument("local water: invalid restart active cell");active[k]=1;}
    for(size_t k=0;k<nc;++k){
        if(!included[k]){if(!w.initial_volumes.empty() && w.initial_volumes[k]>0)throw std::invalid_argument("local water: restart stock outside modeled basin");continue;}
        if(!w.initial_volumes.empty()){
            if(!(w.initial_volumes[k]>=0) || !std::isfinite(w.initial_volumes[k]) || (sink[k] && w.initial_volumes[k]>0))throw std::invalid_argument("local water: invalid restart volume");
            volume[k]=w.initial_volumes[k];level[k]=w.initial_head_hi.empty()?curve(int(k)).level(volume[k]):Head(w.initial_head_hi[k],w.initial_head_lo[k]);if(volume[k]>0)active[k]=1;
            if(!std::isfinite(level[k].hi+level[k].lo) || level[k]<bottom[k] || std::fabs(curve(int(k)).at(level[k])[0]-volume[k])>std::max(1e-6,volume[k]*1e-8))throw std::invalid_argument("local water: restart head/inventory mismatch");
        }else if(active[k] && (initial_depth>0 || std::isfinite(w.initial_level_z))){level[k]=std::isfinite(w.initial_level_z)?Head(std::max(bottom[k],w.initial_level_z)):Head(bottom[k])+initial_depth;volume[k]=curve(int(k)).at(level[k])[0];}
        result.initial+=volume[k];
    }
    result.mean_transfer_m3s.assign(m.faces.size(),0);result.mean_absolute_transfer_m3s.assign(m.faces.size(),0);result.face_from.resize(m.faces.size());result.face_to.resize(m.faces.size());
    for(size_t k=0;k<m.faces.size();++k){const auto&f=m.faces[k];result.face_from[k]=sink[f.a]?spring[f.a]:f.a;result.face_to[k]=f.b<0?-1:(sink[f.b]?spring[f.b]:f.b);}
    std::vector<int>ids,index(nc,-1),owner(nc,-1),active_order;std::vector<FlowEdge>edges;std::vector<std::vector<std::pair<int,double>>>upstream;std::vector<std::vector<int>>node_edges;std::unique_ptr<ILU>linear_solver;
    auto rebuild=[&]() {
        linear_solver.reset();
        ids.clear();std::fill(index.begin(),index.end(),-1);for(size_t k=0;k<nc;++k)if(active[k]){index[k]=int(ids.size());ids.push_back(int(k));}
        for(int k:order){const int r=sink[k]?spring[k]:receiver[k];owner[k]=included[k]?(active[k]?index[k]:(r>=0?owner[r]:-1)):-1;}
        std::vector<std::vector<double>>dense(ids.size(),std::vector<double>(nb,0));
        for(size_t k=0;k<nc;++k)if(included[k] && !active[k] && owner[k]>=0)dense[owner[k]][bin[k]]+=annual[k];
        upstream.assign(ids.size(),{});for(size_t j=0;j<ids.size();++j)for(int b=0;b<nb;++b)if(dense[j][b]!=0)upstream[j].push_back({b,dense[j][b]});
        edges.clear();
        for(size_t j=0;j<m.faces.size();++j){const auto&f=m.faces[j];if(f.b<0){if(active[f.a])edges.push_back({index[f.a],-1,int(j),true,-1e100});continue;}if(!included[f.a] || !included[f.b])continue;
            if(active[f.a] && active[f.b])edges.push_back({index[f.a],index[f.b],int(j),false,-1e100});
            else if(active[f.a] && sink[f.b])edges.push_back({index[f.a],owner[f.b],int(j),true,bottom[f.b]});
            else if(active[f.b] && sink[f.a])edges.push_back({index[f.b],owner[f.a],int(j),true,bottom[f.a]});}
        edges.erase(std::remove_if(edges.begin(),edges.end(),[](const FlowEdge&e){return e.a==e.b;}),edges.end());
        node_edges.assign(ids.size(),{});for(size_t j=0;j<edges.size();++j){node_edges[edges[j].a].push_back(int(j));if(edges[j].b>=0)node_edges[edges[j].b].push_back(int(j));}
        active_order.clear();for(int k:order)if(active[k])active_order.push_back(index[k]);
    };rebuild();
    const bool trace=c.get("local.water_trace",0)!=0;
    if(trace)std::cerr<<"local-water setup cells="<<nc<<" modeled="<<result.model_cells.size()<<" area_km2="<<result.modeled_area_m2/1e6<<" active="<<ids.size()<<" edges="<<edges.size()<<std::endl;
    std::vector<Head>guess=level;
    using Clock=std::chrono::steady_clock;auto progress_time=Clock::now();
    double step=w.initial_step_seconds>0?std::min(max_step,w.initial_step_seconds):std::min(max_step,w.day_seconds);
    auto capture_moment=[&](int day){result.moment_day=day;result.moment_seconds=w.moment_seconds;result.moment_volume=volume;result.moment_stage.resize(nc);result.moment_low.resize(nc);for(size_t k=0;k<nc;++k){result.moment_stage[k]=level[k].hi;result.moment_low[k]=level[k].lo;}result.moment_flow.assign(m.faces.size(),0);for(const auto&e:edges){const auto q=edge_flux(e,face_geometry[e.face],level[ids[e.a]],e.b>=0?level[ids[e.b]]:Head(e.invert));result.moment_flow[e.face]=q[0]*(ids[e.a]==m.faces[e.face].a?1:-1);}};
    for(size_t day=size_t(w.start_day);day<nd;++day) {
        double elapsed=0,day_input=0,day_evap=0,day_seep=0,day_out=0;
        bool midday_saved=false;if(int(day)==w.moment_day && w.moment_seconds==0)capture_moment(int(day));
        std::map<int,double>face_out;
        while(elapsed<w.day_seconds-1e-6) {
            if(progress && std::chrono::duration<double>(Clock::now()-progress_time).count()>30){progress(int(day),std::accumulate(volume.begin(),volume.end(),0.0),elapsed);progress_time=Clock::now();}
            double stop=w.day_seconds;
            if(day>=size_t(std::max(0,w.evaluation_start_day)) && elapsed<w.day_seconds*.5-1e-6)stop=std::min(stop,w.day_seconds*.5);
            if(int(day)==w.moment_day && elapsed<w.moment_seconds-1e-6)stop=std::min(stop,w.moment_seconds);
            const double dt=std::min(step,stop-elapsed),fraction=dt/w.day_seconds;const size_t n=ids.size();
            std::vector<double>old(n),input(n),et(n),ep(n),sk(n),loss(n);std::vector<Head>h(n);
            double bypass=0;
            for(size_t k=0;k<nc;++k)if(included[k] && !active[k] && owner[k]<0)bypass+=annual[k]*response[bin[k]][day]*fraction;
            for(size_t j=0;j<n;++j){const int k=ids[j];const auto&g=curve(k);old[j]=volume[k];const double wet=g.at(level[k])[1];double land=annual[k]*response[bin[k]][day];for(auto[b,weight]:upstream[j])input[j]+=weight*response[b][day];input[j]+=(land*(1-wet/m.cells[k].area)+rain[k]*w.rain_mm[day]/w.climate_rain_mm*wet);input[j]*=fraction;
                ep[j]=heat[k]>0?pet[k]*std::pow(std::max(0.0,w.temp_c[day]+lapse*(w.reference_height_m-height[k])/1000),1.514)/heat[k]*fraction:0;sk[j]=wet>0?seep_area(k,level[k])/wet*fraction:0;et[j]=ep[j]+sk[j];loss[j]=std::min(et[j]*wet,old[j]+input[j]);h[j]=guess[k];}
            // Resolve the first wetting transient before growing the ordinary
            // adaptive timestep. This is a numerical startup step, not an
            // initial water allocation or a change to the source rainfall.
            if(dt>1 && std::accumulate(old.begin(),old.end(),0.0)==0 && std::accumulate(input.begin(),input.end(),0.0)>0){step=1;continue;}
            auto scalar=[&](int j,Head head) {
                const auto v=curve(ids[j]).at(head);double f=v[0]-old[j]-input[j]+loss[j],derivative=v[1],gross=v[0]+old[j]+input[j]+loss[j];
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
            for(auto it=active_order.rbegin();it!=active_order.rend();++it)if(volume[ids[*it]]<=0 || h[*it]<=bottom[ids[*it]]+1e-10)local_root(*it);
            result.smoothing_seconds+=std::chrono::duration<double>(Clock::now()-smoothing_start).count();
            std::vector<double>res(n),diag(n),capacity(n),qa(edges.size()),qb(edges.size()),q(edges.size()),scaling(n);
            double merit=0;
            auto evaluate=[&](const std::vector<Head>&x,bool jacobian) {
                for(size_t j=0;j<n;++j){const auto f=curve(ids[j]).at(x[j]);res[j]=f[0]-old[j]-input[j]+loss[j];if(jacobian){scaling[j]=std::max(1.0,old[j]+input[j]);capacity[j]=f[1];diag[j]=std::max(1e-9,f[1]);}}
                for(size_t j=0;j<edges.size();++j){const auto&e=edges[j];const auto f=edge_flux(e,face_geometry[e.face],x[e.a],e.b>=0?x[e.b]:Head(e.invert));
                    q[j]=f[0];res[e.a]+=dt*f[0];if(jacobian)scaling[e.a]+=dt*std::fabs(f[0]);if(e.b>=0){res[e.b]-=dt*f[0];if(jacobian)scaling[e.b]+=dt*std::fabs(f[0]);}
                    if(jacobian){qa[j]=dt*f[1];qb[j]=dt*f[2];diag[e.a]+=qa[j];if(e.b>=0)diag[e.b]-=qb[j];}
                }
                double norm=0;merit=0;for(size_t j=0;j<n;++j){const double r=res[j]/scaling[j];norm=std::max(norm,std::fabs(r));merit+=r*r;}return norm;
            };
            bool converged=false;
            for(int nonlinear=0;nonlinear<80;++nonlinear) {
                // Nonlinear smoothing moves a dry front by solving monotone
                // local storage/flux equations before the global correction.
                // It changes only the iterate, never the accepted inventory.
                const double norm=evaluate(h,true),old_merit=merit;++result.iterations;
                if(trace && n>0 && nonlinear%10==0){size_t worst=0;for(size_t j=1;j<n;++j)if(std::fabs(res[j])/scaling[j]>std::fabs(res[worst])/scaling[worst])worst=j;const double eps=1e-6;const double numerical=(scalar(int(worst),h[worst]+eps)[0]-scalar(int(worst),h[worst]-eps)[0])/(2*eps);std::cerr<<"local-water day="<<day<<" elapsed="<<elapsed<<" dt="<<dt<<" active="<<n<<" iteration="<<nonlinear<<" residual="<<norm<<" cell="<<ids[worst]<<" head="<<h[worst]<<" low="<<h[worst].lo<<" bottom="<<bottom[ids[worst]]<<" F="<<res[worst]<<" old="<<old[worst]<<" input="<<input[worst]<<" diagonal="<<diag[worst]<<" numerical="<<numerical<<" scalar_delta="<<scalar(int(worst),h[worst])[0]-res[worst]<<std::endl;}
                // Heads retain the sub-ulp pressure difference explicitly.
                // Only ordinary volume/flux arithmetic roundoff enters the
                // residual bound; absolute-elevation ulps are not a waiver.
                bool representable=true;for(size_t j=0;j<n;++j){const double v=curve(ids[j]).at(h[j])[0],tolerance_=1e-12*std::max(1.0,old[j]+input[j]+v)+64*std::numeric_limits<double>::epsilon()*scaling[j];if(std::fabs(res[j])>tolerance_){representable=false;break;}}
                if(representable){converged=true;break;}
                bool seeded=false;
                smoothing_start=Clock::now();
                for(auto it=active_order.rbegin();it!=active_order.rend();++it){const int j=*it;if(h[j]<=bottom[ids[j]]+1e-10 && res[j]<-1e-12){const auto before=h[j];local_root(j);seeded|=before!=h[j];}}
                result.smoothing_seconds+=std::chrono::duration<double>(Clock::now()-smoothing_start).count();
                if(seeded)continue;
                const auto linear_start=Clock::now();
                std::vector<double>rhs(n),delta(n,0);for(size_t j=0;j<n;++j)rhs[j]=-res[j]/scaling[j];
                if(!linear_solver)linear_solver=std::make_unique<ILU>(n,edges);auto&preconditioner=*linear_solver;
                preconditioner.factor(diag,capacity,edges,qa,qb);
                ++result.direct_factorizations;if(!preconditioner.direct_valid)++result.direct_failures;
                auto multiply=[&](const std::vector<double>&x,std::vector<double>&out){for(size_t j=0;j<n;++j)out[j]=std::max(1e-9,capacity[j])*x[j];for(size_t j=0;j<edges.size();++j){const auto&e=edges[j];const double transfer=qa[j]*x[e.a]+(e.b>=0?qb[j]*x[e.b]:0);out[e.a]+=transfer;if(e.b>=0)out[e.b]-=transfer;}for(size_t j=0;j<n;++j)out[j]/=scaling[j];};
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
                if(trace && nonlinear%10==0){std::vector<double>check(n);multiply(delta,check);for(size_t j=0;j<n;++j)check[j]-=rhs[j];std::cerr<<"local-water linear relative="<<std::sqrt(dot(check,check))/std::max(1e-100,initial)<<" ilu="<<preconditioner.valid<<std::endl;}
                result.linear_seconds+=std::chrono::duration<double>(Clock::now()-linear_start).count();const auto line_start=Clock::now();
                // A dry face has zero tangent, so the current Jacobian can
                // contain independent wet systems. Give each its own damping
                // factor while retaining the same global residual acceptance.
                std::vector<int>block(n);std::iota(block.begin(),block.end(),0);auto root=[&](int k){while(block[k]!=k){block[k]=block[block[k]];k=block[k];}return k;};
                for(size_t k=0;k<edges.size();++k){const auto&e=edges[k];if(e.b>=0 && (qa[k]!=0 || qb[k]!=0)){const int a=root(e.a),b=root(e.b);if(a!=b)block[b]=a;}}
                std::vector<double>block_merit(n),scale(n,1);for(size_t j=0;j<n;++j){block[j]=root(int(j));block_merit[block[j]]+=rhs[j]*rhs[j];}
                bool accepted=false;std::vector<Head>candidate(n);
                for(int line=0;line<18;++line){
                    for(size_t j=0;j<n;++j)candidate[j]=max_head(Head(bottom[ids[j]]),h[j]+scale[block[j]]*delta[j]);
                    evaluate(candidate,false);if(merit<old_merit){h.swap(candidate);accepted=true;break;}
                    std::vector<double>next_merit(n);std::vector<uint8_t>bad(n);bool any=false;for(size_t j=0;j<n;++j){const double r=res[j]/scaling[j];next_merit[block[j]]+=r*r;}
                    for(size_t j=0;j<n;++j)if(block[j]==int(j) && next_merit[j]>block_merit[j]){bad[j]=1;any=true;}
                    // A trial can wet a formerly dry contact. Dampen both
                    // sides of such a new connection when either side fails.
                    for(size_t k=0;k<edges.size();++k){const auto&e=edges[k];if(e.b>=0 && q[k]!=0 && block[e.a]!=block[e.b] && (bad[block[e.a]] || bad[block[e.b]])){bad[block[e.a]]=1;bad[block[e.b]]=1;}}
                    for(size_t j=0;j<n;++j)if(block[j]==int(j) && (!any || bad[j]))scale[j]*=.5;
                }
                result.line_search_seconds+=std::chrono::duration<double>(Clock::now()-line_start).count();
                if(trace && nonlinear%10==0)std::cerr<<"local-water minimum line scale="<<*std::min_element(scale.begin(),scale.end())<<" accepted="<<accepted<<std::endl;
                if(!accepted){smoothing_start=Clock::now();for(auto it=active_order.rbegin();it!=active_order.rend();++it)local_root(*it);for(int j:active_order)local_root(j);result.smoothing_seconds+=std::chrono::duration<double>(Clock::now()-smoothing_start).count();evaluate(h,false);if(merit<old_merit)continue;break;}
            }
            if(!converged){if(trace)std::cerr<<"local-water retry nonlinear"<<std::endl;guess=level;step=dt*.5;++result.retries;if(step<.25)throw std::runtime_error("local water: implicit storage/face solve failed");continue;}
            // Activate an actual wetted neighbour before accepting a transfer;
            // the new dry cell starts at zero volume and the step is re-solved.
            bool expanded=false;std::vector<int>add;
            for(const auto&f:m.faces)if(f.b>=0 && included[f.a] && included[f.b] && active[f.a]!=active[f.b]){const int a=active[f.a]?f.a:f.b,b=active[f.a]?f.b:f.a;if(!sink[b] && h[index[a]]>face_geometry[&f-m.faces.data()].lo+1e-7)add.push_back(b);}
            for(int k:add){active[k]=1;expanded=true;}
            if(expanded){for(size_t j=0;j<n;++j)guess[ids[j]]=h[j];rebuild();if(trace)std::cerr<<"local-water expanded="<<ids.size()<<std::endl;continue;}
            evaluate(h,false);std::vector<double>next=old;
            for(size_t j=0;j<n;++j)next[j]+=input[j];
            double trial_out=0;
            for(size_t j=0;j<edges.size();++j){const auto&e=edges[j];const double transfer=q[j]*dt;next[e.a]-=transfer;if(e.b>=0)next[e.b]+=transfer;else trial_out+=transfer;}
            bool positive=true;for(size_t j=0;j<n;++j)if(next[j]<-1e-6)positive=false;
            if(!positive){step=dt*.5;++result.retries;if(step<.25)throw std::runtime_error("local water: negative accepted availability");continue;}
            std::vector<Head>new_level(n);std::vector<double>new_loss(n);double correction=0;
            for(size_t j=0;j<n;++j){new_loss[j]=std::min(std::max(0.0,next[j]),loss[j]);new_level[j]=curve(ids[j]).level(std::max(0.0,next[j]-new_loss[j]));correction=std::max(correction,std::fabs(new_level[j]-h[j]));}
            if(correction>c.get("surface.gs_tol_m")){if(trace)std::cerr<<"local-water retry correction="<<correction<<std::endl;step=dt*.5;++result.retries;if(step<.25)throw std::runtime_error("local water: conservative volume/stage correction exceeds tolerance");continue;}
            std::set<int>expand_basins;
            for(int fi:divide_faces){const auto&f=m.faces[fi];const int a=included[f.a]?f.a:f.b,b=included[f.a]?f.b:f.a,j=index[a];if(j<0 || next[j]-new_loss[j]<=1e-10)continue;const double freeboard=Head(face_geometry[fi].lo)-h[j];if(freeboard<-1e-7)expand_basins.insert(basin[b]);result.minimum_divide_freeboard_m=std::min(result.minimum_divide_freeboard_m,freeboard);++result.divide_tests;}
            if(!expand_basins.empty()){std::string error="local water: expand_basins=";for(int root:expand_basins)error+=std::to_string(root)+",";throw std::runtime_error(error);}
            day_out+=trial_out;
            if(day>=size_t(std::max(w.start_day,w.evaluation_start_day)))for(size_t j=0;j<edges.size();++j){const auto&e=edges[j];const double transfer=std::fabs(q[j])*dt;result.mean_transfer_m3s[e.face]+=q[j]*dt*(ids[e.a]==m.faces[e.face].a?1:-1);result.mean_absolute_transfer_m3s[e.face]+=transfer;
                if(e.b>=0 && !e.one_way && transfer>0){const auto&fg=face_geometry[e.face];const Head head=q[j]>0?h[e.a]:h[e.b];const double d=head.difference(Head(fg.lo));if(d>0){const bool partial=head<fg.hi;const double width=partial?fg.length*d/(fg.hi-fg.lo):fg.length,area=partial?.5*width*d:fg.length*(d+head.difference(Head(fg.hi)))*.5;if(area>0 && width>0){const double froude=std::fabs(q[j])/(area*std::sqrt(9.81*area/width));result.maximum_surface_froude=std::max(result.maximum_surface_froude,froude);result.surface_face_transfer_m3+=transfer;if(froude>1)result.supercritical_face_transfer_m3+=transfer;}}}}
            for(size_t j=0;j<edges.size();++j)if(edges[j].b<0)face_out[edges[j].face]+=q[j]*dt;
            for(size_t j=0;j<n;++j){const int k=ids[j];const double actual_loss=new_loss[j],evap=et[j]>0?actual_loss*ep[j]/et[j]:0;next[j]=std::max(0.0,next[j]-actual_loss);volume[k]=next[j];level[k]=h[j];result.max_local_residual=std::max(result.max_local_residual,std::fabs(res[j]));result.max_surface_jump=std::max(result.max_surface_jump,std::fabs(new_level[j]-h[j]));day_input+=input[j];day_evap+=evap;day_seep+=actual_loss-evap;}
            guess=level;day_input+=bypass;day_out+=bypass;elapsed+=dt;++result.substeps;step=std::min(max_step,dt*1.5);
            if(int(day)==w.moment_day && result.moment_day<0 && std::fabs(elapsed-w.moment_seconds)<1e-6)capture_moment(int(day));
            if(day_frame && day>=size_t(std::max(0,w.evaluation_start_day)) && !midday_saved && std::fabs(elapsed-w.day_seconds*.5)<1e-6){std::vector<double>high(nc),low(nc);for(size_t k=0;k<nc;++k){high[k]=level[k].hi;low[k]=level[k].lo;}day_frame(int(day),high,volume,ids,step,low,elapsed);midday_saved=true;}
        }
        double storage=std::accumulate(volume.begin(),volume.end(),0.0);result.total_storage.push_back(storage);result.exit_m3.push_back(day_out);result.input_m3.push_back(day_input);result.evap_m3.push_back(day_evap);result.seep_m3.push_back(day_seep);
        result.input+=day_input;result.evap+=day_evap;result.seep+=day_seep;result.outlet+=day_out;
        result.outlet_faces.emplace_back();result.outlet_volumes.emplace_back();for(const auto&[face,value]:face_out){result.outlet_faces.back().push_back(face);result.outlet_volumes.back().push_back(value);}
        const bool snapshot=std::find(snapshots.begin(),snapshots.end(),int(day))!=snapshots.end(),frame=day_frame && (day>=size_t(std::max(0,w.evaluation_start_day)) || day%20==0 || day+1==nd);
        if(snapshot || frame){std::vector<double>high(nc),low(nc);for(size_t k=0;k<nc;++k){high[k]=level[k].hi;low[k]=level[k].lo;}if(snapshot){result.stages.push_back(high);result.stages_low.push_back(low);result.volumes.push_back(volume);}if(frame)day_frame(int(day),high,volume,ids,step,low,w.day_seconds);}
        if(progress)progress(int(day),storage,w.day_seconds);
    }
    const double duration=(int(nd)-std::max(w.start_day,w.evaluation_start_day))*w.day_seconds;
    for(auto&v:result.mean_transfer_m3s)v/=std::max(1.0,duration);
    for(auto&v:result.mean_absolute_transfer_m3s)v/=std::max(1.0,duration);
    result.final=std::accumulate(volume.begin(),volume.end(),0.0);result.residual=result.initial+result.input-result.evap-result.seep-result.outlet-result.final;return result;
}
}
