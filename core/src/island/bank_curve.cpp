#include "skyisle/island/bank_curve.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>

namespace skyisle::island {
namespace {
using Edge=std::pair<int,int>;
using Box=std::array<double,4>;
Edge edge(int a,int b){return {std::min(a,b),std::max(a,b)};}
double bed(const LocalNode& p){return p.rock+p.soil;}
double distance(const BankPoint& a,const BankPoint& b){return std::hypot(a.x-b.x,a.z-b.z);}
BankPoint mix(const BankPoint& a,const BankPoint& b,double t){
    return {a.x+t*(b.x-a.x),a.z+t*(b.z-a.z),a.height+t*(b.height-a.height),
            a.cover+t*(b.cover-a.cover),std::max(a.slope,b.slope),false,a.rock_allowance+t*(b.rock_allowance-a.rock_allowance)};
}
bool inside(double x,double z,const std::vector<Box>& windows) {
    return std::any_of(windows.begin(),windows.end(),[&](const Box& b){return x>=b[0] && x<=b[2] && z>=b[1] && z<=b[3];});
}
std::pair<double,double> wet_span(double a,double b) {
    if(a<=0 && b<=0)return {0,0};
    if(a>=0 && b>=0)return {0,1};
    const double t=a/(a-b);
    return a>0?std::make_pair(0.,t):std::make_pair(t,1.);
}
struct Contact { int face;double a,b; };

struct Lines {
    std::vector<BankPoint> vertices;
    std::vector<std::vector<int>> adjacent;
    std::set<Edge> links;
    int vertex(BankPoint p){vertices.push_back(p);adjacent.emplace_back();return int(vertices.size()-1);}
    void link(int a,int b) {
        if(a==b || !links.emplace(edge(a,b)).second)return;
        adjacent[a].push_back(b);adjacent[b].push_back(a);
    }
    void collect(BankGuide role,std::vector<BankPath>& paths) {
        auto trace=[&](int start,int next){
            BankPath path;path.role=role;
            int prev=start;
            path.points.push_back(vertices[start]);
            while(links.erase(edge(prev,next))) {
                if(next==start){path.closed=true;break;}
                auto p=vertices[next];p.fixed|=adjacent[next].size()!=2;path.points.push_back(p);
                if(adjacent[next].size()!=2)break;
                const auto& pair=adjacent[next];const int forward=pair[0]==prev?pair[1]:pair[0];
                prev=next;next=forward;
            }
            if(!path.closed){path.points.front().fixed=true;path.points.back().fixed=true;}
            if(path.points.size()>=2)paths.push_back(std::move(path));
        };
        for(size_t i=0;i<adjacent.size();++i)if(adjacent[i].size()!=2)
            for(int n:adjacent[i])if(links.count(edge(int(i),n)))trace(int(i),n);
        while(!links.empty()){const auto e=*links.begin();trace(e.first,e.second);}
    }
};
struct Stage {double sum=0,weight=0;};
using Diamond=std::array<std::array<double,2>,4>;
Diamond footprint(const BankBend& b){
    const double x=b.control.x,z=b.control.z,w=2.*std::abs(b.sag);
    return {{{b.a.x,b.a.z},{x-w*b.dz,z+w*b.dx},{b.b.x,b.b.z},{x+w*b.dz,z-w*b.dx}}};
}
bool overlaps(const BankBend& first,const BankBend& second){
    if(distance(first.control,second.control)>=first.radius+second.radius)return false;
    const auto a=footprint(first),b=footprint(second);
    for(const auto* shape:{&a,&b})for(size_t i=0;i<4;++i){
        const auto p=(*shape)[i],q=(*shape)[(i+1)%4];const double nx=p[1]-q[1],nz=q[0]-p[0];
        auto range=[&](const Diamond& polygon){
            double lo=INFINITY,hi=-INFINITY;
            for(const auto& v:polygon){const double d=(v[0]-p[0])*nx+(v[1]-p[1])*nz;lo=std::min(lo,d);hi=std::max(hi,d);}
            return std::make_pair(lo,hi);
        };
        const auto left=range(a),right=range(b);
        if(std::min(left.second,right.second)<=std::max(left.first,right.first)+1e-12*std::hypot(nx,nz))return false;
    }
    return true;
}
BankBend scaled(BankBend b,double scale){
    b.a=mix(b.control,b.a,scale);b.b=mix(b.control,b.b,scale);
    b.half_span*=scale;b.sag*=scale;b.radius*=scale;return b;
}
}

uint64_t bank_source_identity(const LocalMesh& mesh){
    uint64_t hash=14695981039346656037ULL;
    auto add=[&](uint64_t x){hash^=x;hash*=1099511628211ULL;};
    auto number=[&](double x){uint64_t bits;std::memcpy(&bits,&x,sizeof(bits));add(bits);};
    add(mesh.island);add(mesh.nodes.size());add(mesh.triangles.size());add(mesh.cells.size());
    for(const auto& p:mesh.nodes){number(p.x);number(p.z);number(p.rock);number(p.soil);number(p.top);number(p.floor);}
    for(const auto& t:mesh.triangles){add(t.a);add(t.b);add(t.c);add(t.cell);}
    return hash;
}
BankCurvePlan bank_curve_plan(const LocalMesh& mesh,const std::vector<double>& depth,const std::vector<int>& kind,
        const std::vector<int>& body,const std::vector<double>& lake_area,const std::vector<std::array<int,2>>& channels,
        const std::vector<Box>& windows,double tolerance,const std::vector<int>& protected_nodes) {
    const auto count=mesh.triangles.size();
    if(depth.size()!=3*count || kind.size()!=count || body.size()!=count || windows.empty() || !(tolerance>0 && std::isfinite(tolerance)))
        throw std::invalid_argument("bank survey: missing signed water columns or survey window");
    for(auto b:windows)if(!(b[0]<b[2] && b[1]<b[3] && std::isfinite(b[0]+b[1]+b[2]+b[3])))
        throw std::invalid_argument("bank survey: invalid bounds");
    std::vector<uint8_t> protect(mesh.nodes.size());
    for(int k:protected_nodes){if(k<0 || size_t(k)>=protect.size())throw std::invalid_argument("bank survey: invalid anchor");protect[k]=1;}
    std::vector<uint8_t> waterfront(mesh.nodes.size());
    for(size_t i=0;i<count;++i){
        const auto& t=mesh.triangles[i];const double* d=&depth[i*3];
        if(kind[i]==3 || std::min({d[0],d[1],d[2]})>0. || std::max({d[0],d[1],d[2]})<=0.)continue;
        for(int k:{t.a,t.b,t.c})if(inside(mesh.nodes[k].x,mesh.nodes[k].z,windows))waterfront[k]=1;
    }
    BankCurvePlan plan;plan.source_geometry=bank_source_identity(mesh);plan.fixed_nodes=protected_nodes;
    plan.rock_profiles=surveyed_rock_edges(mesh,waterfront,protect);
    std::vector<double> rock_allowance(mesh.nodes.size());
    for(const auto& e:plan.rock_profiles)for(int k:{e.a,e.b})rock_allowance[k]=std::max(rock_allowance[k],std::abs(e.midpoint_delta));
    auto point=[&](int i){
        const auto& p=mesh.nodes.at(i);double slope=0.;
        for(int e=mesh.offsets[i];e<mesh.offsets[i+1];++e)
            slope=std::max(slope,std::abs(bed(p)-bed(mesh.nodes[mesh.adjacent[e]]))/mesh.edges[mesh.edge_index[e]].length);
        return BankPoint{p.x,p.z,bed(p),p.soil,slope,p.boundary || bool(protect[i]),rock_allowance[i]};
    };
    Lines axes;std::map<int,int> axis_nodes;
    for(const auto& e:channels){
        const auto& a=mesh.nodes.at(e[0]);const auto& b=mesh.nodes.at(e[1]);
        if(!inside(a.x,a.z,windows) || !inside(b.x,b.z,windows))continue;
        for(int k:e)if(!axis_nodes.count(k))axis_nodes[k]=axes.vertex(point(k));
        axes.link(axis_nodes[e[0]],axis_nodes[e[1]]);
    }
    for(auto [node,k]:axis_nodes)if(axes.adjacent[k].size()!=2)plan.fixed_nodes.push_back(node);
    axes.collect(BankGuide::ChannelAxis,plan.paths);

    // Grade estimates can share a vertex only on a component whose measured
    // faces have a common, positive-width opening. Point contacts and changes
    // from retained water to open flow do not link two shores together.
    std::vector<int> selected,parents;
    std::map<Edge,Contact> contacts;
    auto root=[&](int i){while(parents[i]!=i){parents[i]=parents[parents[i]];i=parents[i];}return i;};
    for(size_t i=0;i<count;++i){
        const auto& t=mesh.triangles[i];const auto& p=mesh.nodes[t.a];
        const auto& q=mesh.nodes[t.b];const auto& r=mesh.nodes[t.c];
        if(!inside((p.x+q.x+r.x)/3.,(p.z+q.z+r.z)/3.,windows) || kind[i]==3)continue;
        const double* d=&depth[3*i];
        if(!std::isfinite(d[0]+d[1]+d[2]) || std::max({d[0],d[1],d[2]})<=0.)continue;
        const int index=int(selected.size());selected.push_back(int(i));parents.push_back(index);
        const int ids[]={t.a,t.b,t.c};
        for(int j=0;j<3;++j){
            const int k=(j+1)%3;const auto key=edge(ids[j],ids[k]);
            const auto span=ids[j]==key.first?wet_span(d[j],d[k]):wet_span(d[k],d[j]);
            if(span.first>=span.second)continue;
            auto slot=contacts.emplace(key,Contact{index,span.first,span.second});
            if(!slot.second){
                const auto& other=slot.first->second;
                if(body[selected[other.face]]==body[i] && std::min(span.second,other.b)>std::max(span.first,other.a))
                    parents[root(index)]=root(other.face);
            }
        }
    }
    std::map<std::pair<int,int>,Stage> grades;
    std::map<int,BankGuide> roles;
    for(size_t i=0;i<selected.size();++i){
        const int face=selected[i],component=root(int(i)),basin=body[face];
        if(basin>=0 && size_t(basin)>=lake_area.size())throw std::invalid_argument("bank survey: invalid water body");
        auto slot=roles.emplace(component,BankGuide::OtherBank);
        if(basin>=0)slot.first->second=lake_area[basin]>=LAKE_AREA_M2?BankGuide::LakeBank:BankGuide::PoolBank;
        else if(kind[face]==1)slot.first->second=BankGuide::ChannelBank;
        const auto& t=mesh.triangles[face];const int ids[]={t.a,t.b,t.c};
        for(int j=0;j<3;++j){
            auto& g=grades[{component,ids[j]}];g.sum+=t.area*(bed(mesh.nodes[ids[j]])+depth[3*face+j]);g.weight+=t.area;
        }
    }
    std::map<int,Lines> networks;
    std::map<std::tuple<int,int,int>,int> crossings;
    for(size_t i=0;i<selected.size();++i){
        const int face=selected[i],component=root(int(i));const auto& t=mesh.triangles[face];
        const int ids[]={t.a,t.b,t.c};double d[3];
        for(int j=0;j<3;++j){const auto& g=grades.at({component,ids[j]});d[j]=g.sum/g.weight-bed(mesh.nodes[ids[j]]);}
        std::array<int,2> cuts{};int nc=0;auto& network=networks[component];
        for(int j=0;j<3;++j){
            const int k=(j+1)%3;
            if((d[j]>0)==(d[k]>0))continue;
            const double f=d[j]/(d[j]-d[k]);
            auto e=edge(ids[j],ids[k]);
            if(f==0.)e={ids[j],ids[j]};else if(f==1.)e={ids[k],ids[k]};
            auto slot=crossings.emplace(std::make_tuple(component,e.first,e.second),-1);
            if(slot.second){
                const auto a=point(ids[j]),b=point(ids[k]);auto p=mix(a,b,f);
                p.fixed=(e.first==e.second && (protect[e.first] || mesh.nodes[e.first].boundary));
                slot.first->second=network.vertex(p);
            }
            cuts[nc++]=slot.first->second;
        }
        if(nc==2)network.link(cuts[0],cuts[1]);
    }
    for(auto& pair:networks)pair.second.collect(roles.at(pair.first),plan.paths);

    std::vector<BankBend> candidates;
    for(size_t pi=0;pi<plan.paths.size();++pi){
        const auto& path=plan.paths[pi];const auto& pts=path.points;const auto n=pts.size();
        for(size_t k=0;k<n;++k){
            const auto& v=pts[k];
            if(v.fixed || (!path.closed && (k==0 || k+1==n))){++plan.hard_knots;continue;}
            const auto& p=pts[(k+n-1)%n];const auto& q=pts[(k+1)%n];
            const double a=distance(p,v),b=distance(q,v);
            if(std::min(a,b)<=tolerance)continue;
            const double ax=(p.x-v.x)/a,az=(p.z-v.z)/a,bx=(q.x-v.x)/b,bz=(q.z-v.z)/b;
            const double chord=std::hypot(bx-ax,bz-az),rise=.5*std::hypot(ax+bx,az+bz);
            if(chord<.01 || rise<1e-8)continue;
            // Half of each adjacent station interval is available to this
            // bend. The cross-bank ribbon tapers to zero at both trim points.
            double trim=.5*std::min(a,b);
            const double slope=std::max({v.slope,p.slope,q.slope});
            if(slope>0.)trim=std::min(trim,2.*(v.cover+v.rock_allowance)/(rise*slope));
            if(.5*trim*rise<tolerance)continue;
            const auto left=mix(v,p,trim/a),right=mix(v,q,trim/b);
            const double dx=(bx-ax)/chord,dz=(bz-az)/chord;
            const double h=(v.z-.5*(left.z+right.z))*dx-(v.x-.5*(left.x+right.x))*dz;
            candidates.push_back({path.role,int(pi),int(k),left,v,right,std::max(trim,2.*std::abs(h)),.5*trim*chord,h,dx,dz});
        }
    }
    // Disjoint mobile patches give every bank one sediment budget and keep
    // neighbouring shores, confluences and holes from being rounded together.
    std::stable_sort(candidates.begin(),candidates.end(),[](const auto& a,const auto& b){return std::abs(a.sag)>std::abs(b.sag);});
    const double bin=mesh.source_res;std::map<Edge,std::vector<int>> bins;
    auto bins_for=[&](const BankBend& b,auto visit){
        for(int i=int(std::floor((b.control.x-b.radius)/bin));i<=int(std::floor((b.control.x+b.radius)/bin));++i)
            for(int j=int(std::floor((b.control.z-b.radius)/bin));j<=int(std::floor((b.control.z+b.radius)/bin));++j)visit(Edge{i,j});
    };
    for(auto b:candidates){
        std::set<int> neighbors;
        bins_for(b,[&](Edge key){const auto it=bins.find(key);if(it!=bins.end())neighbors.insert(it->second.begin(),it->second.end());});
        double scale=1.;
        for(int i:neighbors)if(overlaps(scaled(b,scale),plan.bends[i])){
            double lo=0.,hi=scale;
            for(int k=0;k<36;++k){const double mid=.5*(lo+hi);if(overlaps(scaled(b,mid),plan.bends[i]))hi=mid;else lo=mid;}
            scale=lo;
        }
        if(.5*std::abs(b.sag)*scale<tolerance)continue;
        b=scaled(b,scale);
        const int index=int(plan.bends.size());plan.bends.push_back(b);
        bins_for(b,[&](Edge key){bins[key].push_back(index);});
    }
    return plan;
}
} // namespace skyisle::island
