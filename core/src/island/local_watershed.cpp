#include "skyisle/island/local_watershed.hpp"
#include "skyisle/island/local_passages.hpp"
#include "skyisle/island/contact_solution.hpp"
#include "skyisle/island/local_runout.hpp"
#include "skyisle/island/lateral_erosion.hpp"
#include "submerged_bedload.hpp"
#include "submerged_deposition.hpp"
#include <memory>
#include "skyisle/island/channel_shape.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
namespace skyisle::island {
namespace {
int64_t grid_key(int r,int c) {return int64_t((uint64_t(uint32_t(r))<<32)|uint32_t(c));}
double cross(double ax,double az,double bx,double bz){return ax*bz-az*bx;}
}
LocalMesh local_mesh(const Group& g,const Group& pilot,int island,int refinement,const std::vector<uint8_t>&quad_levels,
        const GridD* common_column_shift,std::vector<double>* sampled_column_shift) {
    if(refinement<1 || refinement>64 || g.H!=pilot.H || g.W!=pilot.W || g.strat_top.size()!=g.height.size()
       || g.skel_top.size()!=g.height.size() || g.runoff.size()!=g.height.size())
        throw std::invalid_argument("local mesh: incomplete initial source or invalid refinement");
    LocalMesh m;m.island=island;m.refinement=refinement;m.source_res=g.res_km*1000;
    if(island<0 || island>=int(g.islands.size()))throw std::invalid_argument("local mesh: island absent");
    if(common_column_shift) {
        if(common_column_shift->H!=g.H || common_column_shift->W!=g.W)
            throw std::invalid_argument("local mesh: shift must cover the original grid");
        for(size_t k=0;k<g.island_id.size();++k)
            if(g.island_id.v[k]==island && !std::isfinite(common_column_shift->v[k]))
                throw std::invalid_argument("local mesh: nonfinite shift on island");
    }
    if (sampled_column_shift) sampled_column_shift->clear();
    m.strat=g.islands[island].strat;
    const int H=g.H,W=g.W,unit=2*refinement;
    std::vector<uint8_t> valid(size_t(H-1)*(W-1)),fine(valid.size());
    if(!quad_levels.empty()){
        if(quad_levels.size()!=valid.size() || (refinement&(refinement-1)))throw std::invalid_argument("local mesh: explicit levels require a same-source quad raster and power-of-two maximum");
        for(int level:quad_levels)if(level<1 || level>refinement || (level&(level-1)))throw std::invalid_argument("local mesh: invalid source-quad subdivision level");
    }
    auto at=[&](int r,int c){return size_t(r)*(W-1)+c;};
    auto feature=[&](int k) {
        return (pilot.river.size() && pilot.river.v[k]>0) || (pilot.lake.size() && pilot.lake.v[k])
            || (pilot.acc_km2.size() && pilot.acc_km2.v[k]>=.3);
    };
    for(int r=0;r+1<H;++r)for(int c=0;c+1<W;++c) {
        const int k[4]={r*W+c,r*W+c+1,(r+1)*W+c,(r+1)*W+c+1};bool ok=true,refine=false;
        for(int p:k){ok&=g.island_id.v[p]==island;refine|=feature(p);}valid[at(r,c)]=ok;
        fine[at(r,c)]=ok?(quad_levels.empty()?(refine?refinement:1):quad_levels[at(r,c)]):0;
    }
    // One native-cell halo around physically identified channel/basin cells.
    const auto flags=fine;
    for(int r=0;r+1<H;++r)for(int c=0;c+1<W;++c)if(quad_levels.empty() && valid[at(r,c)])
        for(int dr=-1;dr<=1;++dr)for(int dc=-1;dc<=1;++dc)
            if(r+dr>=0 && r+dr<H-1 && c+dc>=0 && c+dc<W-1 && flags[at(r+dr,c+dc)]>1)fine[at(r,c)]=uint8_t(refinement);
    std::unordered_map<int64_t,int> nodes;
    auto node=[&](int rr,int cc) {
        const auto key=grid_key(rr,cc);auto found=nodes.find(key);if(found!=nodes.end())return found->second;
        const double r=double(rr)/unit,c=double(cc)/unit;
        LocalNode n;n.x=g.x0*1000+(c+.5)*m.source_res;n.z=-g.y0*1000+(r+.5)*m.source_res;
        const int ri=std::clamp(int(std::lround(r)),0,H-1),ci=std::clamp(int(std::lround(c)),0,W-1);n.source_cell=ri*W+ci;
        auto sample=[&](const GridD&field,double fallback) {return field.size() ? sample_source_grid(field,g.island_id,r,c,island,true,false):fallback;};
        const double ground=sample(g.height,0);n.soil=sample(g.loose0,0);n.rock=ground-n.soil;
        n.top=sample(g.strat_top,0);n.floor=sample(g.skel_top,-1e6);
        double dz = 0;
        if(common_column_shift) {
            // Raster fields can choose different triangulation diagonals. Interpolate
            // the structural displacement once so it cannot create or thin rock.
            dz=sample(*common_column_shift,0);
            n.rock+=dz;n.top+=dz;n.floor+=dz;
        }
        if(!std::isfinite(n.rock+n.soil+n.top+n.floor) || n.soil<0 || n.rock<n.floor-1e-6)
            throw std::invalid_argument("local mesh: invalid initial rock/soil/layer geometry");
        n.runoff_mm=sample(g.runoff,0);n.rain_mm=sample(g.rain,0);n.pet_mm=sample(g.pet,0);n.bfi=sample(g.bfi,0);
        if (sampled_column_shift) sampled_column_shift->push_back(dz);
        const int id=int(m.nodes.size());m.nodes.push_back(n);nodes.emplace(key,id);return id;
    };
    std::vector<int> centers;
    for(int r=0;r+1<H;++r)for(int c=0;c+1<W;++c)if(valid[at(r,c)]) {
        const int subdivisions=fine[at(r,c)],step=unit/subdivisions;
        for(int sr=0;sr<subdivisions;++sr)for(int sc=0;sc<subdivisions;++sc) {
            const int r0=r*unit+sr*step,c0=c*unit+sc*step;
            std::vector<std::pair<int,int>> perimeter;
            // Refined neighbours contribute hanging-edge points to the coarse fan.
            auto side_count=[&](int dr,int dc) {const int nr=r+dr,nc=c+dc;return nr>=0 && nr<H-1 && nc>=0 && nc<W-1 && fine[at(nr,nc)]>subdivisions?fine[at(nr,nc)]/subdivisions:1;};
            const int top=sr==0?side_count(-1,0):1,right=sc+1==subdivisions?side_count(0,1):1;
            const int bottom=sr+1==subdivisions?side_count(1,0):1,left=sc==0?side_count(0,-1):1;
            for(int k=0;k<top;++k)perimeter.push_back({r0,c0+k*step/top});
            for(int k=0;k<right;++k)perimeter.push_back({r0+k*step/right,c0+step});
            for(int k=0;k<bottom;++k)perimeter.push_back({r0+step,c0+step-k*step/bottom});
            for(int k=0;k<left;++k)perimeter.push_back({r0+step-k*step/left,c0});
            LocalCell cell;cell.source_cell=r*W+c;
            centers.push_back(node(r0+step/2,c0+step/2));
            for(auto p:perimeter)cell.vertices.push_back(node(p.first,p.second));m.cells.push_back(std::move(cell));
        }
    }
    assemble_local_fans(m,centers);
    return m;
}
void assemble_local_fans(LocalMesh& m,const std::vector<int>& centers) {
    if(m.hydraulic || centers.size()!=m.cells.size() || !m.triangles.empty() || !m.edges.empty() || !m.faces.empty())
        throw std::invalid_argument("local mesh: expected unassembled solid cells");
    for(auto& node:m.nodes){node.area=0;node.boundary=false;}
    for(size_t i=0;i<m.cells.size();++i) {
        auto& cell=m.cells[i];
        const int center=centers[i];
        const auto& a=m.nodes.at(center);
        cell.x=a.x;cell.z=a.z;cell.area=0;cell.triangles.clear();
        if(cell.vertices.size()<3)throw std::invalid_argument("local mesh: missing cell perimeter");
        for(size_t j=0;j<cell.vertices.size();++j) {
            const int b=cell.vertices[j],c=cell.vertices[(j+1)%cell.vertices.size()];
            const auto& p=m.nodes.at(b);const auto& q=m.nodes.at(c);
            const double area=std::fabs(cross(p.x-a.x,p.z-a.z,q.x-a.x,q.z-a.z))*.5;
            if(!(area>0 && std::isfinite(area)))throw std::runtime_error("local mesh: degenerate source triangle");
            cell.triangles.push_back(int(m.triangles.size()));
            m.triangles.push_back({center,b,c,int(i),area});
            for(int k:{center,b,c})m.nodes[k].area+=area/3;
            cell.area+=area;
        }
    }
    assemble_local_edges(m);
    std::map<std::pair<int,int>,LocalFace> face_map;
    for(size_t k=0;k<m.cells.size();++k) {
        const auto&cell=m.cells[k];for(size_t j=0;j<cell.vertices.size();++j) {
            const int u=cell.vertices[j],v=cell.vertices[(j+1)%cell.vertices.size()];const auto key=std::minmax(u,v);
            auto it=face_map.find(key);if(it==face_map.end())face_map[key]={int(k),-1,u,v,0,0};else it->second.b=int(k);
        }
    }
    for(auto&entry:face_map) {
        auto f=entry.second;const auto&u=m.nodes[f.u];const auto&v=m.nodes[f.v];f.length=std::hypot(u.x-v.x,u.z-v.z);
        const auto&a=m.cells[f.a];f.distance=f.b>=0?std::hypot(a.x-m.cells[f.b].x,a.z-m.cells[f.b].z):std::hypot(a.x-(u.x+v.x)*.5,a.z-(u.z+v.z)*.5);
        m.faces.push_back(f);
    }
}
void assemble_local_edges(LocalMesh& m) {
    if(!m.edges.empty())throw std::invalid_argument("local mesh: edges already assembled");
    struct EdgeBuild {int a,b,count=0;double area=0;};std::map<std::pair<int,int>,EdgeBuild> edge_map;
    for(const auto&t:m.triangles)for(auto e:{std::minmax(t.a,t.b),std::minmax(t.b,t.c),std::minmax(t.c,t.a)}) {
        auto&b=edge_map[e];b.a=e.first;b.b=e.second;++b.count;b.area+=t.area;
    }
    m.offsets.assign(m.nodes.size()+1,0);
    for(const auto&entry:edge_map) {
        if(entry.second.count>2)throw std::invalid_argument("local mesh: non-manifold terrain edge");
        const auto&e=entry.second;const double length=std::hypot(m.nodes[e.a].x-m.nodes[e.b].x,m.nodes[e.a].z-m.nodes[e.b].z);
        m.edges.push_back({e.a,e.b,length,2*e.area/(3*length)});++m.offsets[e.a+1];++m.offsets[e.b+1];
        if(e.count==1)m.nodes[e.a].boundary=m.nodes[e.b].boundary=true;
    }
    std::partial_sum(m.offsets.begin(),m.offsets.end(),m.offsets.begin());m.adjacent.resize(m.offsets.back());m.edge_index.resize(m.offsets.back());auto cursor=m.offsets;
    for(size_t k=0;k<m.edges.size();++k) {const auto&e=m.edges[k];for(auto p:{std::pair<int,int>{e.a,e.b},{e.b,e.a}}) {const int at_=cursor[p.first]++;m.adjacent[at_]=p.second;m.edge_index[at_]=int(k);}}
}
LocalMesh local_hydraulic_mesh(const LocalMesh&source,const std::vector<int>&portal_nodes) {
    LocalMesh out=source;out.cells.clear();out.faces.clear();out.hydraulic=true;
    std::vector<uint8_t> portal(source.nodes.size());
    for(int k:portal_nodes){
        if(k<0 || size_t(k)>=portal.size())throw std::invalid_argument("hydraulic mesh: portal outside terrain");
        portal[k]=1;
    }
    auto ground=[&](int k){return source.nodes[k].rock+source.nodes[k].soil;};
    for(const auto&cell:source.cells) {
        std::vector<int>vertices=cell.vertices;for(int ti:cell.triangles){const auto&t=source.triangles[ti];for(int v:{t.a,t.b,t.c})if(std::find(vertices.begin(),vertices.end(),v)==vertices.end())vertices.push_back(v);}
        auto local=[&](int v){return int(std::find(vertices.begin(),vertices.end(),v)-vertices.begin());};
        std::vector<std::pair<int,int>>links;for(int ti:cell.triangles){const auto&t=source.triangles[ti];for(auto e:{std::pair<int,int>{t.a,t.b},{t.b,t.c},{t.c,t.a}})links.push_back({local(e.first),local(e.second)});}
        std::vector<int>order(vertices.size()),parent(vertices.size(),-1);std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](int a,int b){return ground(vertices[a])<ground(vertices[b]);});
        auto root=[&](int k){while(parent[k]!=k){parent[k]=parent[parent[k]];k=parent[k];}return k;};
        int components=0;bool disconnected=false;
        for(size_t first=0;first<order.size();) {
            size_t last=first;const double z=ground(vertices[order[first]]);
            while(last<order.size() && ground(vertices[order[last]])==z){parent[order[last]]=order[last];++components;++last;}
            for(auto[a,b]:links)if(parent[a]>=0 && parent[b]>=0){a=root(a);b=root(b);if(a!=b){parent[b]=a;--components;}}
            if(components>1){disconnected=true;break;}first=last;
        }
        const bool split_portal=cell.triangles.size()>1 && std::any_of(vertices.begin(),vertices.end(),[&](int k){return portal[k]!=0;});
        if(!disconnected && !split_portal){const int id=int(out.cells.size());out.cells.push_back(cell);for(int ti:cell.triangles)out.triangles[ti].cell=id;}
        else {
            ++out.hydraulic_split_cells;
            for(int ti:cell.triangles){auto&t=out.triangles[ti];LocalCell part;part.vertices={t.a,t.b,t.c};part.triangles={ti};part.source_cell=cell.source_cell;part.area=t.area;for(int v:part.vertices){part.x+=out.nodes[v].x/3;part.z+=out.nodes[v].z/3;}t.cell=int(out.cells.size());out.cells.push_back(std::move(part));}
        }
    }
    // Keep the identical terrain triangles. Only storage ownership and the
    // newly exposed internal hydraulic faces change; no bed vertex is moved.
    std::vector<int>left(source.edges.size(),-1),right(left.size(),-1);
    for(const auto&t:out.triangles)for(auto[a,b]:{std::pair<int,int>{t.a,t.b},{t.b,t.c},{t.c,t.a}}){int ei=-1;for(int p=source.offsets[a];p<source.offsets[a+1];++p)if(source.adjacent[p]==b){ei=source.edge_index[p];break;}if(ei<0)throw std::runtime_error("hydraulic mesh: missing terrain edge");if(left[ei]<0)left[ei]=t.cell;else if(right[ei]<0)right[ei]=t.cell;else throw std::runtime_error("hydraulic mesh: non-manifold terrain");}
    for(size_t k=0;k<source.edges.size();++k)if(left[k]>=0 && left[k]!=right[k]){const auto&e=source.edges[k];LocalFace f{left[k],right[k],e.a,e.b,e.length,0};const auto&a=out.cells[f.a];const auto&u=out.nodes[f.u];const auto&v=out.nodes[f.v];f.distance=f.b>=0?std::hypot(a.x-out.cells[f.b].x,a.z-out.cells[f.b].z):std::hypot(a.x-(u.x+v.x)*.5,a.z-(u.z+v.z)*.5);if(!(f.distance>0))throw std::runtime_error("hydraulic mesh: coincident control centers");out.faces.push_back(f);}
    return out;
}
LocalRoute local_routes(const LocalMesh&m,const std::vector<double>&z) {
    const size_t n=m.nodes.size();if(z.size()!=n)throw std::invalid_argument("local route: size mismatch");
    LocalRoute r;r.receiver.assign(n,-1);r.filled=z;r.length.assign(n,1);r.water.assign(n,0);std::vector<uint8_t>closed(n);
    using Item=std::pair<double,int>;std::priority_queue<Item,std::vector<Item>,std::greater<Item>>q;
    for(size_t k=0;k<n;++k)if(m.nodes[k].boundary){closed[k]=1;q.push({z[k],int(k)});}
    while(!q.empty()) {
        const auto[height,k]=q.top();q.pop();r.order.push_back(k);
        for(int p=m.offsets[k];p<m.offsets[k+1];++p) {
            const int j=m.adjacent[p];if(closed[j])continue;closed[j]=1;
            const double length=m.edges[m.edge_index[p]].length;r.filled[j]=std::max(z[j],height+1e-9*length);
            r.receiver[j]=k;r.length[j]=length;q.push({r.filled[j],j});
        }
    }
    if(r.order.size()!=n)throw std::runtime_error("local route: mesh component without open boundary");
    for(int k:r.order)if(!m.nodes[k].boundary) {
        double slope=-1;for(int p=m.offsets[k];p<m.offsets[k+1];++p) {
            const int j=m.adjacent[p];const double length=m.edges[m.edge_index[p]].length;
            const double s=(r.filled[k]-r.filled[j])/length;if(s>slope && r.filled[j]<r.filled[k]){slope=s;r.receiver[k]=j;r.length[k]=length;}
        }
    }
    // Order must follow the final steepest graph, not heap tie order.
    std::sort(r.order.begin(),r.order.end(),[&](int a,int b){return r.filled[a]!=r.filled[b]?r.filled[a]<r.filled[b]:a<b;});
    for(size_t k=0;k<n;++k)r.water[k]=m.nodes[k].runoff_mm*m.nodes[k].area/1000;
    for(auto it=r.order.rbegin();it!=r.order.rend();++it)if(r.receiver[*it]>=0)r.water[r.receiver[*it]]+=r.water[*it];
    return r;
}
std::vector<double> local_escape_levels(const LocalMesh&m,const std::vector<double>& ground,int stop_at) {
    const size_t n=m.nodes.size();std::vector<double>level(n,std::numeric_limits<double>::infinity());std::vector<uint8_t>closed(n);
    if(ground.size()!=n)throw std::invalid_argument("local depression: wrong ground size");
    using Item=std::pair<double,int>;std::priority_queue<Item,std::vector<Item>,std::greater<Item>>queue;
    for(size_t k=0;k<n;++k){if(!std::isfinite(ground[k]))throw std::invalid_argument("local depression: nonfinite bed");if(m.nodes[k].boundary){level[k]=ground[k];queue.push({level[k],int(k)});}}
    while(!queue.empty()) {
        const auto[height,k]=queue.top();queue.pop();if(closed[k])continue;closed[k]=1;if(k==stop_at)break;
        for(int p=m.offsets[k];p<m.offsets[k+1];++p){const int j=m.adjacent[p];if(closed[j])continue;const double next=std::max(height,ground[j]);if(next<level[j]){level[j]=next;queue.push({next,j});}}
    }
    return level;
}
LocalDepression local_depression(const LocalMesh&m,int node) {
    if(node<0 || node>=int(m.nodes.size()))throw std::invalid_argument("local depression: terrain node outside mesh");
    std::vector<double> ground;ground.reserve(m.nodes.size());
    for(const auto& n:m.nodes)ground.push_back(n.rock+n.soil);
    const auto level=local_escape_levels(m,ground,node);
    if(!std::isfinite(level[node]))throw std::runtime_error("local depression: component has no open boundary");
    LocalDepression result;result.spill_level=level[node];result.bottom=ground[node];if(result.bottom>=result.spill_level)return result;
    std::vector<uint8_t>closed(m.nodes.size());std::vector<int>pending{node};closed[node]=1;
    while(!pending.empty()){const int k=pending.back();pending.pop_back();result.nodes.push_back(k);for(int p=m.offsets[k];p<m.offsets[k+1];++p){const int j=m.adjacent[p];if(!closed[j] && ground[j]<result.spill_level){closed[j]=1;pending.push_back(j);}}}
    std::sort(result.nodes.begin(),result.nodes.end());return result;
}
// Integrate each linear vertex basis over the actual inundated polygon. The
// disjoint shares are used for both seepage and exchange of mobile sediment.
std::array<double,3> local_wet_vertex_areas(const LocalTriangle&t,const std::array<double,3>&bed,double head){
    using Weight=std::array<double,3>;
    if(head<=std::min({bed[0],bed[1],bed[2]}))return {};
    if(head>=std::max({bed[0],bed[1],bed[2]}))return {t.area/3,t.area/3,t.area/3};
    std::array<Weight,4> polygon{};int n=0;
    for(int i=0;i<3;++i){
        const int j=(i+1)%3;const bool a=bed[i]<head,b=bed[j]<head;
        if(a){Weight point{};point[i]=1;polygon[n++]=point;}
        if(a!=b){const double f=(head-bed[i])/(bed[j]-bed[i]);Weight point{};point[i]=1-f;point[j]=f;polygon[n++]=point;}
    }
    Weight result{};
    for(int j=1;j+1<n;++j){
        const auto&a=polygon[0];const auto&b=polygon[j];const auto&c=polygon[j+1];
        const double area=t.area*std::fabs((b[1]-a[1])*(c[2]-a[2])-(c[1]-a[1])*(b[2]-a[2]));
        for(int i=0;i<3;++i)result[i]+=area*(a[i]+b[i]+c[i])/3;
    }
    return result;
}
std::vector<WaterBedFace> local_faces(const LocalMesh&m,const std::vector<double>&stage) {
    if(!stage.empty() && stage.size()!=m.cells.size())throw std::invalid_argument("local faces: stage/cell mismatch");
    std::vector<WaterBedFace> out;out.reserve(m.triangles.size());
    for(const auto&t:m.triangles) {
        WaterBedFace f;f.island=m.island;f.kind=1;int j=0;
        for(int k:{t.a,t.b,t.c}) {const auto&v=m.nodes[k];const double h=v.rock+v.soil;f.v[j++]={v.x,v.z,h,stage.empty()?h-1:stage[t.cell]};}out.push_back(f);
    }
    return out;
}
double local_coefficient_bound(const LocalMesh&m,const Config&c,double dt) {
    const double solid=1-c.get("surface.porosity"),exponent=c.get("surface.spl_m"),kref=c.get("surface.k_ref"),sref=c.get("surface.tensile_ref_mpa"),deposit=c.get("surface.deposit_g");
    const auto strength=c.list("surface.tensile_mpa"),fines=c.list("surface.fines");double bound=1;
    std::vector<double> facet_altitude;
    if(c.get("local.facet_flow",0)!=0){facet_altitude.assign(m.nodes.size(),INFINITY);
        for(const auto& t:m.triangles){const int id[]={t.a,t.b,t.c};for(int j=0;j<3;++j){const auto& a=m.nodes[id[(j+1)%3]];const auto& b=m.nodes[id[(j+2)%3]];
            facet_altitude[id[j]]=std::min(facet_altitude[id[j]],2*t.area/std::hypot(a.x-b.x,a.z-b.z));}}}
    for(size_t k=0;k<m.nodes.size();++k)if(!m.nodes[k].boundary) {
        double length=1e100;for(int p=m.offsets[k];p<m.offsets[k+1];++p)length=std::min(length,m.edges[m.edge_index[p]].length);
        if(!facet_altitude.empty())length=std::min(length,facet_altitude[k]);
        for(int li=1;li<LI_PUMICE;++li) {
            const double excess=std::max(0.0,(1-fines[li-1])/solid-1),K=kref*std::pow(sref/strength[li-1],2);
            bound=std::min(bound,1-dt*K*std::pow(m.nodes[k].area*deposit,exponent)/length*std::pow(excess,exponent+1));
        }
    }
    return bound;
}
void LocalSolidLedger::remove_alluvium(int k,double thickness,double solid_area) {
    if(direct_alluvium_m.empty() || thickness<=0)return;
    const double removed=std::min(thickness,direct_alluvium_m[k]);
    direct_alluvium_m[k]-=removed;labeled_solid_removed_m3+=removed*solid_area;
}
void local_relax_loose(LocalMesh&m,const Config&c,LocalSolidLedger&ledger,const std::vector<int>* disturbed,std::vector<int>* changed) {
    const double angle=c.get("surface.slide_friction_deg")*PI/180,solid=1-m.porosity,tolerance=c.get("surface.gs_tol_m");
    if(!(angle>0 && angle<PI/2 && solid>0 && tolerance>0))throw std::invalid_argument("local loose transport: invalid friction or numerical tolerance");
    const double slope=std::tan(angle);std::queue<int>pending;std::vector<uint8_t>queued(m.nodes.size());
    std::vector<int> inspected;std::vector<uint8_t> inspected_flag(disturbed?m.nodes.size():0),changed_flag(changed?m.nodes.size():0);
    auto enqueue=[&](int k){if(!queued[k] && !m.nodes[k].boundary && m.nodes[k].soil>0){queued[k]=1;pending.push(k);
        if(disturbed && !inspected_flag[k]){inspected_flag[k]=1;inspected.push_back(k);}}};
    auto modified=[&](int k){if(changed && !changed_flag[k]){changed_flag[k]=1;changed->push_back(k);}};
    if(disturbed){for(int k:*disturbed){if(k<0 || size_t(k)>=m.nodes.size())throw std::invalid_argument("local loose transport: invalid disturbed vertex");enqueue(k);for(int j=m.offsets[k];j<m.offsets[k+1];++j)enqueue(m.adjacent[j]);}}
    else for(size_t k=0;k<m.nodes.size();++k)enqueue(int(k));
    size_t updates=0;const size_t maximum=std::max(size_t(1000),m.edges.size()*64);
    while(!pending.empty()) {
        const int hi=pending.front();pending.pop();queued[hi]=0;auto&a=m.nodes[hi];
        if(a.soil<=0)continue;
        for(int p=m.offsets[hi];p<m.offsets[hi+1];++p) {
            const int lo=m.adjacent[p];auto&b=m.nodes[lo];const auto&edge=m.edges[m.edge_index[p]];
            const double excess=(a.rock+a.soil)-(b.rock+b.soil)-slope*edge.length;
            if(excess<=tolerance)continue;
            const double available=a.soil*a.area,inverse_area=1/a.area+(b.boundary?0:1/b.area);
            const double moved=std::min(available,excess/inverse_area);if(!(moved>0))continue;
            const double before_a=a.soil,before_b=b.soil;
            a.soil=moved==available?0:std::min(before_a,(available-moved)/a.area);
            ledger.remove_alluvium(hi,before_a-a.soil,solid*a.area);
            if(b.boundary){ledger.gravity_out+=moved*solid;ledger.bed_out+=moved*solid;}
            else {b.soil+=moved/b.area;modified(lo);}modified(hi);
            const double from=solid*a.area*(before_a-a.soil),to=b.boundary?solid*moved:solid*b.area*(b.soil-before_b);
            // At subnormal thicknesses a relative roundoff bound can itself
            // be zero. Converting one depth ulp on each side back to volume
            // sets the absolute precision of this conservation check.
            const double min_depth=std::numeric_limits<double>::denorm_min();
            const double subnormal_bound=min_depth*(4.+2.*solid*(a.area+(b.boundary?0.:b.area)));
            const double residual=std::fabs(from-to),roundoff=subnormal_bound+
                64*std::numeric_limits<double>::epsilon()*solid*(a.area*(before_a+a.soil)+(b.boundary?moved:b.area*(before_b+b.soil)));
            ledger.max_loose_transfer_residual_m3=std::max(ledger.max_loose_transfer_residual_m3,residual);
            if(residual>roundoff){std::ostringstream message;message.precision(17);message<<"local loose transport: face inventory transfer lost material; from="<<from<<" to="<<to<<" residual="<<residual<<" roundoff="<<roundoff<<" hi="<<hi<<" lo="<<lo<<" area_a="<<a.area<<" area_b="<<b.area<<" soil_a0="<<before_a<<" soil_a1="<<a.soil<<" soil_b0="<<before_b<<" soil_b1="<<b.soil<<" moved="<<moved;throw std::runtime_error(message.str());}
            ledger.loose_face_transfer+=moved*solid;++ledger.loose_transfers;
            if(++updates>maximum)throw std::runtime_error("local loose transport: edge stability did not converge");
            enqueue(hi);enqueue(lo);
            for(int q=m.offsets[hi];q<m.offsets[hi+1];++q)enqueue(m.adjacent[q]);
            if(a.soil<=0)break;
        }
    }
    double error=0;
    if(disturbed){for(int k:inspected){const auto& a=m.nodes[k];if(a.boundary || a.soil<=0)continue;
        for(int j=m.offsets[k];j<m.offsets[k+1];++j){const auto& b=m.nodes[m.adjacent[j]];error=std::max(error,(a.rock+a.soil)-(b.rock+b.soil)-slope*m.edges[m.edge_index[j]].length);}}}
    else for(const auto&e:m.edges)for(auto pair:{std::pair<int,int>{e.a,e.b},{e.b,e.a}}) {
        const auto&a=m.nodes[pair.first];const auto&b=m.nodes[pair.second];
        if(!a.boundary && a.soil>0)error=std::max(error,(a.rock+a.soil)-(b.rock+b.soil)-slope*e.length);
    }
    ledger.max_loose_slope_excess_m=std::max(ledger.max_loose_slope_excess_m,error);
    if(error>tolerance+1e-8)throw std::runtime_error("local loose transport: unsettled loose slope");
}
LocalSolidLedger local_evolve(LocalMesh&m,const Config&c,uint64_t seed,const std::function<void(int,double)>&progress) {
    m.hydraulic=false;
    const size_t n=m.nodes.size();if(!n)throw std::invalid_argument("local evolution: empty mesh");
    const double phi=c.get("surface.porosity"),solid=1-phi,kref=c.get("surface.k_ref"),sref=c.get("surface.tensile_ref_mpa");
    if(!(solid>0 && solid<=1))throw std::invalid_argument("local evolution: invalid porosity");m.porosity=phi;
    std::array<double,LI_COUNT> kr{},ff{},cdf{};
    const auto strength=c.list("surface.tensile_mpa"),fines=c.list("surface.fines"),chemical=c.list("surface.weather_cdf");
    for(int k=1;k<LI_COUNT;++k){kr[k]=strength[k-1]>0?kref*std::pow(sref/strength[k-1],2):0;ff[k]=fines[k-1];cdf[k]=chemical[k-1];}kr[LI_PUMICE]=0;
    const double ks=c.get("surface.k_sed_ratio")*kref,hstar=c.get("surface.h_star_m"),exponent=c.get("surface.spl_m");
    const double rho=c.get("surface.rho_rock"),p0=c.get("surface.soil_p0_m_yr"),h0=c.get("surface.soil_h0_m");
    const double dc=c.get("surface.creep_d_m2_yr"),hc=c.get("surface.creep_h_m"),sc=c.get("surface.creep_sc"),smax=c.get("surface.creep_smax");
    const double end=c.get("surface.window_yr"),tolerance=c.get("surface.gs_tol_m");double nominal=c.get("surface.dt_yr");
    const bool mobile_wet=c.get("local.submerged_bedload",0)!=0;
    const double year_seconds=c.get("local.seconds_per_year",336.*86400.);
    const double resistance=mobile_wet?c.get("hydro.reach_manning_n"):0.;
    std::vector<double> wet_grain;
    if(mobile_wet) {
        wet_grain=c.list("hydro.reach_lith_grain_mm");
        if(wet_grain.size()!=LI_COUNT-1 || !(resistance>0 && year_seconds>0) ||
           !std::isfinite(resistance+year_seconds) ||
           std::any_of(wet_grain.begin(),wet_grain.end(),[](double v){return !(v>0 && std::isfinite(v));}))
            throw std::invalid_argument("submerged bedload: invalid source material, resistance or calendar");
    }
    const int max_iterations=std::max(8,c.geti("surface.gs_iters"));
    if(!(end>0 && nominal>0 && tolerance>0))throw std::invalid_argument("local evolution: invalid temporal controls");
    const auto* shift=c.has_list("local.fold_displacement_m") ? &c.list("local.fold_displacement_m") : nullptr;
    const double growth=c.get("local.fold_growth_years",end);
    double signed_shift=0;
    if(shift) {
        if(shift->size()!=n || !(growth>0 && growth<end) || !std::isfinite(growth))
            throw std::invalid_argument("fold growth needs a displacement per vertex and a final period of erosion");
        double gross=0;
        for(size_t k=0;k<n;++k) {
            const double volume=(*shift)[k]*m.nodes[k].area;
            if(!std::isfinite(volume))throw std::invalid_argument("nonfinite structural displacement");
            signed_shift+=volume;gross+=std::fabs(volume);
        }
        if(std::fabs(signed_shift)>1e-6+1e-9*gross)
            throw std::invalid_argument("regional fold must preserve mean elevation on the physical mesh");
        // Input contacts are the independently generated, fully folded reference.
        // Restore its earlier shape first; the same finite displacement is applied
        // below while erosion and drainage routing proceed in the usual loop.
        for(size_t k=0;k<n;++k) {
            auto& v=m.nodes[k];const double dz=(*shift)[k];
            v.rock-=dz;v.top-=dz;v.floor-=dz;
        }
    }
    const double bound=local_coefficient_bound(m,c,nominal);
    if(bound<=0)nominal*=.5/(1-bound);
    LocalSolidLedger led;double area=0,runoff=0;
    for(const auto&v:m.nodes){led.rock0+=v.rock*v.area;led.soil0+=v.soil*v.area*solid;area+=v.area;runoff+=v.runoff_mm*v.area/1000;}
    const double rbar=std::max(1e-6,runoff/area),settling=c.get("surface.deposit_g")*rbar;
    if(c.get("local.trace_direct_alluvium",0)!=0)led.direct_alluvium_m.resize(n);
    std::vector<double>z(n),R(n),S(n),rn(n),sn(n),qin(n),previous(n),out(n),old_z(n),Q(n);
    std::vector<uint8_t>lith(n),wet(n),losing(n);std::vector<int>destination(n),spring(n);
    const bool karst=c.get("surface.karst",0)!=0,finite=c.has("local.passage_side_m");
    if(finite && !karst)throw std::invalid_argument("local evolution: finite passage scenario requires karst routing");
    std::unique_ptr<LocalBankSurvey> channel_banks;
    if(c.get("local.survey_wetted_width",0)!=0)channel_banks=std::make_unique<LocalBankSurvey>(m);
    Rng rng=entity_rng(seed,ISLAND_STREAM,"local-conservative-surface:"+std::to_string(m.island));
    std::unique_ptr<LocalRunout> slope_events;
    std::unique_ptr<LateralErosion> lateral;
    std::unique_ptr<ContactSolution> contact_solution;std::vector<double> diffuse_carbonate;
    if(c.get("local.epikarst_equilibrium_kg_m3",0)>0){
        if(!finite || !karst)throw std::invalid_argument("contact solution: mapped bounded water routes are required");
        contact_solution=std::make_unique<ContactSolution>(m,c);diffuse_carbonate.resize(n);led.contact_solution_lowering_m.resize(n);
    }
    if(c.get("local.lateral_mode",0)!=0)lateral=std::make_unique<LateralErosion>(m,c);
    if(c.get("local.slope_runout",0)!=0)slope_events=std::make_unique<LocalRunout>(m,c,seed);
    double time=0,dt=std::min(nominal,end);
    while(time<end-1e-8) {
        dt=std::min(dt,end-time);
        for(size_t k=0;k<n;++k){const auto&v=m.nodes[k];z[k]=v.rock+v.soil;R[k]=v.rock;S[k]=v.soil;lith[k]=lith_at(v.rock,v.top,v.floor,m.strat);}
        const auto route=c.get("local.facet_flow",0)!=0?local_facet_routes(m,z):local_routes(m,z);
        for(int k:route.order){const int r=route.receiver[k];spring[k]=lith[k]==LI_LIME?(r<0?-1:(lith[r]==LI_LIME?spring[r]:r)):-1;}
        std::fill(Q.begin(),Q.end(),0);
        LocalPassageRouting passages;
        if(finite){
            passages=local_route_passages(m,route,lith,z,c,rbar,channel_banks.get());
            Q.swap(passages.surface_m3yr);
            for(size_t k=0;k<n;++k){
                // Gravel remains on the surface while at least one formative
                // flow class traverses the inlet. A wholly losing inlet uses
                // the existing bounded deposition and sediment bypass rule.
                losing[k]=passages.destination[k]>=0 && !passages.covered_inlet[k] && Q[k]==0;
                destination[k]=losing[k]?passages.destination[k]:route.receiver[k];
            }
        }else{
            for(size_t k=0;k<n;++k){losing[k]=karst && lith[k]==LI_LIME;destination[k]=losing[k]?spring[k]:route.receiver[k];}
            for(auto it=route.order.rbegin();it!=route.order.rend();++it) {
                const int k=*it;Q[k]+=m.nodes[k].runoff_mm*m.nodes[k].area/1000;
                if(losing[k]){if(destination[k]>=0)Q[destination[k]]+=Q[k];Q[k]=0;}else route.deliver(k,Q[k],Q);
            }
        }
        for(size_t k=0;k<n;++k)wet[k]=route.filled[k]-z[k]>c.get("surface.lake_tol_m");
        std::vector<SubmergedBedload> wet_transport;
        if(mobile_wet) {
            const auto weights=passages.surface_class_m3s.empty()?std::vector<double>{1.}:c.list("local.forming_flow_weights");
            wet_transport=submerged_stream_tubes(m,route,wet,lith,wet_grain,Q,passages.surface_class_m3s,weights,resistance,year_seconds);
        }
        LateralSupply side;
        const bool record_fines=c.get("local.record_final_fines",0)!=0 && time+dt>=end-1e-8;
        if(lateral){
            side=lateral->detach(route,Q,wet,losing,kr,ff,lith,rbar,dt,R,S,z,record_fines);
            for(size_t k=0;k<n;++k)lith[k]=lith_at(R[k],m.nodes[k].top,m.nodes[k].floor,m.strat);
        }
        const double karst_pass=c.get("surface.karst_bed_pass",.5);
        const SubmergedDeposition deposition(m,wet,route.filled,z);
        if(!(karst_pass>=0 && karst_pass<=1))throw std::invalid_argument("local evolution: invalid karst bed-load pass fraction");
        std::vector<int>donor_offsets(n+1);
        auto solid_receivers=[&](int k,auto&& action){if(losing[k]){if(destination[k]>=0)action(destination[k],1.);}else route.receivers(k,action);};
        for(size_t k=0;k<n;++k)solid_receivers(int(k),[&](int to,double){if(losing[to])++donor_offsets[to+1];});
        std::partial_sum(donor_offsets.begin(),donor_offsets.end(),donor_offsets.begin());std::vector<int>donors(donor_offsets.back());std::vector<double>donor_fraction(donors.size());auto cursor=donor_offsets;
        for(size_t k=0;k<n;++k)solid_receivers(int(k),[&](int to,double w){if(losing[to]){const int p=cursor[to]++;donors[p]=int(k);donor_fraction[p]=w;}});
        struct Coefficient {double ar=0,as=0,cc=0,G=0,implicit=1,rock_limit=0;};std::vector<Coefficient>coefficients(n);
        for(size_t k=0;k<n;++k)if(!m.nodes[k].boundary && !wet[k] && !losing[k]){
            auto&a=coefficients[k];const double q=std::max(Q[k],1e-12),qe=(finite?passages.area_power[k]:std::pow(q/rbar,exponent))/route.length[k],cover=std::exp(-S[k]/hstar);
            a.ar=kr[lith[k]]*qe*cover;a.as=ks*qe*(1-cover);a.cc=settling/q;a.G=a.cc*m.nodes[k].area;
            a.rock_limit=m.nodes[k].floor;
            // Surface incision ends when the next water-losing limestone is
            // exposed. Its finite overlying stock cannot be cut as marl for
            // the remainder of a large step. The layer geometry is source data.
            if(karst && lith[k]==LI_MARL){const auto&s=m.strat;const double period=s.bed_lime+s.bed_marl,d=(m.nodes[k].top-R[k])/s.scale;
                if(period>0 && s.bed_lime>0 && s.scale>0 && d<s.t_sed){double phase=std::fmod(d-s.t_cap+s.bed_phase,period);if(phase<0)phase+=period;const double next=d+period-phase;
                    if(next<s.t_sed){const double contact=m.nodes[k].top-next*s.scale;const double below=std::nextafter(contact,-INFINITY);a.rock_limit=std::max(a.rock_limit,std::min(R[k],below));}
                }
            }
            a.implicit=1+dt*a.ar+dt/solid*(a.as-(a.as+(1-ff[lith[k]])*a.ar)*a.G/(1+a.G));
            if(!(a.implicit>0))throw std::runtime_error("local evolution: nonpositive implicit coefficient despite stability bound");
        }
        auto ordinary_cell=[&](int k,double downstream,double incoming){
            const auto&v=m.nodes[k];const auto&a=coefficients[k];const double drop=((z[k]-downstream)+dt*a.cc*incoming/(solid*(1+a.G)))/a.implicit;
            double rock=R[k],soil=S[k];
            if(drop<=0)soil+=dt*a.cc*incoming/((1+a.G)*solid);
            else{
                const double output=(incoming+v.area*(a.as+(1-ff[lith[k]])*a.ar)*drop)/(1+a.G);
                const double unrestricted=R[k]-dt*a.ar*drop;rock=std::max(a.rock_limit,unrestricted);soil+=dt*(a.cc*output-a.as*drop)/solid;
                if(rock>unrestricted){
                    // Re-solve sediment with the ACTUAL rock supply at a floor
                    // or layer contact; the unclipped erosion is not material.
                    const double source=incoming+v.area*(1-ff[lith[k]])*(R[k]-rock)/dt,scale=dt/(solid*(1+a.G));
                    const double actual_drop=(rock+S[k]-downstream+scale*a.cc*source)/(1+scale*a.as);
                    soil=S[k]+scale*(a.cc*source-a.as*std::max(0.0,actual_drop));
                }
                if(soil<0){
                    if(R[k]>downstream){rock=std::max(a.rock_limit,R[k]-dt*a.ar*(R[k]-downstream)/(1+dt*a.ar));soil=0;}
                    else{rock=R[k];soil=std::clamp(downstream-R[k],0.0,S[k]);}
                }
            }
            const double volume_per_m=v.area*solid,available=incoming*dt+v.area*(1-ff[lith[k]])*(R[k]-rock)+volume_per_m*S[k];
            if(soil*volume_per_m>available){soil=available/volume_per_m;while(soil>0 && soil*volume_per_m>available)soil=std::nextafter(soil,0.0);}
            return std::array<double,3>{rock,soil,std::max(0.0,(available-soil*volume_per_m)/dt)};
        };
        auto downstream_level=[&](int k,int override_id,double override_z){
            auto level=[&](int id){return id==override_id?override_z:(wet[id]?route.filled[id]:rn[id]+sn[id]);};
            const int j=route.receiver[k];if(j<0)return z[k];const double w=route.part(k);return w>0?(1.-w)*level(j)+w*level(route.secondary[k]):level(j);
        };
        auto wet_cell=[&](int k,double load) {
            const double depth=deposition.depth(k);
            const double solid_area=m.nodes[k].area*solid;
            if(mobile_wet)return wet_transport[k].exchange(depth,S[k],solid_area,load,dt);
            const double deposit=std::min(load*dt,depth*solid_area);
            return std::make_pair(S[k]+deposit/solid_area,load-deposit/dt);
        };
        rn=R;sn=S;std::fill(previous.begin(),previous.end(),0);double error=1e100;
        for(int iteration=0;iteration<max_iterations;++iteration) {
            for(int k:route.order) {
                const auto&v=m.nodes[k];
                if(v.boundary || wet[k]) {rn[k]=R[k];sn[k]=S[k];continue;}
                const double downstream=downstream_level(k,-1,0.);
                if(losing[k]) {
                    rn[k]=R[k];sn[k]=S[k];
                    // Preserve the source rule: deposition and each sender's
                    // post-erosion height are solved together, not from a
                    // lagged incoming load or the sender's pre-step height.
                    auto feasible=[&](double rise){double incoming=0,ceiling=INFINITY;const double level=R[k]+S[k]+rise;
                        for(int p=donor_offsets[k];p<donor_offsets[k+1];++p){const int d=donors[p];
                            if(wet[d]){incoming+=donor_fraction[p]*std::max(0.,wet_cell(d,previous[d]).second);ceiling=std::min(ceiling,route.filled[d]);}
                            else{const double tail=route.part(d)>0?downstream_level(d,k,level):level;const auto next=ordinary_cell(d,tail,previous[d]);incoming+=donor_fraction[p]*next[2];ceiling=std::min(ceiling,next[0]+next[1]);}
                        }
                        return rise<=(1-karst_pass)*incoming*dt/(v.area*solid) && level<=ceiling;
                    };
                    if(donor_offsets[k]<donor_offsets[k+1] && karst_pass<1 && feasible(0)){
                        double lo=0,hi=1;while(feasible(hi)){hi*=2;if(!std::isfinite(hi))throw std::runtime_error("local karst: nonfinite deposition bracket");}
                        for(int b=0;b<60;++b){const double x=lo+(hi-lo)*.5;if(x==lo || x==hi)break;if(feasible(x))lo=x;else hi=x;}
                        sn[k]=S[k]+lo;
                    }
                    continue;
                }
                const auto next=ordinary_cell(k,downstream,previous[k]);rn[k]=next[0];sn[k]=next[1];
            }
            if(lateral)qin=side.feed;else std::fill(qin.begin(),qin.end(),0);
            for(auto it=route.order.rbegin();it!=route.order.rend();++it) {
                const int k=*it;const auto&v=m.nodes[k];
                if(v.boundary){rn[k]=R[k];sn[k]=S[k];out[k]=qin[k];}
                else if(wet[k]) {
                    const auto next=wet_cell(k,qin[k]);
                    rn[k]=R[k];sn[k]=next.first;out[k]=next.second;
                } else if(losing[k]){
                    double ceiling=INFINITY;for(int p=donor_offsets[k];p<donor_offsets[k+1];++p){const int d=donors[p];ceiling=std::min(ceiling,wet[d]?route.filled[d]:rn[d]+sn[d]);}
                    const double volume_per_m=v.area*solid,room=std::max(0.0,ceiling-R[k]-S[k])*volume_per_m;
                    const double wanted=std::max(0.0,sn[k]-S[k])*volume_per_m,allowed=std::min({wanted,(1-karst_pass)*qin[k]*dt,room});
                    sn[k]=S[k]+allowed/volume_per_m;
                    while(sn[k]>S[k] && ((sn[k]-S[k])*volume_per_m>allowed || R[k]+sn[k]>ceiling))sn[k]=std::nextafter(sn[k],S[k]);
                    out[k]=std::max(0.0,qin[k]-(sn[k]-S[k])*volume_per_m/dt);
                }else{
                    const double volume_per_m=v.area*solid,available=qin[k]*dt+v.area*(1-ff[lith[k]])*(R[k]-rn[k])+volume_per_m*S[k];
                    if(sn[k]*volume_per_m>available){sn[k]=available/volume_per_m;while(sn[k]>0 && sn[k]*volume_per_m>available)sn[k]=std::nextafter(sn[k],0.0);}
                    out[k]=std::max(0.0,(available-sn[k]*volume_per_m)/dt);
                }
                if(losing[k]){if(destination[k]>=0)qin[destination[k]]+=out[k];}else route.deliver(k,out[k],qin);
            }
            error=0;for(size_t k=0;k<n;++k){error=std::max(error,std::fabs(rn[k]+sn[k]-old_z[k]));old_z[k]=rn[k]+sn[k];}
            previous.swap(qin);
            if(iteration>0 && error<tolerance)break;
        }
        if(!(error<tolerance)) {
            ++led.retries;dt*=.5;
            if(dt<nominal/65536)throw std::runtime_error("local evolution: implicit erosion/deposition not converged");
            continue;
        }
        const auto lake_deposit=deposition.bed_increment(S,sn);
        // A closed volume ledger does not certify the frozen surface route.
        // Record dry, initially downhill links that the fluvial intermediate
        // solution reverses before the later loose-material relaxation.
        for (size_t k = 0; k < n; ++k) {
            if (wet[k] || Q[k] <= 0 || out[k] <= 0 || destination[k] != route.receiver[k]) continue;
            route.receivers(int(k), [&](int to, double) {
                if (wet[to]) return;
                const double before = z[k] - z[to], after = (rn[k] + sn[k]) - (rn[to] + sn[to]);
                if (before <= tolerance || after >= -tolerance) return;
                ++led.fluvial_intermediate_reversal_observations;
                if (-after <= led.max_fluvial_intermediate_reversal_m) return;
                led.max_fluvial_intermediate_reversal_m = -after;
                led.fluvial_reversal_before_drop_m = before;
                led.fluvial_reversal_x_m = m.nodes[k].x;
                led.fluvial_reversal_z_m = m.nodes[k].z;
                led.fluvial_reversal_receiver_soil_m = sn[to];
                led.fluvial_reversal_time_yr = time;
                led.fluvial_reversal_step_yr = dt;
            });
        }
        led.max_iteration_error=std::max(led.max_iteration_error,error);++led.steps;
        const double old_bed_out=led.bed_out,old_fines_out=led.fines_out,old_dissolved=led.dissolved;
        if(record_fines){led.final_washload_source_m3yr=std::move(side.fine_feed);led.final_washload_source_m3yr.resize(n);}
        if(lateral){
            led.lateral_rock_m3+=side.rock_m3;led.lateral_loose_m3+=side.loose_m3;led.lateral_fines_m3+=side.fines_m3;
            led.lateral_contacts+=side.contacts;led.fluvial+=side.rock_m3;led.fines_out+=side.fines_m3;
        }
        for(size_t k=0;k<n;++k) {
            const auto&v=m.nodes[k];const double eroded=(R[k]-rn[k])*v.area;
            if(wet[k])sn[k]=S[k]+lake_deposit.thickness[k];
            const double local=eroded*(1-ff[lith[k]])+solid*((S[k]-sn[k])*v.area+lake_deposit.net_bulk_m3[k])+(previous[k]-out[k])*dt;
            led.max_local_fluvial_residual_m3=std::max(led.max_local_fluvial_residual_m3,std::fabs(local));
            led.fluvial+=eroded;led.fines_out+=ff[lith[k]]*eroded;
            if(record_fines)led.final_washload_source_m3yr[k]+=ff[lith[k]]*eroded/dt;
            if(!v.boundary && !wet[k] && !losing[k] && coefficients[k].rock_limit>v.floor && R[k]>coefficients[k].rock_limit && rn[k]<=coefficients[k].rock_limit)++led.fluvial_losing_layer_stop_events;
            if(losing[k] && !v.boundary && !wet[k]){const double input=previous[k]*dt,output=out[k]*dt;led.karst_in_solid_m3+=input;led.karst_deposited_solid_m3+=(sn[k]-S[k])*v.area*solid;led.karst_out_solid_m3+=output;led.karst_cap_bypass_solid_m3+=std::max(0.0,output-karst_pass*input);}
            if(destination[k]<0)led.bed_out+=out[k]*dt;
            if(!led.direct_alluvium_m.empty()){
                const double solid_area=v.area*solid;
                led.remove_alluvium(int(k),v.soil-S[k],solid_area); // material detached from an outer bank
                const double deposit=sn[k]-S[k];
                if(deposit>0){led.direct_alluvium_m[k]+=deposit;led.labeled_solid_added_m3+=deposit*solid_area;}
                else led.remove_alluvium(int(k),-deposit,solid_area);
            }
            m.nodes[k].rock=rn[k];m.nodes[k].soil=std::max(0.0,sn[k]);
        }
        // Weathering is a transfer from rock to porous sediment plus explicit
        // dissolved export. No initial slope clipping discards material.
        if(contact_solution)std::fill(diffuse_carbonate.begin(),diffuse_carbonate.end(),0.);
        for(size_t k=0;k<n;++k) {
            auto&v=m.nodes[k];if(v.boundary || wet[k])continue;
            const int li=lith_at(v.rock,v.top,v.floor,m.strat);if(li==LI_PUMICE)continue;
            double dr=0,residue=0;
            if(li==LI_LIME){dr=dt*(v.runoff_mm/1000)*c.get("surface.lime_c_kg_m3")/rho;residue=c.get("surface.lime_residue");}
            else {residue=1-cdf[li];const double kap=std::max(1e-12,residue/solid);const double snew=h0*std::log(std::exp(std::min(700.0,v.soil/h0))+kap*p0*dt/h0);dr=(snew-v.soil)/kap;}
            const double before=v.rock;dr=std::clamp(dr,0.0,std::max(0.0,before-v.floor));v.rock=std::max(v.floor,before-dr);dr=before-v.rock;v.soil+=dr*residue/solid;
            led.weather+=dr*v.area;led.dissolved+=(1-residue)*dr*v.area;
            if(contact_solution && (li==LI_LIME || li==LI_MARL))diffuse_carbonate[k]=(1.-residue)*dr*v.area*rho/dt;
        }
        if(contact_solution)contact_solution->advance(m,route,passages,diffuse_carbonate,dt,led);
        // Shared-edge loose-material fluxes, limited by each donor inventory.
        std::vector<double> flux(m.edges.size()),available(n,0),factor(n,1);
        for(size_t k=0;k<m.edges.size();++k) {
            const auto&e=m.edges[k];const auto&a=m.nodes[e.a];const auto&b=m.nodes[e.b];
            if(a.boundary || b.boundary)continue;const double dz=(a.rock+a.soil)-(b.rock+b.soil);const int src=dz>0?e.a:e.b;
            const double slope=std::fabs(dz)/e.length,ratio=std::min(slope/sc,smax);
            const double volume=dc*(1-std::exp(-m.nodes[src].soil/hc))*slope/(1-ratio*ratio)*e.width*dt;
            flux[k]=std::copysign(volume,dz);available[src]+=volume;
        }
        std::vector<double>remaining(n),incoming(n),compensation(n);std::vector<uint8_t>creep_changed(n);
        for(size_t k=0;k<n;++k){if(m.nodes[k].soil<0)throw std::runtime_error("local creep: negative initial loose inventory");remaining[k]=m.nodes[k].soil*m.nodes[k].area;if(available[k]>0)factor[k]=std::min(1.0,remaining[k]/available[k]);}
        for(size_t k=0;k<m.edges.size();++k)if(flux[k]!=0){const auto&e=m.edges[k];const int src=flux[k]>0?e.a:e.b,dst=flux[k]>0?e.b:e.a;const double volume=std::min(remaining[src],std::fabs(flux[k])*factor[src]);if(volume<=0)continue;
            remaining[src]=volume==remaining[src]?0:remaining[src]-volume;const double y=volume-compensation[dst],sum=incoming[dst]+y;compensation[dst]=(sum-incoming[dst])-y;incoming[dst]=sum;creep_changed[src]=creep_changed[dst]=1;
        }
        // Apply one nonnegative bulk-volume balance, rather than repeatedly
        // subtracting rounded thicknesses from an almost exhausted donor.
        for(size_t k=0;k<n;++k)if(creep_changed[k]){
            auto& v=m.nodes[k];led.remove_alluvium(int(k),v.soil-remaining[k]/v.area,v.area*solid);
            v.soil=(remaining[k]+incoming[k])/v.area;
        }
        // Finite-volume bank relaxation. Its event intensity scales with area,
        // avoiding more failures merely because the numerical mesh is finer.
        const double recurrence=c.get("surface.slide_return_yr"),angle=c.get("surface.slide_friction_deg")*PI/180;
        const double C4=4*c.get("surface.slide_cohesion_kpa")*1000/(rho*9.81);
        if(slope_events)slope_events->advance(m,time,dt,led);
        else if(recurrence>0)for(const auto&e:m.edges) {
            int hi=e.a,lo=e.b;if(m.nodes[hi].rock+m.nodes[hi].soil<m.nodes[lo].rock+m.nodes[lo].soil)std::swap(hi,lo);
            auto&a=m.nodes[hi];auto&b=m.nodes[lo];if(a.boundary || b.boundary)continue;
            const double height=(a.rock+a.soil)-(b.rock+b.soil),beta=std::atan(height/e.length);
            if(beta<=angle)continue;const double critical=C4*std::sin(beta)*std::cos(angle)/(1-std::cos(beta-angle));
            if(height<=critical)continue;
            const double probability=1-std::exp(-dt/recurrence*std::min(a.area,b.area)/1e4*height/critical);
            if(rng.random()>=probability)continue;
            double low=std::tan(angle)*e.length,high=height;
            for(int it=0;it<45;++it){const double h=(low+high)*.5,bt=std::atan(h/e.length),hc_=C4*std::sin(bt)*std::cos(angle)/(1-std::cos(bt-angle));if(h>hc_)high=h;else low=h;}
            const double reduction=height-(low+high)*.5,loose=a.soil*a.area*solid;
            double moved=reduction/(1/(a.area*solid)+1/(b.area*solid));
            if(moved>loose)moved=loose+(reduction-loose/(a.area*solid)-loose/(b.area*solid))/(1/a.area+1/(b.area*solid));
            moved=std::min(moved,loose+std::max(0.0,a.rock-a.floor)*a.area);
            const double soil=std::min(moved,loose),requested_rock=moved-soil,old_soil=a.soil,old_rock=a.rock;
            a.soil=soil==loose?0:std::min(old_soil,(loose-soil)/(a.area*solid));a.rock=std::max(a.floor,old_rock-requested_rock/a.area);
            const double rock=(old_rock-a.rock)*a.area,actual_soil=(old_soil-a.soil)*a.area*solid;
            led.remove_alluvium(hi,old_soil-a.soil,a.area*solid);
            b.soil+=(rock+actual_soil)/(b.area*solid);led.failed+=rock;++led.bank_events;
        }
        // Fast cohesionless regolith motion is distinct from stochastic rock
        // failure. It transfers only existing loose stock at each geological
        // step, before that step is accepted; it never lowers bedrock or lofts
        // a requested river section. This remains an explicit study option.
        if(c.get("local.loose_repose",0)!=0)local_relax_loose(m,c,led);
        double step_residual=-(led.bed_out-old_bed_out)-(led.fines_out-old_fines_out)-(led.dissolved-old_dissolved);
        step_residual+=side.rock_m3+side.loose_m3;
        for(size_t k=0;k<n;++k){if(m.nodes[k].soil<0 || m.nodes[k].rock<m.nodes[k].floor)throw std::runtime_error("local evolution: accepted rock/loose stock violates its bound");step_residual+=m.nodes[k].area*((R[k]-m.nodes[k].rock)+solid*(S[k]-m.nodes[k].soil));}
        led.max_step_solid_residual_m3=std::max(led.max_step_solid_residual_m3,std::fabs(step_residual));
        if(finite){
            led.max_forming_water_error_m3yr=std::max(led.max_forming_water_error_m3yr,passages.max_budget_difference_m3yr);
            led.last_passage_contacts=passages.contacts;led.last_passage_depressions=passages.depressions;
        }
        if(c.get("local.record_final_bedload",0)!=0 && time+dt>=end-1e-8){
            led.final_sediment_receiver=destination;
            if(!route.secondary.empty()){
                led.final_sediment_secondary=route.secondary;led.final_sediment_secondary_fraction=route.secondary_fraction;
                for(size_t k=0;k<n;++k)if(losing[k]){led.final_sediment_secondary[k]=-1;led.final_sediment_secondary_fraction[k]=0.;}
            }
            led.final_bed_solid_in_m3yr=previous;led.final_bed_solid_out_m3yr=out;
            led.final_lake_bed_transfer_m3yr.resize(n);
            for(size_t k=0;k<n;++k) led.final_lake_bed_transfer_m3yr[k]=lake_deposit.net_bulk_m3[k]*solid/dt;
        }
        if(shift && led.structural_fraction<1.) {
            // An accepted geomorphic interval moves the whole existing column.
            // Rejected trials do not spend displacement; the following interval
            // reroutes water and sediment on the changed surface.
            const double next=std::min(1.,(time+dt)/growth);
            const double part=next-led.structural_fraction;
            for(size_t k=0;k<n;++k) {
                const double dz=part*(*shift)[k];auto& v=m.nodes[k];
                v.rock+=dz;v.top+=dz;v.floor+=dz;
            }
            led.structural_fraction=next;led.structural_shift_integral_m3=next*signed_shift;
        }
        time+=dt;led.years=time;dt=std::min(nominal,dt*2);
        if(progress && (led.steps%10==0 || time>=end-1e-8))progress(led.steps,time);
    }
    double geometric_rock=0,geometric_soil=0;
    for(const auto&v:m.nodes){led.rock1+=v.rock*v.area;led.soil1+=v.soil*v.area*solid;}
    for(const auto&t:m.triangles){for(int k:{t.a,t.b,t.c}){geometric_rock+=m.nodes[k].rock*t.area/3;geometric_soil+=m.nodes[k].soil*solid*t.area/3;}}
    led.geometry_rock_error=geometric_rock-led.rock1;led.geometry_soil_error=geometric_soil-led.soil1;
    if(slope_events){
        led.max_slide_mass_error_m3=slope_events->max_mass_error_m3;led.max_slide_travel_m=slope_events->max_travel_m;
        led.deposited_slides=slope_events->deposited_events;led.exported_slides=slope_events->exported_events;
        led.slide_events=std::move(slope_events->events);
    }
    led.residual=led.fluvial+led.weather+led.failed-led.bed_out-led.fines_out-led.dissolved-(led.soil1-led.soil0);
    return led;
}
}
