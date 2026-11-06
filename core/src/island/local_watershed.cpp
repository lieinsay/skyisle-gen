#include "skyisle/island/local_watershed.hpp"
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
LocalMesh local_mesh(const Group& g,const Group& pilot,int island,int refinement,const std::vector<uint8_t>&quad_levels) {
    if(refinement<1 || refinement>16 || g.H!=pilot.H || g.W!=pilot.W || g.strat_top.size()!=g.height.size()
       || g.skel_top.size()!=g.height.size() || g.runoff.size()!=g.height.size())
        throw std::invalid_argument("local mesh: incomplete initial source or invalid refinement");
    LocalMesh m;m.island=island;m.refinement=refinement;m.source_res=g.res_km*1000;
    if(island<0 || island>=int(g.islands.size()))throw std::invalid_argument("local mesh: island absent");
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
        if(!std::isfinite(n.rock+n.soil+n.top+n.floor) || n.soil<0 || n.rock<n.floor-1e-6)
            throw std::invalid_argument("local mesh: invalid initial rock/soil/layer geometry");
        n.runoff_mm=sample(g.runoff,0);n.rain_mm=sample(g.rain,0);n.pet_mm=sample(g.pet,0);n.bfi=sample(g.bfi,0);
        const int id=int(m.nodes.size());m.nodes.push_back(n);nodes.emplace(key,id);return id;
    };
    auto triangle=[&](int a,int b,int c,int cell) {
        const auto&A=m.nodes[a];const auto&B=m.nodes[b];const auto&C=m.nodes[c];
        const double area=std::fabs(cross(B.x-A.x,B.z-A.z,C.x-A.x,C.z-A.z))*.5;
        if(area<=0)throw std::runtime_error("local mesh: degenerate source triangle");
        const int id=int(m.triangles.size());m.triangles.push_back({a,b,c,cell,area});m.cells[cell].triangles.push_back(id);
        for(int k:{a,b,c})m.nodes[k].area+=area/3;
        m.cells[cell].area+=area;
    };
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
            const int id=int(m.cells.size());LocalCell cell;cell.source_cell=r*W+c;
            const int center=node(r0+step/2,c0+step/2);cell.x=m.nodes[center].x;cell.z=m.nodes[center].z;
            for(auto p:perimeter)cell.vertices.push_back(node(p.first,p.second));m.cells.push_back(std::move(cell));
            const auto vertices=m.cells[id].vertices;
            for(size_t k=0;k<vertices.size();++k)triangle(center,vertices[k],vertices[(k+1)%vertices.size()],id);
        }
    }
    struct EdgeBuild {int a,b,count=0;double area=0;};std::map<std::pair<int,int>,EdgeBuild> edge_map;
    for(const auto&t:m.triangles)for(auto e:{std::minmax(t.a,t.b),std::minmax(t.b,t.c),std::minmax(t.c,t.a)}) {
        auto&b=edge_map[e];b.a=e.first;b.b=e.second;++b.count;b.area+=t.area;
    }
    m.offsets.assign(m.nodes.size()+1,0);
    for(const auto&entry:edge_map) {
        const auto&e=entry.second;const double length=std::hypot(m.nodes[e.a].x-m.nodes[e.b].x,m.nodes[e.a].z-m.nodes[e.b].z);
        m.edges.push_back({e.a,e.b,length,2*e.area/(3*length)});++m.offsets[e.a+1];++m.offsets[e.b+1];
        if(e.count==1)m.nodes[e.a].boundary=m.nodes[e.b].boundary=true;
    }
    std::partial_sum(m.offsets.begin(),m.offsets.end(),m.offsets.begin());m.adjacent.resize(m.offsets.back());m.edge_index.resize(m.offsets.back());auto cursor=m.offsets;
    for(size_t k=0;k<m.edges.size();++k) {const auto&e=m.edges[k];for(auto p:{std::pair<int,int>{e.a,e.b},{e.b,e.a}}) {const int at_=cursor[p.first]++;m.adjacent[at_]=p.second;m.edge_index[at_]=int(k);}}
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
    return m;
}
LocalMesh local_hydraulic_mesh(const LocalMesh&source) {
    LocalMesh out=source;out.cells.clear();out.faces.clear();out.hydraulic=true;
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
        if(!disconnected){const int id=int(out.cells.size());out.cells.push_back(cell);for(int ti:cell.triangles)out.triangles[ti].cell=id;}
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
LocalDepression local_depression(const LocalMesh&m,int node) {
    if(node<0 || node>=int(m.nodes.size()))throw std::invalid_argument("local depression: terrain node outside mesh");
    const size_t n=m.nodes.size();std::vector<double>ground(n),level(n,std::numeric_limits<double>::infinity());std::vector<uint8_t>closed(n);
    using Item=std::pair<double,int>;std::priority_queue<Item,std::vector<Item>,std::greater<Item>>queue;
    for(size_t k=0;k<n;++k){ground[k]=m.nodes[k].rock+m.nodes[k].soil;if(!std::isfinite(ground[k]))throw std::invalid_argument("local depression: nonfinite bed");if(m.nodes[k].boundary){level[k]=ground[k];queue.push({level[k],int(k)});}}
    while(!queue.empty()) {
        const auto[height,k]=queue.top();queue.pop();if(closed[k])continue;closed[k]=1;if(k==node)break;
        for(int p=m.offsets[k];p<m.offsets[k+1];++p){const int j=m.adjacent[p];if(closed[j])continue;const double next=std::max(height,ground[j]);if(next<level[j]){level[j]=next;queue.push({next,j});}}
    }
    if(!closed[node])throw std::runtime_error("local depression: component has no open boundary");
    LocalDepression result;result.spill_level=level[node];result.bottom=ground[node];if(result.bottom>=result.spill_level)return result;
    std::fill(closed.begin(),closed.end(),0);std::vector<int>pending{node};closed[node]=1;
    while(!pending.empty()){const int k=pending.back();pending.pop_back();result.nodes.push_back(k);for(int p=m.offsets[k];p<m.offsets[k+1];++p){const int j=m.adjacent[p];if(!closed[j] && ground[j]<result.spill_level){closed[j]=1;pending.push_back(j);}}}
    std::sort(result.nodes.begin(),result.nodes.end());return result;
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
    for(size_t k=0;k<m.nodes.size();++k)if(!m.nodes[k].boundary) {
        double length=1e100;for(int p=m.offsets[k];p<m.offsets[k+1];++p)length=std::min(length,m.edges[m.edge_index[p]].length);
        for(int li=1;li<LI_PUMICE;++li) {
            const double excess=std::max(0.0,(1-fines[li-1])/solid-1),K=kref*std::pow(sref/strength[li-1],2);
            bound=std::min(bound,1-dt*K*std::pow(m.nodes[k].area*deposit,exponent)/length*std::pow(excess,exponent+1));
        }
    }
    return bound;
}
namespace {
void relax_loose(LocalMesh&m,const Config&c,LocalSolidLedger&ledger) {
    const double angle=c.get("surface.slide_friction_deg")*PI/180,solid=1-m.porosity,tolerance=c.get("surface.gs_tol_m");
    if(!(angle>0 && angle<PI/2 && solid>0 && tolerance>0))throw std::invalid_argument("local loose transport: invalid friction or numerical tolerance");
    const double slope=std::tan(angle);std::queue<int>pending;std::vector<uint8_t>queued(m.nodes.size());
    auto enqueue=[&](int k){if(!queued[k] && !m.nodes[k].boundary && m.nodes[k].soil>0){queued[k]=1;pending.push(k);}};
    for(size_t k=0;k<m.nodes.size();++k)enqueue(int(k));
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
            if(b.boundary){ledger.gravity_out+=moved*solid;ledger.bed_out+=moved*solid;}
            else b.soil+=moved/b.area;
            const double from=solid*a.area*(before_a-a.soil),to=b.boundary?solid*moved:solid*b.area*(b.soil-before_b);
            const double residual=std::fabs(from-to),roundoff=64*std::numeric_limits<double>::epsilon()*solid*(a.area*(before_a+a.soil)+(b.boundary?moved:b.area*(before_b+b.soil)));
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
    for(const auto&e:m.edges)for(auto pair:{std::pair<int,int>{e.a,e.b},{e.b,e.a}}) {
        const auto&a=m.nodes[pair.first];const auto&b=m.nodes[pair.second];
        if(!a.boundary && a.soil>0)error=std::max(error,(a.rock+a.soil)-(b.rock+b.soil)-slope*e.length);
    }
    ledger.max_loose_slope_excess_m=std::max(ledger.max_loose_slope_excess_m,error);
    if(error>tolerance+1e-8)throw std::runtime_error("local loose transport: unsettled loose slope");
}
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
    const int max_iterations=std::max(8,c.geti("surface.gs_iters"));
    if(!(end>0 && nominal>0 && tolerance>0))throw std::invalid_argument("local evolution: invalid temporal controls");
    const double bound=local_coefficient_bound(m,c,nominal);
    if(bound<=0)nominal*=.5/(1-bound);
    LocalSolidLedger led;double area=0,runoff=0;
    for(const auto&v:m.nodes){led.rock0+=v.rock*v.area;led.soil0+=v.soil*v.area*solid;area+=v.area;runoff+=v.runoff_mm*v.area/1000;}
    const double rbar=std::max(1e-6,runoff/area),settling=c.get("surface.deposit_g")*rbar;
    std::vector<double>z(n),R(n),S(n),rn(n),sn(n),qin(n),previous(n),out(n),old_z(n),Q(n);
    std::vector<uint8_t>lith(n),wet(n);std::vector<int>destination(n),spring(n);
    Rng rng=entity_rng(seed,ISLAND_STREAM,"local-conservative-surface:"+std::to_string(m.island));
    double time=0,dt=std::min(nominal,end);
    while(time<end-1e-8) {
        dt=std::min(dt,end-time);
        for(size_t k=0;k<n;++k){const auto&v=m.nodes[k];z[k]=v.rock+v.soil;R[k]=v.rock;S[k]=v.soil;lith[k]=lith_at(v.rock,v.top,v.floor,m.strat);}
        const auto route=local_routes(m,z);
        for(int k:route.order){const int r=route.receiver[k];spring[k]=lith[k]==LI_LIME?(r<0?-1:(lith[r]==LI_LIME?spring[r]:r)):-1;}
        std::fill(Q.begin(),Q.end(),0);
        const bool karst=c.get("surface.karst",0)!=0;
        for(auto it=route.order.rbegin();it!=route.order.rend();++it) {
            const int k=*it;Q[k]+=m.nodes[k].runoff_mm*m.nodes[k].area/1000;
            const int r=karst && lith[k]==LI_LIME?spring[k]:route.receiver[k];
            if(r>=0)Q[r]+=Q[k];if(karst && lith[k]==LI_LIME)Q[k]=0;
        }
        for(size_t k=0;k<n;++k){wet[k]=route.filled[k]-z[k]>c.get("surface.lake_tol_m");destination[k]=karst && lith[k]==LI_LIME?spring[k]:route.receiver[k];}
        rn=R;sn=S;std::fill(previous.begin(),previous.end(),0);double error=1e100;
        for(int iteration=0;iteration<max_iterations;++iteration) {
            for(int k:route.order) {
                const auto&v=m.nodes[k];const int r=route.receiver[k];
                if(v.boundary || wet[k]) {rn[k]=R[k];sn[k]=S[k];continue;}
                const double downstream=r>=0?(wet[r]?route.filled[r]:rn[r]+sn[r]):z[k];
                if(karst && lith[k]==LI_LIME) {rn[k]=R[k];sn[k]=S[k]+(1-c.get("surface.karst_bed_pass",.5))*previous[k]*dt/(v.area*solid);continue;}
                const double q=std::max(Q[k],1e-12),qe=std::pow(q/rbar,exponent)/route.length[k];
                const double cover=std::exp(-S[k]/hstar),ar=kr[lith[k]]*qe*cover,as=ks*qe*(1-cover),cc=settling/q,G=cc*v.area;
                const double coefficient=1+dt*ar+dt/solid*(as-(as+(1-ff[lith[k]])*ar)*G/(1+G));
                if(!(coefficient>0))throw std::runtime_error("local evolution: nonpositive implicit coefficient despite stability bound");
                const double drop=((z[k]-downstream)+dt*cc*previous[k]/(solid*(1+G)))/coefficient;
                rn[k]=R[k];
                if(drop<=0)sn[k]=S[k]+dt*cc*previous[k]/((1+G)*solid);
                else {
                    const double output=(previous[k]+v.area*(as+(1-ff[lith[k]])*ar)*drop)/(1+G);
                    rn[k]=std::max(v.floor,R[k]-dt*ar*drop);sn[k]=S[k]+dt*(cc*output-as*drop)/solid;
                    if(sn[k]<0){rn[k]=std::max(v.floor,R[k]-dt*ar*std::max(0.0,R[k]-downstream)/(1+dt*ar));sn[k]=0;}
                }
            }
            std::fill(qin.begin(),qin.end(),0);
            for(auto it=route.order.rbegin();it!=route.order.rend();++it) {
                const int k=*it;const auto&v=m.nodes[k];
                if(v.boundary){rn[k]=R[k];sn[k]=S[k];out[k]=qin[k];}
                else if(wet[k]) {
                    const double room=std::max(0.0,route.filled[k]-R[k]-S[k])*v.area*solid;
                    const double deposited=std::min(qin[k]*dt,room);rn[k]=R[k];sn[k]=S[k]+deposited/(v.area*solid);out[k]=qin[k]-deposited/dt;
                } else {
                    out[k]=qin[k]+v.area*((1-ff[lith[k]])*(R[k]-rn[k])+solid*(S[k]-sn[k]))/dt;
                    if(out[k]<0){sn[k]+=out[k]*dt/(v.area*solid);out[k]=0;}
                }
                if(destination[k]>=0)qin[destination[k]]+=out[k];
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
        led.max_iteration_error=std::max(led.max_iteration_error,error);++led.steps;
        const LocalSolidLedger step_before=led;
        for(size_t k=0;k<n;++k) {
            const auto&v=m.nodes[k];const double eroded=(R[k]-rn[k])*v.area;
            const double local=eroded*(1-ff[lith[k]])+solid*(S[k]-sn[k])*v.area+(previous[k]-out[k])*dt;
            led.max_local_fluvial_residual_m3=std::max(led.max_local_fluvial_residual_m3,std::fabs(local));
            led.fluvial+=eroded;led.fines_out+=ff[lith[k]]*eroded;
            if(destination[k]<0)led.bed_out+=out[k]*dt;
            m.nodes[k].rock=rn[k];m.nodes[k].soil=std::max(0.0,sn[k]);
        }
        // Weathering is a transfer from rock to porous sediment plus explicit
        // dissolved export. No initial slope clipping discards material.
        for(size_t k=0;k<n;++k) {
            auto&v=m.nodes[k];if(v.boundary || wet[k])continue;
            const int li=lith_at(v.rock,v.top,v.floor,m.strat);if(li==LI_PUMICE)continue;
            double dr=0,residue=0;
            if(li==LI_LIME){dr=dt*(v.runoff_mm/1000)*c.get("surface.lime_c_kg_m3")/rho;residue=c.get("surface.lime_residue");}
            else {residue=1-cdf[li];const double kap=std::max(1e-12,residue/solid);const double snew=h0*std::log(std::exp(std::min(700.0,v.soil/h0))+kap*p0*dt/h0);dr=(snew-v.soil)/kap;}
            const double before=v.rock;dr=std::clamp(dr,0.0,std::max(0.0,before-v.floor));v.rock=std::max(v.floor,before-dr);dr=before-v.rock;v.soil+=dr*residue/solid;
            led.weather+=dr*v.area;led.dissolved+=(1-residue)*dr*v.area;
        }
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
        for(size_t k=0;k<n;++k)if(creep_changed[k])m.nodes[k].soil=(remaining[k]+incoming[k])/m.nodes[k].area;
        // Finite-volume bank relaxation. Its event intensity scales with area,
        // avoiding more failures merely because the numerical mesh is finer.
        const double recurrence=c.get("surface.slide_return_yr"),angle=c.get("surface.slide_friction_deg")*PI/180;
        const double C4=4*c.get("surface.slide_cohesion_kpa")*1000/(rho*9.81);
        if(recurrence>0)for(const auto&e:m.edges) {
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
            b.soil+=(rock+actual_soil)/(b.area*solid);led.failed+=rock;++led.bank_events;
        }
        // Fast cohesionless regolith motion is distinct from stochastic rock
        // failure. It transfers only existing loose stock at each geological
        // step, before that step is accepted; it never lowers bedrock or lofts
        // a requested river section. This remains an explicit study option.
        if(c.get("local.loose_repose",0)!=0)relax_loose(m,c,led);
        double step_residual=-(led.bed_out-step_before.bed_out)-(led.fines_out-step_before.fines_out)-(led.dissolved-step_before.dissolved);
        for(size_t k=0;k<n;++k){if(m.nodes[k].soil<0 || m.nodes[k].rock<m.nodes[k].floor)throw std::runtime_error("local evolution: accepted rock/loose stock violates its bound");step_residual+=m.nodes[k].area*((R[k]-m.nodes[k].rock)+solid*(S[k]-m.nodes[k].soil));}
        led.max_step_solid_residual_m3=std::max(led.max_step_solid_residual_m3,std::fabs(step_residual));
        time+=dt;led.years=time;dt=std::min(nominal,dt*2);
        if(progress && (led.steps%10==0 || time>=end-1e-8))progress(led.steps,time);
    }
    double geometric_rock=0,geometric_soil=0;
    for(const auto&v:m.nodes){led.rock1+=v.rock*v.area;led.soil1+=v.soil*v.area*solid;}
    for(const auto&t:m.triangles){for(int k:{t.a,t.b,t.c}){geometric_rock+=m.nodes[k].rock*t.area/3;geometric_soil+=m.nodes[k].soil*solid*t.area/3;}}
    led.geometry_rock_error=geometric_rock-led.rock1;led.geometry_soil_error=geometric_soil-led.soil1;
    led.residual=led.fluvial+led.weather+led.failed-led.bed_out-led.fines_out-led.dissolved-(led.soil1-led.soil0);
    return led;
}
}
