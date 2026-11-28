#include "skyisle/island/local_rock_detail.hpp"
#include "skyisle/island/channel_shape.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace skyisle::island {
namespace {
double interpolate(const std::array<double,4>& v,double x,double y) {
    if(std::max(v[0],v[3])<=std::max(v[1],v[2]))
        return x>=y?(1-x)*v[0]+(x-y)*v[1]+y*v[3]:(1-y)*v[0]+(y-x)*v[2]+x*v[3];
    return x+y<=1?(1-x-y)*v[0]+x*v[1]+y*v[2]:(1-y)*v[1]+(1-x)*v[2]+(x+y-1)*v[3];
}
RockDetailLedger balance(LocalMesh& m,const std::vector<double>& dz,RockDetailLedger out,double area) {
    double positive=0,negative=0;
    for(size_t k=0;k<dz.size();++k){const double v=dz[k]*m.nodes[k].area;positive+=std::max(0.,v);negative+=std::max(0.,-v);}
    const double moved=std::min(positive,negative);
    const double pos=positive>0?moved/positive:0.,neg=negative>0?moved/negative:0.;
    out.redistributed_m3=moved;out.unused_positive_m3=positive-moved;out.unused_negative_m3=negative-moved;
    for(size_t k=0;k<m.nodes.size();++k){
        auto& v=m.nodes[k];const double before=v.rock;v.rock=std::max(v.floor,before+dz[k]*(dz[k]>0?pos:neg));
        const double change=v.rock-before;out.residual_m3+=v.area*change;out.area_weighted_rms_m+=v.area*change*change;
        out.maximum_cut_m=std::max(out.maximum_cut_m,-change);out.maximum_rise_m=std::max(out.maximum_rise_m,change);
        if(std::abs(change)>1e-8)++out.changed_nodes;
    }
    out.area_weighted_rms_m=std::sqrt(out.area_weighted_rms_m/std::max(1.,area));return out;
}
}
EarlyRockObservation observe_early_rock(const LocalMesh& mesh, const Group& original, const Group& fine) {
    const int island = mesh.island;
    const double spacing = fine.res_km * 1000.;
    if (island < 0 || static_cast<size_t>(island) >= original.islands.size() ||
            static_cast<size_t>(island) >= fine.islands.size() ||
            fine.height.size() != fine.island_id.size() || fine.height.size() != fine.loose0.size() ||
            fine.height.size() != fine.strat_top.size() || mesh.source_res != original.res_km * 1000. ||
            original.inp.seed != fine.inp.seed || original.inp.node != fine.inp.node ||
            !(spacing > 0. && spacing < mesh.source_res)) {
        throw std::invalid_argument("rock detail: incompatible independent island terrain");
    }
    int y0 = fine.H, y1 = -1, x0 = fine.W, x1 = -1;
    for (int row = 0; row < fine.H; ++row) {
        for (int col = 0; col < fine.W; ++col) {
            if (fine.island_id(row, col) != island) continue;
            y0 = std::min(y0, row); y1 = std::max(y1, row);
            x0 = std::min(x0, col); x1 = std::max(x1, col);
        }
    }
    if (y1 < y0) throw std::invalid_argument("rock detail: independent terrain lacks the source island");

    const int rows = y1 - y0 + 1, cols = x1 - x0 + 1;
    GridD rock(rows, cols), top(rows, cols);
    Grid<int16_t> land(rows, cols, 0);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            if (fine.island_id(y0 + row, x0 + col) != island) continue;
            rock(row, col) = fine.height(y0 + row, x0 + col) - fine.loose0(y0 + row, x0 + col);
            top(row, col) = fine.strat_top(y0 + row, x0 + col);
            land(row, col) = 1;
        }
    }
    const auto& base = original.islands[island];
    const auto& other = fine.islands[island];
    // 独立细格允许岛心移动。先登记同一岛心，再去掉共同母格内的区域高差。
    const double dx = (pyround(other.cx, 3) - pyround(base.cx, 3)) * 1000.;
    const double dz = (pyround(base.cy, 3) - pyround(other.cy, 3)) * 1000.;
    const double fx = fine.x0 * 1000. + (x0 + .5) * spacing - dx;
    const double fz = -fine.y0 * 1000. + (y0 + .5) * spacing - dz;
    const double cx = original.x0 * 1000. + .5 * mesh.source_res;
    const double cz = -original.y0 * 1000. + .5 * mesh.source_res;

    LocalMesh sample = mesh;
    EarlyRockObservation observed;
    observed.subgrid.reserve(mesh.nodes.size());
    observed.native_band.reserve(mesh.nodes.size());
    condition_early_rock(sample, rock, top, land, fx, fz, spacing, cx, cz, true);
    for (const auto& node : sample.nodes) observed.subgrid.push_back(node.rock);
    for (size_t k = 0; k < mesh.nodes.size(); ++k) sample.nodes[k].rock = mesh.nodes[k].rock;
    condition_early_rock(sample, rock, top, land, fx, fz, spacing, cx, cz, true, true,
        &observed.native_support);
    for (const auto& node : sample.nodes) observed.native_band.push_back(node.rock);
    return observed;
}

RockDetailLedger condition_early_rock(LocalMesh&m,const GridD& h,const GridD& t,const Grid<int16_t>& land,
    double fx,double fz,double step,double cx,double cz,bool erosion,bool include_native_band,std::vector<uint8_t>* observed) {
    if(m.hydraulic || !(step>0 && step<m.source_res) || h.H!=t.H || h.W!=t.W || h.H!=land.H || h.W!=land.W ||
       !std::isfinite(step+fx+fz+cx+cz))throw std::invalid_argument("rock detail: inconsistent source grids");
    if(observed) observed->assign(m.nodes.size(),0);
    auto sample=[&](double x,double z){
        const double row=(z-fz)/step,col=(x-fx)/step;const int i=int(std::floor(row)),j=int(std::floor(col));
        for(int di=0;di<2;++di)for(int dj=0;dj<2;++dj)
            if(!land.in(i+di,j+dj) || land(i+di,j+dj)!=1)return std::array<double,2>{NAN,NAN};
        return std::array<double,2>{sample_source_grid(h,land,row,col,1,!include_native_band,false),
                                    sample_source_grid(t,land,row,col,1,!include_native_band,false)};
    };
    auto key_of=[](int i,int j){return (uint64_t(uint32_t(i))<<32)|uint32_t(j);};
    if(include_native_band) {
        // The two maps may disagree in datum and regional tilt. Register them
        // on their common coarse support, then transfer only the independently
        // resolved relief. A separable 1:2:1 average exactly reproduces affine
        // offsets and spans the nearest neighbours on the native lattice.
        std::unordered_map<uint64_t,double> difference,trend;
        auto contrast=[&](const std::array<double,2>& a){return erosion?a[0]-a[1]:a[0];};
        for(const auto& n:m.nodes) {
            const double x=(n.x-cx)/m.source_res,y=(n.z-cz)/m.source_res;
            const int j=int(std::lround(x)),i=int(std::lround(y));
            if(std::abs(x-j)>1e-8 || std::abs(y-i)>1e-8)continue;
            const auto observation=sample(n.x,n.z);
            if(std::isfinite(observation[0]+observation[1]))
                difference[key_of(i,j)]=contrast(observation)-(erosion?n.rock-n.top:n.rock);
        }
        auto coarse_trend=[&](int i,int j) {
            const auto key=key_of(i,j);
            auto cached=trend.find(key);if(cached!=trend.end())return cached->second;
            double total=0.;
            for(int di=-1;di<=1;++di)for(int dj=-1;dj<=1;++dj) {
                auto v=difference.find(key_of(i+di,j+dj));
                if(v==difference.end())return std::numeric_limits<double>::quiet_NaN();
                total+=(di==0?2.:1.)*(dj==0?2.:1.)*v->second;
            }
            trend.emplace(key,total/16.);return total/16.;
        };
        RockDetailLedger out;std::vector<double> dz(m.nodes.size());double area=0.;
        for(size_t k=0;k<m.nodes.size();++k) {
            const auto& n=m.nodes[k];if(n.boundary)continue;
            const double x=(n.x-cx)/m.source_res,y=(n.z-cz)/m.source_res;
            const int j=int(std::floor(x)),i=int(std::floor(y));const double u=x-j,v=y-i;
            const double weights[]={(1.-u)*(1.-v),u*(1.-v),(1.-u)*v,u*v};
            const auto observation=sample(n.x,n.z);double regional_offset=0.;
            for(int c=0;c<4;++c)if(weights[c]>0)regional_offset+=weights[c]*coarse_trend(i+c/2,j+c%2);
            if(!std::isfinite(regional_offset+observation[0]+observation[1])){++out.missing_overlap_nodes;continue;}
            if(observed) (*observed)[k]=1;
            dz[k]=std::max(n.floor-n.rock,contrast(observation)-(erosion?n.rock-n.top:n.rock)-regional_offset);
            area+=n.area;
        }
        return balance(m,dz,out,area);
    }
    std::unordered_map<uint64_t,std::array<double,2>> corners;
    auto corner=[&](int i,int j){
        const auto key=key_of(i,j);
        auto it=corners.find(key);if(it!=corners.end())return it->second;
        const auto v=sample(cx+j*m.source_res,cz+i*m.source_res);corners.emplace(key,v);return v;
    };
    RockDetailLedger out;std::vector<double> dz(m.nodes.size());double area=0.;
    for(size_t k=0;k<m.nodes.size();++k){
        const auto& v=m.nodes[k];if(v.boundary)continue;
        double y=(v.z-cz)/m.source_res,x=(v.x-cx)/m.source_res;
        if(std::abs(y-std::round(y))<1e-9)y=std::round(y);
        if(std::abs(x-std::round(x))<1e-9)x=std::round(x);
        const int i=int(std::floor(y)),j=int(std::floor(x));x-=j;y-=i;
        if(x==0 && y==0)continue;
        const auto fine=sample(v.x,v.z);std::array<double,4> ch{},ct{};bool valid=std::isfinite(fine[0]+fine[1]);
        for(int n=0;n<4;++n){const auto c=corner(i+n/2,j+n%2);ch[n]=c[0];ct[n]=c[1];valid&=std::isfinite(c[0]+c[1]);}
        if(!valid){++out.missing_overlap_nodes;continue;}
        if(observed) (*observed)[k]=1;
        double d=fine[0]-interpolate(ch,x,y);
        if(erosion)d-=fine[1]-interpolate(ct,x,y);
        dz[k]=std::max(d,v.floor-v.rock);
        area+=v.area;
    }
    return balance(m,dz,out,area);
}
RockDetailLedger common_early_rock(LocalMesh& m,const std::vector<double>& first,const std::vector<double>& second){
    if(m.hydraulic || first.size()!=m.nodes.size() || second.size()!=first.size())throw std::invalid_argument("rock detail: mismatched supporting terrain");
    std::vector<double> dz(first.size());double area=0.;
    for(size_t i=0;i<dz.size();++i){const auto& n=m.nodes[i];const double a=first[i]-n.rock,b=second[i]-n.rock;
        if(!std::isfinite(a+b) || first[i]<n.floor-1e-8 || second[i]<n.floor-1e-8)throw std::invalid_argument("rock detail: invalid supporting rock");
        if(n.boundary)continue;
        // Minmod retains only direction and magnitude supported by both actual sources.
        if((a>0 && b>0)||(a<0 && b<0))dz[i]=std::copysign(std::min(std::abs(a),std::abs(b)),a);
        area+=n.area;
    }
    return balance(m,dz,{},area);
}

namespace {
RockDetailLedger register_exposed_columns(LocalMesh& m,const std::vector<double>& first,
                                          const std::vector<double>& second,const std::vector<double>& exposure) {
    const size_t n=m.nodes.size();
    if(m.hydraulic || first.size()!=n || second.size()!=n)
        throw std::invalid_argument("exposed rock: incompatible observations");
    std::vector<double> delta(n);
    std::unordered_map<int,std::array<double,2>> budget;
    double support=0.;
    for(size_t k=0;k<n;++k) {
        const auto& c=m.nodes[k];
        if(!std::isfinite(first[k]+second[k]) || first[k]<c.floor-1e-8 || second[k]<c.floor-1e-8)
            throw std::invalid_argument("exposed rock: invalid observed column");
        if(c.boundary || exposure[k]<=0 || !(c.area>0))continue;
        const double a=first[k]-c.rock,b=second[k]-c.rock;
        if(a*b<=0)continue;
        delta[k]=std::max(c.floor-c.rock,std::copysign(std::min(std::abs(a),std::abs(b)),a)*exposure[k]);
        budget[c.source_cell][delta[k]>0?0:1]+=std::abs(delta[k])*c.area;
        support+=c.area;
    }
    double unused_positive=0.,unused_negative=0.;
    for(const auto& entry:budget) {
        const auto& v=entry.second;const double paired=std::min(v[0],v[1]);
        unused_positive+=v[0]-paired;unused_negative+=v[1]-paired;
    }
    for(size_t k=0;k<n;++k)if(delta[k]!=0.) {
        const auto& v=budget.at(m.nodes[k].source_cell);
        delta[k]*=std::min(v[0],v[1])/v[delta[k]>0?0:1];
    }
    auto result=balance(m,delta,{},support);
    result.unused_positive_m3+=unused_positive;result.unused_negative_m3+=unused_negative;
    return result;
}
}

RockDetailLedger condition_exposed_source_rock(LocalMesh& mesh,const std::vector<double>& first,
        const std::vector<double>& second,double cover_scale,const std::vector<uint8_t>& support) {
    if(!(cover_scale>0 && std::isfinite(cover_scale)) || (!support.empty() && support.size()!=mesh.nodes.size()))
        throw std::invalid_argument("exposed source rock: invalid cover scale or survey support");
    std::vector<double> exposure;
    exposure.reserve(mesh.nodes.size());
    for(size_t k=0;k<mesh.nodes.size();++k)
        exposure.push_back(support.empty() || support[k] ? std::exp(-mesh.nodes[k].soil/cover_scale) : 0.);
    return register_exposed_columns(mesh,first,second,exposure);
}

RockDetailLedger condition_exposed_basin_rock(LocalMesh& m,const std::vector<double>& first,const std::vector<double>& second,
                                              const LocalMesh& pilot,double cover_scale) {
    const size_t n=m.nodes.size();
    if(pilot.hydraulic || m.source_res!=pilot.source_res || pilot.nodes.size()!=n ||
       !(cover_scale>0 && std::isfinite(cover_scale)))
        throw std::invalid_argument("exposed basin rock: incompatible reference or observations");
    std::vector<double> ground(n),wet_area(n);
    for(size_t k=0;k<n;++k) {
        const auto& before=m.nodes[k];const auto& after=pilot.nodes[k];
        if(before.x!=after.x || before.z!=after.z || before.source_cell!=after.source_cell || before.area!=after.area)
            throw std::invalid_argument("exposed basin rock: source columns differ");
        ground[k]=after.rock+after.soil;
    }
    const auto escape=local_escape_levels(pilot,ground);
    for(const auto& t:pilot.triangles) {
        const int ids[]={t.a,t.b,t.c};double sill=std::numeric_limits<double>::infinity();
        for(int v:ids)if(escape[v]>ground[v])sill=std::min(sill,escape[v]);
        if(!std::isfinite(sill))continue;
        const auto area=local_wet_vertex_areas(t,{ground[t.a],ground[t.b],ground[t.c]},sill);
        for(int j=0;j<3;++j)wet_area[ids[j]]+=area[j];
    }
    for(size_t k=0;k<n;++k) {
        const auto& after=pilot.nodes[k];
        wet_area[k]=after.area>0 ? std::min(1.,wet_area[k]/after.area)*std::exp(-after.soil/cover_scale) : 0.;
    }
    return register_exposed_columns(m,first,second,wet_area);
}
}
