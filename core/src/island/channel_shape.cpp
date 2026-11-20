#include "skyisle/island/channel_shape.hpp"
#include "skyisle/island/groundwater.hpp"
#include "skyisle/island/local_bedload.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
#include <numeric>
#include <stdexcept>
namespace skyisle::island {
double sample_source_grid(const GridD& field,const Grid<int16_t>& ids,double row,double col,
    int island,bool triangulated,bool quantize) {
    if(field.H!=ids.H || field.W!=ids.W || !std::isfinite(row+col))
        throw std::invalid_argument("source grid sample: invalid source grid/query");
    const int i=int(std::floor(row)),j=int(std::floor(col));const double y=row-i,x=col-j;
    double z[4],w[4]={(1-y)*(1-x),(1-y)*x,y*(1-x),y*x};bool valid[4];
    for(int k=0;k<4;++k) {
        const int r=i+k/2,c=j+k%2;
        valid[k]=field.in(r,c) && ids(r,c)==island && std::isfinite(field(r,c));
        z[k]=valid[k] ? (quantize ? double(float(field(r,c))) : field(r,c)) : 1e100;
    }
    if(triangulated) {
        std::fill(w,w+4,0);
        if(std::max(z[0],z[3])<=std::max(z[1],z[2])) {
            if(x>=y) {w[0]=1-x;w[1]=x-y;w[3]=y;}
            else {w[0]=1-y;w[2]=y-x;w[3]=x;}
        } else if(x+y<=1) {w[0]=1-x-y;w[1]=x;w[2]=y;}
        else {w[1]=1-y;w[2]=1-x;w[3]=x+y-1;}
    }
    double value=0,sum=0;
    for(int k=0;k<4;++k) if(valid[k]) {value+=z[k]*w[k];sum+=w[k];}
    return sum>0 ? value/sum : std::numeric_limits<double>::quiet_NaN();
}
namespace {
constexpr double gravity=9.81,pi=3.14159265358979323846;
struct ShapeGeometry {double area=0,top=0,perimeter=0,pressure=0;};
ShapeGeometry integrate(const std::vector<double>& x,const std::vector<double>& bed,double eta) {
    ShapeGeometry g;
    for(size_t j=0;j+1<x.size();++j) {
        const double dx=x[j+1]-x[j],dz=bed[j+1]-bed[j];
        double a=eta-bed[j],b=eta-bed[j+1],length=dx;
        if(a<0 && b<0) continue;
        if(a<0 || b<0) {
            length=dx*std::max(a,b)/std::fabs(a-b);
            a=std::max(a,b);b=0;
        }
        g.area+=(a+b)*length*.5;g.top+=length;
        g.perimeter+=std::hypot(dx,dz)*(length/dx);
        g.pressure+=(a*a+a*b+b*b)*length/6;
    }
    g.perimeter+=std::max(0.0,eta-bed.front())+std::max(0.0,eta-bed.back());
    return g;
}
class Curve {
    std::vector<double> z,A,T,P,I,dT,dP;
public:
    Curve(const std::vector<double>& x,const std::vector<double>& bed):z(bed) {
        if(x.size()<3 || x.size()!=bed.size()) throw std::invalid_argument("channel shape: invalid section");
        for(size_t j=0;j<x.size();++j) if(!std::isfinite(x[j]+bed[j]) || (j && x[j]<=x[j-1]))
            throw std::invalid_argument("channel shape: invalid source ordinate");
        std::sort(z.begin(),z.end());z.erase(std::unique(z.begin(),z.end()),z.end());
        for(size_t j=0;j<z.size();++j) {
            const auto g=integrate(x,bed,z[j]);A.push_back(g.area);T.push_back(g.top);P.push_back(g.perimeter);I.push_back(g.pressure);
            if(j+1<z.size()) {
                const double gap=z[j+1]-z[j];const auto mid=integrate(x,bed,(z[j]+z[j+1])*.5);
                dT.push_back(2*(mid.top-g.top)/gap);dP.push_back(2*(mid.perimeter-g.perimeter)/gap);
            } else {dT.push_back(0);dP.push_back(2);}
        }
    }
    double floor() const {return z.front();}
    ShapeGeometry at(double eta) const {
        if(eta<z.front()) return {};
        const size_t j=std::upper_bound(z.begin(),z.end(),eta)-z.begin()-1;
        const double h=eta-z[j];
        return {A[j]+T[j]*h+.5*dT[j]*h*h,T[j]+dT[j]*h,P[j]+dP[j]*h,
                I[j]+A[j]*h+.5*T[j]*h*h+dT[j]*h*h*h/6};
    }
    double stage(double area) const {
        if(area<=0) return floor();
        const size_t j=std::upper_bound(A.begin(),A.end(),area)-A.begin()-1;
        const double delta=area-A[j];
        const double dh=2*delta/(T[j]+std::sqrt(T[j]*T[j]+2*dT[j]*delta));
        return z[j]+dh;
    }
    double normal(double q,double slope,double n) const {
        if(q==0) return floor();
        auto discharge=[&](double eta) {const auto g=at(eta);return g.area*std::pow(g.area/g.perimeter,2.0/3)*std::sqrt(slope)/n;};
        double lo=floor(),hi=lo+1;
        while(discharge(hi)<q) hi=lo+2*(hi-lo);
        for(int j=0;j<55;++j) {const double m=(lo+hi)*.5;if(discharge(m)>q) hi=m;else lo=m;}
        return (lo+hi)*.5;
    }
    double critical(double q) const {
        if(q==0) return floor();
        auto fr2=[&](double eta) {const auto g=at(eta);return q*q*g.top/(gravity*g.area*g.area*g.area);};
        double lo=floor()+1e-9,hi=lo+1;
        while(fr2(hi)>1) hi=floor()+2*(hi-floor());
        for(int j=0;j<55;++j) {const double m=(lo+hi)*.5;if(fr2(m)>1) lo=m;else hi=m;}
        return (lo+hi)*.5;
    }
};
double bank_gradient(double height,double cohesion,double phi,double density) {
    const double angle=phi*pi/180;
    auto critical=[&](double beta) {return 4*cohesion/(density*gravity)*std::sin(beta)*std::cos(angle)
                                       /(1-std::cos(beta-angle));};
    if(height<=critical(pi*.5)) return 1e12;
    double lo=angle+1e-8,hi=pi*.5;
    for(int i=0;i<50;++i) {const double beta=(lo+hi)*.5;if(critical(beta)>height) lo=beta;else hi=beta;}
    return std::tan((lo+hi)*.5);
}
}
BudgetSection channel_shape_budget(double ground,double erosion,double loose,double width,double floor,
    const std::vector<double>& discharge,double slope,double n,double cohesion,double phi,double density,int iterations,int points,
    const std::vector<double>& background,const std::vector<double>& rock_floors) {
    if(!(erosion>=0 && loose>=0 && width>0 && slope>=0 && n>0 && cohesion>=0 && phi>0 && phi<89
         && density>0 && iterations>0 && points>=5) || discharge.empty()
       || !std::isfinite(ground+erosion+loose+width+floor+slope+n+cohesion+phi+density))
        throw std::invalid_argument("channel shape budget: invalid source budget/material");
    auto base=background.empty() ? std::vector<double>(points,ground) : background;
    auto floors=rock_floors.empty() ? std::vector<double>(points,floor) : rock_floors;
    if(base.size()!=size_t(points)) throw std::invalid_argument("channel shape budget: background size differs");
    if(floors.size()!=size_t(points)) throw std::invalid_argument("channel shape budget: material floor size differs");
    for(double v:base) if(!std::isfinite(v)) throw std::invalid_argument("channel shape budget: non-finite background");
    const double original=ground-loose+erosion,room=original-floor;
    if(room<erosion-1e-8) throw std::invalid_argument("channel shape budget: mean rock below floor");
    auto q=discharge;for(double v:q) if(!(v>=0) || !std::isfinite(v)) throw std::invalid_argument("channel shape budget: invalid flow");
    std::sort(q.begin(),q.end());
    const double breaks[]={0,.25,.5,.75,.9,.95,.98,.99,.995,1};
    std::vector<double> Q,frequency;
    for(size_t k=0;k+1<sizeof(breaks)/sizeof(double);++k) {
        const size_t a=size_t(breaks[k]*q.size()),b=size_t(breaks[k+1]*q.size());
        if(b>a) {double sum=0;for(size_t j=a;j<b;++j) sum+=q[j];Q.push_back(sum/(b-a));frequency.push_back(double(b-a)/q.size());}
    }
    BudgetSection out;out.status="complete";
    const double dx=width/(points-1),increment=erosion/iterations;
    std::vector<double> cut(points,0),z(points),weight(points),taper(points),w(points,dx);
    std::vector<double> rooms(points),effective(points);
    for(int j=0;j<points;++j) {
        rooms[j]=base[j]-loose+erosion-floors[j];
        if(rooms[j]<erosion-1e-8) throw std::invalid_argument("channel shape budget: background below material floor");
    }
    const double max_room=*std::max_element(rooms.begin(),rooms.end());
    w.front()=w.back()=dx*.5;
    for(int j=0;j<points;++j) {out.x.push_back(-width*.5+j*dx);taper[j]=std::pow(std::sin(pi*j/(points-1)),2);}
    for(int step=1;step<=iterations && erosion>0;++step) {
        if(slope==0) {
            // A flat/adverse source bed supplies no local normal-flow shear
            // estimate. Retain its accepted coarse geometry and historical
            // budget until energy-slope coupling is available; no slope floor.
            std::fill(cut.begin(),cut.end(),erosion);out.status="uniform_historical_budget_no_positive_slope";break;
        }
        for(int j=0;j<points;++j) z[j]=base[j]-ground-cut[j];
        const Curve curve(out.x,z);std::fill(weight.begin(),weight.end(),0);
        for(size_t b=0;b<Q.size();++b) if(Q[b]>0) {
            const double eta=curve.normal(Q[b],slope,n);
            double left=width*.5,right=-width*.5;
            for(int j=0;j<points;++j) if(z[j]<eta) {left=std::min(left,out.x[j]);right=std::max(right,out.x[j]);}
            for(int j=1;j+1<points;++j) {
                const double h=std::max(0.0,eta-z[j]);
                const double wall=std::max(dx*.25,std::min(out.x[j]-left,right-out.x[j]));
                weight[j]+=frequency[b]*h*wall/(wall+h);
            }
        }
        double integral=0;for(int j=1;j+1<points;++j) integral+=weight[j]*w[j];
        if(!(integral>0)) {
            // The source records past incision but the current climate/route
            // may be dry. Preserve its coarse geometry rather than inventing
            // a concentrated active slot from absent flow evidence.
            std::fill(cut.begin(),cut.end(),erosion);out.status="uniform_historical_budget_no_current_flow";break;
        }
        cut.front()=cut.back()=increment*step;
        for(int j=1;j+1<points;++j) cut[j]+=increment*(width-dx)*weight[j]/integral;
        const double target=increment*step;
        double excess=0;
        for(int iteration=0;iteration<3000;++iteration) {
            for(int j=0;j<points;++j) effective[j]=cut[j]-base[j];
            const auto mm=std::minmax_element(effective.begin(),effective.end());
            const double limit=bank_gradient(*mm.second-*mm.first,cohesion,phi,density)*dx;
            for(int j=0;j+1<points;++j) {
                const double diff=(cut[j+1]-base[j+1])-(cut[j]-base[j]);
                if(std::fabs(diff)<=limit) continue;
                if(j==0) cut[j+1]=base[j+1]+cut[j]-base[j]+std::copysign(limit,diff);
                else if(j+2==points) cut[j]=base[j]+cut[j+1]-base[j+1]-std::copysign(limit,diff);
                else {const double mid=(cut[j]-base[j]+cut[j+1]-base[j+1])*.5;cut[j]=base[j]+mid-std::copysign(limit*.5,diff);cut[j+1]=base[j+1]+mid+std::copysign(limit*.5,diff);}
            }
            auto sum=[&](double lambda) {
                double area=dx*target;
                for(int j=1;j+1<points;++j) area+=std::clamp(cut[j]+lambda*taper[j],0.0,rooms[j])*dx;
                return area;
            };
            double lo=-2*(max_room+erosion+1),hi=2*(max_room+erosion+1);
            for(int k=0;k<60;++k) {const double m=(lo+hi)*.5;if(sum(m)>target*width) hi=m;else lo=m;}
            const double lambda=(lo+hi)*.5;
            for(int j=1;j+1<points;++j) cut[j]=std::clamp(cut[j]+lambda*taper[j],0.0,rooms[j]);
            for(int j=0;j<points;++j) effective[j]=cut[j]-base[j];
            const auto mm2=std::minmax_element(effective.begin(),effective.end());
            const double final_limit=bank_gradient(*mm2.second-*mm2.first,cohesion,phi,density)*dx;
            excess=0;for(int j=0;j+1<points;++j) excess=std::max(excess,std::fabs(effective[j+1]-effective[j])-final_limit);
            if(excess<1e-7) break;
        }
        out.max_slope_excess=std::max(out.max_slope_excess,excess);
        if(excess>1e-5) {out.status="bank_projection_not_converged";break;}
    }
    out.rock.resize(points);out.bed.resize(points);
    for(int j=0;j<points;++j) out.rock[j]=base[j]-loose+erosion-cut[j];
    if(out.status=="uniform_historical_budget_no_current_flow" || out.status=="uniform_historical_budget_no_positive_slope") {
        out.bed=base;
        for(int j=0;j<points;++j) out.rock[j]=base[j]-loose;
        return out;
    }
    // Nodal, piecewise-linear ground is the exported geometry. Solve its
    // actual trapezoidal inventory, retaining the coarse soil at the boundary.
    double low=*std::min_element(out.rock.begin(),out.rock.end())-1;
    double high=*std::max_element(out.rock.begin(),out.rock.end())+loose*width/(width-dx)+1;
    for(int iteration=0;iteration<70;++iteration) {
        const double level=(low+high)*.5;double area=loose*dx;
        for(int j=1;j+1<points;++j) area+=std::max(0.0,level-out.rock[j])*w[j];
        if(area>loose*width) high=level;else low=level;
    }
    const double sediment_level=(low+high)*.5;
    double rock_area=0,ground_area=0;
    for(int j=0;j<points;++j) {
        out.bed[j]=(j==0 || j+1==points) ? out.rock[j]+loose : std::max(out.rock[j],sediment_level);
        rock_area+=cut[j]*w[j];ground_area+=(out.bed[j]-base[j])*w[j];
    }
    out.rock_area_residual_m2=rock_area-erosion*width;out.ground_area_residual_m2=ground_area;
    return out;
}

std::vector<SourceShape> channel_shapes_from_source(const Group& g,const std::vector<int32_t>& cells,
    const std::vector<double>& flow,size_t days,const std::vector<double>& slopes,const Config& c,int iterations,int points) {
    const size_t N=g.height.size();
    if(!days || flow.size()!=cells.size()*days || slopes.size()!=cells.size()
       || g.surface_fluvial_cut.size()!=N || g.surface_ground.size()!=N || g.surface_loose.size()!=N || g.skel_top.size()!=N)
        throw std::invalid_argument("source shapes: needs accepted surface budgets and station flow");
    const auto recv=group_recv(g);const double res=g.res_km*1000;
    std::vector<int32_t> donor(N,-1);
    for(size_t k=0;k<N;++k) if(recv[k]>=0 && (donor[recv[k]]<0 || g.acc_km2.v[k]>g.acc_km2.v[donor[recv[k]]])) donor[recv[k]]=int32_t(k);
    auto sample=[&](const GridD& field,double row,double col,int island,bool quantize,bool& boundary) {
        const int i=int(std::floor(row)),j=int(std::floor(col));
        for(int a=0;a<2;++a) for(int b=0;b<2;++b)
            if(!field.in(i+a,j+b) || g.island_id(i+a,j+b)!=island) boundary=true;
        return sample_source_grid(field,g.island_id,row,col,island,true,quantize);
    };
    std::vector<SourceShape> out;out.reserve(cells.size());
    for(size_t index=0;index<cells.size();++index) {
        const int32_t k=cells[index];
        if(k<0 || size_t(k)>=N || g.island_id.v[k]<0) throw std::invalid_argument("source shapes: station outside land");
        const int row=k/g.W,col=k%g.W,island=g.island_id.v[k];
        const int64_t direction=recv[k]>=0 ? recv[k] : donor[k];
        double tx=1,tz=0;
        if(direction>=0) {
            tx=direction%g.W-col;tz=direction/g.W-row;
            if(recv[k]<0) {tx=-tx;tz=-tz;}
            const double length=std::hypot(tx,tz);tx/=length;tz/=length;
        }
        SourceShape shape;shape.cell=k;
        shape.center_x=g.x0*1000+(col+.5)*res;shape.center_z=-g.y0*1000+(row+.5)*res;
        shape.normal_x=tz;shape.normal_z=-tx;
        const double segment=direction>=0 ? res*std::hypot(double(direction%g.W-col),double(direction/g.W-row)) : res;
        const double width=res*res/segment;
        std::vector<double> background(points),floors(points);
        for(int j=0;j<points;++j) {
            const double x=width*(double(j)/(points-1)-.5);
            bool boundary=false;
            background[j]=sample(g.surface_ground,row+shape.normal_z*x/res,col+shape.normal_x*x/res,island,true,boundary);
            floors[j]=sample(g.skel_top,row+shape.normal_z*x/res,col+shape.normal_x*x/res,island,false,boundary);
            if(!std::isfinite(background[j])) background[j]=double(float(g.surface_ground.v[k]));
            if(!std::isfinite(floors[j])) floors[j]=g.skel_top.v[k];
            shape.boundary_samples+=boundary;
        }
        double mean=0;for(int j=0;j<points;++j) mean+=background[j]*(j==0 || j+1==points ? .5 : 1)/(points-1);
        shape.source_cut_m=g.surface_fluvial_cut.v[k];shape.source_loose_m=g.surface_loose.v[k];
        shape.source_ground_m=g.surface_ground.v[k];shape.background_mean_m=mean;shape.background=background;
        std::vector<double> q(flow.begin()+index*days,flow.begin()+(index+1)*days);
        const double erosion=shape.source_cut_m;
        if(erosion<0) throw std::invalid_argument("source shapes: negative accepted erosion budget");
        bool rock_supported=true;
        for(int j=0;j<points;++j) rock_supported&=background[j]-shape.source_loose_m>=floors[j]-1e-8;
        if(!rock_supported) {
            shape.status="source_rock_floor_unresolved";shape.x.resize(points);shape.bed=background;shape.rock=background;
            for(int j=0;j<points;++j) shape.x[j]=width*(double(j)/(points-1)-.5);
        } else {
            const auto result=channel_shape_budget(mean,erosion,shape.source_loose_m,width,
                *std::min_element(floors.begin(),floors.end()),q,slopes[index],c.get("hydro.reach_manning_n"),
                c.get("surface.slide_cohesion_kpa")*1000,c.get("surface.slide_friction_deg"),c.get("surface.rho_rock"),iterations,points,background,floors);
            static_cast<BudgetSection&>(shape)=result;
        }
        out.push_back(std::move(shape));
    }
    return out;
}

namespace {
class ReachGravel {
    const std::vector<ShapeSection>& source;
    const MobileShapeInput& material;
    const std::vector<double>& length;
    std::vector<std::vector<double>> dual_width,wet_weight;
    std::vector<double> available,wet_width,net,demand,edge_amount;
    std::vector<int> source_cell;
    std::vector<std::vector<std::array<double,3>>> terrain_shares;
    std::vector<double> terrain_delta,wet_support;
    struct LateralStrip {std::vector<double> area,stock,wanted,net,transport;};
    std::vector<LateralStrip> transverse;
    std::vector<double> transverse_delta,remaining_soil;
    std::vector<int> first_bin;
    template<class F> void owners(size_t k,size_t j,F&&f)const{
        if(!material.owner_offsets.empty()){
            const int bin=first_bin[k]+int(j);
            for(int p=material.owner_offsets[bin];p<material.owner_offsets[bin+1];++p)f(material.owner_vertices[p],material.owner_area[p]);
        }else for(int i=0;i<3;++i)f(material.terrain_vertices[k][j][i],terrain_shares[k][j][i]);
    }
    void move_transverse(const std::vector<Curve>& curves,const std::vector<double>& eta,const std::vector<double>& flow,
                         double roughness,double dt,ShapeFlow& out){
        const double solid=1.-material.porosity;
        std::fill(transverse_delta.begin(),transverse_delta.end(),0.);
        for(size_t i=0;i<terrain_soil.size();++i)remaining_soil[i]=std::max(0.,terrain_soil[i]-material.terrain_immobile_soil[i]+terrain_delta[i]/(solid*material.terrain_area[i]));
        for(size_t k=0;k<bed.size();++k){
            const auto g=curves[k].at(eta[k]);if(g.area<=0 || g.perimeter<=0 || g.top<=0)continue;
            const double u=.5*(flow[k]+flow[k+1])/g.area,r=g.area/g.perimeter;
            const double qb=gravel_bedload_capacity(1.,u,r,material.grain_m,roughness,material.skin_fraction);
            out.max_width_times_curvature=std::max(out.max_width_times_curvature,g.top*std::fabs(material.curvature_per_m[k]));
            if(qb<=0)continue;
            const double shields=material.skin_fraction*roughness*roughness*u*u/(std::cbrt(r)*1.65*material.grain_m);
            const double inward=material.secondary_strength*g.area/g.top*material.curvature_per_m[k];
            const double downslope=material.transverse_gravity*std::sqrt(.0495/shields);
            auto& strip=transverse[k];const size_t count=bed[k].size();
            for(size_t j=0;j<count;++j){strip.area[j]=strip.stock[j]=strip.wanted[j]=strip.net[j]=strip.transport[j]=0.;
                if(wet_weight[k][j]<=0)continue;
                const double fraction=wet_weight[k][j]/dual_width[k][j];owners(k,j,[&](int id,double area){
                    strip.area[j]+=area*fraction;strip.stock[j]+=area*fraction*solid*remaining_soil[id];
                });
            }
            for(size_t j=0;j+1<count;++j){
                if(eta[k]<=std::max(bed[k][j],bed[k][j+1]) || strip.area[j]<=0 || strip.area[j+1]<=0)continue;
                const double slope=(bed[k][j+1]-bed[k][j])/(source[k].x[j+1]-source[k].x[j]);
                const double moving=qb*(inward-downslope*slope)*length[k]*dt;
                strip.transport[j]=moving;strip.wanted[moving>=0?j:j+1]+=std::fabs(moving);
            }
            for(size_t j=0;j+1<count;++j){const double wanted=strip.transport[j];if(wanted==0)continue;
                const size_t donor=wanted>0?j:j+1;const double moved=wanted*std::min(1.,strip.stock[donor]/strip.wanted[donor]);
                strip.net[j]-=moved;strip.net[j+1]+=moved;out.internal_transverse_solid_m3+=std::fabs(moved);
            }
            for(size_t j=0;j<count;++j){const double change=strip.net[j];if(change==0)continue;
                const double fraction=wet_weight[k][j]/dual_width[k][j];owners(k,j,[&](int id,double area){
                    const double share=change>0?area*fraction/strip.area[j]:area*fraction*solid*remaining_soil[id]/strip.stock[j];
                    transverse_delta[id]+=change*share;
                });
            }
        }
        for(size_t i=0;i<terrain_delta.size();++i)terrain_delta[i]+=transverse_delta[i];
    }
public:
    std::vector<std::vector<double>> bed;
    std::vector<double> terrain_soil;
    double owned_area=0,nominal_area=0,inlet_stock;
    ReachGravel(const std::vector<ShapeSection>&s,const MobileShapeInput&p,const std::vector<double>&dx):
        source(s),material(p),length(dx),dual_width(s.size()),wet_weight(s.size()),
        available(s.size()),wet_width(s.size()),net(s.size()),demand(s.size()),edge_amount(s.size()+1),source_cell(s.size()+1),inlet_stock(p.inlet_stock_m3){
        for(size_t k=0;k<s.size();++k){
            bed.push_back(s[k].bed);dual_width[k].resize(bed[k].size());wet_weight[k].resize(bed[k].size());
            for(size_t j=1;j<bed[k].size();++j){
                const double half=.5*(s[k].x[j]-s[k].x[j-1]);
                dual_width[k][j-1]+=half;dual_width[k][j]+=half;
            }
        }
        if(!p.curvature_per_m.empty()){
            if(p.terrain_area.empty() || p.curvature_per_m.size()!=s.size() || !(p.secondary_strength>=0 && p.transverse_gravity>=0) ||
               !std::isfinite(p.secondary_strength+p.transverse_gravity))throw std::invalid_argument("mobile reach: transverse transport requires source geometry and physical coefficients");
            transverse.resize(s.size());transverse_delta.resize(p.terrain_area.size());remaining_soil.resize(p.terrain_area.size());
            for(size_t k=0;k<s.size();++k){if(!std::isfinite(p.curvature_per_m[k]))throw std::invalid_argument("mobile reach: invalid curvature");
                auto& v=transverse[k];const auto nj=s[k].x.size();v.area.resize(nj);v.stock.resize(nj);v.wanted.resize(nj);v.net.resize(nj);v.transport.resize(nj);
            }
        }
        if(p.terrain_area.empty())return;
        const size_t vertices=p.terrain_area.size();
        if(p.terrain_rock.size()!=vertices || p.terrain_soil.size()!=vertices || p.terrain_immobile_soil.size()!=vertices ||
           p.terrain_vertices.size()!=s.size() || p.terrain_barycentric.size()!=s.size())
            throw std::invalid_argument("mobile reach: incomplete native control volume mapping");
        terrain_soil=p.terrain_soil;terrain_delta.resize(vertices);wet_support.resize(s.size());terrain_shares=p.terrain_barycentric;
        std::vector<double> assigned(vertices);
        for(size_t id=0;id<vertices;++id)if(!(p.terrain_area[id]>0 && terrain_soil[id]>=p.terrain_immobile_soil[id] &&
            p.terrain_immobile_soil[id]>=0) || !std::isfinite(p.terrain_area[id]+p.terrain_rock[id]+terrain_soil[id]))
            throw std::invalid_argument("mobile reach: invalid native inventory");
        for(size_t k=0;k<s.size();++k){
            if(p.terrain_vertices[k].size()!=bed[k].size() || terrain_shares[k].size()!=bed[k].size())
                throw std::invalid_argument("mobile reach: cross-section/support size mismatch");
            for(size_t j=0;j<bed[k].size();++j){
                const double strip=dual_width[k][j]*length[k];nominal_area+=strip;
                double weight=0,initial=0;
                for(int i=0;i<3;++i){
                    const int id=p.terrain_vertices[k][j][i];const double w=p.terrain_barycentric[k][j][i];
                    if(id<0 || size_t(id)>=vertices || !(w>=0 && w<=1 && p.terrain_area[id]>0 &&
                       terrain_soil[id]>=p.terrain_immobile_soil[id] && p.terrain_immobile_soil[id]>=0))
                        throw std::invalid_argument("mobile reach: invalid native material or basis weight");
                    weight+=w;initial+=w*(p.terrain_rock[id]+terrain_soil[id]);terrain_shares[k][j][i]=w*strip;assigned[id]+=w*strip;
                }
                if(std::fabs(weight-1)>1e-8 || std::fabs(initial-bed[k][j])>1e-7)
                    throw std::invalid_argument("mobile reach: station is not on the supplied native bed");
            }
        }
        if(!p.owner_offsets.empty()){
            int bins=0;for(const auto&row:bed){first_bin.push_back(bins);bins+=int(row.size());}
            if(p.owner_offsets.size()!=size_t(bins+1) || p.owner_offsets.front()!=0 ||
               p.owner_offsets.back()!=int(p.owner_vertices.size()) || p.owner_vertices.size()!=p.owner_area.size() ||
               !std::is_sorted(p.owner_offsets.begin(),p.owner_offsets.end()))
                throw std::invalid_argument("mobile reach: invalid strip ownership offsets");
            std::fill(assigned.begin(),assigned.end(),0.);
            for(size_t i=0;i<p.owner_area.size();++i){
                const int id=p.owner_vertices[i];const double area=p.owner_area[i];
                if(id<0 || size_t(id)>=vertices || !(area>0) || !std::isfinite(area))
                    throw std::invalid_argument("mobile reach: invalid strip ownership share");
                assigned[id]+=area;owned_area+=area;
            }
            for(size_t i=0;i<vertices;++i)if(assigned[i]>p.terrain_area[i]*(1+1e-9))
                throw std::invalid_argument("mobile reach: duplicate native solid inventory");
            return;
        }
        for(size_t k=0;k<s.size();++k)for(size_t j=0;j<bed[k].size();++j)for(int i=0;i<3;++i){
            const int id=p.terrain_vertices[k][j][i];
            if(assigned[id]>p.terrain_area[id])terrain_shares[k][j][i]*=p.terrain_area[id]/assigned[id];
            owned_area+=terrain_shares[k][j][i];
        }
    }
    bool advance(const std::vector<Curve>&curves,const std::vector<double>&eta,
                 const std::vector<double>&water_flux,double roughness,double dt,ShapeFlow&out){
        const size_t count=bed.size();const double solid=1.-material.porosity;
        inlet_stock+=dt*material.inlet_recharge_m3s;
        bool active=material.sediment_in_m3s>0;
        for(size_t k=0;k<count && !active;++k){
            const auto g=curves[k].at(eta[k]);if(g.area<=0 || g.perimeter<=0)continue;
            const double flux=std::max(std::fabs(water_flux[k]),std::fabs(water_flux[k+1]));
            active=gravel_bedload_capacity(g.top,flux/g.area,g.area/g.perimeter,material.grain_m,roughness,material.skin_fraction)>0;
        }
        if(!active)return false;
        std::fill(net.begin(),net.end(),0.);std::fill(demand.begin(),demand.end(),0.);
        std::fill(edge_amount.begin(),edge_amount.end(),0.);std::fill(source_cell.begin(),source_cell.end(),-1);
        if(!terrain_soil.empty())std::fill(terrain_delta.begin(),terrain_delta.end(),0.);
        for(size_t k=0;k<count;++k){
            auto&w=wet_weight[k];std::fill(w.begin(),w.end(),0.);
            for(size_t j=1;j<w.size();++j){
                const double span=source[k].x[j]-source[k].x[j-1],a=eta[k]-bed[k][j-1],b=eta[k]-bed[k][j];
                if(a<=0 && b<=0)continue;
                if(a>=0 && b>=0){w[j-1]+=.5*span;w[j]+=.5*span;continue;}
                const double f=std::max(a,b)/std::fabs(a-b),end=.5*span*f*f,start=span*f-end;
                w[j-1]+=a>0?start:end;w[j]+=a>0?end:start;
            }
            available[k]=0;wet_width[k]=0;
            for(size_t j=0;j<w.size();++j){
                available[k]+=w[j]*(bed[k][j]-material.immobile_z[k][j])*length[k]*solid;
                wet_width[k]+=w[j];
            }
            if(!terrain_soil.empty()){
                available[k]=0;wet_support[k]=0;
                for(size_t j=0;j<w.size();++j)if(w[j]>0)owners(k,j,[&](int id,double owned){
                    const double area=owned*w[j]/dual_width[k][j];
                    wet_support[k]+=area;available[k]+=area*(terrain_soil[id]-material.terrain_immobile_soil[id])*solid;
                });
            }
        }
        const auto inlet=curves.front().at(eta.front());
        const double upstream_capacity=(inlet.area>0 && inlet.perimeter>0)?
            gravel_bedload_capacity(inlet.top,water_flux.front()/inlet.area,inlet.area/inlet.perimeter,
                                    material.grain_m,roughness,material.skin_fraction):0.;
        const double supplied=std::min(inlet_stock,(material.sediment_in_m3s+material.inlet_capacity_fraction*upstream_capacity)*dt);
        inlet_stock-=supplied;
        out.sediment_in_m3+=supplied;net[0]+=supplied;
        for(size_t f=1;f<=count;++f){
            const int donor=water_flux[f]>=0?int(f-1):int(f);
            if(donor>=int(count) || available[donor]<=0)continue;
            const auto g=curves[donor].at(eta[donor]);
            if(g.area<=0 || g.perimeter<=0)continue;
            const double rate=gravel_bedload_capacity(g.top,water_flux[f]/g.area,g.area/g.perimeter,
                                                      material.grain_m,roughness,material.skin_fraction);
            source_cell[f]=donor;edge_amount[f]=dt*rate;demand[donor]+=edge_amount[f];
        }
        for(size_t f=1;f<=count;++f){
            const int donor=source_cell[f];if(donor<0 || demand[donor]<=0)continue;
            const double amount=edge_amount[f]*std::min(1.,available[donor]/demand[donor]);
            const int receiver=donor==int(f-1)?int(f):int(f-1);
            net[donor]-=amount;
            if(receiver==int(count))out.sediment_out_m3+=amount;else net[receiver]+=amount;
        }
        for(size_t k=0;k<count;++k){
            if(net[k]==0)continue;
            // A dry receiving front leaves its arriving load at the low point.
            if(wet_width[k]==0){
                const size_t j=std::min_element(bed[k].begin(),bed[k].end())-bed[k].begin();
                wet_weight[k][j]=dual_width[k][j];wet_width[k]=dual_width[k][j];
                if(!terrain_soil.empty()){wet_support[k]=0;owners(k,j,[&](int,double a){wet_support[k]+=a;});}
            }
            if(!terrain_soil.empty()){
                if(net[k]>0 && wet_support[k]<=0)throw std::runtime_error("mobile reach: wet deposition outside the mapped terrain footprint");
                for(size_t j=0;j<bed[k].size();++j)if(wet_weight[k][j]>0)owners(k,j,[&](int id,double owned){
                    const double a=owned*wet_weight[k][j]/dual_width[k][j];
                    const double share=net[k]>0?a/wet_support[k]:a*(terrain_soil[id]-material.terrain_immobile_soil[id])*solid/available[k];
                    terrain_delta[id]+=net[k]*share;
                });
                continue;
            }
            for(size_t j=0;j<bed[k].size();++j){
                const double share=net[k]>0?wet_weight[k][j]/wet_width[k]:
                    wet_weight[k][j]*(bed[k][j]-material.immobile_z[k][j])*length[k]*solid/available[k];
                const double old=bed[k][j],delta=net[k]*share/(length[k]*dual_width[k][j]*solid);
                bed[k][j]=std::max(material.immobile_z[k][j],old+delta);
                out.max_single_update_m=std::max(out.max_single_update_m,std::fabs(bed[k][j]-old));
            }
        }
        if(!terrain_soil.empty()){
            if(!transverse.empty())move_transverse(curves,eta,water_flux,roughness,dt,out);
            for(size_t id=0;id<terrain_soil.size();++id){
                const double old=terrain_soil[id];
                terrain_soil[id]=std::max(material.terrain_immobile_soil[id],old+terrain_delta[id]/(solid*material.terrain_area[id]));
                out.max_single_update_m=std::max(out.max_single_update_m,std::fabs(terrain_soil[id]-old));
            }
            for(size_t k=0;k<count;++k)for(size_t j=0;j<bed[k].size();++j){
                double z=0;
                for(int i=0;i<3;++i){const int id=material.terrain_vertices[k][j][i];z+=material.terrain_barycentric[k][j][i]*(material.terrain_rock[id]+terrain_soil[id]);}
                bed[k][j]=z;
            }
        }
        return true;
    }
    double bed_change()const{
        double change=0;
        if(!terrain_soil.empty()){
            for(size_t id=0;id<terrain_soil.size();++id)
                change+=(terrain_soil[id]-material.terrain_soil[id])*material.terrain_area[id]*(1-material.porosity);
            return change;
        }
        for(size_t k=0;k<bed.size();++k)for(size_t j=0;j<bed[k].size();++j)
            change+=(bed[k][j]-source[k].bed[j])*dual_width[k][j]*length[k]*(1-material.porosity);
        return change;
    }
};
}

std::vector<double> channel_critical_depths(const std::vector<ShapeSection>&sections){
    std::vector<double> depth;depth.reserve(sections.size());
    for(const auto&s:sections){
        if(!(s.flow>=0) || !std::isfinite(s.flow))throw std::invalid_argument("channel critical depth: invalid flow");
        const Curve curve(s.x,s.bed);depth.push_back(curve.critical(s.flow)-curve.floor());
    }
    return depth;
}

ShapeFlow channel_shape_flow(const std::vector<ShapeSection>& s,double n,
    const std::vector<double>& initial,double seconds,double tolerance,double outlet_stage,const MobileShapeInput* mobile) {
    const size_t count=s.size();
    if(count<2 || initial.size()!=count || !(n>0 && seconds>0 && tolerance>0) || !std::isfinite(n+seconds+tolerance))
        throw std::invalid_argument("shape flow: invalid network/state");
    if(mobile && (mobile->immobile_z.size()!=count || mobile->grain_m<=0 || mobile->geometry_tolerance_m<=0 ||
       !(mobile->porosity>=0 && mobile->porosity<1 && mobile->skin_fraction>=0 && mobile->skin_fraction<=1 &&
         mobile->sediment_in_m3s>=0 && mobile->inlet_capacity_fraction>=0 && mobile->inlet_capacity_fraction<=1) ||
       (mobile->sediment_in_m3s>0 && mobile->inlet_capacity_fraction>0) ||
       !(mobile->inlet_stock_m3>=0 && mobile->inlet_recharge_m3s>=0 && std::isfinite(mobile->inlet_recharge_m3s)) ||
       (mobile->inlet_recharge_m3s>0 && !std::isfinite(mobile->inlet_stock_m3)) ||
       !std::isfinite(mobile->grain_m+mobile->geometry_tolerance_m+mobile->sediment_in_m3s) ||
       (!mobile->initial_flow.empty() && mobile->initial_flow.size()!=count) ||
       (!mobile->initial_area.empty() && mobile->initial_area.size()!=count)))
        throw std::invalid_argument("mobile reach: invalid material, inventory or restart state");
    std::vector<Curve> curve,face;std::vector<double> dx(count),A(count),Q(count),eta(count),lateral(count);
    double volume0=0,wave_time=0;
    for(size_t k=0;k<count;++k) {
        if(!(s[k].flow>=0 && (mobile ? initial[k]>=0 : initial[k]>0)) || !std::isfinite(s[k].station+s[k].flow+initial[k]) || (k && s[k].station<=s[k-1].station))
            throw std::invalid_argument("shape flow: invalid section sequence");
        curve.emplace_back(s[k].x,s[k].bed);
        if(mobile){
            if(mobile->immobile_z[k].size()!=s[k].bed.size())throw std::invalid_argument("mobile reach: missing solid support");
            for(size_t j=0;j<s[k].bed.size();++j)if(!(mobile->immobile_z[k][j]<=s[k].bed[j]) || !std::isfinite(mobile->immobile_z[k][j]))
                throw std::invalid_argument("mobile reach: immobile surface above bed");
        }
        dx[k]=k==0 ? .5*(s[1].station-s[0].station) : k+1==count ? .5*(s[k].station-s[k-1].station) : .5*(s[k+1].station-s[k-1].station);
        eta[k]=curve[k].floor()+initial[k];A[k]=curve[k].at(eta[k]).area;Q[k]=s[k].flow;
        if(mobile && !mobile->initial_area.empty()){
            A[k]=mobile->initial_area[k];if(!(A[k]>=0 && std::isfinite(A[k])))throw std::invalid_argument("mobile reach: invalid restart area");
            eta[k]=curve[k].stage(A[k]);
        }
        if(mobile && !mobile->initial_flow.empty()){
            Q[k]=mobile->initial_flow[k];if(!std::isfinite(Q[k]))throw std::invalid_argument("mobile reach: invalid restart discharge");
        }
        if(A[k]==0){
            if(mobile && !mobile->initial_flow.empty() && Q[k]!=0)throw std::invalid_argument("mobile reach: dry restart has nonzero momentum");
            Q[k]=0.;
        }
        volume0+=A[k]*dx[k];
        const double l=k ? .5*(s[k-1].flow+s[k].flow) : s[k].flow;
        const double r=k+1<count ? .5*(s[k].flow+s[k+1].flow) : s[k].flow;
        lateral[k]=(r-l)/dx[k];
        const double speed=A[k]>0 ? std::fabs(Q[k]/A[k])+std::sqrt(gravity*A[k]/curve[k].at(eta[k]).top) : 0.;
        wave_time+=dx[k]/std::max(.1,speed);
    }
    std::vector<ShapeSection> updated;
    if(mobile)updated=s;
    const auto&hydraulic_shape=mobile?updated:s;
    auto face_curve=[&](size_t k){
        if(k==0 || k==count){const auto&sec=hydraulic_shape[k==0?0:count-1];return Curve(sec.x,sec.bed);}
        const auto&l=hydraulic_shape[k-1];const auto&r=hydraulic_shape[k];
        if(r.x.size()!=l.x.size())throw std::invalid_argument("shape flow: section ordinate count differs");
        std::vector<double>x(r.x.size()),z(x.size());
        const double width=.5*(r.x.back()-r.x.front()+l.x.back()-l.x.front());
        for(size_t j=0;j<x.size();++j){x[j]=width*(double(j)/(x.size()-1)-.5);z[j]=std::max(l.bed[j],r.bed[j]);}
        return Curve(x,z);
    };
    for(size_t k=0;k<=count;++k)face.push_back(face_curve(k));
    const double tail=std::isnan(outlet_stage) ? curve.back().critical(s.back().flow) : outlet_stage;
    if(!std::isfinite(tail) || tail<curve.back().floor()) throw std::invalid_argument("shape flow: outlet below bed");
    struct Flux {double mass,momentum;};
    std::vector<Flux> flux(count+1);std::vector<double> nextA(count),nextQ(count),accepted_lateral(count);
    ShapeFlow out;out.status="time_budget_exceeded";double settled=0;
    std::unique_ptr<ReachGravel> gravel;
    std::vector<double> water_flux(count+1);
    if(mobile)gravel=std::make_unique<ReachGravel>(s,*mobile,dx);
    // A dry receiving reach cannot supply the upstream velocity. A supplied
    // source stage sets incoming momentum; otherwise its critical control is
    // used until the receiving bed first wets.
    const bool observed_inlet=mobile && std::isfinite(mobile->inlet_stage_z);
    const double entry_stage=observed_inlet ? mobile->inlet_stage_z : (mobile ? curve.front().critical(s.front().flow) : 0.);
    auto refresh_bed=[&](bool final){
        std::vector<uint8_t> edges(count+1);
        for(size_t k=0;k<count;++k){
            double difference=0;
            for(size_t j=0;j<updated[k].bed.size();++j)
                difference=std::max(difference,std::fabs(gravel->bed[k][j]-updated[k].bed[j]));
            if(difference==0 || (!final && difference<mobile->geometry_tolerance_m))continue;
            updated[k].bed=gravel->bed[k];curve[k]=Curve(updated[k].x,updated[k].bed);edges[k]=edges[k+1]=1;
        }
        for(size_t k=0;k<=count;++k)if(edges[k])face[k]=face_curve(k);
    };
    auto velocity=[&](size_t k) {return A[k]>1e-12 ? Q[k]/A[k] : 0;};
    auto hll=[&](size_t f,double el,double ul,double er,double ur) {
        const auto l=face[f].at(el),r=face[f].at(er);
        const double cl=l.area>0 ? std::sqrt(gravity*l.area/l.top) : 0;
        const double cr=r.area>0 ? std::sqrt(gravity*r.area/r.top) : 0;
        const double lo=std::min({0.0,ul-cl,ur-cr}),hi=std::max({0.0,ul+cl,ur+cr});
        if(lo==hi) return Flux{0,0};
        const double ql=ul*l.area,qr=ur*r.area;
        return Flux{(hi*ql-lo*qr+lo*hi*(r.area-l.area))/(hi-lo),
            (hi*(ql*ul+gravity*l.pressure)-lo*(qr*ur+gravity*r.pressure)+lo*hi*(qr-ql))/(hi-lo)};
    };
    while(out.elapsed_seconds<seconds && out.steps<2000000) {
        double dt=seconds-out.elapsed_seconds;
        for(size_t k=0;k<count;++k) {
            eta[k]=curve[k].stage(A[k]);const auto g=curve[k].at(eta[k]);
            const double wave=g.area>0 ? std::sqrt(gravity*g.area/g.top) : 0;
            dt=std::min(dt,.4*dx[k]/std::max(.01,std::fabs(velocity(k))+wave));
        }
        auto inlet=curve.front().at(eta.front());double entry_area=A.front();const auto outlet=curve.back().at(tail);
        if(mobile && (observed_inlet || A.front()<=1e-12) && s.front().flow>0){
            inlet=curve.front().at(entry_stage);
            if(inlet.area<=0)inlet=curve.front().at(curve.front().critical(s.front().flow));
            entry_area=inlet.area;
            if(entry_area>0 && inlet.top>0)dt=std::min(dt,.4*dx.front()/(s.front().flow/entry_area+std::sqrt(gravity*entry_area/inlet.top)));
        }
        flux.front()={s.front().flow,s.front().flow*s.front().flow/std::max(entry_area,1e-12)+gravity*inlet.pressure};
        for(size_t k=1;k<count;++k) flux[k]=hll(k,eta[k-1],velocity(k-1),eta[k],velocity(k));
        flux.back()=hll(count,eta.back(),velocity(count-1),tail,outlet.area>0?s.back().flow/outlet.area:0.);
        bool accepted=false;
        for(int retry=0;retry<30 && dt>1e-9;++retry) {
            accepted=true;
            for(size_t k=0;k<count;++k) {
                const double transported=A[k]-dt*(flux[k+1].mass-flux[k].mass)/dx[k];
                accepted_lateral[k]=lateral[k];
                if(transported>=0 && dt*lateral[k]<-transported){
                    accepted_lateral[k]=-transported/dt;nextA[k]=0.;
                }else nextA[k]=transported+dt*lateral[k];
                if(!(nextA[k]>=0) || !std::isfinite(nextA[k])) {accepted=false;break;}
                const double source=gravity*(face[k+1].at(eta[k]).pressure-face[k].at(eta[k]).pressure)/dx[k];
                double q=Q[k]-dt*(flux[k+1].momentum-flux[k].momentum)/dx[k]+dt*source;
                if(accepted_lateral[k]<0 && A[k]>1e-12) q+=dt*accepted_lateral[k]*velocity(k);
                if(nextA[k]>1e-12) {
                    const auto g=curve[k].at(curve[k].stage(nextA[k]));
                    const double friction=dt*gravity*n*n/(nextA[k]*std::pow(nextA[k]/g.perimeter,4.0/3));
                    nextQ[k]=2*q/(1+std::sqrt(1+4*friction*std::fabs(q)));
                } else nextQ[k]=0;
                if(!std::isfinite(nextQ[k])) {accepted=false;break;}
            }
            if(accepted) break;dt*=.5;
        }
        if(!accepted) {out.status="invalid_flow_step";break;}
        out.max_stage_rate=0;double error=0;
        for(size_t k=0;k<count;++k) {
            out.max_stage_rate=std::max(out.max_stage_rate,std::fabs(curve[k].stage(nextA[k])-eta[k])/dt);
            const double target=k+1<count ? .5*(s[k].flow+s[k+1].flow) : s.back().flow;
            error=std::max(error,std::fabs(flux[k+1].mass-target)/std::max(.1,target));
            out.lateral_m3+=dt*accepted_lateral[k]*dx[k];
            out.unavailable_lateral_withdrawal_m3+=dt*(accepted_lateral[k]-lateral[k])*dx[k];
        }
        out.inflow_m3+=dt*flux.front().mass;out.outflow_m3+=dt*flux.back().mass;
        out.elapsed_seconds+=dt;++out.steps;A.swap(nextA);Q.swap(nextQ);
        settled=out.max_stage_rate<tolerance && error<.002 ? settled+dt : 0;
        if(mobile){
            for(size_t k=0;k<=count;++k)water_flux[k]=flux[k].mass;
            if(gravel->advance(curve,eta,water_flux,n,dt,out))refresh_bed(false);
        }else if(out.elapsed_seconds>4*wave_time && settled>100) {out.status="steady";break;}
    }
    if(mobile){
        refresh_bed(true);
        if(out.elapsed_seconds>=seconds)out.status="interval_complete";
        out.bed_change_m3=gravel->bed_change();out.final_bed=std::move(gravel->bed);
        out.final_inlet_stock_m3=gravel->inlet_stock;
        out.final_terrain_soil=std::move(gravel->terrain_soil);out.owned_terrain_area_m2=gravel->owned_area;out.nominal_strip_area_m2=gravel->nominal_area;
        out.sediment_residual_m3=out.sediment_in_m3-out.sediment_out_m3-out.bed_change_m3;
    }
    double volume1=0;out.depth.resize(count);out.stage_z.resize(count);out.area_m2.resize(count);out.top_width_m.resize(count);
    for(size_t k=0;k<count;++k) {
        out.stage_z[k]=curve[k].stage(A[k]);out.depth[k]=out.stage_z[k]-curve[k].floor();
        out.area_m2[k]=A[k];out.top_width_m[k]=curve[k].at(out.stage_z[k]).top;volume1+=A[k]*dx[k];
    }
    out.discharge=std::move(Q);out.storage_change_m3=volume1-volume0;
    out.residual_m3=out.inflow_m3+out.lateral_m3-out.outflow_m3-out.storage_change_m3;
    return out;
}
}
