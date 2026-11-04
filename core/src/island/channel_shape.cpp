#include "skyisle/island/channel_shape.hpp"
#include "skyisle/island/groundwater.hpp"
#include <algorithm>
#include <cmath>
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

ShapeFlow channel_shape_flow(const std::vector<ShapeSection>& s,double n,
    const std::vector<double>& initial,double seconds,double tolerance,double outlet_stage) {
    const size_t count=s.size();
    if(count<2 || initial.size()!=count || !(n>0 && seconds>0 && tolerance>0) || !std::isfinite(n+seconds+tolerance))
        throw std::invalid_argument("shape flow: invalid network/state");
    std::vector<Curve> curve,face;std::vector<double> dx(count),A(count),Q(count),eta(count),lateral(count);
    double volume0=0,wave_time=0;
    for(size_t k=0;k<count;++k) {
        if(!(s[k].flow>=0 && initial[k]>0) || !std::isfinite(s[k].station+s[k].flow+initial[k]) || (k && s[k].station<=s[k-1].station))
            throw std::invalid_argument("shape flow: invalid section sequence");
        curve.emplace_back(s[k].x,s[k].bed);
        dx[k]=k==0 ? .5*(s[1].station-s[0].station) : k+1==count ? .5*(s[k].station-s[k-1].station) : .5*(s[k+1].station-s[k-1].station);
        eta[k]=curve[k].floor()+initial[k];A[k]=curve[k].at(eta[k]).area;Q[k]=s[k].flow;volume0+=A[k]*dx[k];
        const double l=k ? .5*(s[k-1].flow+s[k].flow) : s[k].flow;
        const double r=k+1<count ? .5*(s[k].flow+s[k+1].flow) : s[k].flow;
        lateral[k]=(r-l)/dx[k];
        const double wave=std::sqrt(gravity*A[k]/curve[k].at(eta[k]).top);
        wave_time+=dx[k]/std::max(.1,std::fabs(Q[k]/A[k])+wave);
    }
    face.emplace_back(s.front().x,s.front().bed);
    for(size_t k=1;k<count;++k) {
        if(s[k].x.size()!=s[k-1].x.size()) throw std::invalid_argument("shape flow: section ordinate count differs");
        std::vector<double> x(s[k].x.size()),z(x.size());
        const double width=.5*(s[k].x.back()-s[k].x.front()+s[k-1].x.back()-s[k-1].x.front());
        for(size_t j=0;j<x.size();++j) {x[j]=width*(double(j)/(x.size()-1)-.5);z[j]=std::max(s[k-1].bed[j],s[k].bed[j]);}
        face.emplace_back(x,z);
    }
    face.emplace_back(s.back().x,s.back().bed);
    const double tail=std::isnan(outlet_stage) ? curve.back().critical(s.back().flow) : outlet_stage;
    if(!std::isfinite(tail) || tail<curve.back().floor()) throw std::invalid_argument("shape flow: outlet below bed");
    struct Flux {double mass,momentum;};
    std::vector<Flux> flux(count+1);std::vector<double> nextA(count),nextQ(count);
    ShapeFlow out;out.status="time_budget_exceeded";double settled=0;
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
        const auto inlet=curve.front().at(eta.front()),outlet=curve.back().at(tail);
        flux.front()={s.front().flow,s.front().flow*s.front().flow/std::max(A.front(),1e-12)+gravity*inlet.pressure};
        for(size_t k=1;k<count;++k) flux[k]=hll(k,eta[k-1],velocity(k-1),eta[k],velocity(k));
        flux.back()=hll(count,eta.back(),velocity(count-1),tail,s.back().flow/std::max(outlet.area,1e-12));
        bool accepted=false;
        for(int retry=0;retry<30 && dt>1e-9;++retry) {
            accepted=true;
            for(size_t k=0;k<count;++k) {
                nextA[k]=A[k]-dt*(flux[k+1].mass-flux[k].mass)/dx[k]+dt*lateral[k];
                if(!(nextA[k]>=0) || !std::isfinite(nextA[k])) {accepted=false;break;}
                const double source=gravity*(face[k+1].at(eta[k]).pressure-face[k].at(eta[k]).pressure)/dx[k];
                double q=Q[k]-dt*(flux[k+1].momentum-flux[k].momentum)/dx[k]+dt*source;
                if(lateral[k]<0 && A[k]>1e-12) q+=dt*lateral[k]*velocity(k);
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
            out.lateral_m3+=dt*lateral[k]*dx[k];
        }
        out.inflow_m3+=dt*flux.front().mass;out.outflow_m3+=dt*flux.back().mass;
        out.elapsed_seconds+=dt;++out.steps;A.swap(nextA);Q.swap(nextQ);
        settled=out.max_stage_rate<tolerance && error<.002 ? settled+dt : 0;
        if(out.elapsed_seconds>4*wave_time && settled>100) {out.status="steady";break;}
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
