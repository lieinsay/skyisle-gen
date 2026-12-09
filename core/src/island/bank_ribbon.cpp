#include "skyisle/island/bank_curve.hpp"
#include "skyisle/island/bedrock_processes.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace skyisle::island {
namespace {
using Pair=std::array<double,2>;
constexpr int samples=32;
double slope(double a,double b){return a*b>0.?2.*a*b/(a+b):0.;}
double cubic(double a,double b,double da,double db,double f){
    const double t=1.-f;
    return t*t*(1.+2.*f)*a+f*f*(3.-2.*f)*b+f*t*t*da-f*f*t*db;
}
double smooth(double t){t=std::clamp(t,0.,1.);return t*t*(3.-2.*t);}
std::pair<int,double> station(const BankRibbon& r,double s){
    const double v=std::clamp((s-r.sections.front().s)/r.spacing,0.,double(r.sections.size()-1));
    const int i=std::min(int(v),int(r.sections.size())-2);return {i,v-i};
}
Pair frame(const BankRibbon& r,double x,double z){
    const double a=x-r.x,b=z-r.z;return {a*r.dx+b*r.dz,a*r.dz-b*r.dx};
}
struct Sample {double n,ground,rock;};
struct Segment {Sample a,b;};
Sample mix(Sample a,Sample b,double t){
    return {a.n+t*(b.n-a.n),a.ground+t*(b.ground-a.ground),a.rock+t*(b.rock-a.rock)};
}
std::vector<Segment> transect(const LocalMesh& m,const BankRibbon& r,double s,double range){
    std::vector<Segment> line;
    for(const auto& t:m.triangles){
        const int ids[]={t.a,t.b,t.c};std::array<Pair,3> uv;
        for(int j=0;j<3;++j)uv[j]=frame(r,m.nodes[ids[j]].x,m.nodes[ids[j]].z);
        if((uv[0][0]<s)==(uv[1][0]<s) && (uv[0][0]<s)==(uv[2][0]<s))continue;
        std::array<Sample,2> cuts;int hit=0;
        for(int j=0;j<3;++j){
            const int k=(j+1)%3;if((uv[j][0]<s)==(uv[k][0]<s))continue;
            const auto& a=m.nodes[ids[j]];const auto& b=m.nodes[ids[k]];
            cuts[hit++]=mix({uv[j][1],a.rock+a.soil,a.rock},{uv[k][1],b.rock+b.soil,b.rock},
                            (s-uv[j][0])/(uv[k][0]-uv[j][0]));
        }
        if(hit!=2)continue;
        if(cuts[0].n>cuts[1].n)std::swap(cuts[0],cuts[1]);
        if(cuts[1].n-cuts[0].n>1e-9 && cuts[0].n<=range && cuts[1].n>=-range)line.push_back({cuts[0],cuts[1]});
    }
    std::sort(line.begin(),line.end(),[](auto a,auto b){return a.a.n<b.a.n;});
    return line;
}
bool section(const LocalMesh& m,BankRibbon& r,double s,double search,double hint,double direction,BankRibbon::Section& result){
    const auto line=transect(m,r,s,search+r.width+std::abs(hint));
    double best=INFINITY,n=0;
    for(const auto& e:line){
        if(e.a.ground==e.b.ground || (direction!=0. && direction*(e.b.ground-e.a.ground)<=0.) ||
           (e.a.ground-r.datum)*(e.b.ground-r.datum)>0.)continue;
        const double at=e.a.n+(e.b.n-e.a.n)*(r.datum-e.a.ground)/(e.b.ground-e.a.ground);
        if(std::abs(at-hint)<=search && std::abs(at-hint)<best){best=std::abs(at-hint);n=at;}
    }
    if(!std::isfinite(best))return false;
    result.s=s;result.observed=n;
    for(int j=0;j<=samples;++j){
        const double pos=n+r.width*(2.*j/samples-1.);
        auto it=std::find_if(line.begin(),line.end(),[&](const auto& e){return pos>=e.a.n-1e-8 && pos<=e.b.n+1e-8;});
        if(it==line.end())return false;
        const auto p=mix(it->a,it->b,std::clamp((pos-it->a.n)/(it->b.n-it->a.n),0.,1.));
        result.ground.push_back(j==samples/2?r.datum:p.ground);result.rock.push_back(p.rock);
    }
    return true;
}
void finish(BankRibbon& r){
    const int last=int(r.sections.size())-1;
    for(int i=0;i<=last;++i){
        auto& p=r.sections[i];
        // The measured positions are control points. A uniform cubic spline
        // passes through this weighted position at an interior knot. Never
        // cross either of the measured ends of the local bank section.
        p.bank=(i==0 || i==last)?p.observed:std::clamp((r.sections[i-1].observed+4.*p.observed+r.sections[i+1].observed)/6.,
                                                        p.observed-r.width/2.,p.observed+r.width/2.);
    }
    for(int i=0;i<=last;++i){
        auto& p=r.sections[i];auto& a=r.sections[std::max(i-1,0)];auto& b=r.sections[std::min(i+1,last)];
        auto derivative=[&](double x,double y,double z){return i==0?z-y:i==last?y-x:slope(y-x,z-y);};
        p.tangent=derivative(a.bank,p.bank,b.bank);
        for(int j=0;j<=samples;++j){
            p.ground_tangent.push_back(derivative(a.ground[j],p.ground[j],b.ground[j]));
            p.rock_tangent.push_back(derivative(a.rock[j],p.rock[j],b.rock[j]));
        }
    }
    r.bounds={INFINITY,INFINITY,-INFINITY,-INFINITY};
    for(int j=0;j<last*16+1;++j)for(double u:{-r.width,r.width}){
        auto p=r.position(r.sections[0].s+j*r.spacing/16.,u);
        for(int k=0;k<2;++k){r.bounds[k]=std::min(r.bounds[k],p[k]-r.spacing);r.bounds[k+2]=std::max(r.bounds[k+2],p[k]+r.spacing);}
    }
}
}
double BankRibbon::bank(double s)const{
    const auto [i,f]=station(*this,s);const auto& a=sections[i];const auto& b=sections[i+1];
    return cubic(a.bank,b.bank,a.tangent,b.tangent,f);
}
Pair BankRibbon::position(double s,double offset)const{
    const double n=bank(s)+offset;return {x+s*dx+n*dz,z+s*dz-n*dx};
}
Pair BankSectionAxis::position(const std::vector<BankRibbon>& ribbons,double s)const{
    const auto& l=ribbons[left];const auto& r=ribbons[right];
    const double at=std::clamp((s-stations.front()[0])/l.spacing,0.,double(stations.size()-1));
    const int j=std::min(int(at),int(stations.size())-2);const auto& a=stations[j];const auto& b=stations[j+1];
    const double fraction=std::clamp(cubic(a[1],b[1],a[2],b[2],at-j),0.,1.);
    return l.position(s,fraction*(r.bank(s)-l.bank(s)));
}
Pair BankRibbon::profile(double s,double offset)const{
    const auto [i,f]=station(*this,s);const auto& a=sections[i];const auto& b=sections[i+1];
    const double across=std::clamp((offset/profile_width+1.)*.5*samples,0.,double(samples));const int j=std::min(int(across),samples-1);
    auto height=[&](bool rock){
        const auto& a0=rock?a.rock:a.ground;const auto& b0=rock?b.rock:b.ground;
        const auto& da=rock?a.rock_tangent:a.ground_tangent;const auto& db=rock?b.rock_tangent:b.ground_tangent;
        auto value=[&](int k){return cubic(a0[k],b0[k],da[k],db[k],f);};
        const double u=value(j),v=value(j+1),
            left=j==0?v-u:slope(u-value(j-1),v-u),right=j+1==samples?v-u:slope(v-u,value(j+2)-v);
        return cubic(u,v,left,right,across-j);
    };
    return {height(false),height(true)};
}
void register_bank_ribbons(const LocalMesh& m,BankCurvePlan& plan,const std::vector<std::array<double,12>>& specs){
    if(plan.source_geometry!=bank_source_identity(m) || !plan.ribbons.empty())
        throw std::invalid_argument("bank ribbon: expected an unmodified matching survey");
    for(const auto& v:specs){
        if(!std::all_of(v.begin(),v.end(),[](double x){return std::isfinite(x);}) || std::abs(std::hypot(v[2],v[3])-1.)>1e-7 ||
           v[4]<=0. || v[5]<=0. || v[6]<=0. || v[7]<=0. || (std::abs(v[9])!=1. && v[9]!=0.) || v[11]<0 || v[11]>4)
            throw std::invalid_argument("bank ribbon: invalid survey section");
        BankRibbon r;r.x=v[0];r.z=v[1];r.dx=v[2];r.dz=v[3];r.width=r.profile_width=v[6];r.datum=v[10];r.role=int(v[11]);
        const int half_steps=std::max(1,int(std::ceil(v[4]/v[5])));r.spacing=v[4]/half_steps;
        double direction=v[9];
        if(direction==0.){
            BankRibbon::Section middle;
            if(!section(m,r,0.,v[7],v[8],0.,middle))continue;
            direction=middle.ground[samples/2+1]>middle.ground[samples/2-1]?1.:-1.;
        }
        r.rise=direction;
        auto flush=[&](){
            if(r.sections.size()>=3){
                finish(r);r.max_holdout_m=0.;
                bool supported=true;
                for(size_t j=1;j<r.sections.size();++j){
                    const double s=.5*(r.sections[j-1].s+r.sections[j].s),guess=r.bank(s);
                    BankRibbon::Section withheld;
                    if(!section(m,r,s,v[7],guess,direction,withheld)){supported=false;break;}
                    r.max_holdout_m=std::max(r.max_holdout_m,std::abs(guess-withheld.observed));
                }
                // A withheld section must contain the same margin within the
                // measured profile. Preserve separate banks and dry islands.
                if(r.max_holdout_m>r.width) supported=false;
                for(auto& previous:plan.ribbons)if(supported){
                    double gap=INFINITY;
                    for(double s=r.sections.front().s;s<=r.sections.back().s;s+=r.spacing/8.){
                        const auto p=r.position(s,0.);const auto uv=frame(previous,p[0],p[1]);
                        if(uv[0]>=previous.sections.front().s && uv[0]<=previous.sections.back().s)
                            gap=std::min(gap,std::abs(uv[1]-previous.bank(uv[0])));
                    }
                    if(gap<r.width+previous.width){
                        if(std::abs(r.dx*previous.dx+r.dz*previous.dz)<.99 || gap<r.spacing/4.)supported=false;
                        else{r.width=std::min(r.width,.45*gap);previous.width=std::min(previous.width,.45*gap);}
                    }
                }
                if(supported)plan.ribbons.push_back(r);
            }
            r.sections.clear();r.width=r.profile_width;
        };
        BankRibbon::Section center;
        if(!section(m,r,0.,v[7],v[8],direction,center))continue;
        std::vector<BankRibbon::Section> left,right;
        for(int sign:{-1,1}){
            double hint=center.observed;auto& side=sign<0?left:right;
            for(int i=1;i<=half_steps;++i){
                BankRibbon::Section p;
                if(!section(m,r,sign*i*r.spacing,v[7],hint,direction,p) || std::abs(p.observed-hint)>r.width)break;
                hint=p.observed;side.push_back(std::move(p));
            }
        }
        if(left.empty() || right.empty())continue;
        std::reverse(left.begin(),left.end());r.sections=std::move(left);r.sections.push_back(std::move(center));
        for(auto& p:right)r.sections.push_back(std::move(p));
        flush();
    }
    plan.bends.erase(std::remove_if(plan.bends.begin(),plan.bends.end(),[&](const auto& b){
        for(const auto& r:plan.ribbons){
            const auto uv=frame(r,b.control.x,b.control.z);
            if(uv[0]+b.radius>=r.sections.front().s && uv[0]-b.radius<=r.sections.back().s &&
               std::abs(uv[1]-r.bank(uv[0]))<r.width+b.radius)return true;
        }
        return false;
    }),plan.bends.end());
    for(size_t li=0;li<plan.ribbons.size();++li)for(size_t ri=0;ri<plan.ribbons.size();++ri){
        const auto& l=plan.ribbons[li];const auto& r=plan.ribbons[ri];
        if(l.rise>=0 || r.rise<=0 || l.x!=r.x || l.z!=r.z || l.dx!=r.dx || l.dz!=r.dz || l.datum!=r.datum ||
           l.spacing!=r.spacing || l.sections.size()!=r.sections.size() || l.sections.front().s!=r.sections.front().s)continue;
        BankSectionAxis axis;axis.left=int(li);axis.right=int(ri);
        for(size_t i=0;i<l.sections.size();++i){
            const double lo=l.sections[i].observed,hi=r.sections[i].observed,s=l.sections[i].s;
            if(hi<=lo)break;
            const auto cuts=transect(m,l,s,std::max(std::abs(lo),std::abs(hi))+1.);
            double area=0.,moment=0.,wet_width=0.;
            for(const auto& e:cuts){
                const double a=std::max(lo,e.a.n),b=std::min(hi,e.b.n);if(b<=a)continue;
                const double length=e.b.n-e.a.n;
                const double da=l.datum-mix(e.a,e.b,(a-e.a.n)/length).ground,db=l.datum-mix(e.a,e.b,(b-e.a.n)/length).ground;
                if(std::min(da,db)<-1e-7)continue;
                wet_width+=b-a;area+=(b-a)*.5*(da+db);
                moment+=(b-a)*((2*a+b)*da+(a+2*b)*db)/6.;
            }
            if(area<=0. || wet_width<(hi-lo)-1e-5)break;
            axis.stations.push_back({s,std::clamp((moment/area-lo)/(hi-lo),0.,1.),0.});
        }
        if(axis.stations.size()!=l.sections.size())continue;
        for(size_t i=0;i<axis.stations.size();++i){
            auto& a=axis.stations;const double v=a[i][1];
            a[i][2]=i==0?a[1][1]-v:i+1==a.size()?v-a[i-1][1]:slope(v-a[i-1][1],a[i+1][1]-v);
        }
        plan.section_axes.push_back(std::move(axis));
    }
}

void realize_bank_ribbons(const LocalMesh& original,const BankCurvePlan& plan,BankBedChange& result){
    auto& mesh=result.mesh;
    std::vector<uint8_t> fixed(mesh.nodes.size());
    for(int k:plan.fixed_nodes)fixed.at(k)=1;
    for(size_t i=0;i<original.nodes.size();++i)fixed[i]|=original.nodes[i].boundary;
    std::vector<int> parent(mesh.nodes.size(),-1);
    for(size_t t=0;t<mesh.triangles.size();++t){
        const auto& f=mesh.triangles[t];for(int k:{f.a,f.b,f.c})if(parent[k]<0)parent[k]=result.parent_face[t];
    }
    struct Delta {int vertex,lith;double rock,soil,rock_down,rock_up,soil_down,soil_up;};
    struct Budget {double net=0.,down=0.,up=0.,gain=1.;};
    std::vector<int> used(mesh.nodes.size(),-1);
    for(size_t id=0;id<plan.ribbons.size();++id){
        const auto& r=plan.ribbons[id];BankRibbonBudget out;
        std::vector<Delta> changes;std::array<Budget,LI_COUNT> rocks;Budget loose;
        for(size_t i=0;i<mesh.nodes.size();++i){
            auto& v=mesh.nodes[i];if(v.x<r.bounds[0]||v.z<r.bounds[1]||v.x>r.bounds[2]||v.z>r.bounds[3])continue;
            const auto q=frame(r,v.x,v.z);const double s=q[0];
            if(s<=r.sections.front().s || s>=r.sections.back().s)continue;
            const double u=q[1]-r.bank(s),width=std::abs(u)/r.width;
            if(width>=1.)continue;
            if(fixed[i] || used[i]>=0){++out.pinned;continue;}
            const double end=smooth(std::min(s-r.sections.front().s,r.sections.back().s-s)/r.spacing);
            const double core=1.-smooth(std::max(0.,(width-.45)/.55)),gain=end*core;
            if(!(gain>0.))continue;
            const auto fit=r.profile(s,u);
            const auto& t=original.triangles[parent[i]];
            const int lith=lith_at(v.rock,v.top,v.floor,mesh.strat);double lower=v.rock,upper=v.rock,peak_soil=v.soil;
            auto envelope=[&](int k){
                const auto& p=original.nodes[k];peak_soil=std::max(peak_soil,p.soil);
                if(lith_at(p.rock,p.top,p.floor,mesh.strat)==lith){lower=std::min(lower,p.rock);upper=std::max(upper,p.rock);}
            };
            for(int k:{t.a,t.b,t.c}){
                envelope(k);
                for(int j=original.offsets[k];j<original.offsets[k+1];++j)envelope(original.adjacent[j]);
            }
            lower=std::max(lower,next_rock_boundary(v.rock,v.top,v.floor,mesh.strat));
            // No reallocation into a different bed, including a second band
            // of the same material on the other side of a marl layer.
            if(next_rock_boundary(upper,v.top,v.floor,mesh.strat)>v.rock+1e-8 ||
                    lith_at(upper,v.top,v.floor,mesh.strat)!=lith){
                double lo=v.rock,hi=upper;
                for(int k=0;k<40;++k){
                    const double mid=.5*(lo+hi);
                    if(lith_at(mid,v.top,v.floor,mesh.strat)==lith && next_rock_boundary(mid,v.top,v.floor,mesh.strat)<=v.rock+1e-8)lo=mid;
                    else hi=mid;
                }
                upper=lo;
            }
            if(lith==LI_PUMICE)lower=upper=v.rock;
            lower=std::min(lower,v.rock);
            const double dr=gain*(std::clamp(fit[1],lower,upper)-v.rock);
            const double ds=gain*(std::clamp(fit[0]-fit[1],0.,peak_soil)-v.soil);
            // The central water margin is prescribed by the curves. The
            // two side slopes close the finite local material balance.
            const double shoulder=end*4.*core*(1.-core);
            Delta d{int(i),lith,dr,ds,shoulder*std::max(0.,std::min(v.rock,v.rock+dr)-lower),
                shoulder*std::max(0.,upper-std::max(v.rock,v.rock+dr)),shoulder*std::max(0.,std::min(v.soil,v.soil+ds)),
                shoulder*std::max(0.,peak_soil-std::max(v.soil,v.soil+ds))};
            // The donor shoulder must not be excavated below the bank's
            // reference stage merely to balance a different section. On
            // the wet side, deposition cannot create a new dry ridge. Rock
            // and soil draw against the same vertical allowance.
            auto restrict_total=[](double& a,double& b,double room){
                if(a+b>room && a+b>0.){const double scale=room/(a+b);a*=scale;b*=scale;}
            };
            const double ground=v.rock+v.soil;
            if(fit[0]>=r.datum)restrict_total(d.rock_down,d.soil_down,
                std::max(0.,ground+std::min(0.,dr)+std::min(0.,ds)-r.datum));
            if(fit[0]<=r.datum)restrict_total(d.rock_up,d.soil_up,
                std::max(0.,r.datum-ground-std::max(0.,dr)-std::max(0.,ds)));
            changes.push_back(d);used[i]=int(id);
            auto& rock=rocks[lith];rock.net+=dr*v.area;rock.down+=d.rock_down*v.area;rock.up+=d.rock_up*v.area;
            loose.net+=ds*v.area;loose.down+=d.soil_down*v.area;loose.up+=d.soil_up*v.area;
        }
        auto limit=[](Budget& b){
            if(b.net>0.)b.gain=std::min(1.,b.down/b.net);
            else if(b.net<0.)b.gain=std::min(1.,b.up/-b.net);
        };
        for(auto& b:rocks){limit(b);if(std::abs(b.net)>1e-8)out.rock_gain=std::min(out.rock_gain,b.gain);}
        limit(loose);out.soil_gain=loose.gain;
        auto balanced=[](const Budget& b,double delta,double down,double up){
            if(b.net>0. && b.down>0.)delta-=b.net/b.down*down;
            if(b.net<0. && b.up>0.)delta-=b.net/b.up*up;
            return delta*b.gain;
        };
        for(const auto& d:changes){
            auto& v=mesh.nodes[d.vertex];const double oldr=v.rock,olds=v.soil;
            v.rock+=balanced(rocks[d.lith],d.rock,d.rock_down,d.rock_up);
            v.soil=std::max(0.,v.soil+balanced(loose,d.soil,d.soil_down,d.soil_up));
            const double dr=v.rock-oldr,ds=v.soil-olds;
            (dr>=0?out.rock_fill:out.rock_cut)+=std::abs(dr)*v.area;
            (ds>=0?out.soil_fill:out.soil_cut)+=std::abs(ds)*v.area;
            out.max_rock_change=std::max(out.max_rock_change,std::abs(dr));out.max_soil_change=std::max(out.max_soil_change,std::abs(ds));
        }
        const double rock_error=std::abs(out.rock_fill-out.rock_cut),soil_error=std::abs(out.soil_fill-out.soil_cut);
        if(rock_error>1e-6+1e-10*out.rock_cut || soil_error>1e-6+1e-10*out.soil_cut)
            throw std::runtime_error("bank ribbon: material balance failed");
        result.cut_m3+=out.soil_cut;result.fill_m3+=out.soil_fill;
        result.max_rock_change_m=std::max(result.max_rock_change_m,out.max_rock_change);
        result.rock_residual_m3=std::max(result.rock_residual_m3,rock_error);
        result.max_patch_residual_m3=std::max(result.max_patch_residual_m3,soil_error);
        result.ribbon_budgets.push_back(out);
    }
}
} // namespace skyisle::island
