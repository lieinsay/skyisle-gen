#include "skyisle/island/watershed_geometry.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace skyisle::island {
namespace {
double cross(double ax,double az,double bx,double bz) {return ax*bz-az*bx;}
bool weights(const WaterBedFace& f,double x,double z,std::array<double,3>& w) {
    const auto&a=f.v[0];const auto&b=f.v[1];const auto&c=f.v[2];
    const double D=cross(b.x-a.x,b.z-a.z,c.x-a.x,c.z-a.z);
    if(std::fabs(D)<1e-10) return false;
    w[1]=cross(x-a.x,z-a.z,c.x-a.x,c.z-a.z)/D;
    w[2]=cross(b.x-a.x,b.z-a.z,x-a.x,z-a.z)/D;w[0]=1-w[1]-w[2];
    return *std::min_element(w.begin(),w.end())>=-1e-8;
}
WaterBedVertex mix(const WaterBedVertex&a,const WaterBedVertex&b,double t) {
    return {a.x+(b.x-a.x)*t,a.z+(b.z-a.z)*t,a.bed+(b.bed-a.bed)*t,a.stage+(b.stage-a.stage)*t};
}
int64_t key(int x,int z) {return int64_t((uint64_t(uint32_t(x))<<32)|uint32_t(z));}
}
std::vector<WaterBedFace> watershed_strip_faces(const GridD& h,const Grid<int16_t>& ids,
    double x0,double z0,double res,const std::vector<SourceShape>& s,
    const std::vector<std::array<int32_t,2>>& edges,const std::vector<double>& stages) {
    if(stages.size()!=s.size() || !(res>0)) throw std::invalid_argument("watershed loft: invalid stages/grid");
    std::vector<WaterBedFace> out;
    for(auto e:edges) {
        if(e[0]<0 || e[1]<0 || size_t(e[0])>=s.size() || size_t(e[1])>=s.size()) throw std::invalid_argument("watershed loft: invalid edge");
        const auto&a=s[e[0]];const auto&b=s[e[1]];
        if(a.x.size()!=b.x.size()) throw std::invalid_argument("watershed loft: ordinate counts differ");
        const int island=ids.v[a.cell];
        auto vertex=[&](const SourceShape&p,int k,double stage) {return WaterBedVertex{p.center_x+p.normal_x*p.x[k],p.center_z+p.normal_z*p.x[k],p.bed[k]-p.background[k],stage};};
        for(size_t j=0;j+1<a.x.size();++j) {
            const WaterBedVertex v[4]={vertex(a,int(j),stages[e[0]]),vertex(a,int(j+1),stages[e[0]]),vertex(b,int(j),stages[e[1]]),vertex(b,int(j+1),stages[e[1]])};
            for(const auto tri:{std::array<int,3>{0,1,3},std::array<int,3>{0,3,2}}) {
                std::vector<WaterBedVertex> raw={v[tri[0]],v[tri[1]],v[tri[2]]};
                double minx=1e100,maxx=-1e100,minz=1e100,maxz=-1e100;
                for(const auto&p:raw) {minx=std::min(minx,p.x);maxx=std::max(maxx,p.x);minz=std::min(minz,p.z);maxz=std::max(maxz,p.z);}
                for(int r=std::max(0,int(std::floor((minz-z0)/res)));r<=std::min(h.H-2,int(std::floor((maxz-z0)/res)));++r)
                for(int c=std::max(0,int(std::floor((minx-x0)/res)));c<=std::min(h.W-2,int(std::floor((maxx-x0)/res)));++c) {
                    const int k[4]={r*h.W+c,r*h.W+c+1,(r+1)*h.W+c,(r+1)*h.W+c+1};
                    bool valid=true;for(int q:k) valid&=ids.v[q]==island;if(!valid)continue;
                    double z[4];for(int n=0;n<4;++n)z[n]=double(float(h.v[k[n]]));
                    const bool ad=std::max(z[0],z[3])<=std::max(z[1],z[2]);
                    const int fs[4][3]={{0,1,3},{0,3,2},{0,1,2},{1,3,2}};
                    for(int f=ad?0:2;f<(ad?2:4);++f) {
                        WaterBedFace base;base.island=island;
                        for(int n=0;n<3;++n) {const int q=fs[f][n];base.v[n]={x0+(c+q%2)*res,z0+(r+q/2)*res,z[q],0};}
                        auto poly=raw;
                        for(int n=0;n<3 && !poly.empty();++n) {
                            const auto&u=base.v[n];const auto&t=base.v[(n+1)%3];std::vector<WaterBedVertex> next;
                            auto side=[&](const WaterBedVertex&p){return cross(t.x-u.x,t.z-u.z,p.x-u.x,p.z-u.z);};
                            for(size_t m=0;m<poly.size();++m) {
                                const auto&p=poly[m];const auto&q=poly[(m+1)%poly.size()];const double sp=side(p),sq=side(q);
                                if(sp>=-1e-9)next.push_back(p);
                                if((sp>0 && sq<0)||(sp<0 && sq>0))next.push_back(mix(p,q,sp/(sp-sq)));
                            }
                            poly=std::move(next);
                        }
                        for(auto&p:poly) {std::array<double,3>w;weights(base,p.x,p.z,w);for(int n=0;n<3;++n)p.bed+=w[n]*base.v[n].bed;}
                        for(size_t n=1;n+1<poly.size();++n) {
                            WaterBedFace face{{poly[0],poly[n],poly[n+1]},island,1};
                            if(std::fabs(cross(face.v[1].x-face.v[0].x,face.v[1].z-face.v[0].z,face.v[2].x-face.v[0].x,face.v[2].z-face.v[0].z))>1e-8)out.push_back(face);
                        }
                    }
                }
            }
        }
    }
    return out;
}
namespace {
template<class Distance,class Emit>
void clip_triangle(const WaterBedFace& f,Distance distance,Emit emit) {
    std::array<WaterBedVertex,4> polygon;size_t count=0;
    for(int k=0;k<3;++k) {
        const auto& a=f.v[k];const auto& b=f.v[(k+1)%3];
        const double da=distance(a),db=distance(b);
        if(da>0)polygon[count++]=a;
        if((da>0)!=(db>0))polygon[count++]=mix(a,b,da/(da-db));
    }
    for(size_t j=1;j+1<count;++j) {
        WaterBedFace part=f;
        part.v={polygon[0],polygon[j],polygon[j+1]};
        emit(part);
    }
}
}
void append_wet_faces(const WaterBedFace& f,double minimum_depth,std::vector<WaterBedFace>& out) {
    clip_triangle(f,[&](const WaterBedVertex& v){return v.stage-v.bed-minimum_depth;},
        [&](const WaterBedFace& part){out.push_back(part);});
}
void append_water_kind(const WaterBedFace& f,double minimum_depth,bool lake,std::vector<WaterBedFace>& out) {
    if (!std::isfinite(f.retained_spill)) {
        if ((f.kind==2)==lake) append_wet_faces(f,minimum_depth,out);
        return;
    }
    clip_triangle(f,[&](const WaterBedVertex& v){return lake ? f.retained_spill-v.bed : v.bed-f.retained_spill;},
        [&](WaterBedFace part){
            part.kind=lake ? 2 : 1;
            part.retained_spill=-std::numeric_limits<double>::infinity();
            append_wet_faces(part,minimum_depth,out);
        });
}
std::vector<WaterBedFace> wet_faces(const std::vector<WaterBedFace>& faces) {
    std::vector<WaterBedFace> out;
    for(const auto& f:faces)append_wet_faces(f,0.,out);
    return out;
}
std::vector<WaterBedFace> protect_lake_geometry(const std::vector<WaterBedFace>& faces) {
    std::vector<const WaterBedFace*> lakes;for(const auto&f:faces)if(f.kind==2)lakes.push_back(&f);
    std::vector<WaterBedFace> out;
    for(const auto&f:faces) {
        if(f.kind==2) {out.push_back(f);continue;}
        std::vector<std::vector<WaterBedVertex>> pieces{{f.v.begin(),f.v.end()}};
        double xmin=1e100,xmax=-1e100,zmin=1e100,zmax=-1e100;
        for(const auto&v:f.v) {xmin=std::min(xmin,v.x);xmax=std::max(xmax,v.x);zmin=std::min(zmin,v.z);zmax=std::max(zmax,v.z);}
        for(const auto* lake:lakes) {
            if(lake->island!=f.island)continue;
            double a=1e100,b=-1e100,c=1e100,d=-1e100;
            for(const auto&v:lake->v) {a=std::min(a,v.x);b=std::max(b,v.x);c=std::min(c,v.z);d=std::max(d,v.z);}
            if(b<=xmin || a>=xmax || d<=zmin || c>=zmax)continue;
            const auto&v0=lake->v[0];const auto&v1=lake->v[1];const auto&v2=lake->v[2];
            const double sign=cross(v1.x-v0.x,v1.z-v0.z,v2.x-v0.x,v2.z-v0.z)>=0 ? 1:-1;
            std::vector<std::vector<WaterBedVertex>> next;
            for(auto poly:pieces) {
                for(int e=0;e<3 && !poly.empty();++e) {
                    const auto&u=lake->v[e];const auto&v=lake->v[(e+1)%3];std::vector<WaterBedVertex> inside,outside;
                    auto side=[&](const WaterBedVertex&p){return sign*cross(v.x-u.x,v.z-u.z,p.x-u.x,p.z-u.z);};
                    for(size_t j=0;j<poly.size();++j) {
                        const auto&p=poly[j];const auto&q=poly[(j+1)%poly.size()];const double sp=side(p),sq=side(q);
                        if(sp>=0)inside.push_back(p);if(sp<=0)outside.push_back(p);
                        if((sp<0 && sq>0)||(sp>0 && sq<0)) {const auto r=mix(p,q,sp/(sp-sq));inside.push_back(r);outside.push_back(r);}
                    }
                    if(outside.size()>=3)next.push_back(std::move(outside));poly=std::move(inside);
                }
            }
            pieces=std::move(next);
        }
        for(const auto&poly:pieces)for(size_t j=1;j+1<poly.size();++j) {
            const auto&a=poly[0];const auto&b=poly[j];const auto&c=poly[j+1];
            if(std::fabs(cross(b.x-a.x,b.z-a.z,c.x-a.x,c.z-a.z))>1e-8){out.push_back(f);out.back().v={a,b,c};}
        }
    }
    return out;
}
void WatershedGeometry::index() {
    terrain_vertices.clear();terrain_indices.clear();
    buckets.clear();double sum_area=0;
    for(const auto&f:faces)sum_area+=std::fabs(cross(f.v[1].x-f.v[0].x,f.v[1].z-f.v[0].z,f.v[2].x-f.v[0].x,f.v[2].z-f.v[0].z))*.5;
    // Dense corridor lofts need small buckets; a conforming island-wide mesh
    // has much larger faces and must not allocate millions of empty fine bins.
    const double average=faces.empty()?res*res:sum_area/faces.size();
    bucket_m=std::max(1.0,res*std::clamp(2*std::sqrt(average/(res*res)),.1,1.0));
    for(size_t n=0;n<faces.size();++n) {
        const auto&f=faces[n];double a=1e100,b=-1e100,c=1e100,d=-1e100;
        for(const auto&p:f.v) {a=std::min(a,p.x);b=std::max(b,p.x);c=std::min(c,p.z);d=std::max(d,p.z);}
        const auto&v0=f.v[0];const auto&v1=f.v[1];const auto&v2=f.v[2];
        const double sign=cross(v1.x-v0.x,v1.z-v0.z,v2.x-v0.x,v2.z-v0.z)>=0?1:-1;
        for(int i=int(std::floor(c/bucket_m));i<=int(std::floor(d/bucket_m));++i)
        for(int j=int(std::floor(a/bucket_m));j<=int(std::floor(b/bucket_m));++j) {
            const double x=j*bucket_m,z=i*bucket_m;bool intersects=true;
            for(int e=0;e<3;++e) {
                const auto&u=f.v[e];const auto&v=f.v[(e+1)%3];
                const double A=-sign*(v.z-u.z),B=sign*(v.x-u.x);
                const double high=A*(x+(A>=0?bucket_m:0)-u.x)+B*(z+(B>=0?bucket_m:0)-u.z);
                if(high<-1e-8) {intersects=false;break;}
            }
            if(intersects)buckets[key(j,i)].push_back(n);
        }
    }
}
std::vector<size_t> WatershedGeometry::query_faces(double xmin,double zmin,double xmax,double zmax) const {
    std::vector<size_t>out;if(xmin>xmax || zmin>zmax)return out;
    for(int r=int(std::floor(zmin/bucket_m));r<=int(std::floor(zmax/bucket_m));++r)
    for(int c=int(std::floor(xmin/bucket_m));c<=int(std::floor(xmax/bucket_m));++c){const auto it=buckets.find(key(c,r));if(it!=buckets.end())out.insert(out.end(),it->second.begin(),it->second.end());}
    std::sort(out.begin(),out.end());out.erase(std::unique(out.begin(),out.end()),out.end());return out;
}
bool WatershedGeometry::set_terrain_appearance(std::vector<std::array<float,5>> vertices,std::vector<std::array<uint32_t,3>> indices,double cover_scale) {
    if(indices.size()!=faces.size() || vertices.empty() || !std::isfinite(cover_scale) || cover_scale<0)return false;
    for(const auto& v:vertices) {
        const double length=std::hypot(double(v[0]),double(v[1]),double(v[2]));
        if(!std::isfinite(length) || std::fabs(length-1.)>1e-5 || v[1]<0 ||
           !std::isfinite(v[3]) || !std::isfinite(v[4]) || v[3]<0 || v[4]<0)return false;
        if(cover_scale>0 ? v[4]>v[3] : double(v[3])+v[4]>1.+1e-6)return false;
    }
    for(const auto& ix:indices)for(uint32_t k:ix)if(k>=vertices.size())return false;
    terrain_vertices=std::move(vertices);terrain_indices=std::move(indices);cover_scale_m=cover_scale;return true;
}
double WatershedGeometry::ground(double x,double z,int island,std::array<float,5>* appearance) const {
    if(appearance)*appearance={0,0,0,-1,0};
    const double r=std::clamp((z-z0)/res,0.0,double(background.H-1)),c=std::clamp((x-x0)/res,0.0,double(background.W-1));
    double y=sample_source_grid(background,islands,r,c,island,true,true);
    bool found=false;size_t best=0;std::array<double,3> selected{};
    const auto it=buckets.find(key(int(std::floor(x/bucket_m)),int(std::floor(z/bucket_m))));
    if(it!=buckets.end())for(size_t n:it->second) {
        const auto&f=faces[n];if(f.island!=island)continue;std::array<double,3>w;
        if(!weights(f,x,z,w))continue;double value=0;for(int k=0;k<3;++k)value+=w[k]*f.v[k].bed;
        if(!found || value<y){y=value;best=n;selected=w;}found=true;
    }
    if(appearance && found && best<terrain_indices.size()) {
        appearance->fill(0.);
        for(size_t j=0;j<3;++j) {
            const auto& v=terrain_vertices[terrain_indices[best][j]];
            for(size_t k=0;k<5;++k)(*appearance)[k]+=float(selected[j]*v[k]);
        }
        auto& v=*appearance;const double length=std::hypot(double(v[0]),double(v[1]),double(v[2]));
        if(length>0)for(size_t k=0;k<3;++k)v[k]=float(v[k]/length);
        if(cover_scale_m>0) {
            const double soil=std::max(0.,double(v[3]));
            const double covered=-std::expm1(-soil/cover_scale_m);
            v[3]=float(1.-covered);
            v[4]=float(soil>0 ? covered*v[4]/soil : 0.);
        }
        v[3]=std::clamp(v[3],0.f,1.f);v[4]=std::clamp(v[4],0.f,1.f-v[3]);
    }
    return y;
}
double WatershedGeometry::stage(double x,double z,int island,int* surface_kind,const WaterBedFace** selected) const {
    if(surface_kind) *surface_kind=0;
    if(selected)*selected=nullptr;
    double y=-1e100;const auto it=buckets.find(key(int(std::floor(x/bucket_m)),int(std::floor(z/bucket_m))));
    if(it!=buckets.end())for(size_t n:it->second) {
        const auto&f=faces[n];if(f.island!=island)continue;std::array<double,3>w;
        if(weights(f,x,z,w)) {
            double value=0;
            for(int k=0;k<3;++k)value+=w[k]*f.v[k].stage;
            if(value>y) {
                y=value;
                if(surface_kind) {
                    *surface_kind=f.kind;
                    if(std::isfinite(f.retained_spill)) {
                        double bed=0;
                        for(int k=0;k<3;++k)bed+=w[k]*f.v[k].bed;
                        if(bed<f.retained_spill)*surface_kind=2;
                    }
                }
                if(selected)*selected=&f;
            }
        }
    }
    return y;
}
}
