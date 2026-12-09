#include "bind_util.hpp"
#include "skyisle/island/bank_curve.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <nanobind/stl/array.h>
#include <nanobind/stl/vector.h>

using namespace skyisle::island;
void bind_bank_curve(nb::module_& module){
    module.def("bank_hydraulic_cells",[](const LocalMesh& mesh){return bank_hydraulic_cells(mesh);},nb::call_guard<nb::gil_scoped_release>());
    module.def("bank_rock_profiles",[](const LocalMesh& mesh,nb::handle waterfront,nb::handle protected_sites){
        const auto wet=anyvec<uint8_t>(waterfront),fixed=anyvec<uint8_t>(protected_sites);
        if(wet.size()!=mesh.nodes.size() || fixed.size()!=wet.size())throw std::invalid_argument("bank rock: survey size mismatch");
        std::vector<BankCurvePlan::RockProfile> profiles;
        {nb::gil_scoped_release release;profiles=surveyed_rock_edges(mesh,wet,fixed);}
        std::vector<double> rows;
        for(const auto& p:profiles)rows.insert(rows.end(),{double(p.a),double(p.b),p.midpoint_delta,p.withheld_error,p.linear_error});
        return to_np(std::move(rows),{profiles.size(),5});
    });
    // Web raster coordinates are supplied by the registered camera. Binary
    // samples retain their original triangle and perspective-correct weights.
    module.def("bank_survey_raster",[](ArrD2 projected,ArrI2 tri,ArrD2 signed_depth,int width,int height){
        if(projected.shape(1)!=4 || tri.shape(1)!=3 || signed_depth.shape(1)!=3 ||
           (signed_depth.shape(0)!=0 && signed_depth.shape(0)!=tri.shape(0)) ||
           width<1 || height<1 || width>4096 || height>4096)throw std::invalid_argument("invalid bank raster");
        const size_t count=size_t(width)*height;
        std::vector<int> ids(count,-1);std::vector<double> rank(count,-std::numeric_limits<double>::infinity());
        std::vector<float> weights(2*count);
        {
            nb::gil_scoped_release release;
            for(size_t i=0;i<tri.shape(0);++i){
                const int a=tri(i,0),b=tri(i,1),c=tri(i,2);
                if(std::min({a,b,c})<0 || size_t(std::max({a,b,c}))>=projected.shape(0))
                    throw std::invalid_argument("bank raster triangle outside point data");
                const double x=projected(a,0),y=projected(a,1),dx=projected(b,0)-x,dy=projected(b,1)-y,
                    ex=projected(c,0)-x,ey=projected(c,1)-y,det=dx*ey-dy*ex;
                if(!std::isfinite(x+y+dx+dy+ex+ey) || std::abs(det)<1.e-14 ||
                   std::min({projected(a,2),projected(b,2),projected(c,2)})<=0.)continue;
                const int left=int(std::clamp(std::floor(std::min({x,x+dx,x+ex})),0.,double(width))),
                          right=int(std::clamp(std::ceil(std::max({x,x+dx,x+ex})),0.,double(width)));
                const int top=int(std::clamp(std::floor(std::min({y,y+dy,y+ey})),0.,double(height))),
                          bottom=int(std::clamp(std::ceil(std::max({y,y+dy,y+ey})),0.,double(height)));
                for(int row=top;row<bottom;++row)for(int col=left;col<right;++col){
                    const double sx=col+.5-x,sy=row+.5-y,u=(sx*ey-sy*ex)/det,v=(dx*sy-dy*sx)/det,t=1.-u-v;
                    if(std::min({t,u,v})< -1e-10)continue;
                    const double ta=t*projected(a,2),tb=u*projected(b,2),tc=v*projected(c,2),sum=ta+tb+tc;
                    const double z=t*projected(a,3)+u*projected(b,3)+v*projected(c,3);
                    const size_t p=size_t(row)*width+col;
                    if(z<rank[p] || (signed_depth.shape(0) && ta*signed_depth(i,0)+tb*signed_depth(i,1)+tc*signed_depth(i,2)<=0.))continue;
                    ids[p]=int(i);rank[p]=z;weights[2*p]=float(tb/sum);weights[2*p+1]=float(tc/sum);
                }
            }
        }
        return nb::make_tuple(to_np(std::move(ids),{size_t(height),size_t(width)}),
            to_np(std::move(weights),{size_t(height),size_t(width),2}),to_np(std::move(rank),{size_t(height),size_t(width)}));
    });
    nb::class_<BankCurvePlan>(module,"BankCurvePlan")
        .def("hydraulic_mesh",[](const BankCurvePlan& plan,const LocalMesh& mesh,int resolution,const std::vector<int>& portals){
            nb::gil_scoped_release release;return bank_hydraulic_cells(mesh,&plan,resolution,portals);
        })
        .def("register_ribbons",[](BankCurvePlan& p,const LocalMesh& m,const std::vector<std::array<double,12>>& specs){
            nb::gil_scoped_release release;register_bank_ribbons(m,p,specs);
        })
        .def_prop_ro("ribbons",[](const BankCurvePlan& p){
            nb::list rows;
            for(const auto& r:p.ribbons){
                nb::dict data;data["frame"]=std::array<double,4>{r.x,r.z,r.dx,r.dz};data["datum"]=r.datum;
                data["width"]=r.width;data["profile_width"]=r.profile_width;data["spacing"]=r.spacing;
                data["holdout_max_m"]=r.max_holdout_m;data["kind"]=r.role;
                data["rise"]=r.rise;std::vector<double> profiles;
                for(const auto& s:r.sections)for(size_t j=0;j<s.rock.size();++j)
                    profiles.insert(profiles.end(),{s.ground[j],s.rock[j],s.ground_tangent[j],s.rock_tangent[j]});
                data["profiles"]=to_np(std::move(profiles),{r.sections.size(),r.sections.front().rock.size(),4});
                std::vector<double> knots;for(const auto& s:r.sections)knots.insert(knots.end(),{s.s,s.observed,s.bank,s.tangent});
                data["stations"]=to_np(std::move(knots),{r.sections.size(),4});rows.append(data);
            }
            return rows;
        })
        .def_prop_ro("section_axes",[](const BankCurvePlan& p){
            nb::list rows;for(const auto& a:p.section_axes){
                nb::dict item;item["left"]=a.left;item["right"]=a.right;item["stations"]=a.stations;rows.append(item);
            }return rows;
        })
        .def_prop_ro("guides",[](const BankCurvePlan& p){
            nb::list paths;
            for(const auto& g:p.paths){
                nb::dict item;item["kind"]=int(g.role);item["closed"]=g.closed;
                std::vector<double> vertices;vertices.reserve(g.points.size()*6);
                for(const auto& v:g.points)vertices.insert(vertices.end(),{v.x,v.z,v.height,v.cover,v.slope,double(v.fixed)});
                item["vertices"]=to_np(std::move(vertices),{g.points.size(),6});paths.append(item);
            }
            return paths;
        })
        .def_prop_ro("controls",[](const BankCurvePlan& p){
            std::vector<double> rows;
            for(const auto& b:p.bends)rows.insert(rows.end(),{double(b.path),double(b.knot),b.a.x,b.a.z,b.control.x,b.control.z,
                b.b.x,b.b.z,b.radius,b.sag});
            return to_np(std::move(rows),{p.bends.size(),10});
        },nb::rv_policy::reference)
        .def_prop_ro("hard_knots",[](const BankCurvePlan& p){return p.hard_knots;})
        .def_prop_ro("rock_profiles",[](const BankCurvePlan& plan){
            std::vector<double> rows;
            for(const auto& p:plan.rock_profiles)rows.insert(rows.end(),{double(p.a),double(p.b),p.midpoint_delta,p.withheld_error,p.linear_error});
            return to_np(std::move(rows),{plan.rock_profiles.size(),5});
        },nb::rv_policy::reference)
        .def("realize",[](const BankCurvePlan& plan,const LocalMesh& base,int subdivisions){
            BankBedChange changed;
            {nb::gil_scoped_release release;changed=realize_bank_curves(base,plan,subdivisions);}
            nb::dict out;out["cut_m3"]=changed.cut_m3;out["fill_m3"]=changed.fill_m3;
            out["max_patch_residual_m3"]=changed.max_patch_residual_m3;out["max_change_m"]=changed.max_change_m;
            out["active_bends"]=changed.active_bends;out["refined_faces"]=changed.refined_faces;
            out["constrained_spans"]=changed.constrained_spans;
            out["rock_faces"]=changed.rock_faces;out["max_rock_change_m"]=changed.max_rock_change_m;
            out["rock_residual_m3"]=changed.rock_residual_m3;
            nb::list budgets;for(const auto& b:changed.ribbon_budgets){
                nb::dict item;item["rock_cut_m3"]=b.rock_cut;item["rock_fill_m3"]=b.rock_fill;
                item["soil_cut_m3"]=b.soil_cut;item["soil_fill_m3"]=b.soil_fill;
                item["max_rock_change_m"]=b.max_rock_change;item["max_soil_change_m"]=b.max_soil_change;
                item["rock_gain"]=b.rock_gain;item["soil_gain"]=b.soil_gain;item["pinned_nodes"]=b.pinned;budgets.append(item);
            }
            out["ribbon_budgets"]=budgets;
            const size_t nbends=changed.transferred_by_bend.size();
            out["transferred"]=to_np(std::move(changed.transferred_by_bend),{nbends});
            const size_t count=changed.parent_face.size();
            out["parents"]=to_np(std::move(changed.parent_face),{count});out["mesh"]=nb::cast(std::move(changed.mesh));
            return out;
        });
    module.def("bank_curve_plan",[](const LocalMesh& mesh,ArrD2 depth,nb::handle kind,nb::handle body,ArrD1 areas,
                    ArrI2 channels,const std::vector<std::array<double,4>>& windows,double tolerance,
                    const std::vector<int>& anchors){
        if(depth.shape(1)!=3 || channels.shape(1)!=2)throw std::invalid_argument("bank curves: invalid array dimensions");
        std::vector<std::array<int,2>> edges;edges.reserve(channels.shape(0));
        for(size_t i=0;i<channels.shape(0);++i)edges.push_back({channels(i,0),channels(i,1)});
        auto kinds=anyvec<int>(kind),bodies=anyvec<int>(body);
        std::vector<double> d(depth.data(),depth.data()+depth.size()),a(areas.data(),areas.data()+areas.size());
        nb::gil_scoped_release release;
        return bank_curve_plan(mesh,d,kinds,bodies,a,edges,windows,tolerance,anchors);
    },nb::arg("mesh"),nb::arg("depth"),nb::arg("kind"),nb::arg("body"),nb::arg("lake_areas"),
       nb::arg("channels"),nb::arg("windows"),nb::arg("tolerance"),nb::arg("anchors")=std::vector<int>{});
}
