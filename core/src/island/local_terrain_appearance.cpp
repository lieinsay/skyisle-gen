#include "skyisle/island/local_watershed.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace skyisle::island {
std::vector<std::array<float,5>> local_terrain_appearance(const LocalMesh& mesh,
        const std::vector<double>& fluvial_thickness,double cover_scale) {
    if(fluvial_thickness.size()!=mesh.nodes.size() || !(cover_scale>0 && std::isfinite(cover_scale)))
        throw std::invalid_argument("terrain appearance: missing sediment or invalid exposure scale");
    using Vec=std::array<double,3>;
    std::vector<Vec> sums(mesh.nodes.size());
    auto edge=[](const LocalNode& from,const LocalNode& to)->Vec {
        return {to.x-from.x,(to.rock+to.soil)-(from.rock+from.soil),to.z-from.z};
    };
    for(const auto& tri:mesh.triangles) {
        const int id[]={tri.a,tri.b,tri.c};
        const Vec a=edge(mesh.nodes[id[0]],mesh.nodes[id[1]]),b=edge(mesh.nodes[id[0]],mesh.nodes[id[2]]);
        Vec normal{a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
        const double length=std::hypot(normal[0],normal[1],normal[2]);
        if(!(length>0))continue;
        const double sign=normal[1]<0?-1.:1.;
        for(double& component:normal)component*=sign/length;
        for(int j=0;j<3;++j) {
            const Vec u=edge(mesh.nodes[id[j]],mesh.nodes[id[(j+1)%3]]);
            const Vec v=edge(mesh.nodes[id[j]],mesh.nodes[id[(j+2)%3]]);
            // Corner angles add on coplanar subdivisions. A large coarse face
            // and its finer neighbour therefore agree at a shared terrain node.
            const double angle=std::atan2(length,u[0]*v[0]+u[1]*v[1]+u[2]*v[2]);
            for(size_t axis=0;axis<3;++axis)sums[id[j]][axis]+=angle*normal[axis];
        }
    }
    std::vector<std::array<float,5>> result(mesh.nodes.size());
    for(size_t k=0;k<result.size();++k) {
        const double soil=mesh.nodes[k].soil,deposited=fluvial_thickness[k];
        if(!(soil>=0 && deposited>=0 && deposited<=soil+1e-7 && std::isfinite(soil+deposited)))
            throw std::invalid_argument("terrain appearance: fluvial cover exceeds loose stock");
        const auto& n=sums[k];const double length=std::hypot(n[0],n[1],n[2]);
        const double rock=std::exp(-soil/cover_scale);
        const double fluvial=soil>0?(1.-rock)*std::min(1.,deposited/soil):0.;
        result[k]={float(length?n[0]/length:0.),float(length?n[1]/length:1.),float(length?n[2]/length:0.),
                   float(rock),float(fluvial)};
    }
    return result;
}
}
