#include "skyisle/island/local_watershed.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace skyisle::island {
LocalRoute local_facet_routes(const LocalMesh& mesh, const std::vector<double>& ground) {
    auto route = local_routes(mesh, ground);
    const size_t count = mesh.nodes.size();
    route.secondary.assign(count, -1);
    route.secondary_fraction.assign(count, 0.);
    std::vector<double> steepest(count);
    for (size_t k = 0; k < count; ++k) {
        const int next = route.receiver[k];
        if (next >= 0) steepest[k] = (route.filled[k] - route.filled[next]) / route.length[k];
    }

    for (const auto& triangle : mesh.triangles) {
        const int vertices[] = {triangle.a, triangle.b, triangle.c};
        for (int corner = 0; corner < 3; ++corner) {
            const int k = vertices[corner], b = vertices[(corner + 1) % 3], c = vertices[(corner + 2) % 3];
            const auto& from = mesh.nodes[k];
            if (from.boundary || route.filled[k] <= route.filled[b] || route.filled[k] <= route.filled[c]) continue;
            const double bx = mesh.nodes[b].x - from.x, bz = mesh.nodes[b].z - from.z;
            const double cx = mesh.nodes[c].x - from.x, cz = mesh.nodes[c].z - from.z;
            const double hb = route.filled[b] - route.filled[k], hc = route.filled[c] - route.filled[k];
            const double determinant = bx * cz - bz * cx;
            const double downhill_x = (hc * bz - hb * cz) / determinant;
            const double downhill_z = (hb * cx - hc * bx) / determinant;
            const double u = (downhill_x * cz - downhill_z * cx) / determinant;
            const double v = (bx * downhill_z - bz * downhill_x) / determinant;
            if (u <= 0 || v <= 0) continue;
            const double slope = std::hypot(downhill_x, downhill_z);
            if (slope <= steepest[k] * (1. + 1e-12)) continue;

            // The steepest ray exits the opposite edge between b and c.
            // Linear shares reconstruct both components of its direction on
            // irregular triangles as well as on a 45 degree raster facet.
            const double wb = u / (u + v), wc = v / (u + v);
            if (std::min(wb, wc) <= 1e-12) continue;
            steepest[k] = slope;
            route.receiver[k] = wb >= wc ? b : c;
            route.secondary[k] = wb >= wc ? c : b;
            route.secondary_fraction[k] = std::min(wb, wc);
            route.length[k] = std::hypot(wb * bx + wc * cx, wb * bz + wc * cz);
        }
    }
    for (size_t k = 0; k < count; ++k) route.water[k] = mesh.nodes[k].area * mesh.nodes[k].runoff_mm * .001;
    for (auto it = route.order.rbegin(); it != route.order.rend(); ++it) route.deliver(*it, route.water[*it], route.water);
    return route;
}

int route_flooded_conveyance(const LocalMesh& mesh,const std::vector<double>& bed,const std::vector<double>& spill,
                             const std::vector<uint8_t>& wet,LocalRoute& route) {
    const size_t n=mesh.nodes.size();
    if (n!=bed.size() || n!=spill.size() || n!=wet.size() || n!=route.order.size())
        throw std::invalid_argument("flooded conveyance: inconsistent terrain or route");
    route.flooded_offsets.clear();
    route.flooded_outlets.clear();
    const double infinity=std::numeric_limits<double>::infinity();
    std::vector<double> distance(n,infinity),conveyance(n);
    // The escape survey identifies the actual outlet. Measure distance in
    // metres on its draining graph; the tiny artificial fill slope used to
    // order a flat is never used as a water-surface gradient or a velocity.
    for (int k:route.order) {
        if (!wet[k]) continue;
        const double h=spill[k]-bed[k];
        if (!(h>0)) throw std::invalid_argument("flooded conveyance: dry station in pool");
        conveyance[k]=std::pow(h,5./3.);
        bool leaves=route.receiver[k]<0;
        route.receivers(k,[&](int j,double){if (!wet[j] || spill[j]!=spill[k]) leaves=true;});
        if (leaves) { distance[k]=0.;continue; }
        for (int pos=mesh.offsets[k];pos<mesh.offsets[k+1];++pos) {
            const int j=mesh.adjacent[pos];
            if (wet[j] && spill[j]==spill[k] && route.filled[j]<route.filled[k])
                distance[k]=std::min(distance[k],distance[j]+mesh.edges[mesh.edge_index[pos]].length);
        }
    }
    route.flooded_offsets.resize(n+1);
    int divided=0;
    for (size_t k=0;k<n;++k) {
        const int begin=int(route.flooded_outlets.size());
        route.flooded_offsets[k]=begin;
        if (!wet[k] || !std::isfinite(distance[k]) || distance[k]<=0.) continue;
        double total=0.;
        for (int pos=mesh.offsets[k];pos<mesh.offsets[k+1];++pos) {
            const int j=mesh.adjacent[pos];
            if (!wet[j] || spill[j]!=spill[k] || route.filled[j]>=route.filled[k] || distance[j]>=distance[k]) continue;
            const auto& e=mesh.edges[mesh.edge_index[pos]];
            const double projected=e.width*std::min(1.,(distance[k]-distance[j])/e.length);
            // Parallel strips at a common energy grade share discharge in
            // proportion to width * depth^(5/3). A shallow neck limits the
            // two serial halves of one opening. Common roughness cancels.
            const double weight=projected*2.*conveyance[k]*conveyance[j]/(conveyance[k]+conveyance[j]);
            if (weight>0.) {route.flooded_outlets.push_back({j,weight});total+=weight;}
        }
        if (int(route.flooded_outlets.size())==begin) continue;
        if (int(route.flooded_outlets.size())>begin+1) ++divided;
        double remaining=1.;
        for (size_t i=begin;i+1<route.flooded_outlets.size();++i) {
            auto& fraction=route.flooded_outlets[i].fraction;
            fraction=std::min(remaining,fraction/total);
            remaining-=fraction;
        }
        route.flooded_outlets.back().fraction=remaining;
    }
    route.flooded_offsets[n]=int(route.flooded_outlets.size());
    for (size_t k=0;k<n;++k) route.water[k]=mesh.nodes[k].area*mesh.nodes[k].runoff_mm*.001;
    for (auto it=route.order.rbegin();it!=route.order.rend();++it) route.deliver(*it,route.water[*it],route.water);
    return divided;
}
}
