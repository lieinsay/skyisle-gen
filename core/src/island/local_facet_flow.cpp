#include "skyisle/island/local_watershed.hpp"
#include <algorithm>
#include <cmath>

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
}
