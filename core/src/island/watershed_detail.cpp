#include "skyisle/island/watershed_formation.hpp"

#include <algorithm>
#include <cmath>

#include "skyisle/island/local_passages.hpp"

namespace skyisle::island {

std::vector<uint8_t> watershed_detail_levels(const WatershedBed& bed, int rows, int cols, int refinement) {
    const auto& mesh = bed.terrain;
    const auto& config = bed.forming_config;
    std::vector<double> ground(mesh.nodes.size());
    for (size_t i = 0; i < ground.size(); ++i) ground[i] = mesh.nodes[i].rock + mesh.nodes[i].soil;
    const auto route = config.get("local.facet_flow", 0) != 0 ? local_facet_routes(mesh, ground) : local_routes(mesh, ground);
    const auto sill = local_escape_levels(mesh, ground);
    const double relief_tolerance = config.get("surface.lake_tol_m");
    const double minimum_pool = 4. * mesh.source_res * mesh.source_res;
    const double minimum_runoff = config.get("hydro.river_min_q_m3s") * config.get("local.seconds_per_year");
    const bool mapped = config.has("local.passage_side_m");
    const auto passages = mapped ? local_route_passages(mesh, config) : LocalPassageRouting{};
    const auto& annual = mapped ? passages.surface_m3yr : route.water;

    // 按原生流量门槛布置河道细网，洼地面积由三角面在各自溢流高程处裁切。
    std::vector<int> pool(ground.size(), -1);
    std::vector<double> pool_area(ground.size());
    for (int node : route.order) {
        if (sill[node] - ground[node] <= relief_tolerance) continue;
        const int next = route.receiver[node];
        pool[node] = next >= 0 && pool[next] >= 0 && sill[node] == sill[next] ? pool[next] : node;
    }
    for (const auto& face : mesh.triangles) {
        const int vertices[] = {face.a, face.b, face.c};
        const std::array<double,3> heights{ground[face.a], ground[face.b], ground[face.c]};
        for (int j = 0; j < 3; ++j) {
            const int node = vertices[j];
            if (pool[node] >= 0) pool_area[pool[node]] += local_wet_vertex_areas(face, heights, sill[node])[j];
        }
    }

    const int stride = cols - 1;
    const size_t count = static_cast<size_t>(rows - 1) * stride;
    const auto index = [cols, stride](int cell) { return static_cast<size_t>(cell / cols) * stride + cell % cols; };
    std::vector<int> subdivisions(count);
    std::vector<uint8_t> levels(count, 1);
    for (const auto& cell : mesh.cells) ++subdivisions[index(cell.source_cell)];
    for (size_t quad = 0; quad < count; ++quad) {
        if (subdivisions[quad]) levels[quad] = uint8_t(std::lround(std::sqrt(subdivisions[quad])));
    }
    for (const auto& face : mesh.triangles) {
        for (int node : {face.a, face.b, face.c}) {
            if (annual[node] >= minimum_runoff || (pool[node] >= 0 && pool_area[pool[node]] >= minimum_pool)) {
                const size_t cell = index(mesh.cells[face.cell].source_cell);
                levels[cell] = uint8_t(refinement);
                break;
            }
        }
    }
    for (int level = refinement; level > 2; level /= 2) {
        for (int row = 0; row + 1 < rows; ++row) {
            for (int col = 0; col + 1 < cols; ++col) {
                const auto cell = index(row * cols + col);
                if (levels[cell] != level) continue;
                for (int y = std::max(0, row - 1); y <= std::min(rows - 2, row + 1); ++y) {
                    for (int x = std::max(0, col - 1); x <= std::min(cols - 2, col + 1); ++x) {
                        const auto neighbor = index(y * cols + x);
                        if (subdivisions[neighbor]) levels[neighbor] = std::max(levels[neighbor], uint8_t(level / 2));
                    }
                }
            }
        }
    }
    return levels;
}

}
