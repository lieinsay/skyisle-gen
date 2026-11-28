#include "skyisle/island/watershed_formation.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "skyisle/island/local_passages.hpp"

namespace skyisle::island {
namespace {

std::vector<double> ground_elevation(const LocalMesh& mesh) {
    std::vector<double> ground(mesh.nodes.size());
    for (size_t i = 0; i < ground.size(); ++i) ground[i] = mesh.nodes[i].rock + mesh.nodes[i].soil;
    return ground;
}

std::vector<uint8_t> pool_support(const LocalMesh& mesh, const std::vector<double>& ground, double relief_tolerance) {
    const auto sill = local_escape_levels(mesh, ground);
    const double minimum_pool = 4. * mesh.source_res * mesh.source_res;

    // 洼地面积由真实三角面在各自溢流高程处裁切。
    std::vector<int> pool(ground.size(), -1);
    std::vector<double> pool_area(ground.size());
    std::vector<int> pending;
    for (size_t root = 0; root < ground.size(); ++root) {
        if (pool[root] >= 0 || sill[root] - ground[root] <= relief_tolerance) continue;
        pool[root] = int(root);
        pending.push_back(int(root));
        while (!pending.empty()) {
            const int node = pending.back();
            pending.pop_back();
            for (int edge = mesh.offsets[node]; edge < mesh.offsets[node + 1]; ++edge) {
                const int other = mesh.adjacent[edge];
                if (pool[other] >= 0 || sill[other] != sill[root] || sill[other] - ground[other] <= relief_tolerance) continue;
                pool[other] = int(root);
                pending.push_back(other);
            }
        }
    }
    for (const auto& face : mesh.triangles) {
        const int vertices[] = {face.a, face.b, face.c};
        const std::array<double,3> heights{ground[face.a], ground[face.b], ground[face.c]};
        for (int j = 0; j < 3; ++j) {
            const int node = vertices[j];
            if (pool[node] >= 0) pool_area[pool[node]] += local_wet_vertex_areas(face, heights, sill[node])[j];
        }
    }
    std::vector<uint8_t> supported(pool.size());
    for (size_t i = 0; i < pool.size(); ++i) supported[i] = pool[i] >= 0 && pool_area[pool[i]] >= minimum_pool;
    return supported;
}
}

std::vector<uint8_t> watershed_detail_levels(const LocalMesh& early, const std::vector<double>& registered_rock,
        const WatershedBed& bed, int rows, int cols, int refinement) {
    const auto& mesh = bed.terrain;
    const auto& config = bed.forming_config;
    if (early.nodes.size() != mesh.nodes.size() || registered_rock.size() != early.nodes.size() ||
            early.island != mesh.island || mesh.hydraulic || early.hydraulic) {
        throw std::invalid_argument("watershed detail needs the aligned early and pilot meshes");
    }
    const double relief_tolerance = config.get("surface.lake_tol_m");
    auto early_ground = ground_elevation(early);
    for (size_t i = 0; i < early_ground.size(); ++i) early_ground[i] += registered_rock[i];
    // 岩面登记在已褶皱的调查坐标上。演化从褶皱生长前开始，与 local_evolve 的初态相同。
    if (config.has_list("local.fold_displacement_m")) {
        const auto& shift = config.list("local.fold_displacement_m");
        if (shift.size() != early_ground.size()) throw std::invalid_argument("watershed detail needs the pilot fold displacement");
        for (size_t i = 0; i < early_ground.size(); ++i) early_ground[i] -= shift[i];
    }
    const auto final_ground = ground_elevation(mesh);
    const auto final_pools = pool_support(mesh, final_ground, relief_tolerance);
    const auto early_pools = pool_support(early, early_ground, relief_tolerance);
    const double minimum_runoff = config.get("hydro.river_min_q_m3s") * config.get("local.seconds_per_year");
    std::vector<double> annual;
    if (config.has("local.passage_side_m")) {
        annual = local_route_passages(mesh, config).surface_m3yr;
    } else {
        const bool use_facets = config.get("local.facet_flow", 0) != 0;
        annual = (use_facets ? local_facet_routes(mesh, final_ground) : local_routes(mesh, final_ground)).water;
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
            if (annual[node] >= minimum_runoff || final_pools[node] || early_pools[node]) {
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
