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

std::vector<uint8_t> watershed_survey_levels(const Group& source,int refinement,const Config& config,const Group* drainage) {
    if (!config.has_list("watershed.survey_windows_m")) return {};
    const auto& windows=config.list("watershed.survey_windows_m");
    if (windows.empty() || windows.size()%4 || refinement<1 || refinement>64 || (refinement&(refinement-1)))
        throw std::invalid_argument("invalid watershed survey windows or refinement");
    for (size_t i=0;i<windows.size();i+=4)
        if (!(windows[i]<windows[i+2] && windows[i+1]<windows[i+3]) ||
                !std::isfinite(windows[i]+windows[i+1]+windows[i+2]+windows[i+3]))
            throw std::invalid_argument("watershed survey needs finite west, north, east, south bounds");
    const double spacing=source.res_km*1000.;
    std::vector<uint8_t> levels(size_t(source.H-1)*(source.W-1),1);
    const bool regional=drainage && config.get("watershed.direct_formation",0)>=2;
    for (int r=0;r+1<source.H;++r) for (int c=0;c+1<source.W;++c) {
        auto& current=levels[size_t(r)*(source.W-1)+c];
        if (regional) {
            // The two independent early-rock surveys cover the island. Sample
            // their first finer scale also on native channels and lake margins.
            for (int k : {r*source.W+c,r*source.W+c+1,(r+1)*source.W+c,(r+1)*source.W+c+1}) {
                if ((drainage->river.size() && drainage->river.v[k]) ||
                        (drainage->lake.size() && drainage->lake.v[k])) current=uint8_t(std::min(2,refinement));
            }
        }
        const double x=source.x0*1000.+(c+1)*spacing, z=-source.y0*1000.+(r+1)*spacing;
        for (size_t i=0;i<windows.size();i+=4) {
            const double distance=std::max({windows[i]-x,x-windows[i+2],windows[i+1]-z,z-windows[i+3],0.});
            int level=refinement;
            for (double padding=.5*spacing;level>1 && distance>padding;padding+=spacing) level/=2;
            current=std::max(current,uint8_t(level));
        }
    }
    return levels;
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
    const bool surveyed=config.has_list("watershed.survey_windows_m");
    const bool regional=surveyed && config.get("watershed.direct_formation",0)>=2;
    const double background_request=config.get("watershed.background_detail_refinement",refinement);
    if((config.has("watershed.background_detail_refinement") || config.has_list("watershed.focus_detail_windows_m")) &&
            (!(background_request>=early.refinement && background_request<=refinement) ||
            std::floor(background_request)!=background_request ||
            (int(background_request)&(int(background_request)-1))))
        throw std::invalid_argument("watershed detail: invalid background subdivision");
    const int background=int(background_request);
    std::vector<uint8_t> channels;
    if (regional) channels=pilot_valley_stations(mesh,config);
    for (const auto& face : mesh.triangles) {
        const size_t cell = index(mesh.cells[face.cell].source_cell);
        const bool outside=surveyed && subdivisions[cell] < early.refinement*early.refinement;
        if (outside && !regional) continue;
        for (int node : {face.a, face.b, face.c}) {
            if ((regional ? channels[node]!=0 : annual[node]>=minimum_runoff) || final_pools[node] || early_pools[node] ||
                    (surveyed && !outside && std::fabs(registered_rock[node])>relief_tolerance)) {
                const int base=int(std::lround(std::sqrt(subdivisions[cell])));
                levels[cell] = uint8_t(outside ? std::min({background,2*base,4}) : background);
                break;
            }
        }
    }
    if(config.has_list("watershed.focus_detail_windows_m")) {
        const auto& windows=config.list("watershed.focus_detail_windows_m");
        if(windows.empty() || windows.size()%4)throw std::invalid_argument("watershed detail: incomplete local survey rectangle");
        for(size_t i=0;i<windows.size();i+=4)
            if(!(windows[i]<windows[i+2] && windows[i+1]<windows[i+3]) ||
                    !std::isfinite(windows[i]+windows[i+1]+windows[i+2]+windows[i+3]))
                throw std::invalid_argument("watershed detail: invalid local survey rectangle");
        std::vector<double> x(count),z(count);
        for(const auto& cell:mesh.cells) {
            const size_t quad=index(cell.source_cell);
            x[quad]+=cell.x;z[quad]+=cell.z;
        }
        const double half=.5*mesh.source_res;
        for(size_t k=0;k<count;++k)if(subdivisions[k]) {
            const double cx=x[k]/subdivisions[k],cz=z[k]/subdivisions[k];
            for(size_t i=0;i<windows.size();i+=4) {
                if(cx+half>windows[i] && cx-half<windows[i+2] && cz+half>windows[i+1] && cz-half<windows[i+3]){
                    levels[k]=uint8_t(refinement);break;
                }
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
