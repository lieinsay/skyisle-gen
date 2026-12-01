#pragma once
#include "skyisle/island/local_watershed.hpp"
#include <algorithm>
#include <cmath>

namespace skyisle::island {

struct LakeBedDeposit {
    std::vector<double> thickness;
    std::vector<double> net_bulk_m3;
};

// Linear bed elements share the accommodation under a flooded stream tube.
// The same area weights gather its available volume and place its trapped
// load back on the bed. Existing rock and sediment never enter this transfer.
class SubmergedDeposition {
    struct Link { int a, b; double area; };
    const LocalMesh& mesh;
    std::vector<Link> links;
    std::vector<double> column, mean_column;

public:
    SubmergedDeposition(const LocalMesh& m, const std::vector<uint8_t>& wet,
            const std::vector<double>& level, const std::vector<double>& ground)
        : mesh(m), column(wet.size()) {
        for (size_t k=0; k<wet.size(); ++k) {
            if (wet[k]) column[k]=std::max(0.,level[k]-ground[k]);
        }
        mean_column=column;
        for (const auto& t : m.triangles) {
            const int nodes[]={t.a,t.b,t.c};
            for (int side=0; side<3; ++side) {
                const int a=nodes[side], b=nodes[(side+1)%3], opposite=nodes[(side+2)%3];
                if (!wet[a] || !wet[b]) continue;
                const double stage=std::min(level[a],level[b]);
                const double da=stage-ground[a], db=stage-ground[b];
                if (da<=0 || db<=0) continue;
                // Integral of N_a N_b on a triangle = area/12. If the third
                // corner is exposed, subtract its similar dry triangle.
                double area=t.area/12;
                const double dry=ground[opposite]-stage;
                if (dry>0) {
                    const double dry_fraction=(dry/(dry+da))*(dry/(dry+db));
                    area*=(1.-dry_fraction)*(1.+dry_fraction);
                }
                links.push_back({a,b,area});
                const double volume=area*(column[b]-column[a]);
                mean_column[a]+=volume/m.nodes[a].area;
                mean_column[b]-=volume/m.nodes[b].area;
            }
        }
    }
    double depth(int k) const { return mean_column[k]; }

    LakeBedDeposit bed_increment(const std::vector<double>& before, const std::vector<double>& after) const {
        std::vector<double> fraction(column.size());
        for (size_t k=0; k<column.size(); ++k) {
            if (mean_column[k]>0) fraction[k]=std::clamp((after[k]-before[k])/mean_column[k],0.,1.);
        }
        // Unshared area stays with its station. Each bed vertex thus receives
        // a convex combination of fill fractions, bounded by its own column.
        LakeBedDeposit result{fraction,std::vector<double>(column.size())};
        for (const auto& link : links) {
            const double shared_fill=link.area*(fraction[link.b]-fraction[link.a]);
            result.thickness[link.a]+=shared_fill/mesh.nodes[link.a].area;
            result.thickness[link.b]-=shared_fill/mesh.nodes[link.b].area;
            // Gross placements across this part of the face, netted in bulk m³.
            const double volume=link.area*(column[link.a]*fraction[link.b]-column[link.b]*fraction[link.a]);
            result.net_bulk_m3[link.a]+=volume;
            result.net_bulk_m3[link.b]-=volume;
        }
        for (size_t k=0; k<column.size(); ++k) result.thickness[k]*=column[k];
        return result;
    }
};
}
