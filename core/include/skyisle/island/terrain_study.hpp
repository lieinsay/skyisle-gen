#pragma once
#include "skyisle/island/local_watershed.hpp"
#include <memory>

namespace skyisle::island {

// A read-only experimental reconstruction of a published bed. The owning LocalMesh
// must outlive the study. Both the section query and the display use the same
// canonical subtriangles; the input bed and its weather checkpoint are immutable.
class TerrainStudy {
  public:
    enum Anchor { Cover = 0, Rock = 1, Rim = 2, Critical = 4, FlatGate = 8 };
    struct Sample {
        int face = -1, anchors = 0, lithology = 0;
        double x = 0, z = 0, reference = 0, trial = 0, rock = 0, reference_slope = 0, trial_slope = 0, strength = 0;
    };
    struct Map {
        std::vector<float>
            vertices; // local X, Z, reference, delta, rock, slope gain, reference minus cutting level
        std::vector<uint32_t> triangles;
        size_t parents = 0;
        double area = 0, max_change = 0, max_volume_error = 0;
        // Horizontal slice: wetted plan area and void volume below the level.
        std::array<double, 2> reference_slice{}, trial_slice{};
    };
    explicit TerrainStudy(const LocalMesh &bed);
    // Registered, independently formed edge profiles: height at both ends
    // and the midpoint, plus the smallest observed cover at those three sites.
    TerrainStudy(const LocalMesh &bed, const std::vector<std::array<int, 2>> &edges,
                 const std::vector<std::array<double, 4>> &observations);
    ~TerrainStudy();
    TerrainStudy(const TerrainStudy &) = delete;
    TerrainStudy &operator=(const TerrainStudy &) = delete;
    std::array<double, 6> bounds() const; // min X,Y,Z; max X,Y,Z
    std::array<double, 3> center() const; // a source vertex nearest the plan center
    std::array<size_t, 4> counts() const; // vertices, faces, fully smooth sites, partially limited sites
    std::array<size_t, 3> observation_counts() const; // supplied, admissible, applied
    Sample sample(double x, double z) const;
    Map map(const std::array<double, 4> &box, bool overview, double level) const;
    // Minimax escape from a real surface point to the perimeter of the
    // same local survey. Returns reference/trial pass elevations and depth.
    std::array<double, 4> outlet(double x, double z, double span) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace skyisle::island
