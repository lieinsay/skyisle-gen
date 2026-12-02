#include "bind_util.hpp"
#include "skyisle/island/terrain_study.hpp"
#include <nanobind/stl/array.h>
#include <nanobind/stl/vector.h>
#include <limits>

using skyisle::island::LocalMesh;
using skyisle::island::TerrainStudy;

void bind_terrain_study(nb::module_ &m) {
    m.attr("TERRAIN_STUDY_VERSION") = "hct-cover-profile-1";
    nb::class_<TerrainStudy>(m, "TerrainStudy")
        .def(nb::init<const LocalMesh &>(), nb::keep_alive<1, 2>(), nb::call_guard<nb::gil_scoped_release>())
        .def(nb::init<const LocalMesh &, const std::vector<std::array<int, 2>> &,
                      const std::vector<std::array<double, 4>> &>(),
             nb::keep_alive<1, 2>(), nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("bounds", &TerrainStudy::bounds)
        .def_prop_ro("center", &TerrainStudy::center)
        .def_prop_ro("counts", &TerrainStudy::counts)
        .def_prop_ro("observation_counts", &TerrainStudy::observation_counts)
        .def("outlet", &TerrainStudy::outlet, nb::call_guard<nb::gil_scoped_release>())
        .def("points",
             [](const TerrainStudy &bed, const std::vector<std::array<double, 2>> &coords) {
                 std::vector<double> data;
                 data.reserve(coords.size() * 10);
                 {
                     nb::gil_scoped_release release;
                     for (auto p : coords) {
                         auto s = bed.sample(p[0], p[1]);
                         data.insert(data.end(), {double(s.face), s.reference, s.trial, s.rock, s.reference_slope,
                                                  s.trial_slope, s.strength, double(s.anchors),
                                                  s.trial - s.reference, double(s.lithology)});
                     }
                 }
                 return to_np(std::move(data), {coords.size(), 10});
             })
        .def(
            "map",
            [](const TerrainStudy &bed, std::array<double, 4> box, bool overview, double level) {
                TerrainStudy::Map result;
                {
                    nb::gil_scoped_release release;
                    result = bed.map(box, overview, level);
                }
                nb::dict d;
                size_t n = result.vertices.size() / 7, t = result.triangles.size() / 3;
                d["vertices"] = to_np(std::move(result.vertices), {n, 7});
                d["triangles"] = to_np(std::move(result.triangles), {t, 3});
                d["parents"] = result.parents;
                d["area"] = result.area;
                d["max_change"] = result.max_change;
                d["max_volume_error"] = result.max_volume_error;
                d["reference_slice"] = result.reference_slice;
                d["trial_slice"] = result.trial_slice;
                return d;
            },
            nb::arg("box"), nb::arg("overview") = false,
            nb::arg("level") = std::numeric_limits<double>::quiet_NaN());
}
