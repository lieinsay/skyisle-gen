#pragma once

#include "skyisle/island/local_watershed.hpp"

namespace skyisle::island {

struct LocalBasinPatch {
    int cell;
    double spill;
    std::vector<int> triangles;
};
struct LocalBasinEdge {
    int left, right;
    double invert;
};
struct LocalBasinSurvey {
    std::vector<LocalBasinPatch> patches;
    std::vector<LocalBasinEdge> edges;
};

// 在成熟的物理网格上从开放边界反求最低溢口。可在天气变化时复用。
LocalBasinSurvey survey_local_basins(const LocalMesh &mesh);
// 按接受的水头截取溢口以下库存，跨过同一条湿边才合并。标记确定在湖内的源面。
std::vector<RetainedLake> measure_local_lakes(const LocalMesh &mesh, const LocalBasinSurvey &survey,
        const LocalWaterResult &water, std::vector<WaterBedFace> &faces, std::vector<int> *face_bodies=nullptr);

}
