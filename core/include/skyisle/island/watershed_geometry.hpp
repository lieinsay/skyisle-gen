#pragma once
#include "skyisle/island/channel_shape.hpp"
#include <limits>
#include <memory>
#include <unordered_map>
namespace skyisle::island {
struct WaterBedVertex {double x=0,z=0,bed=0,stage=0;};
// 1 river or unclassified open water, 2 lake, 3 reconstructed slope runoff.
struct WaterBedFace {
    std::array<WaterBedVertex,3> v;
    int island=0,kind=1;
    double flow_x=0,flow_z=0;
    bool current_known=false;
    bool channel_flow=false; // 同刻有地表交换，敞水部分在单元内沿湿边接到有水的调查河路。
    bool small_basin=false; // 有独立水体面积观测，且小于湖盆面积口径。
    // 跨越湖口的源面，在此床面等高线两侧分别量作湖与河。
    double retained_spill=-std::numeric_limits<double>::infinity();
};
// Cowardin/FGDC 的面积项。只给当刻连通蓄水面分档，枯水水深、岸型和植被另需观测。
inline constexpr double LAKE_AREA_M2=80000.;
enum class SurfaceWaterClass { Other=0, Channel=1, Lake=2, Runoff=3, SmallBasin=4 };
inline SurfaceWaterClass surface_water_class(const WaterBedFace& face,double bed) {
    if (face.kind==2 || bed<face.retained_spill)
        return face.small_basin ? SurfaceWaterClass::SmallBasin : SurfaceWaterClass::Lake;
    if (face.kind==3) return SurfaceWaterClass::Runoff;
    return face.channel_flow ? SurfaceWaterClass::Channel : SurfaceWaterClass::Other;
}
// 同一洼地中经实际湿边相连的一片水，面积与水量只计至地形溢口。
struct RetainedLake {
    int id=-1, island=-1, cells=0;
    double x=0,z=0,level=0,spill=0,bottom=0,area=0,volume=0;
    double min_x=0,max_x=0,min_z=0,max_z=0;
};
struct DrainagePoint {
    double x=0,z=0,area_km2=0;
    int vertex=-1;
    std::array<int,2> downstream{{-1,-1}};
};
struct WettedChannel {
    DrainagePoint site;
    double dir_x=0,dir_z=0,width=0;
};
// Split an exported section loft at every source PL face. The resulting bed
// is exactly source background + PL section residual inside each face.
std::vector<WaterBedFace> watershed_strip_faces(const GridD& background,const Grid<int16_t>& ids,
    double x0,double z0,double res,const std::vector<SourceShape>& sections,
    const std::vector<std::array<int32_t,2>>& edges,const std::vector<double>& stages);
std::vector<WaterBedFace> wet_faces(const std::vector<WaterBedFace>& faces);
// Clip the footprint at a depth while retaining the original bed and stage.
void append_wet_faces(const WaterBedFace& face,double minimum_depth,std::vector<WaterBedFace>& out);
void append_water_kind(const WaterBedFace& face,double minimum_depth,bool lake,std::vector<WaterBedFace>& out);
std::vector<WaterBedFace> protect_lake_geometry(const std::vector<WaterBedFace>& faces);
class WatershedGeometry {
    std::unordered_map<int64_t,std::vector<size_t>> buckets;
    double bucket_m=10;
    std::vector<std::array<float,5>> terrain_vertices;
    std::vector<std::array<uint32_t,3>> terrain_indices;
    double cover_scale_m=0;
public:
    GridD background;Grid<int16_t> islands;
    double x0=0,z0=0,res=100;
    std::vector<WaterBedFace> faces;
    std::vector<RetainedLake> retained_lakes;
    std::shared_ptr<const std::vector<DrainagePoint>> drainage;
    void index();
    // A positive scale selects soil and transported thicknesses (m); legacy
    // fields already contain exposed-rock and fluvial fractions.
    bool set_terrain_appearance(std::vector<std::array<float,5>> vertices,std::vector<std::array<uint32_t,3>> indices,double cover_scale=0);
    // Spatial candidates in original face order; callers retain exact clipping.
    std::vector<size_t> query_faces(double xmin,double zmin,double xmax,double zmax) const;
    double ground(double x,double z,int island,std::array<float,5>* appearance=nullptr) const;
    double stage(double x,double z,int island,int* surface_kind=nullptr,const WaterBedFace** selected=nullptr) const;
    double channel_width(double x,double z,int island,double flow_x,double flow_z) const;
    bool nearest_wet_channel(double x,double z,int island,double radius,double min_area_km2,WettedChannel& result) const;
};
}
