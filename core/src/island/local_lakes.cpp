#include "skyisle/island/local_lakes.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace skyisle::island {

LocalBasinSurvey survey_local_basins(const LocalMesh &mesh) {
    std::vector<double> ground;
    ground.reserve(mesh.nodes.size());
    for (const auto &v : mesh.nodes) ground.push_back(v.rock + v.soil);
    const auto escape = local_escape_levels(mesh,ground);
    std::vector<int> basin(ground.size(),-1), queue;
    for (int root=0;root<int(ground.size());++root) {
        if (basin[root]>=0 || ground[root]>=escape[root]) continue;
        if (!std::isfinite(escape[root])) throw std::invalid_argument("流域陆地缺少开放边界");
        queue.assign(1,root);
        basin[root]=root;
        for (size_t head=0;head<queue.size();++head) {
            const int k=queue[head];
            for (int e=mesh.offsets[k];e<mesh.offsets[k+1];++e) {
                const int j=mesh.adjacent[e];
                if (basin[j]>=0 || ground[j]>=escape[root] || escape[j]!=escape[root]) continue;
                basin[j]=root;
                queue.push_back(j);
            }
        }
    }
    LocalBasinSurvey survey;
    const auto key=[](int cell,int root){return (uint64_t(uint32_t(cell))<<32)|uint32_t(root);};
    std::unordered_map<uint64_t,int> patch;
    for (size_t i=0;i<mesh.triangles.size();++i) {
        const auto &t=mesh.triangles[i];
        int k=t.a;
        if (ground[t.b]<ground[k]) k=t.b;
        if (ground[t.c]<ground[k]) k=t.c;
        if (basin[k]<0) continue;
        const auto inserted=patch.emplace(key(t.cell,basin[k]),int(survey.patches.size()));
        if (inserted.second) survey.patches.push_back({t.cell,escape[k],{}});
        survey.patches[inserted.first->second].triangles.push_back(int(i));
    }
    for (const auto &f:mesh.faces) {
        if (f.b<0) continue;
        const int low=ground[f.u]<ground[f.v] ? f.u : f.v;
        if (basin[low]<0) continue;
        const auto a=patch.find(key(f.a,basin[low])), b=patch.find(key(f.b,basin[low]));
        if (a!=patch.end() && b!=patch.end()) survey.edges.push_back({a->second,b->second,ground[low]});
    }
    return survey;
}

std::vector<RetainedLake> measure_local_lakes(const LocalMesh &mesh, const LocalBasinSurvey &survey,
        const LocalWaterResult &water, std::vector<WaterBedFace> &faces, std::vector<int> *face_bodies) {
    if (faces.size()!=mesh.triangles.size() || water.moment_volume.size()!=mesh.cells.size() ||
            water.moment_stage.size()!=mesh.cells.size()) throw std::invalid_argument("湖泊量测缺少当前源面或库存");
    const size_t n=survey.patches.size();
    std::vector<int> local_ids;
    auto &face_ids=face_bodies ? *face_bodies : local_ids;
    face_ids.assign(faces.size(),-1);
    std::vector<int> parent(n);
    std::iota(parent.begin(),parent.end(),0);
    const auto root=[&](int k) {
        while (parent[k]!=k) { parent[k]=parent[parent[k]]; k=parent[k]; }
        return k;
    };
    std::vector<double> cap(n);
    for (size_t i=0;i<n;++i) {
        const auto &p=survey.patches[i];
        const bool open_water=water.moment_volume[p.cell]>0 &&
            std::any_of(p.triangles.begin(),p.triangles.end(),[&](int t){ return faces[t].kind!=3; });
        cap[i]=open_water ? std::min(p.spill,water.moment_stage[p.cell]) : -std::numeric_limits<double>::infinity();
    }
    for (const auto &edge:survey.edges) {
        if (std::min(cap[edge.left],cap[edge.right])<=edge.invert) continue;
        const int a=root(edge.left), b=root(edge.right);
        parent[std::max(a,b)]=std::min(a,b);
    }
    std::vector<RetainedLake> bodies;
    std::vector<double> sample_depth;
    std::vector<int> body_of(n,-1);
    std::vector<WaterBedFace> wet;
    for (size_t i=0;i<n;++i) {
        if (!std::isfinite(cap[i])) continue;
        const auto &p=survey.patches[i];
        int &id=body_of[root(int(i))];
        bool counted=false;
        for (int ti:p.triangles) {
            auto &source=faces[ti];
            if (source.kind==3) continue;
            WaterBedFace capped=source;
            for (auto &v:capped.v) v.stage=cap[i];
            wet.clear();
            append_wet_faces(capped,0.,wet);
            if (wet.empty()) continue;
            if (id<0) {
                id=int(bodies.size());
                RetainedLake lake;
                lake.id=ti; lake.island=mesh.island; lake.spill=p.spill;
                lake.bottom=lake.min_x=lake.min_z=std::numeric_limits<double>::infinity();
                lake.max_x=lake.max_z=-lake.min_x;
                bodies.push_back(lake);
                sample_depth.push_back(0.);
            }
            auto &lake=bodies[id];
            face_ids[ti]=id;
            if (!counted) {++lake.cells; counted=true;}
            for (const auto &part:wet) {
                const auto &a=part.v[0],&b=part.v[1],&c=part.v[2];
                const double area=.5*std::abs((b.x-a.x)*(c.z-a.z)-(b.z-a.z)*(c.x-a.x));
                const double depth=((a.stage-a.bed)+(b.stage-b.bed)+(c.stage-c.bed))/3.;
                lake.area+=area;
                lake.volume+=area*depth;
                if (depth>sample_depth[id]) {
                    sample_depth[id]=depth;
                    lake.x=(a.x+b.x+c.x)/3.; lake.z=(a.z+b.z+c.z)/3.;
                    lake.level=water.moment_stage[p.cell];
                }
                for (const auto &v:part.v) {
                    lake.bottom=std::min(lake.bottom,v.bed);
                    lake.min_x=std::min(lake.min_x,v.x); lake.max_x=std::max(lake.max_x,v.x);
                    lake.min_z=std::min(lake.min_z,v.z); lake.max_z=std::max(lake.max_z,v.z);
                }
            }
            // 溢出时，只有整张床面都在溢口下，才将该面标作湖面，越过湖口的河水沿用实测流速。
            const double rim=std::max({source.v[0].bed,source.v[1].bed,source.v[2].bed});
            if (source.kind==1) {
                if (water.moment_stage[p.cell]<=p.spill || rim<=p.spill) source.kind=2;
                else source.retained_spill=p.spill;
            }
        }
    }
    for (size_t i=0;i<faces.size();++i)
        faces[i].small_basin=face_ids[i]>=0 && bodies[face_ids[i]].area<LAKE_AREA_M2;
    return bodies;
}
}
