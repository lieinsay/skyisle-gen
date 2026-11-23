#pragma once
#include "skyisle/island/local_watershed.hpp"

namespace skyisle::island {
// Transport follows accepted physical water transfers. The caller rebuilds
// the hydraulic geometry between coupled intervals from the returned stocks.
class AcceptedBedload {
    struct Lane {int target;double capacity;};
    struct Share {int vertex;double area;};
    const LocalMesh& mesh;
    LocalWaterResult& ledger;
    double roughness,grain,skin,concentration,solid;
    std::vector<int> local,physical,touched,indegree;
    std::vector<unsigned char> feed,visited;
    std::vector<double> stock,bed,arriving,capacity,stage,delta;
    std::vector<std::vector<Lane>> downstream;
    void touch(int cell,double head);
public:
    AcceptedBedload(const LocalMesh&,const LocalWaterForcing&,LocalWaterResult&,double manning);
    void face(int index,double discharge,double first_head,double second_head,double seconds);
    void advance();
    void finish();
};
}
