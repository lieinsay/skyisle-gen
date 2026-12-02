#pragma once
#include "skyisle/island/local_watershed.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <tuple>

namespace skyisle::island {

struct BedChannelRoutes {
    LocalRoute drainage;
    std::vector<double> contributing_m2;
    // A spill joins two drainage trees for the catchment budget. No surveyed
    // river runs uphill from the bed minimum to this pass.
    std::vector<uint8_t> spill_link, receiving_spill, pool_reach;
};

// Drain soil and rock down their actual grades first. Route each internally
// draining basin's aggregate supply through a lowest attainable saddle. A
// drowned internal pass transfers the budget to the shared reservoir, without
// inventing an inflowing channel along the submerged part of the next tree.
inline BedChannelRoutes bed_channel_routes(const LocalMesh& mesh,const std::vector<double>& bed) {
    const int n=int(bed.size());
    BedChannelRoutes result;
    auto& route=result.drainage;
    route.receiver.assign(n,-1);
    route.length.assign(n,0.);
    route.order.resize(n);
    std::iota(route.order.begin(),route.order.end(),0);
    std::sort(route.order.begin(),route.order.end(),[&](int a,int b){
        return bed[a]!=bed[b]?bed[a]<bed[b]:a<b;
    });
    std::vector<int> basin(n);
    std::vector<double> to_bottom(n);
    int basin_count=0;
    for (int i:route.order) {
        double steepest=0.;
        if (!mesh.nodes[i].boundary) for (int k=mesh.offsets[i];k<mesh.offsets[i+1];++k) {
            const int j=mesh.adjacent[k];
            const double length=mesh.edges[mesh.edge_index[k]].length;
            const double grade=(bed[i]-bed[j])/length;
            if (grade>steepest) {
                steepest=grade;route.receiver[i]=j;route.length[i]=length;
            }
        }
        const int j=route.receiver[i];
        basin[i]=j<0?i:basin[j];
        if (j<0) ++basin_count;
        else to_bottom[i]=route.length[i]+to_bottom[j];
    }
    struct Pass { int other,here,there; double crest,distance; };
    std::vector<std::vector<Pass>> contacts(n);
    for (const auto& e:mesh.edges) {
        if (basin[e.a]==basin[e.b]) continue;
        const double crest=std::max(bed[e.a],bed[e.b]);
        const double distance=to_bottom[e.a]+e.length+to_bottom[e.b];
        contacts[basin[e.a]].push_back({basin[e.b],e.a,e.b,crest,distance});
        contacts[basin[e.b]].push_back({basin[e.a],e.b,e.a,crest,distance});
    }
    const double infinity=std::numeric_limits<double>::infinity();
    std::vector<double> spill(n,infinity),distance(n,infinity);
    std::vector<int> exit(n,-1),lip(n,-1),order,rank(n,-1);
    using Item=std::tuple<double,double,int>;
    std::priority_queue<Item,std::vector<Item>,std::greater<Item>> pending;
    for (int i=0;i<n;++i) if (mesh.nodes[i].boundary) {
        spill[i]=bed[i];distance[i]=0.;pending.emplace(spill[i],0.,i);
    }
    while (!pending.empty()) {
        const auto [level,travel,i]=pending.top();pending.pop();
        if (rank[i]>=0 || level!=spill[i] || travel!=distance[i]) continue;
        rank[i]=int(order.size());order.push_back(i);
        for (const auto& pass:contacts[i]) {
            const int j=pass.other;
            if (rank[j]>=0 || mesh.nodes[j].boundary) continue;
            const double h=std::max(level,pass.crest),length=travel+pass.distance;
            if (h>spill[j] || (h==spill[j] && length>=distance[j])) continue;
            spill[j]=h;distance[j]=length;exit[j]=pass.here;lip[j]=pass.there;
            pending.emplace(h,length,j);
        }
    }
    if (int(order.size())!=basin_count) throw std::runtime_error("channel survey: basin has no route to an island edge");
    // Count connected sublevel area at the real spill. An inlet and outlet
    // on opposite shores of a lake are not joined with a fictitious river.
    std::vector<int> pool(n);
    std::iota(pool.begin(),pool.end(),0);
    auto root=[&](int i){while(pool[i]!=i){pool[i]=pool[pool[i]];i=pool[i];}return i;};
    for (int i:order) for (const auto& p:contacts[i]) {
        if (spill[i]==spill[p.other] && p.crest<spill[i]) {
            const int a=root(i),b=root(p.other);
            if (a!=b) pool[a]=b;
        }
    }
    std::vector<double> flooded(n);
    for (const auto& t:mesh.triangles) {
        int k=t.a;
        if (bed[t.b]<bed[k]) k=t.b;
        if (bed[t.c]<bed[k]) k=t.c;
        const int s=basin[k];
        if (bed[k]>=spill[s]) continue;
        const auto w=local_wet_vertex_areas(t,{bed[t.a],bed[t.b],bed[t.c]},spill[s]);
        flooded[root(s)]+=w[0]+w[1]+w[2];
    }
    const double independent_pool=4.*mesh.source_res*mesh.source_res;
    result.spill_link.assign(n,0);
    result.receiving_spill.assign(n,0);
    result.pool_reach.assign(n,0);
    for (int i:order) {
        const int shore=exit[i];
        if (shore<0) continue;
        const int parent=basin[shore];
        if (bed[shore]>=spill[parent] || mesh.nodes[parent].boundary) result.receiving_spill[shore]=1;
        if (flooded[root(i)]>=independent_pool) {
            result.spill_link[i]=1;
            route.receiver[i]=shore;
        } else {
            // A pool below the survey footprint may be part of a channel.
            // Reverse the actual bed descent from its measured sill; this
            // preserves the seabed trace of a pool/riffle, not a straight
            // segment drawn over intervening high ground. Only banked,
            // continuously supplied pool reaches may subsequently be mapped.
            int k=lip[i],next=shore;
            while (k>=0) {
                const int old=route.receiver[k];
                route.receiver[k]=next;
                result.pool_reach[k]=1;
                route.length[k]=std::hypot(mesh.nodes[k].x-mesh.nodes[next].x,mesh.nodes[k].z-mesh.nodes[next].z);
                next=k;k=old;
            }
        }
    }
    // A station that falls below one connected lake's spill can drain to
    // that reservoir. Its internal routing is not a measured exposed reach.
    for (int i=0;i<n;++i) {
        const int j=route.receiver[i];
        if (j>=0 && bed[i]<spill[basin[i]] && bed[j]<spill[basin[i]] &&
                flooded[root(basin[i])]>=independent_pool) result.spill_link[i]=1;
    }
    std::vector<int> indegree(n),upstream_first;
    for (int j:route.receiver) if (j>=0) ++indegree[j];
    auto& area=result.contributing_m2;area.resize(n);
    for (int i=0;i<n;++i) {
        area[i]=mesh.nodes[i].area;
        if (indegree[i]==0) upstream_first.push_back(i);
    }
    for (size_t p=0;p<upstream_first.size();++p) {
        const int i=upstream_first[p],j=route.receiver[i];
        if (j<0) continue;
        area[j]+=area[i];
        if (--indegree[j]==0) upstream_first.push_back(j);
    }
    if (int(upstream_first.size())!=n) throw std::runtime_error("channel survey: cyclic saddle connection");
    route.order.assign(upstream_first.rbegin(),upstream_first.rend());
    return result;
}
}
