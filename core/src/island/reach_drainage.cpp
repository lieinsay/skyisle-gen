#include "skyisle/island/reach_landform.hpp"
#include "skyisle/island/local_watershed.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace skyisle::island {
// At any candidate water level, exterior vertices joined below that level
// are interchangeable for the purpose of finding a spill. Kruskal's sweep
// retains all such connections between the local patch and the fixed exterior.
ReachDrainageSupport reach_drainage_support(const LocalMesh& m,const std::vector<int>& mobile) {
    const int n=int(m.nodes.size()),count=int(mobile.size());
    if(!count)throw std::invalid_argument("reach drainage: empty local patch");
    std::vector<int> local(n,-1),parent(n+1),rank(n+1),terminal(n+1,-1);
    std::iota(parent.begin(),parent.end(),0);
    for(int i=0;i<count;++i){const int k=mobile[i];if(k<0 || k>=n || local[k]>=0)
        throw std::invalid_argument("reach drainage: invalid or duplicate vertex");local[k]=i;}
    ReachDrainageSupport out;out.outlet=count;out.vertices=count+1;terminal[n]=count;
    auto fixed_node=[&](int k){if(terminal[k]<0)terminal[k]=out.vertices++;return terminal[k];};
    auto add=[&](int a,int b,double level){out.edges.push_back({a,b});out.saddle.push_back(level);};
    auto z=[&](int k){return m.nodes[k].rock+m.nodes[k].soil;};
    struct Link {int a,b;double level;};
    std::vector<Link> fixed;fixed.reserve(m.edges.size());
    const double low=std::numeric_limits<double>::lowest();
    for(const auto& e:m.edges) {
        const int a=e.a,b=e.b;
        if(local[a]>=0 && local[b]>=0)add(local[a],local[b],low);
        else if(local[a]>=0)add(local[a],fixed_node(b),z(b));
        else if(local[b]>=0)add(local[b],fixed_node(a),z(a));
        else fixed.push_back({a,b,std::max(z(a),z(b))});
    }
    for(int i=0;i<n;++i)if(m.nodes[i].boundary){
        if(local[i]>=0)add(local[i],out.outlet,low);
        else fixed.push_back({i,n,z(i)});
    }
    std::stable_sort(fixed.begin(),fixed.end(),[](const Link&a,const Link&b){return a.level<b.level;});
    auto root=[&](int k){while(parent[k]!=k){parent[k]=parent[parent[k]];k=parent[k];}return k;};
    for(const auto& e:fixed){
        int a=root(e.a),b=root(e.b);if(a==b)continue;
        if(rank[a]<rank[b])std::swap(a,b);
        if(terminal[a]>=0 && terminal[b]>=0)add(terminal[a],terminal[b],e.level);
        if(terminal[a]<0)terminal[a]=terminal[b];
        parent[b]=a;if(rank[a]==rank[b])++rank[a];
    }
    return out;
}
}
