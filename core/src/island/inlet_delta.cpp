#include "inlet_delta.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>

namespace skyisle::island {
namespace {
struct Front {
    std::vector<int> entry;
    std::vector<double> rise;
    double remaining=0.,apex=0.;
};

// Geodesic distance stays in the same submerged basin. For equal grain
// material an advancing front has a flat topset at the sill and a foreset
// bounded by repose. Its extent is solved from the incoming volume.
void measure_front(const LocalMesh& mesh,const std::vector<int>& vertices,const std::vector<int>& local,
                   double friction,Front& front) {
    using Site=std::pair<double,int>;
    std::priority_queue<Site,std::vector<Site>,std::greater<Site>> queue;
    front.rise.assign(vertices.size(),std::numeric_limits<double>::infinity());
    for(int j:front.entry){front.rise[j]=0.;queue.push({0.,j});}
    while(!queue.empty()) {
        const auto [rise,j]=queue.top();queue.pop();
        if(rise!=front.rise[j])continue;
        const int k=vertices[j];
        for(int e=mesh.offsets[k];e<mesh.offsets[k+1];++e) {
            const int next=local[mesh.adjacent[e]];
            if(next<0)continue;
            const double travel=rise+friction*mesh.edges[mesh.edge_index[e]].length;
            if(travel<front.rise[next]){front.rise[next]=travel;queue.push({travel,next});}
        }
    }
}

void deposit(const LocalMesh& mesh,const std::vector<int>& vertices,const std::vector<int>& local,
             const std::vector<double>& bed,double sill,double friction,std::vector<Front>& fronts,
             double volume,double capacity,std::vector<double>& added) {
    const size_t n=vertices.size();
    if(volume>=capacity) {
        for(int k:vertices)added[k]=sill-bed[k];
        return;
    }
    std::vector<double> level(n),area(n),demand(n),accept(n);
    for(size_t j=0;j<n;++j){level[j]=bed[vertices[j]];area[j]=mesh.nodes[vertices[j]].area;}
    for(auto& front:fronts)measure_front(mesh,vertices,local,friction,front);
    double outstanding=volume;
    const double tolerance=1e-9+1e-11*volume;
    while(outstanding>tolerance) {
        std::fill(demand.begin(),demand.end(),0.);
        for(auto& front:fronts) {
            if(front.remaining<=0.)continue;
            double lo=std::numeric_limits<double>::infinity(),hi=-lo;
            for(size_t j=0;j<n;++j)if(level[j]<sill){
                lo=std::min(lo,level[j]+front.rise[j]);
                hi=std::max(hi,sill+front.rise[j]);
            }
            for(int iter=0;iter<48;++iter) {
                const double mid=.5*(lo+hi);
                double occupied=0.;
                for(size_t j=0;j<n;++j)
                    occupied+=area[j]*std::max(0.,std::min(sill,mid-front.rise[j])-level[j]);
                if(occupied<front.remaining)lo=mid;else hi=mid;
            }
            front.apex=.5*(lo+hi);
            for(size_t j=0;j<n;++j)
                demand[j]+=std::max(0.,std::min(sill,front.apex-front.rise[j])-level[j]);
        }
        for(size_t j=0;j<n;++j)accept[j]=demand[j]>0.?std::min(1.,(sill-level[j])/demand[j]):0.;
        // All simultaneous entries see the same remaining rock accommodation.
        // Competing proposals share a full site; only their unpaid budgets advance again.
        double next=0.;
        for(auto& front:fronts)if(front.remaining>0.) {
            double accepted=0.;
            for(size_t j=0;j<n;++j)
                accepted+=area[j]*accept[j]*std::max(0.,std::min(sill,front.apex-front.rise[j])-level[j]);
            front.remaining=std::max(0.,front.remaining-accepted);
            next+=front.remaining;
        }
        for(size_t j=0;j<n;++j)level[j]=std::min(sill,level[j]+accept[j]*demand[j]);
        if(next>tolerance && next>=outstanding)throw std::runtime_error("inlet delta: allocation stalled");
        outstanding=next;
    }
    for(size_t j=0;j<n;++j)added[vertices[j]]=level[j]-bed[vertices[j]];
}
}

InletDeltaBalance place_inlet_deltas(const LocalMesh& mesh,const std::vector<uint8_t>& wet,const std::vector<double>& spill,
        const std::vector<double>& bed,const std::vector<double>& retained,double friction,std::vector<double>& added) {
    const size_t n=mesh.nodes.size();
    if(wet.size()!=n || spill.size()!=n || bed.size()!=n || retained.size()!=n || added.size()!=n || !(friction>0.))
        throw std::invalid_argument("inlet delta: incomplete bed or grain friction");
    InletDeltaBalance audit;
    std::vector<uint8_t> visited(n),entry_seen(n);
    std::vector<int> local(n,-1),vertices;
    for(size_t start=0;start<n;++start) {
        if(!wet[start] || visited[start])continue;
        const double sill=spill[start];
        vertices={int(start)};visited[start]=1;
        double volume=0.,supplied=0.,capacity=0.;
        for(size_t j=0;j<vertices.size();++j) {
            const int k=vertices[j];local[k]=int(j);const double a=mesh.nodes[k].area;
            volume+=a*added[k];capacity+=a*(sill-bed[k]);supplied+=retained[k];
            for(int e=mesh.offsets[k];e<mesh.offsets[k+1];++e) {
                const int other=mesh.adjacent[e];
                if(!visited[other] && wet[other] && spill[other]==sill){visited[other]=1;vertices.push_back(other);}
            }
        }
        const double residual=std::abs(volume-supplied);
        audit.max_source_residual_m3=std::max(audit.max_source_residual_m3,residual);
        if(residual>1e-6+1e-9*volume || volume>capacity+1e-7+1e-10*capacity)
            throw std::runtime_error("inlet delta: retained material and incoming parcels disagree");
        if(volume>1e-8 && supplied>0.) {
            std::vector<Front> fronts;
            for(int k:vertices)if(retained[k]>0. && !entry_seen[k]) {
                auto& front=fronts.emplace_back();
                front.entry={local[k]};entry_seen[k]=1;
                for(size_t j=0;j<front.entry.size();++j) {
                    const int v=vertices[front.entry[j]];front.remaining+=retained[v];
                    for(int e=mesh.offsets[v];e<mesh.offsets[v+1];++e){
                        const int other=mesh.adjacent[e];
                        if(local[other]>=0 && !entry_seen[other] && retained[other]>0.){
                            entry_seen[other]=1;front.entry.push_back(local[other]);
                        }
                    }
                }
                front.remaining*=volume/supplied;
            }
            std::vector<double> before;before.reserve(vertices.size());
            for(int k:vertices)before.push_back(added[k]);
            deposit(mesh,vertices,local,bed,sill,friction,fronts,volume,capacity,added);
            double received=0.;
            for(size_t j=0;j<vertices.size();++j) {
                const int k=vertices[j];const double a=mesh.nodes[k].area;
                received+=a*added[k];audit.relocated_bulk_m3+=a*std::max(0.,added[k]-before[j]);
            }
            if(std::abs(received-volume)>1e-6+1e-9*volume)
                throw std::runtime_error("inlet delta: deposited volume does not close");
            ++audit.basins;audit.inlets+=int(fronts.size());audit.retained_bulk_m3+=received;
        }
        for(int k:vertices)local[k]=-1;
    }
    return audit;
}
}
