#include "shore_recharge.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <tuple>

namespace skyisle::island {
std::vector<ColumnRecharge> survey_carbonate_recharge(const LocalMesh& mesh,
        const std::vector<int>& strata,const std::vector<double>& submerged_area,double seep_m_yr,
        LocalSolidLedger& ledger) {
    const auto count=mesh.nodes.size();
    if(strata.size()!=count || submerged_area.size()!=count || !(mesh.source_res>0.) || !(seep_m_yr>=0.))
        throw std::invalid_argument("carbonate recharge: invalid source survey");
    std::vector<int> connected(count,-1),pending;
    double ox=INFINITY,oz=INFINITY;
    for(size_t i=0;i<count;++i) {
        const auto& n=mesh.nodes[i];ox=std::min(ox,n.x);oz=std::min(oz,n.z);
        if(strata[i]<0 || n.boundary || connected[i]>=0)continue;
        connected[i]=int(i);pending.push_back(int(i));
        while(!pending.empty()) {
            int k=pending.back();pending.pop_back();
            for(int e=mesh.offsets[k];e<mesh.offsets[k+1];++e) {
                int j=mesh.adjacent[e];
                if(connected[j]>=0 || mesh.nodes[j].boundary || strata[j]!=strata[i])continue;
                connected[j]=int(i);pending.push_back(j);
            }
        }
    }
    struct Basis {std::array<int,4> index{};std::array<double,4> weight{};};
    struct Account {double fresh=0.,capacity=0.;};
    std::vector<Basis> basis(count);
    std::vector<Account> accounts;
    std::map<std::tuple<int,int,int>,int> index;
    std::vector<ColumnRecharge> result(count);
    double supplied=0.,distributed=0.;
    for(size_t i=0;i<count;++i) {
        if(connected[i]<0)continue;
        const auto& n=mesh.nodes[i];
        const double x=(n.x-ox)/mesh.source_res,z=(n.z-oz)/mesh.source_res;
        const int cx=int(x),cz=int(z);
        const double fx=x-cx,fz=z-cz,dry=std::clamp(1.-submerged_area[i]/n.area,0.,1.);
        const double runoff=n.runoff_mm*.001;
        const double fresh=dry*runoff,wet=(1.-dry)*std::min(runoff,seep_m_yr);
        result[i]={fresh+wet,wet};
        supplied+=n.area*fresh;
        for(int k=0;k<4;++k) {
            const int dx=k%2,dz=k/2;
            const double weight=(dx?fx:1.-fx)*(dz?fz:1.-fz);
            if(!weight)continue;
            auto slot=index.emplace(std::make_tuple(connected[i],cx+dx,cz+dz),int(accounts.size()));
            if(slot.second)accounts.emplace_back();
            const int j=slot.first->second;basis[i].index[k]=j;basis[i].weight[k]=weight;
            const double a=n.area*weight;
            accounts[j].fresh+=a*fresh;
            accounts[j].capacity+=a*result[i].metres_per_year;
        }
    }
    for(auto& account:accounts) {
        account.fresh=account.capacity>0.?std::clamp(account.fresh/account.capacity,0.,1.):0.;
    }
    for(size_t i=0;i<count;++i) {
        if(connected[i]<0)continue;
        double share=0.;
        for(int k=0;k<4;++k)if(basis[i].weight[k]>0.)
            share+=basis[i].weight[k]*accounts[basis[i].index[k]].fresh;
        result[i].metres_per_year*=share;result[i].inundated_metres_per_year*=share;
        distributed+=mesh.nodes[i].area*result[i].metres_per_year;
    }
    const double residual=std::abs(distributed-supplied);
    if(residual>1e-7+1e-10*supplied)throw std::runtime_error("carbonate recharge: water budget does not close");
    ledger.max_recharge_survey_error_m3yr=std::max(ledger.max_recharge_survey_error_m3yr,residual);
    return result;
}
}
