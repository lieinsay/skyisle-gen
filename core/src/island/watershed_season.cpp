#include "skyisle/island/watershed_season.hpp"
#include "skyisle/island/groundwater.hpp"
#include "skyisle/flow.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
namespace skyisle::island {
WatershedSeason watershed_season(const Group& g,const LakeSet& basins,
    const WatershedWeather& w,const Config& c,const std::vector<int32_t>& stations,
    const std::vector<double>& seep,double initial_fraction) {
    const size_t N=g.height.size(),nd=w.rain_mm.size();
    if(!nd || w.temp_c.size()!=nd || w.reference_temp_c.empty() || !(w.climate_rain_mm>0 && w.day_seconds>0)
       || !(initial_fraction>=0 && initial_fraction<=1) || seep.size()!=basins.lakes.size() || w.evaluation_start_day>=nd)
        throw std::invalid_argument("watershed season: invalid weather, seepage or initial storage");
    for(const auto* a:{&g.rain,&g.runoff,&g.pet,&g.bfi}) if(a->size()!=N)
        throw std::invalid_argument("watershed season: missing source hydro fields");
    if(g.island_id.size()!=N || g.lith.size()!=N || g.recv_i.size()!=N || g.recv_j.size()!=N)
        throw std::invalid_argument("watershed season: missing source topology/material");
    for(double v:seep) if(!(v>=0) || !std::isfinite(v)) throw std::invalid_argument("watershed season: invalid seepage scenario");
    for(size_t d=0;d<nd;++d) if(!(w.rain_mm[d]>=0) || !std::isfinite(w.rain_mm[d]+w.temp_c[d]))
        throw std::invalid_argument("watershed season: invalid weather value");
    const double cell=g.res_km*g.res_km*1e6;
    auto recv=group_recv(g);
    Mask land(g.H,g.W,0);
    for(size_t k=0;k<N;++k) land.v[k]=g.island_id.v[k]>=0;
    auto order=downstream_first(recv,land);
    if(g.karst.size()==N) {
        std::vector<uint8_t> sinks(N);
        for(size_t k=0;k<N;++k) sinks[k]=g.karst.v[k]==1;
        const auto underground=karst_routes(recv,order,sinks);
        for(size_t k=0;k<N;++k) if(underground[k]!=-1) recv[k]=underground[k];
        order=downstream_first(recv,land);
    }
    WatershedSeason out;out.basin_at.assign(N,-1);out.station_cells=stations;out.flow_receivers=recv;
    for(int32_t k:stations) if(k<0 || size_t(k)>=N || !land.v[k])
        throw std::invalid_argument("watershed season: station outside source land");
    // A depression much faster than the one-hour storage step remains in the
    // flowing-reach solver. It is not deleted or counted as a seasonal lake.
    for(const auto& b:basins.lakes) {
        const double incoming=b.q_catch+b.q_up+b.q_shore+b.p_lake;
        if(incoming>0 && b.volume_m3*g.year_s/incoming<3600) continue;
        if(b.cells.empty()) continue;
        LakeStorageGeometry geometry;
        geometry.cell_m2=cell;geometry.spill_z=b.spill_z;
        for(int32_t k:b.cells) {
            if(k<0 || size_t(k)>=N || !land.v[k] || !(g.height.v[k]<b.spill_z))
                throw std::invalid_argument("watershed season: source basin/ground mismatch");
            geometry.floor_z.push_back(g.height.v[k]);
            out.basin_at[k]=int(out.geometry.size());
        }
        out.geometry.push_back(std::move(geometry));out.source_ids.push_back(b.id);
    }
    const size_t nl=out.geometry.size();out.outlets.assign(nl,-1);
    std::vector<int32_t> owner(N,-1);
    for(int32_t k:order) {
        const int id=out.basin_at[k];const auto r=recv[k];
        owner[k]=id>=0 ? id : (r>=0 ? owner[r] : -1);
        if(id>=0 && out.outlets[id]<0) {
            out.outlets[id]=k;
            out.geometry[id].down=r>=0 ? owner[r] : -1;
            // Mapped source channel width at the lip; otherwise one mapped
            // spill face. This is recorded and its stage excess is checked.
            out.geometry[id].outlet_width_m=r>=0 && g.width_m.size()==N && g.width_m.v[r]>0
                ? g.width_m.v[r] : std::sqrt(cell);
        }
    }
    double zmin=1e100,zmax=-1e100;
    for(int32_t k:order) {zmin=std::min(zmin,g.height.v[k]);zmax=std::max(zmax,g.height.v[k]);}
    const int bands=std::max(1,c.geti("rivers.bands")),nb=LI_COUNT*bands;
    std::vector<int> bin(N,-1);std::vector<double> annual(N),weight(nb),zsum(nb),bfsum(nb);
    for(int32_t k:order) {
        if(g.lith.v[k]>=LI_COUNT || !(g.runoff.v[k]>=0 && g.rain.v[k]>=0 && g.pet.v[k]>=0))
            throw std::invalid_argument("watershed season: invalid source scalar");
        const int b=std::min(bands-1,int(bands*(g.height.v[k]-zmin)/std::max(1.0,zmax-zmin)));
        bin[k]=g.lith.v[k]*bands+b;annual[k]=g.runoff.v[k]*cell/1000;
        weight[bin[k]]+=annual[k];zsum[bin[k]]+=annual[k]*g.height.v[k];bfsum[bin[k]]+=annual[k]*g.bfi.v[k];
    }
    const auto recession=c.list("water.recession_days");
    std::vector<std::vector<double>> response(nb,std::vector<double>(nd));
    const double snow_t=c.get("rivers.snow_t_c"),melt_t=c.get("rivers.melt_t_c"),ddf=c.get("rivers.ddf_mm");
    const double aq=1-std::exp(-1/c.get("rivers.quick_min_days"));
    for(int b=0;b<nb;++b) if(weight[b]>0) {
        const int lith=b/bands;
        const double height=zsum[b]/weight[b],bf=std::clamp(bfsum[b]/weight[b],0.0,1.0);
        const double tau=lith>0 && lith-1<int(recession.size()) ? recession[lith-1] : 30;
        const double as=1-std::exp(-1/std::max(1.0,tau));
        double snow=0,fast=0,slow=0;
        for(size_t d=0;d<nd;++d) {
            const double t=w.temp_c[d]+w.lapse_c_km*(w.reference_height_m-height)/1000;
            double liquid=0;
            if(t<=snow_t) snow+=w.rain_mm[d]; else liquid=w.rain_mm[d];
            const double melt=std::min(snow,ddf*std::max(0.0,t-melt_t));
            snow-=melt;liquid+=melt;
            const double input=liquid/w.climate_rain_mm;
            fast+=(1-bf)*input;slow+=bf*input;
            response[b][d]=aq*fast+as*slow;fast*=1-aq;slow*=1-as;
        }
    }
    std::vector<std::vector<double>> direct(nl,std::vector<double>(nb)),inside(nl,std::vector<double>(nb));
    std::vector<double> rain(nl),pet(nl),height(nl),initial(nl);
    for(int32_t k:order) {
        const int id=out.basin_at[k];
        if(id>=0) {
            inside[id][bin[k]]+=annual[k];rain[id]+=g.rain.v[k];pet[id]+=g.pet.v[k];height[id]+=g.height.v[k];
        } else if(owner[k]>=0) direct[owner[k]][bin[k]]+=annual[k];
    }
    std::vector<LakeStorageForcing> forcing(nl);
    for(size_t l=0;l<nl;++l) {
        auto& f=forcing[l];const double cells=out.geometry[l].floor_z.size(),area=cells*cell;
        f.inflow_m3.assign(nd,0);f.land_runoff_m.assign(nd,0);f.rain_m.resize(nd);f.pet_m.resize(nd);
        f.seep_m.assign(nd,seep[out.source_ids[l]]);
        const double delta=w.lapse_c_km*(w.reference_height_m-height[l]/cells)/1000;
        double heat=0;for(double t:w.reference_temp_c) heat+=std::pow(std::max(0.0,t+delta),1.514);
        for(size_t d=0;d<nd;++d) {
            for(int b=0;b<nb;++b) {
                f.inflow_m3[d]+=direct[l][b]*response[b][d];
                f.land_runoff_m[d]+=inside[l][b]*response[b][d]/area;
            }
            f.rain_m[d]=(rain[l]/cells)/1000*w.rain_mm[d]/w.climate_rain_mm;
            f.pet_m[d]=heat>0 ? (pet[l]/cells)/1000*std::pow(std::max(0.0,w.temp_c[d]+delta),1.514)/heat : 0;
        }
        auto floors=out.geometry[l].floor_z;std::sort(floors.begin(),floors.end());floors.push_back(out.geometry[l].spill_z);
        double capacity=0;for(size_t k=0;k+1<floors.size();++k) capacity+=(k+.5)*cell*(floors[k+1]-floors[k]);
        initial[l]=capacity*initial_fraction;
    }
    out.storage=lake_storage_network(out.geometry,forcing,initial,w.day_seconds);
    out.station_flow_m3s.assign(stations.size()*nd,0);out.surface_exit_m3.assign(nd,0);out.underground_exit_m3.assign(nd,0);
    out.mean_transfer_m3s.assign(N,0);
    std::vector<double> flux(N);std::vector<std::vector<size_t>> at(N);
    for(size_t s=0;s<stations.size();++s) at[stations[s]].push_back(s);
    for(size_t d=0;d<nd;++d) {
        std::fill(flux.begin(),flux.end(),0);
        for(int32_t k:order) if(out.basin_at[k]<0) {
            flux[k]=annual[k]*response[bin[k]][d];out.surface_input_m3+=flux[k];
        }
        for(auto it=order.rbegin();it!=order.rend();++it) {
            const int32_t k=*it;const int l=out.basin_at[k];
            if(l>=0) flux[k]=out.outlets[l]==k ? out.storage.lakes[l].outflow_m3[d] : 0;
            if(d>=w.evaluation_start_day) out.mean_transfer_m3s[k]+=flux[k]/((nd-w.evaluation_start_day)*w.day_seconds);
            const bool sink=g.karst.size()==N && g.karst.v[k]==1;
            for(size_t s:at[k]) out.station_flow_m3s[s*nd+d]=sink ? 0 : flux[k]/w.day_seconds;
            if(recv[k]>=0) flux[recv[k]]+=flux[k];
            else if(sink) out.underground_exit_m3[d]+=flux[k];else out.surface_exit_m3[d]+=flux[k];
        }
    }
    for(size_t l=0;l<nl;++l) {
        double direct_total=std::accumulate(forcing[l].inflow_m3.begin(),forcing[l].inflow_m3.end(),0.0);
        double upstream=0;
        for(size_t a=0;a<nl;++a) if(out.geometry[a].down==int(l)) upstream+=out.storage.lakes[a].outlet_m3;
        out.shore_input_m3+=out.storage.lakes[l].inflow_m3-direct_total-upstream;
    }
    out.residual_m3=out.surface_input_m3+out.shore_input_m3+out.storage.precipitation_m3
        -out.storage.evaporation_m3-out.storage.seep_m3-out.storage.stored_change_m3
        -std::accumulate(out.surface_exit_m3.begin(),out.surface_exit_m3.end(),0.0)
        -std::accumulate(out.underground_exit_m3.begin(),out.underground_exit_m3.end(),0.0);
    return out;
}
}
