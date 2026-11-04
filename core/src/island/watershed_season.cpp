#include "skyisle/island/watershed_season.hpp"
#include "skyisle/island/groundwater.hpp"
#include "skyisle/flow.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <map>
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
    // Reconstruct the same PL source bed consumed by the game. The lower-max
    // diagonal preserves D8 spill connectivity; each face belongs to at most
    // one accepted depression. Dry shore remains part of its finite volume.
    out.lake_triangles.resize(nl);
    std::vector<std::vector<std::pair<int,double>>> fractions(N);
    std::vector<double> mapped_fraction(N);
    for(int i=0;i+1<g.H;++i) for(int j=0;j+1<g.W;++j) {
        const int32_t k[4]={i*g.W+j,i*g.W+j+1,(i+1)*g.W+j,(i+1)*g.W+j+1};
        const int island=g.island_id.v[k[0]];
        if(island<0 || g.island_id.v[k[1]]!=island || g.island_id.v[k[2]]!=island || g.island_id.v[k[3]]!=island) continue;
        double z[4];for(int a=0;a<4;++a) z[a]=double(float(g.height.v[k[a]]));
        const bool ad=std::max(z[0],z[3])<=std::max(z[1],z[2]);
        const int faces[4][3]={{0,1,3},{0,3,2},{0,1,2},{1,3,2}};
        const double cover[4][4]={{.125,.25,0,.125},{.125,0,.25,.125},{.25,.125,.125,0},{0,.125,.125,.25}};
        for(int f=ad?0:2;f<(ad?2:4);++f) {
            int lake=-1;
            for(int a:faces[f]) if(out.basin_at[k[a]]>=0) {
                if(lake>=0 && lake!=out.basin_at[k[a]]) throw std::invalid_argument("watershed season: adjacent distinct source basins");
                lake=out.basin_at[k[a]];
            }
            if(lake<0) continue;
            const auto* face=faces[f];
            out.geometry[lake].triangles.push_back({{z[face[0]],z[face[1]],z[face[2]]},cell*.5});
            out.lake_triangles[lake].push_back({k[face[0]],k[face[1]],k[face[2]]});
            for(int a=0;a<4;++a) if(cover[f][a]>0) {
                fractions[k[a]].push_back({lake,cover[f][a]});mapped_fraction[k[a]]+=cover[f][a];
            }
        }
    }
    // Degenerate one-row test grids have no faces; preserve the legacy finite
    // cell contract there. Real two-dimensional exports require PL faces.
    for(size_t l=0;l<nl;++l) if(out.geometry[l].triangles.empty()) {
        if(g.H>1 && g.W>1) throw std::invalid_argument("watershed season: basin has no same-island source faces");
        for(size_t k=0;k<N;++k) if(out.basin_at[k]==int(l)) {fractions[k].push_back({int(l),1});mapped_fraction[k]=1;}
    }
    for(double f:mapped_fraction) if(f>1+1e-12)
        throw std::invalid_argument("watershed season: overlapping lake control volumes");
    for(size_t l=0;l<nl;++l) if(!out.lake_triangles[l].empty()) {
        std::map<std::pair<int32_t,int32_t>,int> count;
        for(const auto&t:out.lake_triangles[l])for(int e=0;e<3;++e)++count[std::minmax(t[e],t[(e+1)%3])];
        double lip=1e100;
        for(const auto& [edge,n]:count) if(n==1) {
            const auto [a,b]=edge;
            const double za=double(float(g.height.v[a])),zb=double(float(g.height.v[b]));
            const double length=std::sqrt(cell)*std::hypot(double(a/g.W-b/g.W),double(a%g.W-b%g.W));
            out.geometry[l].outlet_edges.push_back({za,zb,length});lip=std::min({lip,za,zb});
        }
        if(std::fabs(lip-out.geometry[l].spill_z)>.001)
            throw std::invalid_argument("watershed season: reconstructed lake control lip differs from source spill");
        out.geometry[l].spill_z=lip;
    }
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
    std::vector<double> rain(nl),pet(nl),height(nl),initial(nl),mapped_cells(nl);
    for(int32_t k:order) {
        for(const auto& [id,f]:fractions[k]) {
            inside[id][bin[k]]+=annual[k]*f;rain[id]+=g.rain.v[k]*f;pet[id]+=g.pet.v[k]*f;
            height[id]+=g.height.v[k]*f;mapped_cells[id]+=f;
        }
        if(owner[k]>=0) direct[owner[k]][bin[k]]+=annual[k]*(1-mapped_fraction[k]);
    }
    std::vector<LakeStorageForcing> forcing(nl);
    for(size_t l=0;l<nl;++l) {
        auto& f=forcing[l];const double cells=mapped_cells[l],area=cells*cell;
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
        initial[l]=lake_geometry_state(out.geometry[l],out.geometry[l].spill_z).volume_m3*initial_fraction;
    }
    out.storage=lake_storage_network(out.geometry,forcing,initial,w.day_seconds);
    out.station_flow_m3s.assign(stations.size()*nd,0);out.surface_exit_m3.assign(nd,0);out.underground_exit_m3.assign(nd,0);
    out.mean_transfer_m3s.assign(N,0);
    std::vector<double> flux(N);std::vector<std::vector<size_t>> at(N);
    for(size_t s=0;s<stations.size();++s) at[stations[s]].push_back(s);
    for(size_t d=0;d<nd;++d) {
        std::fill(flux.begin(),flux.end(),0);
        for(int32_t k:order) {
            flux[k]=annual[k]*(1-mapped_fraction[k])*response[bin[k]][d];out.surface_input_m3+=flux[k];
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
