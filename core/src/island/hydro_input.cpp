#include "skyisle/island/hydro_input.hpp"
#include "natural_water.hpp"

#include <cmath>
#include <queue>
#include <stdexcept>
#include <utility>

namespace skyisle::island {
namespace {
using namespace natural_water;
constexpr double D = HydroInput::day_seconds;

void require(bool ok, const char* error) {
    if (!ok) throw std::invalid_argument(std::string("ZHY1: ") + error);
}

// Priority flood on the final bed. Stop at the FIRST receiving station,
// flooded lake cell or unchannelled coast. Never accumulate station Q here.
std::vector<HydroCell> catchments(const IslandBody3D& b) {
    const int n = b.cols*b.rows, R = int(b.reaches.size()), rim = R+int(b.lakes.size());
    const double dx = b.spacing_m;
    std::vector<int> index(n,-1);
    std::vector<HydroCell> cells;
    std::vector<double> bed(n);
    for (int k=0; k<n; ++k) {
        const double x = b.x0_m + dx*(k%b.cols), z = b.z0_m + dx*(k/b.cols);
        const auto s = b.sample_surface(x,z);
        if (!s.land) continue;
        bool wet = false;
        if (s.lake_id>=0) {
            const auto& l = b.lakes.at(s.lake_id);
            wet = s.ground_y < l.spill_m && lake_storage::sample_lake_access(l,x,z)<=l.spill_m;
        }
        const double runoff = b.ctrl_runoff_mm.at(k);
        // The mantle of control points extends beyond the land mask. On a
        // land centre use the same lower bound as ZIB's drainage survey.
        require(std::isfinite(runoff) && std::isfinite(s.ground_y) && std::isfinite(s.slope_deg) &&
                s.surface_mat>SUB_AIR && s.surface_mat<SUB_MAT_COUNT, "invalid land sample");
        index[k] = int(cells.size());
        bed[k] = s.ground_y;
        cells.push_back({uint32_t(k),wet ? R+s.lake_id : -1,-1,float(dx*dx),float(s.ground_y),
                         float(s.slope_deg),float(yield_ratio(std::max(10.,runoff),b.mean_rain_mm)),
                         s.surface_mat,uint8_t(wet)});
    }
    require(!cells.empty(), "empty land mask");
    std::vector<double> nearest(n,std::numeric_limits<double>::infinity());
    for (int r=0; r<R; ++r) {
        const auto& stations = b.reaches[r].stations;
        for (size_t j=0; j<stations.size(); ++j) {
            const auto& s = stations[j];
            const double u=(s.x-b.x0_m)/dx, v=(s.z-b.z0_m)/dx;
            if (!(u>=0 && u<b.cols-.5 && v>=0 && v<b.rows-.5)) continue;
            const int col=int(u+.5), row=int(v+.5), k=row*b.cols+col;
            if (index[k]<0) continue;
            auto& c = cells[index[k]];
            const double dist = (u-col)*(u-col)+(v-row)*(v-row);
            if (!c.lake_surface && dist<nearest[k]) {
                nearest[k]=dist;
                c.owner=r;
                c.station=int32_t(j);
            }
        }
    }

    auto adjacent = [&](int k, auto visit) {
        for (int i=-1; i<=1; ++i) for (int j=-1; j<=1; ++j) if (i || j) {
            const int y=k/b.cols+i, x=k%b.cols+j;
            visit(y<0 || y>=b.rows || x<0 || x>=b.cols ? -1 : y*b.cols+x, i && j);
        }
    };
    using Entry = std::pair<double,int>;
    std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> pending;
    std::vector<bool> queued(n,false);
    for (auto& cell : cells) {
        const int k=int(cell.grid);
        adjacent(k,[&](int j,bool) {
            if (cell.owner<0 && (j<0 || index[j]<0)) cell.owner=rim;
        });
        if (cell.owner>=0) {
            queued[k]=true;
            pending.push({bed[k],k});
        }
    }
    while (!pending.empty()) {
        const auto entry=pending.top();
        pending.pop();
        const int k=entry.second;
        auto& c=cells[index[k]];
        if (c.owner<0) {
            double best=-1.;
            adjacent(k,[&](int j,bool diagonal) {
                if (j<0 || index[j]<0 || bed[j]>bed[k]) return;
                const auto& down=cells[index[j]];
                const double slope=(bed[k]-bed[j])/(diagonal ? std::sqrt(2.) : 1.);
                if (down.owner>=0 && slope>best) {
                    best=slope;
                    c.owner=down.owner;
                    c.station=down.station;
                }
            });
            require(c.owner>=0, "land cell without receiver");
        }
        adjacent(k,[&](int j,bool) {
            if (j<0 || index[j]<0 || queued[j]) return;
            queued[j]=true;
            bed[j]=std::max(bed[k],bed[j]);
            pending.push({bed[j],j});
        });
    }
    return cells;
}

std::vector<HydroTransfer> connections(const IslandBody3D& b) {
    const int R=int(b.reaches.size());
    std::vector<HydroTransfer> links;
    std::vector<bool> paired(b.cavities.size(),false);
    for (int i=0; i<R; ++i) {
        const auto& r=b.reaches[i];
        require(r.id==i && !r.stations.empty() && (r.down_reach<0 || r.into_lake<0), "invalid reach");
        const int last=int(r.stations.size())-1;
        const auto& a=r.stations.back();
        if (r.down_reach>=0) {
            const auto& t=b.reaches.at(r.down_reach).stations.at(r.down_station);
            links.push_back({i,last,r.down_reach,r.down_station,-1,a.x,a.z,t.x,t.z,1.});
        } else if (r.into_lake>=0) {
            const auto& l=b.lakes.at(r.into_lake);
            links.push_back({i,last,R+l.id,-1,-1,a.x,a.z,a.x,a.z,1.});
        }
        if (r.from_lake>=0) {
            const auto& l=b.lakes.at(r.from_lake);
            const auto& t=r.stations.front();
            require(l.out_reach==i, "lake outlet mismatch");
            links.push_back({R+l.id,-1,i,0,-1,l.outlet_x,l.outlet_z,t.x,t.z,1.});
        }
        if (r.into_cavity<0 && r.from_cavity<0) continue;
        const auto& cv=b.cavities.at(r.into_cavity);
        require(r.into_cavity==r.from_cavity && cv.id==r.into_cavity && !paired[cv.id] &&
                cv.kind==0 && cv.open_inlet && cv.open_outlet && cv.nodes.size()>=2 &&
                r.sink_station>=0 && r.sink_station<r.spring_station && r.spring_station<=last,
                "broken sink/spring pair");
        const double f=cv.flow_mean_m3s/r.stations[r.sink_station].q_mean_m3s;
        require(f>0. && f<=1., "invalid bypass fraction");
        paired[cv.id]=true;
        const auto& sink=cv.nodes.front();
        const auto& spring=cv.nodes.back();
        links.push_back({i,r.sink_station,i,r.spring_station,cv.id,sink.x,sink.z,spring.x,spring.z,f});
    }
    for (size_t i=0; i<b.cavities.size(); ++i)
        require(b.cavities[i].kind!=0 || paired[i], "unpaired underground river");
    for (size_t i=0; i<b.lakes.size(); ++i) {
        const auto& l=b.lakes[i];
        require(l.id==int(i) && (l.out_reach<0 || b.reaches.at(l.out_reach).from_lake==l.id),
                "unpaired lake outlet");
    }
    return links;
}

HydroDay storm(const LocalWaterForcing& w, size_t i) {
    const auto& p=w.rain_mm;
    // Largest shared boundary rates bounded by both neighbouring daily
    // averages. Solve the two trapezoids for the noon rate; no storm RNG.
    const double a=i ? std::min(p[i-1],p[i]) : p[i];
    const double b=i+1<p.size() ? std::min(p[i+1],p[i]) : p[i];
    return {p[i],w.temp_c[i],{a,2.*p[i]-.5*(a+b),b}};
}

double rain_rate(const HydroDay& day, double seconds) {
    const int j=seconds<D/2 ? 0 : 1;
    const double t=seconds/(D/2)-j;
    return (1.-t)*day.rate[j]+t*day.rate[j+1];
}

struct Depth { double rain=0., melt=0., fast=0., slow=0.; };

// Closed form of dS/dt = a + b*t - S/tau. The small-step series avoids
// cancellation of the first two moments for subsecond queries.
double release(double& store, double tau, double a, double b, double dt) {
    const double x=dt/tau, decay=-std::expm1(-x);
    double f=dt-tau*decay, g=.5*dt*dt-tau*f;
    if (x<.001) {
        f=dt*x*(.5-x*(1./6.-x*(1./24.-x*(1./120.-x/720.))));
        g=dt*dt*x*(1./6.-x*(1./24.-x*(1./120.-x*(1./720.-x/5040.))));
    }
    const double out=store*decay+a*f+b*g;
    store+=dt*(a+.5*b*dt)-out;
    return out;
}

Depth advance(const HydroDay& day, HydroStores& stores, double from, double until, const HydroParameters& p) {
    Depth q;
    while (from<until) {
        const double end=from<D/2 ? std::min(until,D/2) : until;
        const double dt=(end-from)/D;
        const double a=rain_rate(day,from), z=rain_rate(day,end);
        const double precip=.5*(a+z)*dt;
        q.rain+=precip;
        auto feed=[&](double start,double slope,double days) {
            q.fast+=release(stores.fast_mm,p.fast_days,(1.-p.bfi)*start,(1.-p.bfi)*slope,days);
            q.slow+=release(stores.slow_mm,p.slow_days,p.bfi*start,p.bfi*slope,days);
        };
        if (day.temp_c<=p.snow_c) {
            stores.snow_mm+=precip;
            feed(0.,0.,dt);
        } else {
            const double melt=p.melt_mm_c_day*(day.temp_c-p.snow_c);
            const double amount=std::min(stores.snow_mm,melt*dt);
            const double wet=amount==melt*dt ? dt : amount/melt;
            const double slope=(z-a)/dt;
            if (wet>0.) feed(a+melt,slope,wet);
            if (wet<dt) feed(a+slope*wet,slope,dt-wet);
            stores.snow_mm-=amount;
            q.melt+=amount;
        }
        from=end;
    }
    return q;
}
} // namespace

void HydroArea::add(const HydroCell& c) {
    if (c.lake_surface) lake_m2+=c.area_m2;
    else {
        land_m2+=c.area_m2;
        effective_m2+=double(c.area_m2)*c.runoff_ratio;
    }
}

HydroInput HydroInput::layout(const HydroSource& source) {
    const auto& b=source.body;
    HydroInput h;
    h.id_=source.id;
    h.zib_sha256_=source.zib_sha256;
    h.weather_sha256_=source.weather_sha256;
    h.grid_={b.rows,b.cols,b.x0_m,b.z0_m,b.spacing_m};
    h.params_={fast_days,slow_days,bfi,snow_c,melt_mm_c_day,kLakeLossMDay,b.mean_runoff_mm,b.mean_rain_mm,{}};
    for (uint8_t m=0; m<SUB_MAT_COUNT; ++m) h.params_.ksat_m_day[m]=subsurface_mat_ksat_m_day(m);
    h.reaches_=int32_t(b.reaches.size());
    h.transfers_=connections(b);
    for (size_t d=0; d<source.weather.rain_mm.size(); ++d) h.days_.push_back(storm(source.weather,d));
    return h;
}

void HydroInput::verify_cells(const IslandBody3D& body) const {
    const auto reference=catchments(body);
    require(cells_.size()==reference.size(),"incomplete land coverage");
    for (size_t i=0; i<cells_.size(); ++i) {
        const auto& c=cells_[i];
        const auto& e=reference[i];
        require(c.grid==e.grid,"land mask does not match terrain");
        require(c.owner==e.owner && c.station==e.station,"catchment receiver mismatch");
        require(c.elevation_m==e.elevation_m && c.slope_deg==e.slope_deg && c.area_m2==e.area_m2 &&
                c.material==e.material && c.runoff_ratio==e.runoff_ratio && c.lake_surface==e.lake_surface,
                "cell properties do not match terrain");
    }
}

HydroInput HydroInput::build(const HydroSource& source) {
    auto h=layout(source);
    h.cells_=catchments(source.body);
    h.index(source);
    h.initial_=h.moment(h.id_.start_day,h.id_.start_seconds);
    return h;
}

double HydroInput::Lake::stage(double v) const {
    return v<=0. ? floor_m : bracket_lake_curve(volume,v,ContinuousLake::high_stage_fraction).sample(level);
}
double HydroInput::Lake::surface(double v) const {
    return v<=0. ? 0. : bracket_lake_curve(volume,v,1.2).sample(area);
}
double HydroInput::Lake::outflow(double v) const {
    return lake_weir_discharge(*this,stage(v));
}

double HydroInput::reference_runoff_ratio() const {
    return yield_ratio(params_.mean_runoff_mm,params_.mean_rain_mm);
}

void HydroInput::index(const HydroSource& source) {
    const auto& b=source.body;
    for (const auto& l:b.lakes)
        lakes_.push_back({l.floor_m,l.spill_m,l.outlet_width_m,l.level_curve_m,l.vol_curve_m3,l.area_curve_m2});
    const int n=reaches_+lakes();
    areas_.resize(n+1);
    outgoing_.assign(n,-1);
    bypass_.assign(reaches_,-1);
    above_sink_m2_.assign(reaches_,0.);
    std::vector<int> degree(n,0);
    for (size_t i=0; i<transfers_.size(); ++i) {
        const auto& t=transfers_[i];
        if (t.cavity>=0) {
            bypass_.at(t.from)=int(i);
        } else {
            require(outgoing_.at(t.from)<0,"duplicate downstream receiver");
            outgoing_[t.from]=int(i);
            ++degree.at(t.to);
        }
    }
    for (int k=0; k<n; ++k) if (!degree[k]) order_.push_back(k);
    for (size_t i=0; i<order_.size(); ++i) {
        const int j=outgoing_[order_[i]];
        if (j>=0 && --degree[transfers_[j].to]==0) order_.push_back(transfers_[j].to);
    }
    require(int(order_.size())==n,"cycle in surface transfers");
    for (const auto& c:cells_) {
        areas_.at(c.owner).add(c);
        total_.add(c);
        if (c.owner<reaches_ && bypass_[c.owner]>=0 &&
            c.station<=transfers_[bypass_[c.owner]].from_station)
            above_sink_m2_[c.owner]+=double(c.area_m2)*c.runoff_ratio;
    }

    // Only day zero is inherited. ZWW1 has no antecedent series. ZWW2 uses
    // the original calendar's warm-up once, and never as playable rain.
    const auto zero=b.solve_water_moment(source.weather,0,0.);
    const double ratio=reference_runoff_ratio();
    Boundary start{{zero.snow_mm,zero.fast_mm/ratio,zero.slow_mm/ratio},zero.lake_volume_m3};
    starts_.reserve(days_.size()+1);
    starts_.push_back(start);
    HydroMoment m;
    m.lake_volume_m3=start.volume;
    for (int d=0; d<int(days_.size()); ++d) {
        advance_lakes(m,d,D);
        advance(days_[d],start.stores,0.,D,params_);
        start.volume=m.lake_volume_m3;
        starts_.push_back(start);
    }
}

HydroSupply HydroInput::interval(double t0,double t1,const HydroArea& area) const {
    require(t0>=0. && t1>=t0 && t1<=D*days_.size(),"interval outside weather");
    HydroSupply sum;
    while (t0<t1) {
        const size_t d=size_t(t0/D);
        const double base=d*D, end=std::min(t1,base+D);
        auto stores=starts_[d].stores;
        if (t0>base) advance(days_[d],stores,0.,t0-base,params_);
        const auto q=advance(days_[d],stores,t0-base,end-base,params_);
        sum.rain_mm+=q.rain;
        sum.melt_mm+=q.melt;
        sum.fast_m3+=q.fast*area.effective_m2*.001;
        sum.base_m3+=q.slow*area.effective_m2*.001;
        t0=end;
    }
    sum.rain_m3=sum.rain_mm*(area.land_m2+area.lake_m2)*.001;
    sum.lake_rain_m3=sum.rain_mm*area.lake_m2*.001;
    return sum;
}

HydroSupply HydroInput::integrate(double t0,double t1) const { return interval(t0,t1,total_); }
HydroSupply HydroInput::integrate_catchment(size_t owner,double t0,double t1) const {
    return interval(t0,t1,areas_.at(owner));
}
HydroSupply HydroInput::integrate_cell(size_t i,double t0,double t1) const {
    HydroArea a;
    a.add(cells_.at(i));
    return interval(t0,t1,a);
}

// Zero travel-time reference accounting only. An edge carries one shared
// amount, never counted as an external source. No stage propagation or SWE.
void HydroInput::route(HydroMoment& m,double yield_ms,double rain_ms,double dt) const {
    std::vector<double> incoming(areas_.size()),sink=above_sink_m2_;
    for (auto& v:sink) v*=yield_ms;
    m.transfer_m3s.resize(transfers_.size());
    m.lake_stage_m.resize(lakes());
    m.lake_outflow_m3s.resize(lakes());
    m.rim_out_m3s=yield_ms*areas_.back().effective_m2;
    m.river_out_m3s=m.unlinked_spill_m3s=m.lake_change_m3s=m.lake_loss_m3s=0.;
    for (int i:order_) {
        double q=incoming[i]+yield_ms*areas_[i].effective_m2;
        if (i>=reaches_) {
            const int l=i-reaches_;
            const auto& lake=lakes_[l];
            auto& v=m.lake_volume_m3[l];
            const double input=q+rain_ms*areas_[i].lake_m2;
            double loss=lake.surface(v)*params_.lake_loss_m_day/D;
            if (dt>0.) {
                loss=std::min(loss,input+v/dt);
                const double available=v+(input-loss)*dt;
                const double sill=bracket_lake_curve(lake.level,lake.spill_m).sample(lake.volume);
                if (available<=sill) {
                    v=std::max(0.,available);
                    q=0.;
                } else {
                    double lo=sill,hi=available;
                    for (int j=0; j<48; ++j) {
                        const double mid=.5*(lo+hi);
                        if (mid+dt*lake.outflow(mid)<available) lo=mid;
                        else hi=mid;
                    }
                    v=.5*(lo+hi);
                    q=(available-v)/dt;
                }
            } else q=lake.outflow(v);
            m.lake_outflow_m3s[l]=q;
            m.lake_stage_m[l]=lake.stage(v);
            m.lake_loss_m3s+=loss;
            m.lake_change_m3s+=input-loss-q;
        } else if (bypass_[i]>=0) {
            const int j=bypass_[i];
            const double diverted=sink[i]*transfers_[j].fraction;
            require(diverted>=0. && diverted<=q+1e-10,"bypass exceeds incoming water");
            m.transfer_m3s[j]=diverted;
            // The withdrawal rejoins this same reach before its downstream edge.
        }
        const int j=outgoing_[i];
        if (j>=0) {
            const auto& t=transfers_[j];
            m.transfer_m3s[j]=q;
            incoming[t.to]+=q;
            if (t.to<reaches_ && bypass_[t.to]>=0 && t.to_station<=transfers_[bypass_[t.to]].from_station)
                sink[t.to]+=q;
        } else if (i<reaches_) m.river_out_m3s+=q;
        else m.unlinked_spill_m3s+=q;
    }
}

void HydroInput::advance_lakes(HydroMoment& m,int d,double seconds,HydroBudget* budget) const {
    // Same six implicit weir steps as the source, anchored at midnight.
    // A partial last step never mutates a cached day boundary.
    auto stores=starts_[d].stores;
    for (double from=0.; from<seconds; from+=D/6.) {
        const double end=std::min(seconds,from+D/6.), dt=end-from;
        const auto q=advance(days_[d],stores,from,end,params_);
        route(m,(q.fast+q.slow)*.001/dt,q.rain*.001/dt,dt);
        if (budget) {
            budget->river_m3+=m.river_out_m3s*dt;
            budget->rim_m3+=m.rim_out_m3s*dt;
            budget->unlinked_spill_m3+=m.unlinked_spill_m3s*dt;
            budget->lake_loss_m3+=m.lake_loss_m3s*dt;
            const double liquid=days_[d].temp_c>params_.snow_c ? q.rain+q.melt : 0.;
            budget->land_loss_m3+=liquid*.001*(total_.land_m2-total_.effective_m2);
        }
    }
}

HydroBudget HydroInput::year_budget(size_t year) const {
    require(year<days_.size()/year_days,"year outside weather");
    const int first=int(year)*year_days, end=first+year_days;
    const auto& before=starts_[first];
    const auto& after=starts_[end];
    HydroBudget budget;
    HydroMoment m;
    m.lake_volume_m3=before.volume;
    for (int d=first; d<end; ++d) advance_lakes(m,d,D,&budget);
    for (size_t l=0; l<before.volume.size(); ++l)
        budget.lake_storage_change_m3+=after.volume[l]-before.volume[l];
    budget.snow_change_m3=(after.stores.snow_mm-before.stores.snow_mm)*.001*total_.land_m2;
    budget.groundwater_change_m3=(after.stores.fast_mm-before.stores.fast_mm+
                                after.stores.slow_mm-before.stores.slow_mm)*.001*total_.effective_m2;
    return budget;
}

HydroMoment HydroInput::moment(int d,double seconds) const {
    require(d>=0 && size_t(d)<days_.size() && seconds>=0. && seconds<=D,"moment outside weather");
    HydroMoment m;
    m.lake_volume_m3=starts_[d].volume;
    advance_lakes(m,d,seconds);
    m.stores=starts_[d].stores;
    advance(days_[d],m.stores,0.,seconds,params_);
    m.rain_mm_day=rain_rate(days_[d],seconds);
    const double base=m.stores.slow_mm/params_.slow_days;
    const double yield_ms=(m.stores.fast_mm/params_.fast_days+base)*.001/D;
    m.runoff_m3s=yield_ms*total_.effective_m2;
    m.base_m3s=base*total_.effective_m2*.001/D;
    m.lake_rain_m3s=m.rain_mm_day*total_.lake_m2*.001/D;
    route(m,yield_ms,m.rain_mm_day*.001/D,0.);
    return m;
}

} // namespace skyisle::island
