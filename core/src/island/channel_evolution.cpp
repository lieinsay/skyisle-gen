#include "skyisle/island/channel_evolution.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace skyisle::island {
namespace {
constexpr double gravity = 9.81, submerged_density = 1.65;
struct Geometry { double area, radius, top; };
Geometry geometry(const ChannelSection& s, double depth) {
    const double area = s.width * depth + s.side_slope * depth * depth;
    const double perimeter = s.width + 2 * depth * std::hypot(1.0, s.side_slope);
    return {area, area / perimeter, s.width + 2 * s.side_slope * depth};
}
double froude2(const ChannelSection& s, double depth) {
    const auto a = geometry(s, depth);
    return s.flow * s.flow * a.top / (gravity * a.area * a.area * a.area);
}
double critical(const ChannelSection& s) {
    double low = 1e-9, high = 1;
    while (froude2(s, high) > 1) high *= 2;
    for (int k = 0; k < 60; ++k) {
        const double mid = (low + high) * .5;
        if (froude2(s, mid) > 1) low = mid; else high = mid;
    }
    return (low + high) * .5;
}
double friction(const ChannelSection& s, double depth, double n) {
    const auto a = geometry(s, depth);
    return std::pow(n * s.flow / (a.area * std::pow(a.radius, 2.0 / 3)), 2);
}
double head(const ChannelSection& s, double depth) {
    const auto a = geometry(s, depth);
    return s.bed + depth + std::pow(s.flow / a.area, 2) / (2 * gravity);
}
void validate(const std::vector<ChannelSection>& s, double n, bool allow_zero = false) {
    if (s.size() < 2 || !(n > 0) || !std::isfinite(n))
        throw std::invalid_argument("channel: need sections and finite positive roughness");
    for (size_t k = 0; k < s.size(); ++k) {
        const auto& x = s[k];
        for (double v : {x.station, x.bed, x.rock, x.width, x.bank_top, x.side_slope, x.flow, x.grain})
            if (!std::isfinite(v)) throw std::invalid_argument("channel: non-finite input");
        if (!(x.width >= 0 && (x.width > 0 || x.side_slope > 0)
              && (allow_zero ? x.flow >= 0 : x.flow > 0) && x.grain > 0 && x.side_slope >= 0
              && x.rock <= x.bed && x.bed <= x.bank_top)
            || (k && !(x.station > s[k-1].station)))
            throw std::invalid_argument("channel: inconsistent source section");
    }
}
std::vector<double> cells(const std::vector<ChannelSection>& s) {
    std::vector<double> length(s.size());
    length.front() = .5 * (s[1].station - s[0].station);
    length.back() = .5 * (s.back().station - s[s.size()-2].station);
    for (size_t k = 1; k+1 < s.size(); ++k)
        length[k] = .5 * (s[k+1].station - s[k-1].station);
    return length;
}
}

ChannelProfile channel_profile(const std::vector<ChannelSection>& s, double n) {
    validate(s, n);
    ChannelProfile p;
    const int count = static_cast<int>(s.size());
    p.depth.assign(count, -1);
    p.friction.assign(count, 0);
    p.area.assign(count, 0);
    p.radius.assign(count, 0);
    p.depth.back() = critical(s.back());
    p.first = count - 1;
    for (int k = count - 2; k >= 0; --k) {
        const double dx = s[k+1].station - s[k].station;
        const double downstream_head = head(s[k+1], p.depth[k+1]);
        const double downstream_friction = friction(s[k+1], p.depth[k+1], n);
        auto residual = [&](double y) {
            return head(s[k], y) - downstream_head
                 - dx * .5 * (downstream_friction + friction(s[k], y, n));
        };
        double low = critical(s[k]), high = std::max(1.0, 2 * low);
        if (residual(low) > 1e-9) break; // A subcritical branch cannot cross this control.
        while (residual(high) < 0 && high < 1e5) high *= 2;
        if (!std::isfinite(residual(high)) || residual(high) < 0) break;
        for (int iteration = 0; iteration < 60; ++iteration) {
            const double mid = (low + high) * .5;
            if (residual(mid) > 0) high = mid; else low = mid;
        }
        p.depth[k] = (low + high) * .5;
        p.first = k;
    }
    for (int k = p.first; k < count; ++k) {
        const auto a = geometry(s[k], p.depth[k]);
        p.area[k] = a.area;
        p.radius[k] = a.radius;
        p.friction[k] = friction(s[k], p.depth[k], n);
    }
    return p;
}

ChannelEvolution evolve_channel(const std::vector<ChannelSection>& initial, double n,
                                double porosity, double supply, double seconds, double max_step,
                                const std::vector<RockSection>& rock) {
    validate(initial, n);
    if (!(porosity >= 0 && porosity < 1 && supply >= 0 && seconds >= 0 && max_step > 0)
        || !std::isfinite(seconds + max_step + supply))
        throw std::invalid_argument("channel: invalid duration, sediment supply or porosity");
    ChannelEvolution out;
    out.sections = initial;
    if (!rock.empty() && rock.size()!=initial.size())
        throw std::invalid_argument("channel rock: material count differs from sections");
    auto materials=rock;
    for(size_t k=0;k<rock.size();++k) {
        const auto& r=rock[k]; const auto& s=initial[k];
        const double top=s.width+2*s.side_slope*(s.bank_top-s.bed);
        if (!(r.minimum_rock_z<=s.rock && r.max_top_width>=top-1e-8
              && r.bank_coarse_fraction>=0 && r.bank_coarse_fraction<=1 && r.bank_loose_depth>=0)
            || !std::isfinite(r.minimum_rock_z+r.max_top_width+r.bank_coarse_fraction+r.bank_loose_depth))
            throw std::invalid_argument("channel rock: invalid material or bank boundary");
        saltation_abrasion(0,s.grain,0,0,r.abrasion); // Validate SI material even without tools.
        if(k>0 && k+1<rock.size() && !r.joints.geometry_known) ++out.missing_joints;
        if(r.joints.geometry_known) plucking_check(0,1,0,r.joints);
    }
    const auto dx = cells(initial);
    std::vector<double> volumes(initial.size()), floors(initial.size()), floor_width(initial.size());
    const double solid = 1 - porosity;
    for (size_t k = 0; k < initial.size(); ++k) {
        const auto& s = initial[k];
        const double top_width = s.width + 2 * s.side_slope * (s.bank_top - s.bed);
        const double apex = s.side_slope > 0 ? s.bank_top - top_width / (2*s.side_slope) : s.rock;
        floors[k] = std::max(s.rock, apex);
        floor_width[k] = std::max(0.0, top_width - 2*s.side_slope*(s.bank_top-floors[k]));
        const double thickness = s.bed - floors[k];
        volumes[k] = (floor_width[k]*thickness + s.side_slope*thickness*thickness) * dx[k] * solid;
    }
    const auto start_volumes = volumes;
    out.status = "complete";
    while (out.elapsed_seconds < seconds) {
        const auto water = channel_profile(out.sections, n);
        if (water.first != 0) { out.status = "unsupported_flow_transition"; break; }
        std::vector<double> capacity(initial.size(), 0);
        double dt = std::min(max_step, seconds - out.elapsed_seconds);
        for (size_t k = 1; k+1 < initial.size(); ++k) {
            const auto& s = out.sections[k];
            // MPM bed load for a single non-cohesive representative grain.
            const double theta = water.radius[k] * water.friction[k] / (submerged_density * s.grain);
            capacity[k] = 8 * std::sqrt(submerged_density * gravity * std::pow(s.grain, 3))
                        * std::pow(std::max(0.0, theta - .047), 1.5) * s.width;
        }
        if (out.steps >= 1000000) { out.status = "step_budget_exceeded"; break; }
        auto trial = out.sections;
        auto trial_volumes = volumes;
        auto trial_floors=floors, trial_width=floor_width;
        auto trial_materials=materials;
        double abrasion=0, plucked=0, bank=0, bank_bulk=0, fines=0;
        double incoming = 0;
        bool accepted = false;
        std::string failure = "step_budget_exceeded";
        for (int attempt = 0; attempt < 32 && dt >= 1e-6; ++attempt) {
            trial = out.sections;
            trial_volumes = volumes;
            trial_floors=floors; trial_width=floor_width; trial_materials=materials;
            abrasion=plucked=bank=bank_bulk=fines=0;
            incoming = supply;
            double factor = 1;
            for (size_t k = 1; k+1 < initial.size(); ++k) {
                const double outgoing = std::min(capacity[k], incoming + volumes[k] / dt);
                trial_volumes[k] += (incoming - outgoing) * dt;
                // Rock is exposed only after the pre-existing mobile inventory
                // has gone. Newly failed bank debris becomes next-step bedload.
                if (!materials.empty() && volumes[k]<1e-10 && trial_volumes[k]<1e-10
                    && std::fabs(out.sections[k].bed-out.sections[k].rock)<1e-8) {
                    const auto& s=out.sections[k]; const auto& r=materials[k];
                    const double shear=1000*gravity*water.radius[k]*water.friction[k];
                    const double wear=s.width>0 ? saltation_abrasion(shear,s.grain,
                        outgoing/s.width,capacity[k]/s.width,r.abrasion) : 0;
                    double pluck_rate=0;
                    const double angle=std::atan((out.sections[k-1].bed-out.sections[k+1].bed)
                        /(out.sections[k+1].station-out.sections[k-1].station));
                    const auto check=plucking_check(shear,water.depth[k],angle,r.joints);
                    if(check.supported && (check.lifting||check.sliding) && r.joints.available_depth>0) {
                        if(!r.joints.export_verified || !(r.joints.clearance_seconds>0)) {
                            failure="plucking_requires_block_clearance"; factor=0; break;
                        }
                        pluck_rate=std::min(r.joints.height/r.joints.clearance_seconds,
                                           r.joints.available_depth/dt);
                    }
                    double room=std::max(0.0,s.rock-r.minimum_rock_z);
                    if(r.relax_banks && s.side_slope>0) {
                        const double top=s.width+2*s.side_slope*(s.bank_top-s.bed);
                        room=std::min(room,std::max(0.0,(r.max_top_width-top)/(2*s.side_slope)));
                    } else if(s.side_slope>0) room=std::min(room,s.width/(2*s.side_slope));
                    const double requested=(wear+pluck_rate)*dt;
                    if(requested>room+1e-10) {
                        failure="rock_or_bank_boundary_requires_refresh";
                        factor=std::min(factor,.9*room/requested);
                    }
                    const double cut=std::min(requested,room);
                    const double rock_allowance=.1*std::max(.1,water.depth[k]);
                    if(cut>rock_allowance) factor=std::min(factor,.9*rock_allowance/cut);
                    const double top_depth=s.bank_top-s.bed;
                    // Fixed edges narrow the floor. Relaxed banks retreat at
                    // the supplied stable slope, preserving the floor width.
                    const double footprint=r.relax_banks ? s.width*cut
                        : s.width*cut-s.side_slope*cut*cut;
                    const double rock_volume=std::max(0.0,footprint)*dx[k];
                    const double wear_fraction=requested>0 ? wear*dt/requested : 0;
                    abrasion+=rock_volume*wear_fraction;
                    plucked+=rock_volume*(1-wear_fraction);
                    fines+=rock_volume*wear_fraction;
                    const double wedge=r.relax_banks
                        ? (2*s.side_slope*top_depth*cut+s.side_slope*cut*cut)*dx[k] : 0;
                    const double loose_wedge=r.relax_banks
                        ? 2*s.side_slope*std::min(top_depth,r.bank_loose_depth)*cut*dx[k] : 0;
                    const double bank_solid=wedge-porosity*loose_wedge;
                    bank_bulk+=wedge; bank+=bank_solid;
                    fines+=bank_solid*(1-r.bank_coarse_fraction);
                    trial_volumes[k]+=bank_solid*r.bank_coarse_fraction;
                    trial[k].rock=s.rock-cut;
                    trial_floors[k]=trial[k].rock;
                    trial_width[k]=r.relax_banks ? s.width : std::max(0.0,s.width-2*s.side_slope*cut);
                    trial_materials[k].joints.available_depth=std::max(0.0,r.joints.available_depth-cut);
                }
                const double area = std::max(0.0, trial_volumes[k]) / (dx[k]*solid);
                const double thickness = area > 0
                    ? 2*area/(trial_width[k] + std::sqrt(trial_width[k]*trial_width[k] + 4*trial[k].side_slope*area))
                    : 0;
                trial[k].bed = trial_floors[k] + thickness;
                trial[k].width = trial_width[k] + 2*trial[k].side_slope*thickness;
                const double change = trial[k].bed - out.sections[k].bed;
                const double allowance = .1 * std::max(.1, water.depth[k]);
                if (std::fabs(change) > allowance)
                    factor = std::min(factor, .9*allowance/std::fabs(change));
                if (trial[k].bed > trial[k].bank_top) {
                    failure = "bank_deposition_requires_lateral_geometry";
                    const double room = trial[k].bank_top - out.sections[k].bed;
                    factor = std::min(factor, .5*std::max(0.0, room)/change);
                }
                incoming = outgoing;
            }
            if (factor < 1) { dt *= factor; continue; }
            // Both end sections are fixed external controls. Resolve a
            // possible new hydraulic control before accepting any bed change.
            if (channel_profile(trial, n).first != 0) {
                failure = "unsupported_flow_transition";
                dt *= .5;
                continue;
            }
            accepted = true;
            break;
        }
        if (!accepted) { out.status = failure; break; }
        out.sections = std::move(trial);
        volumes = std::move(trial_volumes);
        floors=std::move(trial_floors); floor_width=std::move(trial_width);
        materials=std::move(trial_materials);
        out.abrasion_m3+=abrasion; out.plucked_m3+=plucked;
        out.bank_eroded_m3+=bank; out.fines_export_m3+=fines;
        out.bank_eroded_bulk_m3+=bank_bulk;
        out.supply_m3 += supply * dt;
        out.export_m3 += incoming * dt;
        out.elapsed_seconds += dt;
        ++out.steps;
    }
    for (size_t k = 0; k < volumes.size(); ++k) out.stored_change_m3 += volumes[k] - start_volumes[k];
    out.residual_m3 = out.supply_m3+out.abrasion_m3+out.bank_eroded_m3
                   -out.export_m3-out.fines_export_m3-out.stored_change_m3;
    // Detached blocks leave only under the explicitly verified export boundary;
    // they cancel the plucked rock source and are recorded separately above.
    return out;
}
ChannelFlow channel_flow(const std::vector<ChannelSection>& s, double n,
                         const std::vector<double>& initial_depth,
                         double max_seconds, double tolerance, double outlet_depth) {
    validate(s,n,true);
    const size_t count = s.size();
    if (initial_depth.size()!=count || !(max_seconds>0 && tolerance>0)
        || !std::isfinite(max_seconds+tolerance+outlet_depth))
        throw std::invalid_argument("channel flow: invalid initial state or budget");
    const auto dx = cells(s);
    std::vector<ChannelSection> face(count+1);
    face.front()=s.front(); face.back()=s.back();
    for (size_t k=1;k<count;++k) {
        face[k]=s[k];
        face[k].bed=std::max(s[k-1].bed,s[k].bed);
        face[k].width=.5*(s[k-1].width+s[k].width);
        face[k].side_slope=.5*(s[k-1].side_slope+s[k].side_slope);
    }
    auto pressure=[](const ChannelSection& x,double y) {
        return .5*x.width*y*y+x.side_slope*y*y*y/3;
    };
    auto depth=[](const ChannelSection& x,double area) {
        return area>0 ? 2*area/(x.width+std::sqrt(x.width*x.width+4*x.side_slope*area)) : 0;
    };
    std::vector<double> A(count), Q(count), y(count), eta(count), lateral(count);
    double initial_volume=0, wave_time=0;
    for(size_t k=0;k<count;++k) {
        if (!(initial_depth[k]>0) || !std::isfinite(initial_depth[k]))
            throw std::invalid_argument("channel flow: need finite positive initial depth");
        A[k]=geometry(s[k],initial_depth[k]).area;
        Q[k]=s[k].flow;
        initial_volume+=A[k]*dx[k];
        const double l=k ? .5*(s[k-1].flow+s[k].flow) : s.front().flow;
        const double r=k+1<count ? .5*(s[k].flow+s[k+1].flow) : s.back().flow;
        lateral[k]=(r-l)/dx[k];
        const double c=std::sqrt(gravity*A[k]/geometry(s[k],initial_depth[k]).top);
        wave_time+=dx[k]/std::max(.1,std::fabs(Q[k]/A[k])+c);
    }
    struct Flux { double mass, momentum; };
    auto flux=[&](const ChannelSection& f,double e1,double u1,double e2,double u2) {
        const double h1=std::max(0.0,e1-f.bed), h2=std::max(0.0,e2-f.bed);
        const auto g1=geometry(f,h1),g2=geometry(f,h2);
        const double a1=g1.area,a2=g2.area,q1=u1*a1,q2=u2*a2;
        const double c1=a1>0 ? std::sqrt(gravity*a1/g1.top) : 0;
        const double c2=a2>0 ? std::sqrt(gravity*a2/g2.top) : 0;
        const double lo=std::min({0.0,u1-c1,u2-c2}), hi=std::max({0.0,u1+c1,u2+c2});
        const double f1=q1*u1+gravity*pressure(f,h1), f2=q2*u2+gravity*pressure(f,h2);
        if (hi==lo) return Flux{0,0};
        return Flux{(hi*q1-lo*q2+lo*hi*(a2-a1))/(hi-lo),
                    (hi*f1-lo*f2+lo*hi*(q2-q1))/(hi-lo)};
    };
    ChannelFlow out;
    out.status="time_budget_exceeded";
    const double tail=outlet_depth>=0 ? outlet_depth : critical(s.back());
    std::vector<Flux> F(count+1);
    std::vector<double> An(count),Qn(count);
    double settled=0;
    while(out.elapsed_seconds<max_seconds && out.steps<2000000) {
        double dt=max_seconds-out.elapsed_seconds;
        for(size_t k=0;k<count;++k) {
            y[k]=depth(s[k],A[k]); eta[k]=s[k].bed+y[k];
            const double u=A[k]>1e-12 ? Q[k]/A[k] : 0;
            const auto g=geometry(s[k],y[k]);
            const double c=A[k]>0 ? std::sqrt(gravity*A[k]/g.top) : 0;
            dt=std::min(dt,.4*dx[k]/std::max(.01,std::fabs(u)+c));
        }
        const double h0=y.front();
        F.front()={s.front().flow,s.front().flow*s.front().flow/std::max(A.front(),1e-12)
                   +gravity*pressure(s.front(),h0)};
        for(size_t k=1;k<count;++k)
            F[k]=flux(face[k],eta[k-1],A[k-1]>1e-12?Q[k-1]/A[k-1]:0,
                              eta[k],A[k]>1e-12?Q[k]/A[k]:0);
        const double at=geometry(s.back(),tail).area;
        F.back()=flux(face.back(),eta.back(),Q.back()/std::max(A.back(),1e-12),
                     s.back().bed+tail,s.back().flow/std::max(at,1e-12));
        bool accepted=false;
        for(int retry=0;retry<30 && dt>1e-9;++retry) {
            accepted=true;
            for(size_t k=0;k<count;++k) {
                An[k]=A[k]-dt*(F[k+1].mass-F[k].mass)/dx[k]+dt*lateral[k];
                if (!(An[k]>=0) || !std::isfinite(An[k])) {accepted=false;break;}
                const double yl=std::max(0.0,eta[k]-face[k].bed);
                const double yr=std::max(0.0,eta[k]-face[k+1].bed);
                const double source=gravity*(pressure(face[k+1],yr)-pressure(face[k],yl))/dx[k];
                double q=Q[k]-dt*(F[k+1].momentum-F[k].momentum)/dx[k]+dt*source;
                if(lateral[k]<0 && A[k]>1e-12) q+=dt*lateral[k]*Q[k]/A[k];
                if(An[k]>1e-12) {
                    const auto g=geometry(s[k],depth(s[k],An[k]));
                    const double c=dt*gravity*n*n/(An[k]*std::pow(g.radius,4.0/3));
                    Qn[k]=2*q/(1+std::sqrt(1+4*c*std::fabs(q)));
                } else Qn[k]=0;
                if(!std::isfinite(Qn[k])) {accepted=false;break;}
            }
            if(accepted) break;
            dt*=.5;
        }
        if(!accepted) {out.status="invalid_flow_step";break;}
        out.max_stage_rate=0;
        double flux_error=0;
        for(size_t k=0;k<count;++k) {
            out.max_stage_rate=std::max(out.max_stage_rate,std::fabs(depth(s[k],An[k])-y[k])/dt);
            const double target=k+1<count ? .5*(s[k].flow+s[k+1].flow) : s.back().flow;
            flux_error=std::max(flux_error,std::fabs(F[k+1].mass-target)/std::max(1.0,target));
            out.lateral_m3+=dt*lateral[k]*dx[k];
        }
        out.inflow_m3+=dt*F.front().mass;
        out.outflow_m3+=dt*F.back().mass;
        out.elapsed_seconds+=dt; ++out.steps;
        A.swap(An); Q.swap(Qn);
        settled=(out.max_stage_rate<tolerance && flux_error<.002) ? settled+dt : 0;
        if(out.elapsed_seconds>4*wave_time && settled>100) {out.status="steady";break;}
    }
    out.depth.resize(count);
    double final_volume=0;
    for(size_t k=0;k<count;++k) {
        out.depth[k]=depth(s[k],A[k]);
        final_volume+=A[k]*dx[k];
    }
    out.discharge=std::move(Q);
    out.storage_change_m3=final_volume-initial_volume;
    out.residual_m3=out.inflow_m3+out.lateral_m3-out.outflow_m3-out.storage_change_m3;
    return out;
}
} // namespace skyisle::island
