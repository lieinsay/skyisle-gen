#pragma once
#include <algorithm>
#include <cmath>
#include "island_body_river.hpp"

namespace skyisle::island::banks {

// 高程及其对世界水平坐标的一阶导数。对截断和分段只传播被选一侧的导数。
struct Field {
    double v, x, z;
    Field(double a=0.,double dx=0.,double dz=0.) : v(a),x(dx),z(dz) {}
};
inline Field operator+(Field a,Field b) {return {a.v+b.v,a.x+b.x,a.z+b.z};}
inline Field operator-(Field a,Field b) {return {a.v-b.v,a.x-b.x,a.z-b.z};}
inline Field operator*(Field a,Field b) {return {a.v*b.v,a.x*b.v+a.v*b.x,a.z*b.v+a.v*b.z};}
inline Field operator/(Field a,Field b) {
    const double q=a.v/b.v;
    return {q,(a.x-q*b.x)/b.v,(a.z-q*b.z)/b.v};
}
inline Field min(Field a,Field b) {return a.v<b.v ? a : b;}
inline Field max(Field a,Field b) {return a.v>b.v ? a : b;}
inline Field clamp(Field a,Field l=0.,Field h=1.) {return min(max(a,l),h);}
inline Field abs(Field a) {return a.v<0. ? 0.-a : a;}
inline Field smooth(Field a) {a=clamp(a);return a*a*(3.-2.*a);}
inline Field smoother(Field a) {a=clamp(a);return a*a*a*(10.+a*(6.*a-15.));}
inline Field sine(Field a) {const double d=std::cos(a.v);return {std::sin(a.v),d*a.x,d*a.z};}
inline Field length(Field a,Field b) {
    const double d=std::hypot(a.v,b.v);
    return d>0. ? Field{d,(a.v*a.x+b.v*b.x)/d,(a.v*a.z+b.v*b.z)/d} : Field{};
}
// 湖水更新和下伏隔水层共同限制的碳酸盐溶蚀。只取成湖后已连通的低点
// 的连续支撑，离岸以原始淹深控制。支撑半径略大于核心间距，重叠处不叠加侵蚀。
inline Field solution_depth(const StratRec& s, Field top, Field surface, Field soil, Field skeleton,
                            Field x, Field z, const std::vector<uint64_t>& codes,
                            const std::vector<ContinuousLake>& lakes) {
    const Field rock = surface - soil;
    if (!s.on || s.bed_marl <= 0. || s.bed_lime <= 0. || s.scale <= 0. ||
        lith_at(rock.v, top.v, skeleton.v, s) != LI_LIME) return {};
    const Field d = (top - rock) / s.scale;
    const double period = s.bed_lime + s.bed_marl;
    const double cycle = std::floor((std::max(s.t_cap, d.v) - s.t_cap + s.bed_phase) / period);
    double base = s.t_cap - s.bed_phase + cycle * period + s.bed_lime;
    if (d.v < s.t_cap && base <= s.t_cap) base = s.t_cap;
    // 岛缘可能在首层泥灰岩前已被骨架截去，末层也可能直接接辉长岩。
    // 此时只有细粒湖泥连续封底的悬栖湖允许溶蚀，不能把岩层凭空延伸。
    // 层顶初露时沿厚度逐渐起效。灰岩帽与首层灰岩贯通时不重复衰减。
    const double roof = base - s.bed_lime;
    const Field exposure = roof <= s.t_cap ? Field(1.) : smooth((d - roof) * s.scale / 1.5);
    const Field marl = base < s.t_sed ? smooth((top - base*s.scale - skeleton) / 2.) : Field{};
    const Field seal = exposure * (marl + (1.-marl)*smooth((soil - .25) / .65));
    const Field limit = max(skeleton, top - std::min(base, s.t_sed)*s.scale);
    const Field available = max(0., rock - limit - 2.);
    Field result, coverage;
    int last = -1;
    for (const auto code : codes) {
        const int id = int(code >> 32);
        const auto& lake = lakes[id];
        if (surface.v >= lake.spill_m) continue;
        const auto& c = lake.core_pts[uint32_t(code)];
        const Field dx = x-c[0], dz = z-c[1];
        const Field r2 = dx*dx + dz*dz;
        if (r2.v >= 80.*80.) continue;
        if (id != last) { last = id; coverage = {}; }
        coverage = coverage + (1.-coverage) * (1.-smooth((r2 - 32.*32.) / (80.*80.-32.*32.)));
        // 在 20 万年的成谷时间窗，按有效交换水柱每年最多 1 m、净携带
        // 60 mg/L、灰岩密度 2700 kg/m³ 估算上限。滞水湖由更新量限制。
        const double area = lake.core_pts.size() * 56.*56.;
        const double flushing = lake.mean_inflow_m3s * (336.*86400.) / area;
        const double corrosion = 200000. * .060 / 2700. * flushing / (flushing + 4.);
        const Field inundation = lake.spill_m - surface;
        const Field potential = seal * coverage * corrosion * smooth(inundation / 1.25);
        result = max(result, min(available, potential));
    }
    return result;
}

inline Field ramp(Field width,Field mean) {return clamp(mean/max(.01,width),.01,.20);}
inline Field shape(Field u,Field r) {
    if (u.v>=r.v && u.v<=1.-r.v) return (u-.5*r)/(1.-r);
    const Field t=clamp((u.v<.5 ? u : 1.-u)/r);
    const Field foot=r*t*t*t*(1.-.5*t)/(1.-r);
    return u.v<.5 ? foot : 1.-foot;
}

// 微地形仅在有沉积空间的河漫滩、浅埋地下水滩地和覆土坡脚显现。
// 以板块走向为局部基，三个非平行波组刻画短脊、浅槽和阶地，米制尺度与 LOD 无关。
inline Field terrace(Field x,Field z,Field soil,Field alluvium,Field water_gap,Field grade,Field coast,
                     double angle,double phase) {
    const Field low=(1.-smooth((grade-.04)/.10))*max(smooth(alluvium/.30),1.-smooth((water_gap-1.)/3.));
    const Field foot=smooth((grade-.12)/.10)*(1.-smooth((grade-.23)/.16));
    const Field support=max(low,foot)*smooth((soil-.12)/.4)*smooth(coast/32.);
    if (support.v<=0.) return {};
    const double c=std::cos(angle),s=std::sin(angle);
    const Field along=c*x+s*z,across=c*z-s*x;
    const Field amp=clamp(.16*soil,.10,.40)*support;
    return amp*(.54*sine(.1428*across+.0476*along+phase)+.30*sine(.2513*along-.1257*across+2.*phase)
        +.16*sine(.3636*across+.3636*along-phase));
}

struct Bank {
    Field half,center,shoulder,plain_side,hard,bend,grain;
    bool outside;
};

// 造床总宽和深泓不变。弯道把岸肩向冲刷侧推移，凸岸随粗粒滞留而宽展。
// 砂砾尺度取归档的 D50，弯曲强度取按有符号曲率及槽宽计算的偏心率。
inline Bank section(Field width,Field flood,Field asymmetry,Field d50,Field hard,bool positive,Field open) {
    const Field half=.5*width,center=.56*half*asymmetry;
    const Field grain=d50/(d50+32.);
    // 偏心达到最大值的 3/4 时深泓已偏出半槽宽的四成，凸岸上滩由堆积坡控制，
    // 避免再把深槽的平均坡降混进成熟点坝。缓弯仍连续过渡。
    const Field bend=open*smooth(abs(asymmetry)/(.75*.46));
    const bool outside=(positive ? asymmetry.v : -asymmetry.v)>0.;
    const Field shift=half*asymmetry*(.19+.21*grain)*bend;
    const Field shoulder=half+(positive ? shift : 0.-shift);
    const Field plain=.5*(flood-width)*(1.-(outside ? .45 : -.45)*bend*(1.-.5*grain));
    return {half,center,shoulder,plain,hard,bend,grain,outside};
}

struct Channel {
    Field y,weight;
    double bar,bank;
};

inline Field scarp_width(const Bank &b,Field base,Field r) {
    const Field grade=(1.-b.hard)*(.404+.221*b.grain)+b.hard*(1.+1.14*b.grain);
    return clamp(base/max(.001,grade),r,1.);
}
inline Field bar_toe(Field r) {return clamp(.5+2.*r,.55,.72);}

inline Channel channel(const Bank &b,Field n,Field floor,Field depth,Field mean,Field flood,Field open,bool compound) {
    const bool positive=n.v>b.center.v;
    const Field side=max(.01,b.shoulder+(positive ? 0.-b.center : b.center));
    const Field distance=abs(n-b.center);
    const Field offset=distance-side;
    const Field bar=b.outside ? Field{} : b.bend*(1.-b.hard);
    if (offset.v<=0.) {
        const Field u=distance/side;
        const Field r=ramp(side,mean);
        Field y=shape(u,r);
        // 冲刷侧把落差集中到土岸或基岩能支撑的陡坎。大部分落差位于坎身，
        // 两端保留连续坡脚与坡肩。中段坡度由落差、可用宽度和材料共同限制。
        const Field base=depth/(side*(1.-r));
        if (compound && base.v>0.) {
            // 内槽在约六成槽宽处转入缓滩。保留平岸高、深泓及岸脚切线。
            // 以内坡剩余的稳定坡度决定展平槽底的幅度，陡岸与尖灭河口平顺退回。
            const Field toe=.55+.15*b.grain;
            const Field core=clamp(u/toe);
            const Field blend=open*(1.-b.bend)*clamp((.67-base)/.67);
            y=y*(1.-blend*(1.-core)*(1.-core));
        }
        if (b.outside && depth.v>0.) {
            const Field band=scarp_width(b,base,r);
            const Field steep=shape(clamp(.5+(u-.5)/band),r);
            y=y+open*b.bend*(steep-y);
        } else if (base.v>0.) {
            // 侧向堆积使点坝上部转缓，较深处仍留过水槽。
            const Field target=.070+.106*b.grain;
            // 沙砾坝的上部坡降独立于槽深。把其余落差放入靠近槽底的水下坡，
            // 两段都在岸肩平滑转平，保留原深泓、平岸高和实际可用岸宽。
            const Field toe=bar_toe(r);
            const Field lower=shape(min(1.,u/toe),r);
            y=y+open*bar*clamp(1.-target/base)*(lower-y);
        }
        return {floor+depth*y,1.,bar.v,y.v};
    }
    const Field outer=max(.01,.5*flood+10.-b.shoulder);
    const Field grade=.09+.29*b.hard;
    const Field span=max(1.,b.half);
    const Field t=min(1.,offset/span);
    const Field rise=grade*(span*t*t*t*(1.-.5*t)+max(0.,offset-span));
    // 限于既有洪泛查询范围，在滩外缘回接母床。
    const Field lateral=min(outer,max(1.,b.plain_side+10.));
    return {floor+depth+rise,1.-smoother(offset/lateral),bar.v,1.};
}

// 用投影正交方程求弧参数梯度，保留首尾径向端盖。
struct Profile {
    Field width,flood,mean,depth,floor,center,grain,left,right,open,bank_y;
    Bank side(bool positive) const {
        return section(width,flood,center,grain,positive ? left : right,positive,open);
    }
};

inline Profile profile(const RiverStation &a,const RiverStation &b,Field f,Field radial,
                       const ContinuousLake *lake,bool inlet) {
    const auto mix=[&](double u,double v){return u+(v-u)*f;};
    Profile p{mix(a.w_bf_m,b.w_bf_m),mix(a.w_fp_m,b.w_fp_m),mix(a.d_bf_m,b.d_bf_m),
        mix(a.d_max_m,b.d_max_m),mix(a.z_thalweg,b.z_thalweg),mix(a.asymmetry,b.asymmetry)*radial,
        mix(a.d50_mm,b.d50_mm),mix(a.hard_left,b.hard_left),mix(a.hard_right,b.hard_right),
        1.,mix(a.z_orig,b.z_orig)};
    // 受水湖消落滩沿用河口展开曲线，只有脱离湖面控制后才形成弯道陡坎。
    if (inlet && lake && p.depth.v>0.) p.open=smooth((p.bank_y-lake->spill_m)/p.depth);
    return p;
}

inline Field mouth(const Profile &p,Field n,Field side,Field grad,bool compound) {
    const Field span=min(.5*side,.5*(p.flood-p.width)+10.);
    const Field r=ramp(side,p.mean),offset=.5*side*r;
    if (span.v<=3.*offset.v || abs(n).v>=span.v) return {};
    const Field slope=p.depth/(side*(1.-r)),t=n/span;
    const Field shoulder=slope*(.25*span*(1.-t)*(1.-t)-offset*smooth(.5*(1.-t)));
    const Field bound=.25*slope*(1.-3.*offset/span),roll=1.-abs(t);
    Field correction=clamp(grad,0.-bound,bound);
    if (compound) {
        // 三角洲的冲淤扇向两肩展宽时，随断面坡降平缓过渡。
        // 只在扇缘滚降区抵消横向母床偏斜，保留两侧谷壁与硬岩。
        const Field grade=slope*(.5-.75*offset/span);
        const Field apron=clamp(grade,.040,.045);
        correction=clamp(grad+grade-apron,0.-.48*slope,.48*slope);
    }
    const Field original=n.v<0. ? p.depth*(1.-shape(1.+n/side,r)) : Field{};
    return smooth((span-3.*offset)/offset)*(shoulder+correction*n*roll*roll-original);
}

inline Field carve(const ContinuousReach &reach,int sid,double fraction,double lateral,const RiverCurvePoint &axis,
                   Field x,Field z,Field base,Field grade_x,Field grade_z,const ContinuousLake *lake,Field relief,
                   double &weight,double &alluvium,double &valley,uint8_t &zone,bool compound=false) {
    const auto &a=reach.stations[sid],&b=reach.stations[sid+1];
    const auto ex=x.v-axis.x,ez=z.v-axis.z;
    const double den=axis.dx*axis.dx+axis.dz*axis.dz-ex*axis.ddx-ez*axis.ddz;
    const bool cap=(sid==0 && fraction==0.) || (sid+2==int(reach.stations.size()) && fraction==1.);
    const Field f=cap || den<=1.e-10 ? Field(fraction) : Field(fraction,axis.dx/den,axis.dz/den);
    const Field dt=f-fraction;
    const Field dx=axis.dx+axis.ddx*dt,dz=axis.dz+axis.ddz*dt;
    const Field speed=max(.000001,length(dx,dz));
    const Field rx=x-(axis.x+axis.dx*dt),rz=z-(axis.z+axis.dz*dt);
    const Field across=(dx*rz-dz*rx)/speed;
    Field n=across,radial=1.;
    if (cap) {
        n=length(rx,rz)*(lateral<0. ? -1. : 1.);
        if (abs(n).v>1.e-6) radial=clamp(abs(across/n));
    }
    n.v=lateral;
    const auto p=profile(a,b,f,radial,lake,reach.into_lake>=0);
    const auto side=p.side(n.v>.28*p.center.v*p.width.v);
    const auto end=cap ? 1.-smooth(abs((rx*dx+rz*dz)/speed)/max(1.,.5*p.width)) : Field(1.);
    const auto c=channel(side,n,p.floor,p.depth,p.mean,p.flood,p.open,compound && !reach.is_ephemeral);
    const Field w=c.weight*end;
    weight=w.v;
    if (w.v<=0.) {valley=0.;zone=0;return base;}
    const Field edge=abs(n)-side.shoulder;
    Field bed=c.y+relief*p.open*smooth(edge/max(1.,p.mean));
    if (lake) {
        const double flood=lake->level_curve_m.back();
        const auto expose=smoother((p.bank_y-flood)/(lake->natural_flood_ceiling_m()-flood));
        bed=bed+(1.-expose)*(base-p.bank_y);
        if (p.open.v<1.) {
            const Field gradient=(dx*grade_z-dz*grade_x)/speed;
            const Field dist=side.half+(n.v<side.center.v ? side.center : 0.-side.center);
            bed=bed-mouth(p,abs(n)-side.half,dist,n.v<0. ? 0.-gradient : gradient,compound)*
                (1.-p.open)*(1.-side.hard)*radial;
        }
    }
    const double cover=std::max(0.,p.floor.v-(a.z_rock_bed+fraction*(b.z_rock_bed-a.z_rock_bed)));
    const double sediment=cover+(.42-cover)*c.bank+.38*c.bar*p.mean.v*c.bank*(1.-c.bank);
    const double hard=side.hard.v*smooth(c.bank/.35).v;
    alluvium=std::max(0.,sediment+hard*(.05-sediment))*c.weight.v;
    zone=edge.v<=0. ? 1 : (edge.v<side.plain_side.v ? 2 : 0);
    valley=end.v*(edge.v<=0. ? 2.-c.bank : 1.-smoother(edge/max(2.,.35*side.half)).v);
    return base-w*max(0.,base-bed);
}
} // namespace skyisle::island::banks
