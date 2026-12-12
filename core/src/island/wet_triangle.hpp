#pragma once

#include <algorithm>

namespace skyisle::island {

// 着色器在三角形内线性插值带符号水深。等深线平行切出相似三角形，
// 两条边的截取比例之积就是面积份额。先排序，避免等深边参与除法。
struct WetTriangle {
    double lo, mid, hi;

    WetTriangle(double a, double b, double c) : lo(a), mid(b), hi(c) {
        if (lo > mid) std::swap(lo, mid);
        if (mid > hi) std::swap(mid, hi);
        if (lo > mid) std::swap(lo, mid);
    }

    double fraction_above(double threshold) const {
        if (hi <= threshold) return 0.;
        if (lo >= threshold) return 1.;
        if (mid <= threshold)
            return (hi - threshold) / (hi - lo) * ((hi - threshold) / (hi - mid));
        return 1. - (threshold - lo) / (hi - lo) * ((threshold - lo) / (mid - lo));
    }

    // max(0, 水深) 在整个水平投影上的平均值。干三角形的负积分须从全三角形扣除。
    double mean_positive_depth() const {
        if (hi <= 0.) return 0.;
        if (lo >= 0.) return (lo + mid + hi) / 3.;
        const double wet = fraction_above(0.);
        return mid <= 0. ? hi * wet / 3. : (lo * wet + mid + hi) / 3.;
    }
};

} // namespace skyisle::island
