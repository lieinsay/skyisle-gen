#pragma once
#include <cstddef>
#include <vector>

namespace skyisle::island {
// Volumes are solid gravel. Strip widths in probability space are shares of
// the actual water discharge, ordered from one surveyed bank to the other.
class ReachGravelLoad {
public:
    explicit ReachGravelLoad(std::size_t bins);
    void reset(double incoming);
    bool advance(std::size_t offset, const std::vector<double>& share,
                 const std::vector<double>& capacity, const std::vector<double>& mobile,
                 double side_input, double dt, bool retain_lanes);
    std::vector<double> exchange;
    double outflow=0.;
private:
    std::vector<double> previous_edges, previous_cumulative, incoming;
    bool first=true;
};
}
