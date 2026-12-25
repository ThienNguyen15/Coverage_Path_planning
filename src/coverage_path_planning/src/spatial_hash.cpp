/* =========================================================================
    spatial_hash.cpp, counting sort of points into a dense uniform grid

    1. SpatialHash::build
       - Counts per cell, prefix sums, then a fill pass over the points
       - Points keep their input order inside a cell, so visits are
         deterministic
   ========================================================================= */
#include "coverage_path_planning/spatial_hash.hpp"

#include <cmath>
#include <algorithm>

namespace coverage {

void SpatialHash::build(const std::vector<Eigen::Vector3d>& points, double cell)
{
    cell_ = cell;
    start_.clear();
    items_.clear();
    if (points.empty())
        return;

    // Size the grid on the bounding box of the points
    Eigen::Vector3d lo = points.front();
    Eigen::Vector3d hi = points.front();
    for (const Eigen::Vector3d& p : points) {
        lo = lo.cwiseMin(p);
        hi = hi.cwiseMax(p);
    }
    origin_ = lo;
    for (int a = 0; a < 3; ++a)
        dims_[a] = int(std::floor((hi[a] - lo[a]) / cell_)) + 1;
    const int cells = dims_.x() * dims_.y() * dims_.z();

    // Count, prefix sum, then fill in input order
    std::vector<int> owner(points.size());
    start_.assign(size_t(cells) + 1, 0);
    for (size_t i = 0; i < points.size(); ++i) {
        const Eigen::Vector3i c = cellIndex(points[i]);
        owner[i] = (c.z() * dims_.y() + c.y()) * dims_.x() + c.x();
        ++start_[owner[i] + 1];
    }
    for (int c = 0; c < cells; ++c)
        start_[c + 1] += start_[c];
    std::vector<int> fill(start_.begin(), start_.end() - 1);
    items_.resize(points.size());
    for (size_t i = 0; i < points.size(); ++i)
        items_[fill[owner[i]]++] = int(i);
}


Eigen::Vector3i SpatialHash::cellIndex(const Eigen::Vector3d& p) const
{
    Eigen::Vector3i c;
    for (int a = 0; a < 3; ++a) {
        const double t = std::floor((p[a] - origin_[a]) / cell_);
        c[a] = int(std::max(-2.0, std::min(t, double(dims_[a]) + 1.0)));
    }
    return c;
}

}  // namespace coverage
