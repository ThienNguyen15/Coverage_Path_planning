/* =========================================================================
    spatial_hash.hpp, uniform grid over points for fixed-radius queries

    1. SpatialHash
       - Dense grid with cell edge equal to the query radius over the
         bounding box of the points, filled by a counting sort in O(n)
       - forEachNear visits the points of the query cell and of its face,
         edge and corner neighbours, callers still test the exact distance
       - Read-only after build, safe to share between OpenMP threads
   ========================================================================= */
#pragma once

#include <vector>
#include <Eigen/Dense>

namespace coverage {

/* =========================================================================
    SpatialHash, points bucketed for queries of one radius

    - Holds the patches for the visibility matrix, the views for the
      coverage of the cells and the cloud for the FC-Planner scoring
   ========================================================================= */
class SpatialHash {
public:
    // Construction
    void build(const std::vector<Eigen::Vector3d>& points, double cell);

    // Main API
    template <typename Visit>
    void forEachNear(const Eigen::Vector3d& query, Visit&& visit) const
    {
        if (start_.empty())
            return;
        const Eigen::Vector3i c = cellIndex(query);
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const Eigen::Vector3i n = c + Eigen::Vector3i(dx, dy, dz);
                    if ((n.array() < 0).any() || (n.array() >= dims_.array()).any())
                        continue;
                    const int flat = (n.z() * dims_.y() + n.y()) * dims_.x() + n.x();
                    for (int k = start_[flat]; k < start_[flat + 1]; ++k)
                        visit(items_[k]);
                }
            }
        }
    }

private:
    // Internal helpers
    Eigen::Vector3i cellIndex(const Eigen::Vector3d& p) const;

    // State
    double cell_ = 1.0;
    Eigen::Vector3d origin_ = Eigen::Vector3d::Zero();
    Eigen::Vector3i dims_ = Eigen::Vector3i::Zero();
    std::vector<int> start_;
    std::vector<int> items_;
};

}  // namespace coverage
