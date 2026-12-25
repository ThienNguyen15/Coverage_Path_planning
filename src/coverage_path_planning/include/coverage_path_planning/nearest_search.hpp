/* =========================================================================
    nearest_search.hpp, nearest surface cell queries behind a PCL-free
    interface

    1. NearestSurface
       - kd-tree over the fine cell centres, built once per model
       - nearest() returns the index and distance of the closest cell
   ========================================================================= */
#pragma once

#include <memory>
#include <vector>
#include <Eigen/Dense>

namespace coverage {

/* =========================================================================
    NearestSurface, closest fine cell to a position

    - Owned by SurfaceModel, queried by the sampler from one thread, for the
      clearance and for the aim of the uniform shell
   ========================================================================= */
class NearestSurface {
public:
    // Construction
    NearestSurface();
    ~NearestSurface();
    NearestSurface(const NearestSurface&) = delete;
    NearestSurface& operator=(const NearestSurface&) = delete;
    void build(const std::vector<Eigen::Vector3f>& points);

    // Main API
    bool nearest(const Eigen::Vector3d& query, int& index, double& distance) const;

private:
    // State
    struct Impl;
    std::unique_ptr<Impl> impl_{nullptr};       // direct init, Impl is incomplete here
};

}  // namespace coverage
