/* =========================================================================
    safe_path.hpp, collision checks and grid paths between viewpoints

    1. PathGrid
       - Coarse grid over the surface box, the start point and a margin of
         the camera range, a cell is free when its centre keeps the path
         clearance to every fine cell and to the ground
       - With the clearance checked by validate, a straight move between
         two free neighbour cells cannot cut a fine surface cell
       - Free cells are labelled by connected component, a position is
         reachable when its cell lies in the component of the start, so a
         grid path exists between any two reachable positions
       - segmentBlocked walks the fine occupancy bits along a segment and
         also refuses an endpoint below the ground
       - segmentOpen asks for more, every coarse cell on the segment has to
         be free and connected to the start
       - pathLength attaches both ends to nearby free cells through
         unblocked segments, then runs A* on the free cells with the
         neighbours of a cube and the straight line heuristic
       - Read-only after build, safe to share between OpenMP threads
   ========================================================================= */
#pragma once

#include "coverage_path_planning/config.hpp"
#include "coverage_path_planning/surface_model.hpp"

#include <vector>
#include <cstdint>
#include <Eigen/Dense>

namespace coverage {

/* =========================================================================
    PathGrid, free space around the structure

    - Built by CoveragePlanner, the sampler asks which positions the UAV can
      reach, the tour evaluation asks for blocked edges and their detours,
      the leg cost asks which legs stay in the open cells
   ========================================================================= */
class PathGrid {
public:
    // Construction
    void build(const SurfaceModel& model, const PlannerConfig& cfg);

    // Main API
    bool reachable(const Eigen::Vector3d& p) const;
    bool segmentBlocked(const Eigen::Vector3d& a, const Eigen::Vector3d& b) const;
    bool segmentOpen(const Eigen::Vector3d& a, const Eigen::Vector3d& b) const;
    double pathLength(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                      std::vector<Eigen::Vector3d>* path, bool& ok) const;
    int64_t cellCount() const { return int64_t(free_.size()); }
    int64_t freeCount() const { return free_count_; }
    int64_t reachableCount() const { return reachable_count_; }
    int componentCount() const { return component_count_; }
    bool startAttached() const { return start_component_ >= 0; }

private:
    // Internal helpers
    void labelComponents(const Eigen::Vector3d& start);
    int attach(const Eigen::Vector3d& p) const;
    Eigen::Vector3d centerOf(int index) const;
    Eigen::Vector3i cellIndexOf(const Eigen::Vector3d& p) const;
    Eigen::Vector3i unflatten(int index) const;
    int flatten(const Eigen::Vector3i& c) const;

    // State
    const SurfaceModel* model_ = nullptr;
    double edge_ = 1.0;
    Eigen::Vector3d origin_ = Eigen::Vector3d::Zero();
    Eigen::Vector3i dims_ = Eigen::Vector3i::Zero();
    std::vector<char> free_;
    int64_t free_count_ = 0;
    std::vector<int> component_;                // label per cell, minus one when blocked
    int component_count_ = 0;
    int start_component_ = -1;                  // minus one when the start has no free cell
    int64_t reachable_count_ = 0;               // cells in the component of the start
    bool has_ground_ = false;
    double ground_z_ = 0.0;
};

}  // namespace coverage
