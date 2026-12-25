/* =========================================================================
    distance_field.hpp, smooth distance to the surface for the trajectory

    1. DistanceField
       - Exact distances on a fine lattice around the surface, computed when
         a query first needs them, trilinear in between, so the value and
         its gradient are cheap enough for every sample of every iteration
       - Lattice stored in blocks, a block farther from the surface than the
         limit holds nothing and answers with the limit at once
       - The ground is one more surface when the model has one
   ========================================================================= */
#pragma once

#include "coverage_path_planning/config.hpp"
#include "coverage_path_planning/surface_model.hpp"

#include <vector>
#include <Eigen/Dense>

namespace coverage {

/* =========================================================================
    DistanceField, distance to the structure up to a limit

    - Built by CoveragePlanner for one flight, read by TrajectoryCost, the
      exact distance also by the check of a finished flight
    - Fills itself while it is read, one thread at a time
   ========================================================================= */
class DistanceField {
public:
    // Construction
    DistanceField(const SurfaceModel& model, const PlannerConfig& cfg, double limit);

    // Main API
    double at(const Eigen::Vector3d& p, Eigen::Vector3d& gradient);
    double exact(const Eigen::Vector3d& p) const;

private:
    // Internal helpers
    double surfaceDistance(const Eigen::Vector3d& p, Eigen::Vector3d& gradient);
    double corner(int block, const Eigen::Vector3i& base, int x, int y, int z);
    int blockIndex(const Eigen::Vector3i& b) const;

    // State
    const SurfaceModel* model_ = nullptr;
    double limit_ = 0.0;
    bool has_ground_ = false;
    double ground_z_ = 0.0;
    Eigen::Vector3d origin_ = Eigen::Vector3d::Zero();
    Eigen::Vector3i dims_ = Eigen::Vector3i::Zero();    // blocks per axis
    std::vector<int> slot_;                     // place of a block in values_, or its state
    std::vector<float> values_;                 // corners of the filled blocks
};

}  // namespace coverage
