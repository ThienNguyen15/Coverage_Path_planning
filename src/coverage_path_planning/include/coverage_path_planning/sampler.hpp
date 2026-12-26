/* =========================================================================
    sampler.hpp, candidate viewpoints around the surface

    1. SampleStats
       - Draw and rejection counters of one sampling run

    2. ViewpointSampler
       - normal_offset puts the camera near the reversed patch normal at a
         random distance, first one seed per patch in random order, then a
         fill that draws patches in proportion to their cell count
       - A rigid camera may see its patch off the image centre, inside a
         band of the vertical field, a gimbal camera sees it on the axis
       - uniform_shell draws positions in the bounding box inflated by
         d_max and looks at the nearest surface cell, the baseline strategy
       - A candidate is kept only when it is valid, the UAV can reach it
         from the start and it sees the patch or cell it was aimed at
       - One std::mt19937_64 per run used sequentially, so the candidate
         set depends only on the seed and not on the thread count
   ========================================================================= */
#pragma once

#include "coverage_path_planning/camera.hpp"
#include "coverage_path_planning/config.hpp"
#include "coverage_path_planning/safe_path.hpp"
#include "coverage_path_planning/visibility.hpp"
#include "coverage_path_planning/surface_model.hpp"

#include <random>
#include <vector>
#include <cstdint>
#include <Eigen/Dense>

namespace coverage {

/* =========================================================================
    SampleStats, why draws were kept or rejected

    - Filled by ViewpointSampler, written to the CSV files by coverage_bench
   ========================================================================= */
struct SampleStats {
    uint64_t draws = 0;
    uint64_t rejected_clearance = 0;            // too close to the surface or the ground
    uint64_t rejected_reach = 0;                // no flight path from the start
    uint64_t rejected_visibility = 0;           // valid position that misses its own target
    int seeded_patches = 0;                     // patches that received a seed candidate
    VisibilityStats visibility;
};


/* =========================================================================
    ViewpointSampler, step 1 of the pipeline

    - Built per patch size by CoveragePlanner, its candidates feed the
      visibility matrix
   ========================================================================= */
class ViewpointSampler {
public:
    // Construction
    ViewpointSampler(const SurfaceModel& model, const VisibilityChecker& vis,
                     const PathGrid& grid, const PlannerConfig& cfg);

    // Main API
    std::vector<Viewpoint> sample(uint64_t seed, SampleStats& stats) const;

private:
    // Internal helpers
    bool normalOffset(int patch, std::mt19937_64& rng, Viewpoint& out, SampleStats& stats) const;
    bool uniformShell(std::mt19937_64& rng, Viewpoint& out, SampleStats& stats) const;
    bool flyablePosition(const Eigen::Vector3d& x, int& nearest, double& distance,
                         SampleStats& stats) const;
    double aimPitch(double pitch) const;

    // State
    const SurfaceModel* model_ = nullptr;
    const VisibilityChecker* vis_ = nullptr;
    const PathGrid* grid_ = nullptr;
    PlannerConfig cfg_;
    double cos_cone_ = 1.0;
    double pitch_fixed_ = 0.0;
    double pitch_min_ = 0.0;
    double pitch_max_ = 0.0;
    double aim_band_ = 0.0;                     // elevation band of a rigid ray around the pitch
    Eigen::Vector3d shell_lo_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d shell_hi_ = Eigen::Vector3d::Zero();
};

}  // namespace coverage
