/* =========================================================================
    visibility.hpp, visibility conditions and the sparse visibility matrix

    1. CoverMatrix
       - Sparse 0/1 matrix A, rows are patches and columns are candidates
       - Columns in CSC order from the visibility stage, rows in CSR order
         from buildRows for the set cover solvers
       - Every row list and column list is sorted ascending

    2. VisibilityStats
       - Language independent counters of the visibility stage

    3. VisibilityChecker
       - Rules R1 to R4 tested from the cheapest to the most expensive,
         R4 is the 3D-DDA on the fine occupancy bits
       - Tests the patches of the model or another grouping of its cells
       - Spatial hash over the patch representatives with cell edge d_max,
         a viewpoint only tests the patches of its neighbouring hash cells
       - buildMatrix computes one column per viewpoint in an OpenMP loop,
         a column depends only on its viewpoint so the matrix does not
         depend on the thread count
   ========================================================================= */
#pragma once

#include "coverage_path_planning/camera.hpp"
#include "coverage_path_planning/config.hpp"
#include "coverage_path_planning/spatial_hash.hpp"
#include "coverage_path_planning/surface_model.hpp"

#include <vector>
#include <cstdint>
#include <Eigen/Dense>

namespace coverage {

/* =========================================================================
    CoverMatrix, which candidate sees which patch

    - Produced by VisibilityChecker, consumed by every set cover solver
   ========================================================================= */
struct CoverMatrix {
    int rows = 0;                               // patches
    int cols = 0;                               // candidates
    std::vector<int64_t> col_start;             // column j owns col_rows from col_start[j]
    std::vector<int> col_rows;
    std::vector<int64_t> row_start;             // row i owns row_cols from row_start[i]
    std::vector<int> row_cols;

    int64_t nnz() const { return int64_t(col_rows.size()); }
    int columnSize(int j) const { return int(col_start[j + 1] - col_start[j]); }
    int rowSize(int i) const { return int(row_start[i + 1] - row_start[i]); }
    void buildRows();
    int maxColumn() const;
    int coverableRows() const;
};


/* =========================================================================
    VisibilityStats, counters reported next to the stage time

    - Filled by buildMatrix and by the sampler, summed over threads
   ========================================================================= */
struct VisibilityStats {
    uint64_t pairs_tested = 0;                  // pairs inside the hash neighbourhood
    uint64_t dda_calls = 0;                     // pairs that passed R1 to R3
    uint64_t dda_steps = 0;                     // cells stepped by the DDA

    void add(const VisibilityStats& o)
    {
        pairs_tested += o.pairs_tested;
        dda_calls += o.dda_calls;
        dda_steps += o.dda_steps;
    }
};


/* =========================================================================
    VisibilityChecker, the four visibility conditions of the report

    - Built once per patch size by CoveragePlanner, used by the sampler,
      the matrix stage and the coverage evaluator, and by EnhancedPlanner on
      its finer patches
    - The patch list has to outlive the checker
   ========================================================================= */
class VisibilityChecker {
public:
    // Construction
    VisibilityChecker(const SurfaceModel& model, const CameraModel& camera,
                      const PlannerConfig& cfg);
    VisibilityChecker(const SurfaceModel& model, const std::vector<Patch>& patches,
                      const CameraModel& camera, const PlannerConfig& cfg);

    // Main API
    bool visible(const Eigen::Vector3d& eye, const Eigen::Matrix3d& rot,
                 const Eigen::Vector3d& target, const Eigen::Vector3d& normal,
                 const Eigen::Vector3i& target_cell, VisibilityStats& stats) const;
    bool seesPatch(const Viewpoint& v, int patch, VisibilityStats& stats) const;
    CoverMatrix buildMatrix(const std::vector<Viewpoint>& views, VisibilityStats& stats) const;
    double maxRange() const { return d_max_; }

private:
    // State
    const SurfaceModel* model_ = nullptr;
    const std::vector<Patch>* patches_ = nullptr;
    CameraModel camera_;
    double d_max_ = 0.0;
    double d_min_sq_ = 0.0;
    double d_max_sq_ = 0.0;
    double cos_incidence_ = 1.0;
    int skip_ = 0;
    int threads_ = 1;
    SpatialHash patch_hash_;
};

}  // namespace coverage
