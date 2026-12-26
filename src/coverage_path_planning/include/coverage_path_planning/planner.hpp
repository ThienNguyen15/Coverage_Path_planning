/* =========================================================================
    planner.hpp, pipeline G from the fine cells to the evaluated tours

    1. RunOptions
       - Extra work asked by the benchmark or the viewer

    2. PrepareStats, TourResult, CoverSolution, GreedyVariant, RunResult
       - Everything one run measures, coverage_bench writes it to CSV and
         coverage_viz_node draws it

    3. CoveragePlanner
       - prepare loads the model once, groups the patches, builds the
         path grid and loads the FC-Planner cloud, every step timed
       - run samples, builds the matrix, solves the cover by greedy and
         by ILP, then per cover builds the distance matrix, the tours, the
         bounds, the repaired paths, the coverage and the overlap
       - run is const and keeps no state between calls, so runs with the
         same seed give the same candidates and the same covers

    4. warnStage, peakRssMb
       - Warning on stderr for a stage over the time budget
       - Largest memory the process has held so far
   ========================================================================= */
#pragma once

#include "coverage_path_planning/tsp.hpp"
#include "coverage_path_planning/camera.hpp"
#include "coverage_path_planning/config.hpp"
#include "coverage_path_planning/sampler.hpp"
#include "coverage_path_planning/evaluator.hpp"
#include "coverage_path_planning/safe_path.hpp"
#include "coverage_path_planning/set_cover.hpp"
#include "coverage_path_planning/visibility.hpp"
#include "coverage_path_planning/surface_model.hpp"

#include <memory>
#include <string>
#include <vector>
#include <cstdint>
#include <Eigen/Dense>

namespace coverage {

/* =========================================================================
    RunOptions, extra work of one run, off by default

    - Set by coverage_bench and coverage_viz_node
   ========================================================================= */
struct RunOptions {
    bool greedy_variants = false;               // time naive, lazy and bucket on the same matrix
    bool keep_paths = false;                    // keep the flown polyline of every tour edge
    bool keep_matrix = false;                   // keep the visibility matrix in the result
};


/* =========================================================================
    PrepareStats, one-off work per model and patch size
   ========================================================================= */
struct PrepareStats {
    int64_t cells = 0;
    int patches = 0;
    int64_t grid_cells = 0;
    int64_t grid_free = 0;
    int grid_components = 0;                    // connected components of the free cells
    int64_t grid_reachable = 0;                 // free cells connected to the start
    int64_t fc_points = 0;
    size_t occupancy_bytes = 0;
    double load_ms = 0.0;
    double patch_ms = 0.0;
    double grid_ms = 0.0;
    double fc_load_ms = 0.0;
};


/* =========================================================================
    TourResult, one tour over the start and one cover

    - order lists nodes, node 0 is the start and node t + 1 is the t-th
      chosen candidate of the cover
    - The start asks for no camera pose, so its two edges add no yaw change
   ========================================================================= */
struct TourResult {
    bool ok = false;
    std::vector<int> order;
    double length = 0.0;                        // under the Euclidean matrix of the solver
    double length_euclid = 0.0;
    double length_safe = 0.0;                   // blocked edges replaced by grid paths
    int blocked_edges = 0;
    int unresolved_edges = 0;                   // blocked edges without a grid path
    double flight_time = 0.0;                   // stop at every viewpoint
    double flight_time_lb = 0.0;                // safe length over the top speed
    int heading_turns = 0;                      // flight direction changes above the turn angle
    int yaw_turns = 0;                          // camera yaw changes above the turn angle
    double yaw_total_deg = 0.0;                 // camera yaw summed over the viewpoints
    double ms = 0.0;                            // tour solver time
    double safe_ms = 0.0;                       // blocked edge repair time
    double start_length = 0.0;                  // nearest neighbour tour before 2-opt
    uint64_t passes = 0;
    uint64_t moves = 0;
    std::string error = "";
    std::vector<std::vector<Eigen::Vector3d>> legs;
};


/* =========================================================================
    CoverSolution, one cover and everything computed on it
   ========================================================================= */
struct CoverSolution {
    bool ok = false;                            // covers every coverable patch
    std::vector<int> chosen;                    // candidate indices
    double ms = 0.0;
    uint64_t gain_evaluations = 0;
    int pruned = 0;
    bool ilp_optimal = false;
    double ilp_bound = 0.0;
    double ilp_gap = 0.0;
    double matrix_ms = 0.0;
    double mst = 0.0;
    double double_tree = 0.0;
    double exact_length = 0.0;
    double exact_bound = 0.0;
    bool exact_optimal = false;
    std::string exact_method = "";
    double exact_ms = 0.0;
    TourResult nn_2opt;
    TourResult lkh;
    CoverageResult coverage;                    // fine cells, incidence limit included
    OverlapResult overlap;                      // filled on request
    CoverageResult fc_planner;                  // FC-Planner scoring on its cloud
};


/* =========================================================================
    GreedyVariant, one greedy algorithm timed on the matrix of the run
   ========================================================================= */
struct GreedyVariant {
    std::string name = "";
    CoverResult result;
    int size_pruned = 0;
    bool same_as_lazy = false;                  // identical selection sequence
};


/* =========================================================================
    RunResult, everything one seed produced

    - sampleAndMatrix stops after the matrix and keeps it, run fills the
      covers and drops the matrix unless asked to keep it
   ========================================================================= */
struct RunResult {
    uint64_t seed = 0;
    int patches = 0;
    int candidates = 0;
    int64_t nnz = 0;
    int delta = 0;
    int coverable = 0;
    double sample_ms = 0.0;
    double visibility_ms = 0.0;
    double lp_bound = 0.0;
    bool lp_ok = false;
    double lp_ms = 0.0;
    double peak_rss_mb = 0.0;
    SampleStats sample_stats;
    VisibilityStats vis_stats;
    std::vector<Viewpoint> views;
    CoverMatrix matrix;
    std::vector<GreedyVariant> greedy_variants;
    CoverSolution greedy;
    CoverSolution ilp;
    bool has_ilp = false;
};


/* =========================================================================
    CoveragePlanner, owner of the model and of every per-model structure

    - Built by coverage_bench and coverage_viz_node from one config, read by
      EnhancedPlanner
   ========================================================================= */
class CoveragePlanner {
public:
    // Construction
    explicit CoveragePlanner(const PlannerConfig& cfg);
    bool prepare(std::string& error);

    // Main API
    RunResult run(uint64_t seed, const RunOptions& opt) const;
    RunResult sampleAndMatrix(uint64_t seed) const;
    void evaluateTour(TourResult& tour, const std::vector<Viewpoint>& stops,
                      bool keep_paths) const;
    std::vector<Eigen::Vector3d> tourNodes(const std::vector<Viewpoint>& stops) const;
    void scoreViews(const std::vector<Viewpoint>& stops, CoverageResult& coverage,
                    OverlapResult& overlap, CoverageResult& fc_planner) const;
    const PlannerConfig& config() const { return cfg_; }
    const CameraModel& camera() const { return camera_; }
    const SurfaceModel& model() const { return model_; }
    const PathGrid& grid() const { return grid_; }
    const VisibilityChecker& visibility() const { return *vis_; }
    const PrepareStats& prepareStats() const { return prep_; }
    std::string lkhBinary() const;

private:
    // Internal helpers
    void finishCover(CoverSolution& sol, const std::vector<Viewpoint>& views, uint64_t seed,
                     const RunOptions& opt) const;

    // State
    PlannerConfig cfg_;
    CameraModel camera_;
    SurfaceModel model_;
    PathGrid grid_;
    std::unique_ptr<VisibilityChecker> vis_ = nullptr;
    std::unique_ptr<ViewpointSampler> sampler_ = nullptr;
    std::vector<Eigen::Vector3f> fc_cloud_;
    PrepareStats prep_;
};


/* =========================================================================
    Budget warning of one stage and the memory of the process
   ========================================================================= */
void warnStage(const char* stage, double ms);
double peakRssMb();

}  // namespace coverage
