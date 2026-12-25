/* =========================================================================
    enhanced_planner.hpp, viewpoints, tour and motion planned together

    1. SmoothFlight
       - Trajectory through given viewpoints with the work of its fit and the
         limits read back from the finished flight

    2. EnhancedPlan
       - Viewpoints in flight order, the search that chose them, the flight
         through them and the coverage they reach

    3. EnhancedPlanner
       - prepare checks its part of the config and groups the fine patches
       - Starts from the sampled viewpoints, the matrix and one plan of
         CoveragePlanner, which stays as it is
       - plan searches the viewpoints and their order together, then fits the
         trajectory through them
       - Every step is open on its own, so coverage_bench can leave one out
         and measure what it is worth

    4. flightOrder, stopsInOrder
       - A tour of CoveragePlanner as candidate indices from the start on,
         and the viewpoints of such an order
   ========================================================================= */
#pragma once

#include "coverage_path_planning/camera.hpp"
#include "coverage_path_planning/planner.hpp"
#include "coverage_path_planning/leg_cost.hpp"
#include "coverage_path_planning/evaluator.hpp"
#include "coverage_path_planning/trajectory.hpp"
#include "coverage_path_planning/visibility.hpp"
#include "coverage_path_planning/flight_model.hpp"
#include "coverage_path_planning/joint_search.hpp"
#include "coverage_path_planning/surface_model.hpp"
#include "coverage_path_planning/trajectory_cost.hpp"

#include <memory>
#include <string>
#include <vector>
#include <cstdint>

namespace coverage {

/* =========================================================================
    SmoothFlight, one flight without stops through a list of viewpoints

    - Produced by EnhancedPlanner, read by FlightTimeline and coverage_bench
   ========================================================================= */
struct SmoothFlight {
    bool ok = false;
    std::string error = "";
    FlightRequest request;
    FlightTrajectory trajectory;
    TrajectoryStats stats;
    FlightCheck check;
    int detours = 0;                            // legs led around the structure on the path grid
    int unresolved = 0;                         // legs that need a detour but have none
    double ms = 0.0;                            // detours, distances and fit, without the check
};


/* =========================================================================
    EnhancedPlan, everything the enhanced method produced for one seed

    - Built by EnhancedPlanner::plan, read by coverage_bench and by
      coverage_viz_node
   ========================================================================= */
struct EnhancedPlan {
    bool ok = false;                            // a cover with a flight that keeps its clearance
    std::string error = "";
    std::vector<Viewpoint> stops;               // in flight order
    double detail_ms = 0.0;                     // visibility of the fine patches
    JointPlan search;
    SmoothFlight flight;
    CoverageResult coverage;
    OverlapResult overlap;
    CoverageResult fc_planner;
};


/* =========================================================================
    EnhancedPlanner, joint search and smooth flight on top of a base plan

    - Built once per prepared CoveragePlanner, which has to outlive it
    - Read-only after prepare
   ========================================================================= */
class EnhancedPlanner {
public:
    // Construction
    explicit EnhancedPlanner(const CoveragePlanner& base);
    bool prepare(std::string& error);

    // Main API
    EnhancedPlan plan(const RunResult& run, const std::vector<int>& start_order) const;
    DetailCover detailCover(const std::vector<Viewpoint>& views) const;
    LegCost legCost(const std::vector<Viewpoint>& views, double photo_speed) const;
    JointSearchOptions searchOptions() const;
    SmoothFlight fly(const std::vector<Viewpoint>& stops) const;
    const MotionLimits& limits() const { return limits_; }
    int detailPatches() const { return int(detail_patches_.size()); }
    double prepareMs() const { return prepare_ms_; }

private:
    // Internal helpers
    void routeLegs(const std::vector<Viewpoint>& stops, SmoothFlight& flight) const;

    // State
    const CoveragePlanner* base_ = nullptr;
    MotionLimits limits_;
    std::vector<Patch> detail_patches_;
    std::vector<int64_t> detail_cells_;         // surface cells in every fine patch
    std::unique_ptr<VisibilityChecker> detail_vis_ = nullptr;
    double prepare_ms_ = 0.0;
};


/* =========================================================================
    Tours of CoveragePlanner read as orders of the joint search
   ========================================================================= */
std::vector<int> flightOrder(const RunResult& run, const CoverSolution& cover,
                             const TourResult& tour);
std::vector<Viewpoint> stopsInOrder(const std::vector<Viewpoint>& views,
                                    const std::vector<int>& order);

}  // namespace coverage
