/* =========================================================================
    evaluator.hpp, final coverage and overlap of a viewpoint set

    1. CoverageResult
       - Ratio, covered and total point counts and the stage time

    2. surfaceCoverage
       - Visibility conditions of the planner, incidence limit included, on
         every fine cell with the normal of that cell
       - Spatial hash over the views with cell edge d_max, a cell tests its
         nearby views in list order and stops at the first success
       - On request keeps, per cell, the position in the view list of the
         first view that covers it or minus one

    3. OverlapResult, viewOverlap
       - Same conditions, but a cell tests every nearby view, so it counts
         the cells seen at all, the cells seen twice or more and all
         sightings, slower than surfaceCoverage and asked for separately

    4. fcPlannerCoverage
       - Coverage the way FC-Planner scores it, on its own point cloud, one
         image per view split evenly in the tangent of the angle, the
         nearest point of every pixel counts as seen, ties go to the lower
         point index, no incidence limit
       - One image buffer per thread, a view writes only the pixels it
         touches and clears them afterwards
   ========================================================================= */
#pragma once

#include "coverage_path_planning/camera.hpp"
#include "coverage_path_planning/visibility.hpp"
#include "coverage_path_planning/surface_model.hpp"

#include <vector>
#include <cstdint>
#include <Eigen/Dense>

namespace coverage {

/* =========================================================================
    CoverageResult, share of the points that at least one view covers

    - Returned by both coverage measures, read by coverage_bench and by
      coverage_viz_node
   ========================================================================= */
struct CoverageResult {
    double ratio = 0.0;
    int64_t covered = 0;
    int64_t total = 0;
    std::vector<int> first_view;                // filled by surfaceCoverage on request
    double ms = 0.0;
};


/* =========================================================================
    OverlapResult, how often the views repeat a cell

    - Returned by viewOverlap, coverage_bench turns the counts into ratios
   ========================================================================= */
struct OverlapResult {
    int64_t covered = 0;                        // cells seen by at least one view
    int64_t repeated = 0;                       // cells seen by two views or more
    int64_t sightings = 0;                      // views summed over the cells
    double ms = 0.0;
};


/* =========================================================================
    Coverage and overlap of the viewpoints of one set cover
   ========================================================================= */
CoverageResult surfaceCoverage(const SurfaceModel& model, const VisibilityChecker& vis,
                               const std::vector<Viewpoint>& views, int threads, bool keep_map);
OverlapResult viewOverlap(const SurfaceModel& model, const VisibilityChecker& vis,
                          const std::vector<Viewpoint>& views, int threads);
CoverageResult fcPlannerCoverage(const std::vector<Eigen::Vector3f>& points,
                                 const CameraModel& camera, double max_dist,
                                 const std::vector<Viewpoint>& views, int threads);

}  // namespace coverage
