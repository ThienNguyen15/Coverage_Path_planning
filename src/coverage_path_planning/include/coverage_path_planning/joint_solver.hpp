/* =========================================================================
    joint_solver.hpp, exact optimum of cover plus tour on tiny instances

    1. CoverTour
       - One minimal cover with its optimal tour from the start node

    2. enumerateMinimalCovers
       - Every subset of the candidates, capped in candidate count, the
         cover test runs on row bitsets built from the subset without its
         lowest member
       - A subset is minimal when no single removal still covers
       - Optimal tour of every minimal cover by Held-Karp, so the best
         entry for a given lambda is the joint optimum, an optimal joint
         solution can always use a minimal cover

    3. bestJoint
       - Index of the entry with the least tour length plus lambda times
         the cover size, minus one when the list is empty

    4. JointTour, solveJointTour
       - Cover and tour of least flight time under LegCost, where the time
         of a viewpoint depends on the nodes before and after it
       - Subset dynamic programme over the visited viewpoints and the last
         two of them, over every cover, since a viewpoint nobody needs can
         save time at the corners
   ========================================================================= */
#pragma once

#include "coverage_path_planning/tsp.hpp"
#include "coverage_path_planning/leg_cost.hpp"
#include "coverage_path_planning/visibility.hpp"

#include <string>
#include <vector>

namespace coverage {

/* =========================================================================
    CoverTour, one minimal cover and its shortest tour

    - Produced by enumerateMinimalCovers, consumed by bestJoint and by the
      two-phase experiment of coverage_bench
   ========================================================================= */
struct CoverTour {
    std::vector<int> chosen;                    // candidate indices, ascending
    std::vector<int> tour;                      // node order, node j + 1 is candidate j
    double length = 0.0;
};


/* =========================================================================
    Exact joint solver, false with a message in error over its size limits
   ========================================================================= */
bool enumerateMinimalCovers(const CoverMatrix& a, const DistanceMatrix& d, int hk_max,
                            std::vector<CoverTour>& out, std::string& error);
int bestJoint(const std::vector<CoverTour>& covers, double lambda);


/* =========================================================================
    JointTour, plan of least flight time without stops

    - Produced by solveJointTour, the search experiment of coverage_bench
      measures the joint search against it
   ========================================================================= */
struct JointTour {
    std::vector<int> order;                     // start node first, then the viewpoints
    double time = 0.0;
};


/* =========================================================================
    Exact joint solver with corners, false with a message over its limit
   ========================================================================= */
bool solveJointTour(const CoverMatrix& a, const LegCost& cost, JointTour& best,
                    std::string& error);

}  // namespace coverage
