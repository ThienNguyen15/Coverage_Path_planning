/* =========================================================================
    joint_search.hpp, viewpoints and tour improved together

    1. DetailCover
       - Visibility matrix of a finer patch grouping with the surface cells
         every fine patch stands for, it measures the coverage of a plan
         while the search runs

    2. JointSearchOptions, JointPlan
       - Work, temperatures and weights of one search, and the plan it ends
         with next to the plan it began with

    3. searchJoint
       - Simulated annealing over covers with their tours, the cost is the
         flight time of LegCost plus the weighted share of unseen cells
       - One move draws a sampled viewpoint, a new one is added at its best
         place and every viewpoint it makes redundant is dropped, a chosen
         one is dropped when it is redundant
       - Two moves change only the order: turn a part of the tour around, or
         shift a short run next to a viewpoint nearby
       - Every state covers all coverable patches, the best state is kept,
         so the plan never costs more than the start plan
       - The work is a number of moves, so one seed gives one plan on every
         machine
   ========================================================================= */
#pragma once

#include "coverage_path_planning/leg_cost.hpp"
#include "coverage_path_planning/visibility.hpp"

#include <vector>
#include <cstdint>

namespace coverage {

/* =========================================================================
    DetailCover, fine patches seen by every sampled viewpoint

    - Built by CoveragePlanner, columns match the columns of the matrix the
      cover is solved on
   ========================================================================= */
struct DetailCover {
    CoverMatrix matrix;
    std::vector<int64_t> cells;                 // surface cells in every fine patch
};


/* =========================================================================
    JointSearchOptions, work and weights of one search

    - Filled by CoveragePlanner from its config, coverage_bench varies them
   ========================================================================= */
struct JointSearchOptions {
    int64_t moves = 0;
    double temperature_start = 1.5;             // seconds
    double temperature_end = 0.02;
    double coverage_weight = 0.0;               // seconds per percent of unseen cells
    bool change_viewpoints = true;              // false only changes the order
};


/* =========================================================================
    JointPlan, best plan of one search

    - order holds the start node first, then the chosen viewpoints as they
      are flown
   ========================================================================= */
struct JointPlan {
    bool ok = false;                            // covers every coverable patch
    std::vector<int> order;
    double start_time = 0.0;                    // flight time of the start plan
    double time = 0.0;
    double start_unseen = 0.0;                  // percent of the surface cells
    double unseen = 0.0;
    int64_t moves = 0;
    int64_t accepted = 0;
    double ms = 0.0;
};


/* =========================================================================
    Search from a start plan, a null detail leaves the coverage out
   ========================================================================= */
JointPlan searchJoint(const CoverMatrix& cover, const DetailCover* detail, const LegCost& cost,
                      const std::vector<int>& start_order, const JointSearchOptions& opt,
                      uint64_t seed);

}  // namespace coverage
