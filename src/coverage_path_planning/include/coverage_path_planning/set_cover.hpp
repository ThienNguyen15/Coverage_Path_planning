/* =========================================================================
    set_cover.hpp, phase 1 solvers on the visibility matrix

    1. CoverResult, greedy variants
       - greedyNaive recomputes every gain each round, the reference
       - greedyLazy keeps stale gains in a max-heap keyed by gain and
         minus index, it picks exactly what greedyNaive picks
       - greedyBucket keeps every gain in a bucket of doubly linked lists
         and lowers gains as rows get covered, O(nnz + N + Delta), ties
         follow list order and may differ from the two others
       - Only coverable rows count, rows no candidate sees are ignored

    2. pruneRedundant, isCover
       - Reverse selection order, drops a column whose rows are all
         covered at least twice, the result is a minimal cover

    3. IlpResult, solveIlp, solveLp
       - HiGHS model with one binary per candidate and one covering row
         per coverable patch, warm started from a greedy cover
       - Absolute gap just under one, the objective is an integer so the
         solver stops as soon as optimality is proven
       - solveLp drops integrality and returns the LP optimum, its ceiling
         is the lower bound on large instances
   ========================================================================= */
#pragma once

#include "coverage_path_planning/visibility.hpp"

#include <string>
#include <vector>
#include <cstdint>

namespace coverage {

/* =========================================================================
    CoverResult, selection of one greedy variant before pruning

    - Consumed by CoveragePlanner and by the timing of the variants
   ========================================================================= */
struct CoverResult {
    std::vector<int> chosen;                    // candidate indices in selection order
    uint64_t gain_evaluations = 0;              // gains computed or updated
    double ms = 0.0;
};


/* =========================================================================
    IlpResult, outcome of the HiGHS set cover model

    - optimal is true only when HiGHS proved optimality, bound is its dual
      bound and gap its relative MIP gap
   ========================================================================= */
struct IlpResult {
    std::vector<int> chosen;
    double objective = 0.0;
    double bound = 0.0;
    double gap = 0.0;
    bool optimal = false;
    bool solved = false;                        // a feasible cover is available
    double ms = 0.0;
};


/* =========================================================================
    Set cover solvers, all on the same visibility matrix
   ========================================================================= */
CoverResult greedyNaive(const CoverMatrix& a);
CoverResult greedyLazy(const CoverMatrix& a);
CoverResult greedyBucket(const CoverMatrix& a);
CoverResult greedyByName(const CoverMatrix& a, const std::string& name);
int pruneRedundant(const CoverMatrix& a, std::vector<int>& chosen);
bool isCover(const CoverMatrix& a, const std::vector<int>& chosen);
IlpResult solveIlp(const CoverMatrix& a, const std::vector<int>& warm_start, double time_limit);
double solveLp(const CoverMatrix& a, double time_limit, bool& ok);

}  // namespace coverage
