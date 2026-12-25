/* =========================================================================
    enhance_bench.hpp, experiments of the enhanced plan in coverage_bench

    1. runEnhance
       - Plan with stops, the same tour flown smoothly and the enhanced plan
         on the same sampled viewpoints, one row per seed and variant
       - On request also the variants with one part left out: the order alone
         searched again, a search that counts a full stop at every viewpoint,
         corners counted only after that search, coverage left out

    2. runEnhanceGap
       - Joint search and two separate phases against the exact optimum on
         tiny sub-instances
   ========================================================================= */
#pragma once

#include "coverage_path_planning/planner.hpp"
#include "coverage_path_planning/bench_shared.hpp"

#include <string>

namespace coverage {

namespace bench {

/* =========================================================================
    Experiments called by coverage_bench, each returns the exit code
   ========================================================================= */
int runEnhance(const CoveragePlanner& planner, const BenchOptions& opt, const std::string& out);
int runEnhanceGap(const CoveragePlanner& planner, const BenchOptions& opt, const std::string& out);

}  // namespace bench

}  // namespace coverage
