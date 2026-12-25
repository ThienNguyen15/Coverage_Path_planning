/* =========================================================================
    planner.cpp, stage order, timing and per-cover phase 2

    1. CoveragePlanner::prepare
       - Checks the config, loads the fine cells, groups the patches,
         builds the visibility checker, the path grid and the sampler, then
         loads the FC-Planner cloud when the config names one
       - Refuses a start without a free grid cell within reach

    2. CoveragePlanner::run
       - Sampling, visibility, greedy with pruning, optional greedy
         variants, LP bound and ILP warm started from greedy
       - Phase 2 and evaluation run once per cover, the ILP cover is
         skipped when HiGHS returns no feasible cover
       - sampleAndMatrix stops after the matrix, for the sub-instances of
         the joint experiment and the tour scaling runs

    3. CoveragePlanner::finishCover
       - Euclidean distance matrix, MST and double tree bounds, nearest
         neighbour plus 2-opt, LKH, the exact tour when asked, repaired
         lengths of both tours, the score of the viewpoints

    4. CoveragePlanner::scoreViews
       - Coverage of the fine cells, the overlap when asked and the coverage
         the way FC-Planner scores it

    5. CoveragePlanner::evaluateTour
       - Straight edges when the fine DDA finds no surface cell, A* grid
         paths otherwise, edges run in parallel
       - Flight time stops at every viewpoint, one trapezoid leg per edge
       - Heading turns over the whole flown polyline from the start back to
         it, yaw turns between consecutive viewpoints
   ========================================================================= */
#include "coverage_path_planning/planner.hpp"
#include "coverage_path_planning/geometry.hpp"
#include "coverage_path_planning/point_io.hpp"
#include "coverage_path_planning/flight_model.hpp"

#include <cmath>
#include <cstdio>
#include <utility>
#include <algorithm>
#include <sys/resource.h>

namespace coverage {

CoveragePlanner::CoveragePlanner(const PlannerConfig& cfg)
    : cfg_(cfg),
      camera_(cfg.fov_h_deg, cfg.fov_v_deg, config::FC_IMAGE_WIDTH, config::FC_IMAGE_HEIGHT)
{
}


bool CoveragePlanner::prepare(std::string& error)
{
    error = cfg_.validate();
    if (!error.empty())
        return false;

    // Load the fine cells
    Clock::time_point t0 = Clock::now();
    if (!model_.load(cfg_, error))
        return false;
    prep_.load_ms = elapsedMs(t0);
    prep_.cells = int64_t(model_.cellCenters().size());
    prep_.occupancy_bytes = model_.occupancy().bytes();
    warnStage("load", prep_.load_ms);

    // Group the patches and build the structures that depend on them
    t0 = Clock::now();
    model_.buildPatches(cfg_.patch_size);
    vis_ = std::make_unique<VisibilityChecker>(model_, camera_, cfg_);
    prep_.patch_ms = elapsedMs(t0);
    prep_.patches = int(model_.patches().size());
    warnStage("patches", prep_.patch_ms);

    // Build the coarse path grid, the sampler keeps its candidates in reach of the start
    t0 = Clock::now();
    grid_.build(model_, cfg_);
    sampler_ = std::make_unique<ViewpointSampler>(model_, *vis_, grid_, cfg_);
    prep_.grid_ms = elapsedMs(t0);
    prep_.grid_cells = grid_.cellCount();
    prep_.grid_free = grid_.freeCount();
    prep_.grid_components = grid_.componentCount();
    prep_.grid_reachable = grid_.reachableCount();
    warnStage("path grid", prep_.grid_ms);
    if (!grid_.startAttached()) {
        error = "flight.start has no free cell of the path grid within reach";
        return false;
    }

    // Load the FC-Planner cloud when the config names one
    if (!cfg_.fc_cloud_path.empty()) {
        t0 = Clock::now();
        if (!loadPointCloud(resolvePath(cfg_.fc_cloud_path), fc_cloud_, error))
            return false;
        prep_.fc_load_ms = elapsedMs(t0);
        prep_.fc_points = int64_t(fc_cloud_.size());
    }
    return true;
}


RunResult CoveragePlanner::run(uint64_t seed, const RunOptions& opt) const
{
    RunResult r;
    r.seed = seed;
    r.patches = int(model_.patches().size());

    // Sample the candidates
    Clock::time_point t0 = Clock::now();
    r.views = sampler_->sample(seed, r.sample_stats);
    r.candidates = int(r.views.size());
    r.sample_ms = elapsedMs(t0);
    warnStage("sampling", r.sample_ms);

    // Build the visibility matrix
    t0 = Clock::now();
    CoverMatrix a = vis_->buildMatrix(r.views, r.vis_stats);
    r.visibility_ms = elapsedMs(t0);
    r.nnz = a.nnz();
    r.delta = a.maxColumn();
    r.coverable = a.coverableRows();
    warnStage("visibility", r.visibility_ms);

    // Solve the cover greedily and drop redundant viewpoints
    t0 = Clock::now();
    CoverResult g = greedyByName(a, cfg_.greedy);
    r.greedy.chosen = g.chosen;
    r.greedy.pruned = cfg_.prune ? pruneRedundant(a, r.greedy.chosen) : 0;
    r.greedy.ms = elapsedMs(t0);
    r.greedy.gain_evaluations = g.gain_evaluations;
    r.greedy.ok = isCover(a, r.greedy.chosen);
    warnStage("greedy", r.greedy.ms);

    // Time the three greedy variants on the same matrix
    if (opt.greedy_variants) {
        const CoverResult lazy = greedyLazy(a);
        for (const char* name : {"naive", "lazy", "bucket"}) {
            GreedyVariant v;
            v.name = name;
            v.result = greedyByName(a, name);
            v.same_as_lazy = v.result.chosen == lazy.chosen;
            std::vector<int> pruned = v.result.chosen;
            pruneRedundant(a, pruned);
            v.size_pruned = int(pruned.size());
            r.greedy_variants.push_back(v);
        }
    }

    // Solve the LP relaxation for the lower bound
    if (cfg_.run_lp) {
        t0 = Clock::now();
        r.lp_bound = solveLp(a, cfg_.ilp_time_limit, r.lp_ok);
        r.lp_ms = elapsedMs(t0);
        warnStage("lp", r.lp_ms);
    }

    // Solve the ILP warm started from the greedy cover
    if (cfg_.run_ilp) {
        const IlpResult ilp = solveIlp(a, r.greedy.chosen, cfg_.ilp_time_limit);
        r.has_ilp = ilp.solved;
        r.ilp.chosen = ilp.chosen;
        r.ilp.ms = ilp.ms;
        r.ilp.ilp_optimal = ilp.optimal;
        r.ilp.ilp_bound = ilp.bound;
        r.ilp.ilp_gap = ilp.gap;
        r.ilp.ok = ilp.solved && isCover(a, ilp.chosen);
        warnStage("ilp", ilp.ms);
    }

    // Run phase 2 and the evaluation on every cover
    finishCover(r.greedy, r.views, seed, opt);
    if (r.has_ilp)
        finishCover(r.ilp, r.views, seed, opt);
    if (opt.keep_matrix)
        r.matrix = std::move(a);
    r.peak_rss_mb = peakRssMb();
    return r;
}


RunResult CoveragePlanner::sampleAndMatrix(uint64_t seed) const
{
    RunResult r;
    r.seed = seed;
    r.patches = int(model_.patches().size());

    // Sample the candidates and keep their visibility matrix
    Clock::time_point t0 = Clock::now();
    r.views = sampler_->sample(seed, r.sample_stats);
    r.candidates = int(r.views.size());
    r.sample_ms = elapsedMs(t0);
    t0 = Clock::now();
    r.matrix = vis_->buildMatrix(r.views, r.vis_stats);
    r.visibility_ms = elapsedMs(t0);
    r.nnz = r.matrix.nnz();
    r.delta = r.matrix.maxColumn();
    r.coverable = r.matrix.coverableRows();
    return r;
}


void CoveragePlanner::finishCover(CoverSolution& sol, const std::vector<Viewpoint>& views,
                                  uint64_t seed, const RunOptions& opt) const
{
    std::vector<Viewpoint> stops;
    stops.reserve(sol.chosen.size());
    for (const int j : sol.chosen)
        stops.push_back(views[j]);
    const std::vector<Eigen::Vector3d> nodes = tourNodes(stops);
    const int k = int(nodes.size());

    // Build the Euclidean distance matrix
    Clock::time_point t0 = Clock::now();
    const DistanceMatrix d = euclideanMatrix(nodes);
    sol.matrix_ms = elapsedMs(t0);
    warnStage("distance matrix", sol.matrix_ms);

    // Compute the MST bound and the double tree tour
    sol.mst = mstLength(d, nullptr);
    sol.double_tree = tourLength(d, doubleTree(d));

    // Build the nearest neighbour tour and improve it with 2-opt
    t0 = Clock::now();
    TourResult& two = sol.nn_2opt;
    two.order = nearestNeighbour(d);
    two.start_length = tourLength(d, two.order);
    TwoOptStats stats;
    twoOpt(d, two.order, 0, stats);
    two.ms = elapsedMs(t0);
    two.length = tourLength(d, two.order);
    two.passes = stats.passes;
    two.moves = stats.moves;
    two.ok = isTour(two.order, k);
    warnStage("nn and 2-opt", two.ms);

    // Run LKH on the same matrix
    if (cfg_.run_lkh) {
        const LkhResult lk = solveLkh(d, lkhBinary(), seed, cfg_.lkh_time_limit);
        sol.lkh.ok = lk.ok;
        sol.lkh.order = lk.tour;
        sol.lkh.length = lk.length;
        sol.lkh.ms = lk.ms;
        sol.lkh.error = lk.error;
        warnStage("lkh", lk.ms);
    }

    // Solve the tour exactly when asked, Held-Karp on small sets, DFJ otherwise
    if (cfg_.run_exact_tsp) {
        t0 = Clock::now();
        if (k <= cfg_.held_karp_max) {
            std::vector<int> tour;
            double length = 0.0;
            sol.exact_optimal = heldKarp(d, tour, length);
            sol.exact_length = length;
            sol.exact_bound = length;
            sol.exact_method = "held_karp";
        } else {
            const ExactTspResult ex = solveDfj(d, cfg_.exact_tsp_time_limit);
            sol.exact_optimal = ex.optimal;
            sol.exact_length = ex.length;
            sol.exact_bound = ex.bound;
            sol.exact_method = "dfj";
        }
        sol.exact_ms = elapsedMs(t0);
        warnStage("exact tsp", sol.exact_ms);
    }

    // Repair blocked edges of both tours, then time them and count their turns
    if (two.ok)
        evaluateTour(two, stops, opt.keep_paths);
    if (sol.lkh.ok)
        evaluateTour(sol.lkh, stops, opt.keep_paths);

    scoreViews(stops, sol.coverage, sol.overlap, sol.fc_planner);
}


void CoveragePlanner::scoreViews(const std::vector<Viewpoint>& stops, CoverageResult& coverage,
                                 OverlapResult& overlap, CoverageResult& fc_planner) const
{
    // Score the views on the fine cells, then the way FC-Planner does on its cloud
    if (cfg_.eval_coverage) {
        coverage = surfaceCoverage(model_, *vis_, stops, cfg_.threads, false);
        warnStage("coverage", coverage.ms);
    }
    if (cfg_.eval_overlap) {
        overlap = viewOverlap(model_, *vis_, stops, cfg_.threads);
        warnStage("overlap", overlap.ms);
    }
    if (cfg_.eval_fc_planner && !fc_cloud_.empty()) {
        fc_planner = fcPlannerCoverage(fc_cloud_, camera_, cfg_.fc_max_dist, stops, cfg_.threads);
        warnStage("fc-planner coverage", fc_planner.ms);
    }
}


void CoveragePlanner::evaluateTour(TourResult& tour, const std::vector<Viewpoint>& stops,
                                   bool keep_paths) const
{
    const Clock::time_point t0 = Clock::now();
    const std::vector<Eigen::Vector3d> nodes = tourNodes(stops);
    const int k = int(tour.order.size());
    const int edges = k > 1 ? k : 0;
    std::vector<double> leg(size_t(k), 0.0);
    std::vector<char> blocked(size_t(k), 0);
    std::vector<char> unresolved(size_t(k), 0);
    std::vector<std::vector<Eigen::Vector3d>> legs(static_cast<size_t>(k));

    // Keep straight edges, route blocked ones on the grid
    #pragma omp parallel for schedule(dynamic, 1) num_threads(cfg_.threads)
    for (int e = 0; e < edges; ++e) {
        const Eigen::Vector3d& a = nodes[tour.order[e]];
        const Eigen::Vector3d& b = nodes[tour.order[(e + 1) % k]];
        leg[e] = (b - a).norm();
        legs[e] = {a, b};
        if (!grid_.segmentBlocked(a, b))
            continue;
        blocked[e] = 1;
        bool ok = false;
        std::vector<Eigen::Vector3d> detour;
        const double length = grid_.pathLength(a, b, &detour, ok);
        if (ok) {
            leg[e] = length;
            legs[e] = std::move(detour);
        } else {
            unresolved[e] = 1;
        }
    }
    tour.safe_ms = elapsedMs(t0);
    warnStage("path repair", tour.safe_ms);

    // Sum the lengths and the leg times, then the yaw changes between viewpoints
    const double turn_angle = cfg_.turn_angle_deg * M_PI / 180.0;
    tour.length_euclid = 0.0;
    tour.length_safe = 0.0;
    tour.flight_time = 0.0;
    tour.blocked_edges = 0;
    tour.unresolved_edges = 0;
    tour.yaw_turns = 0;
    double yaw_total = 0.0;
    for (int e = 0; e < edges; ++e) {
        const int a = tour.order[e];
        const int b = tour.order[(e + 1) % k];
        tour.length_euclid += (nodes[b] - nodes[a]).norm();
        tour.length_safe += leg[e];
        tour.flight_time += legTime(leg[e], cfg_.v_max, cfg_.a_max);
        tour.blocked_edges += blocked[e];
        tour.unresolved_edges += unresolved[e];

        // Skip the edges of the start, it asks for no camera pose
        if (a == 0 || b == 0)
            continue;
        const double yaw = yawChange(stops[a - 1], stops[b - 1]);
        yaw_total += yaw;
        tour.yaw_turns += yaw > turn_angle;
    }
    tour.yaw_total_deg = yaw_total * 180.0 / M_PI;
    tour.flight_time_lb = tour.length_safe / cfg_.v_max;

    // Join the legs from the start back to the start and count the corners
    const int first =
        int(std::find(tour.order.begin(), tour.order.end(), 0) - tour.order.begin());
    std::vector<Eigen::Vector3d> path;
    for (int e = 0; e < edges; ++e) {
        const std::vector<Eigen::Vector3d>& part = legs[size_t((first + e) % k)];
        path.insert(path.end(), part.begin(), part.end());
    }
    tour.heading_turns = countTurns(path, turn_angle);
    if (keep_paths)
        tour.legs = std::move(legs);
}


std::vector<Eigen::Vector3d> CoveragePlanner::tourNodes(const std::vector<Viewpoint>& stops) const
{
    std::vector<Eigen::Vector3d> nodes;
    nodes.reserve(stops.size() + 1);
    nodes.push_back(cfg_.start);
    for (const Viewpoint& v : stops)
        nodes.push_back(v.position);
    return nodes;
}


std::string CoveragePlanner::lkhBinary() const
{
    return cfg_.lkh_path.empty() ? std::string(LKH_DEFAULT_PATH) : resolvePath(cfg_.lkh_path);
}


void warnStage(const char* stage, double ms)
{
    if (ms > config::STAGE_WARN_MS)
        std::fprintf(stderr, "[planner] stage %s took %.1f ms, over the budget\n", stage, ms);
}


double peakRssMb()
{
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    return double(usage.ru_maxrss) / 1024.0;
}

}  // namespace coverage
