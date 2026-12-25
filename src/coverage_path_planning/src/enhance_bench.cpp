/* =========================================================================
    enhance_bench.cpp, the enhanced plan against the plan with stops

    1. Variant, SeedVariants
       - One order of viewpoints with the work spent to find it, and the
         rows every variant of one seed writes
       - Variants with the same viewpoints share one coverage score
       - Leg and corner time come from the leg cost without a photo limit
         below the config, the same measure for every variant

    2. saveFlight
       - States of the plan with stops and of the enhanced plan at a fixed
         time step and at every photo, for the path and speed figure of the
         report

    3. runEnhanceGap
       - Start plan of the search is the greedy cover with its exact shortest
         tour, the best result two separate phases can reach
   ========================================================================= */
#include "coverage_path_planning/tsp.hpp"
#include "coverage_path_planning/config.hpp"
#include "coverage_path_planning/geometry.hpp"
#include "coverage_path_planning/leg_cost.hpp"
#include "coverage_path_planning/set_cover.hpp"
#include "coverage_path_planning/flight_model.hpp"
#include "coverage_path_planning/joint_search.hpp"
#include "coverage_path_planning/joint_solver.hpp"
#include "coverage_path_planning/enhance_bench.hpp"
#include "coverage_path_planning/flight_timeline.hpp"
#include "coverage_path_planning/enhanced_planner.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
#include <fstream>
#include <utility>
#include <algorithm>

namespace coverage {

namespace bench {

namespace {

constexpr double STATE_STEP = 0.2;              // seconds between two saved states of a flight
constexpr double DEG = M_PI / 180.0;


/* =========================================================================
    ViewScore, coverage of one set of viewpoints by every measure
   ========================================================================= */
struct ViewScore {
    CoverageResult coverage;
    OverlapResult overlap;
    CoverageResult fc_planner;
};


/* =========================================================================
    Variant, one order of viewpoints on its way to a row

    - Built by SeedVariants, a variant may start from another one and adds
      its own work to the work spent so far
   ========================================================================= */
struct Variant {
    std::vector<int> order;                     // start node first
    double plan_ms = 0.0;                       // everything before the trajectory
    double detail_ms = 0.0;
    double search_ms = 0.0;
    int64_t moves = 0;
    int64_t accepted = 0;
    ViewScore score;
};


/* =========================================================================
    SeedVariants, every variant of one seed

    - Lives for one seed of runEnhance, writes one row per variant
   ========================================================================= */
class SeedVariants {
public:
    // Construction
    SeedVariants(const EnhancedPlanner& enhanced, const CoveragePlanner& planner,
                 const RunResult& run, const TourResult& tour, const std::string& tag,
                 CsvTable& table);

    // Main API
    const Variant& base() const { return base_; }
    Variant searchAll(const Variant& from, double photo_speed, double coverage_weight);
    Variant searchOrder(const Variant& from);
    void writeStops(const char* name, const Variant& v);
    SmoothFlight writeSmooth(const char* name, const Variant& v);
    int failures() const { return failures_; }

private:
    // Internal helpers
    void setPlan(const char* name, const Variant& v);
    void addWork(const JointPlan& found, Variant& v) const;

    // State
    const EnhancedPlanner& enhanced_;
    const CoveragePlanner& planner_;
    const RunResult& run_;
    const TourResult& tour_;
    std::string tag_ = "";
    CsvTable& table_;
    LegCost cost_;                              // corners and camera as the flight has them
    DetailCover detail_;
    double detail_ms_ = 0.0;
    Variant base_;
    int failures_ = 0;
};


SeedVariants::SeedVariants(const EnhancedPlanner& enhanced, const CoveragePlanner& planner,
                           const RunResult& run, const TourResult& tour, const std::string& tag,
                           CsvTable& table)
    : enhanced_(enhanced),
      planner_(planner),
      run_(run),
      tour_(tour),
      tag_(tag),
      table_(table),
      cost_(enhanced.legCost(run.views, planner.config().photo_speed))
{
    // Take the greedy plan of the run with the time of all its stages
    const CoverSolution& cover = run.greedy;
    base_.order = flightOrder(run, cover, tour);
    base_.plan_ms = run.sample_ms + run.visibility_ms + cover.ms + cover.matrix_ms + tour.ms;
    base_.score = {cover.coverage, cover.overlap, cover.fc_planner};
    const Clock::time_point t0 = Clock::now();
    detail_ = enhanced.detailCover(run.views);
    detail_ms_ = elapsedMs(t0);
}


// Search viewpoints and order together with the given price of a photo
Variant SeedVariants::searchAll(const Variant& from, double photo_speed, double coverage_weight)
{
    Variant v = from;
    JointSearchOptions opt = enhanced_.searchOptions();
    opt.coverage_weight = coverage_weight;
    const bool counts_cells = coverage_weight > 0.0;
    const LegCost cost = enhanced_.legCost(run_.views, photo_speed);
    addWork(searchJoint(run_.matrix, counts_cells ? &detail_ : nullptr, cost, from.order, opt,
                        run_.seed), v);
    v.detail_ms = counts_cells ? detail_ms_ : 0.0;
    v.plan_ms += v.detail_ms;
    planner_.scoreViews(stopsInOrder(run_.views, v.order), v.score.coverage, v.score.overlap,
                        v.score.fc_planner);
    return v;
}


// Keep the viewpoints and search their order with the corners
Variant SeedVariants::searchOrder(const Variant& from)
{
    Variant v = from;
    JointSearchOptions opt = enhanced_.searchOptions();
    opt.change_viewpoints = false;
    addWork(searchJoint(run_.matrix, nullptr, cost_, from.order, opt, run_.seed), v);
    return v;
}


void SeedVariants::addWork(const JointPlan& found, Variant& v) const
{
    v.order = found.order;
    v.search_ms += found.ms;
    v.plan_ms += found.ms;
    v.moves += found.moves;
    v.accepted += found.accepted;
}


void SeedVariants::setPlan(const char* name, const Variant& v)
{
    // Fly the order with a stop at every viewpoint, the measure of the main runs
    TourResult stops;
    stops.ok = true;
    for (size_t i = 0; i < v.order.size(); ++i)
        stops.order.push_back(int(i));
    planner_.evaluateTour(stops, stopsInOrder(run_.views, v.order), false);

    // Split the modelled time without stops into legs and corners
    double corner_time = 0.0;
    const size_t k = v.order.size();
    for (size_t i = 0; i < k; ++i)
        corner_time += cost_.cornerTime(v.order[(i + k - 1) % k], v.order[i], v.order[(i + 1) % k]);
    const double model_time = cost_.tourTime(v.order);
    const std::vector<int> chosen(v.order.begin() + 1, v.order.end());

    const PlannerConfig& cfg = planner_.config();
    table_.set("model", cfg.model_name);
    table_.set("tag", tag_);
    table_.set("seed", run_.seed);
    table_.set("variant", name);
    table_.set("m", run_.patches);
    table_.set("n", run_.candidates);
    table_.set("nnz", run_.nnz);
    table_.set("fine_patches", enhanced_.detailPatches());
    table_.set("fine_patch_ms", enhanced_.prepareMs());
    table_.set("camera_rate_deg", cfg.camera_rate_deg);
    table_.set("photo_speed_limit", cfg.photo_speed);
    table_.set("flight_clearance", cfg.flight_clearance);
    table_.set("coverage_weight", cfg.coverage_weight);
    table_.set("threads", cfg.threads);
    table_.set("cover_ok", isCover(run_.matrix, chosen));
    table_.set("cover_size", chosen.size());
    table_.set("stop_time", stops.flight_time);
    table_.set("stop_length", stops.length_safe);
    table_.set("blocked_edges", stops.blocked_edges);
    table_.set("heading_turns", stops.heading_turns);
    table_.set("yaw_total_deg", stops.yaw_total_deg);
    table_.set("model_time", model_time);
    table_.set("leg_time", model_time - corner_time);
    table_.set("corner_time", corner_time);
    table_.set("coverage", ratioOrEmpty(v.score.coverage));
    table_.set("fc_planner_coverage", ratioOrEmpty(v.score.fc_planner));
    table_.set("moves", v.moves);
    table_.set("accepted", v.accepted);
    table_.set("detail_ms", v.detail_ms);
    table_.set("search_ms", v.search_ms);
}


void SeedVariants::writeStops(const char* name, const Variant& v)
{
    // Leave the columns of a smooth flight empty, a flight with stops needs no fit
    setPlan(name, v);
    const PlannerConfig& cfg = planner_.config();
    const double compute_ms = v.plan_ms + tour_.safe_ms;
    table_.set("flight_ok", tour_.ok);
    table_.set("flight_time", tour_.flight_time);
    table_.set("length", tour_.length_safe);
    table_.set("max_speed", cfg.v_max);
    table_.set("max_acceleration", cfg.a_max);
    for (const char* key : {"max_photo_speed", "mean_photo_speed", "max_camera_rate_deg",
                            "viewpoint_error", "min_distance", "closed_samples", "detours",
                            "unresolved", "pieces", "evaluations", "rounds", "stretch"})
        table_.set(key, "");
    table_.set("trajectory_ms", 0.0);
    table_.set("compute_ms", compute_ms);
    table_.set("peak_rss_mb", peakRssMb());
    table_.flush();
}


SmoothFlight SeedVariants::writeSmooth(const char* name, const Variant& v)
{
    // Fit the trajectory and read its limits back
    setPlan(name, v);
    const SmoothFlight f = enhanced_.fly(stopsInOrder(run_.views, v.order));
    if (!f.ok) {
        std::fprintf(stderr, "[bench] seed %lu %s: %s\n", (unsigned long)run_.seed, name,
                     f.error.c_str());
        ++failures_;
    }
    table_.set("flight_ok", f.ok);
    table_.set("flight_time", numberOrEmpty(f.ok, f.trajectory.duration()));
    table_.set("length", numberOrEmpty(f.ok, f.check.length));
    table_.set("max_speed", numberOrEmpty(f.ok, f.check.max_speed));
    table_.set("max_acceleration", numberOrEmpty(f.ok, f.check.max_acceleration));
    table_.set("max_photo_speed", numberOrEmpty(f.ok, f.check.max_photo_speed));
    table_.set("mean_photo_speed", numberOrEmpty(f.ok, f.check.mean_photo_speed));
    table_.set("max_camera_rate_deg", numberOrEmpty(f.ok, f.check.max_camera_rate / DEG));
    table_.set("viewpoint_error", numberOrEmpty(f.ok, f.check.viewpoint_error));
    table_.set("min_distance", numberOrEmpty(f.ok, f.check.min_distance));
    table_.set("closed_samples", numberOrEmpty(f.ok, double(f.check.closed_samples)));
    table_.set("detours", f.detours);
    table_.set("unresolved", f.unresolved);
    table_.set("pieces", f.stats.pieces);
    table_.set("evaluations", f.stats.evaluations);
    table_.set("rounds", f.stats.rounds);
    table_.set("stretch", f.stats.stretch);
    table_.set("trajectory_ms", f.ms);
    table_.set("compute_ms", v.plan_ms + f.ms);
    table_.set("peak_rss_mb", peakRssMb());
    table_.flush();
    return f;
}


/* =========================================================================
    States of one flight at a fixed time step and at every photo
   ========================================================================= */
void appendStates(std::ofstream& f, const char* name, const FlightTimeline& flight)
{
    // Merge the photo instants into the even steps
    std::vector<std::pair<double, bool>> instants;
    for (int q = 0; q * STATE_STEP < flight.duration(); ++q)
        instants.emplace_back(q * STATE_STEP, false);
    instants.emplace_back(flight.duration(), false);
    for (size_t v = 0; v < flight.views().size(); ++v)
        instants.emplace_back(flight.arrival(v), true);
    std::sort(instants.begin(), instants.end());

    for (const auto& [t, photo] : instants) {
        const FlightSample s = flight.at(t);
        f << name << "," << t << "," << photo << "," << s.position.x() << "," << s.position.y()
          << "," << s.position.z() << "," << s.velocity.norm() << "," << s.acceleration.norm()
          << "," << s.yaw / DEG << "," << s.pitch / DEG << "\n";
    }
}


/* =========================================================================
    Both flights of the first seed, false when the file cannot be written
   ========================================================================= */
bool saveFlight(const std::string& path, const PlannerConfig& cfg, const RunResult& run,
                const TourResult& tour, const SmoothFlight& smooth,
                const std::vector<Viewpoint>& stops)
{
    std::vector<Viewpoint> chosen;
    for (const int j : run.greedy.chosen)
        chosen.push_back(run.views[size_t(j)]);
    std::ofstream f(path);
    f << "variant,t,photo,x,y,z,speed,acceleration,yaw_deg,pitch_deg\n";
    appendStates(f, "stop", FlightTimeline(tour, chosen, cfg.v_max, cfg.a_max));
    appendStates(f, "joint", FlightTimeline(smooth, stops));
    f.flush();
    return bool(f);
}

}  // namespace


int runEnhance(const CoveragePlanner& planner, const BenchOptions& opt, const std::string& out)
{
    const PlannerConfig& cfg = planner.config();
    EnhancedPlanner enhanced(planner);
    std::string error;
    if (!enhanced.prepare(error)) {
        std::fprintf(stderr, "[bench] prepare failed: %s\n", error.c_str());
        return 1;
    }
    CsvTable table(out + "/" + opt.tag + "_runs.csv");
    bool failed = false;
    for (int k = 0; k < opt.runs; ++k) {
        // Run the base plan, its LKH tour is the start of every variant
        const uint64_t seed = opt.seed0 + uint64_t(k);
        const Clock::time_point t0 = Clock::now();
        RunOptions run_opt;
        run_opt.keep_matrix = true;
        run_opt.keep_paths = k == 0 && !opt.save_flight.empty();
        const RunResult run = planner.run(seed, run_opt);
        const TourResult& tour = run.greedy.lkh;
        if (!tour.ok) {
            std::fprintf(stderr, "[bench] seed %lu: no LKH tour, %s\n", (unsigned long)seed,
                         tour.error.c_str());
            failed = true;
            continue;
        }

        // Write the plan with stops, its smooth flight and the enhanced plan
        SeedVariants variants(enhanced, planner, run, tour, opt.tag, table);
        const Variant joint =
            variants.searchAll(variants.base(), cfg.photo_speed, cfg.coverage_weight);
        variants.writeStops("stop", variants.base());
        variants.writeSmooth("smooth", variants.base());
        const SmoothFlight flight = variants.writeSmooth("joint", joint);

        // Leave one part out at a time
        if (opt.enhance_variants) {
            const Variant joint_stop = variants.searchAll(variants.base(), 0.0,
                                                          cfg.coverage_weight);
            variants.writeSmooth("reorder", variants.searchOrder(variants.base()));
            variants.writeSmooth("joint_stop", joint_stop);
            variants.writeSmooth("joint_stop_reorder", variants.searchOrder(joint_stop));
            variants.writeSmooth("joint_no_coverage",
                                 variants.searchAll(variants.base(), cfg.photo_speed, 0.0));
        }
        failed = failed || variants.failures() > 0;
        if (k == 0 && !opt.save_flight.empty() &&
            !saveFlight(opt.save_flight, cfg, run, tour, flight,
                        stopsInOrder(run.views, joint.order))) {
            std::fprintf(stderr, "[bench] cannot save the flights to %s\n",
                         opt.save_flight.c_str());
            failed = true;
        }

        // Print one progress line per seed
        const double time = flight.trajectory.duration();
        std::printf("[bench] %s seed %lu (%d/%d): flight %.1f -> %.1f s (%+.1f%%) | views %zu -> "
                    "%zu | coverage %.2f -> %.2f%% | %.1f s\n",
                    cfg.model_name.c_str(), (unsigned long)seed, k + 1, opt.runs, tour.flight_time,
                    time, 100.0 * (time / tour.flight_time - 1.0), run.greedy.chosen.size(),
                    joint.order.size() - 1, 100.0 * run.greedy.coverage.ratio,
                    100.0 * joint.score.coverage.ratio, elapsedMs(t0) / 1000.0);
        std::fflush(stdout);
    }
    return failed || table.failed() ? 1 : 0;
}


int runEnhanceGap(const CoveragePlanner& planner, const BenchOptions& opt, const std::string& out)
{
    const PlannerConfig& cfg = planner.config();
    EnhancedPlanner enhanced(planner);
    std::string error;
    if (!enhanced.prepare(error)) {
        std::fprintf(stderr, "[bench] prepare failed: %s\n", error.c_str());
        return 1;
    }
    CsvTable t(out + "/" + opt.tag + "_runs.csv");
    for (int k = 0; k < opt.runs; ++k) {
        // Cut a small piece out of the run
        const uint64_t seed = opt.seed0 + uint64_t(k);
        const RunResult run = planner.sampleAndMatrix(seed);
        std::mt19937_64 rng(seed ^ STREAM_SALT);
        SubInstance sub;
        if (!cutSubInstance(planner, run, opt.region_patches, opt.enhance_gap_candidates, rng,
                            sub))
            continue;
        const LegCost cost(sub.views, sub.start, enhanced.limits(), &planner.grid());

        // Solve both phases one after the other, each as well as it can be solved
        std::vector<int> cover = greedyLazy(sub.matrix).chosen;
        pruneRedundant(sub.matrix, cover);
        std::vector<Eigen::Vector3d> nodes = {sub.start};
        for (const int j : cover)
            nodes.push_back(sub.views[size_t(j)].position);
        std::vector<int> tour;
        double length = 0.0;
        if (!heldKarp(euclideanMatrix(nodes), tour, length)) {
            std::printf("[bench] enhance gap seed %lu skipped: %zu viewpoints in the cover\n",
                        (unsigned long)seed, cover.size());
            continue;
        }
        std::vector<int> two_phase;
        for (const int node : tour)
            two_phase.push_back(node == 0 ? cost.startNode() : cover[size_t(node - 1)]);

        // Search from that plan, then find the optimum
        JointSearchOptions search_opt = enhanced.searchOptions();
        search_opt.coverage_weight = 0.0;
        const JointPlan found =
            searchJoint(sub.matrix, nullptr, cost, two_phase, search_opt, seed);
        JointTour best;
        const Clock::time_point t0 = Clock::now();
        if (!solveJointTour(sub.matrix, cost, best, error)) {
            std::printf("[bench] enhance gap seed %lu skipped: %s\n", (unsigned long)seed,
                        error.c_str());
            continue;
        }
        const double exact_ms = elapsedMs(t0);

        // Write one row per sub-instance
        t.set("model", cfg.model_name);
        t.set("tag", opt.tag);
        t.set("seed", seed);
        t.set("patch_size", cfg.patch_size);
        t.set("candidates", sub.matrix.cols);
        t.set("rows", sub.matrix.coverableRows());
        t.set("moves", found.moves);
        t.set("size_two_phase", two_phase.size() - 1);
        t.set("size_search", found.order.size() - 1);
        t.set("size_exact", best.order.size() - 1);
        t.set("time_two_phase", found.start_time);
        t.set("time_search", found.time);
        t.set("time_exact", best.time);
        t.set("ratio_two_phase", best.time > 0.0 ? found.start_time / best.time : 1.0);
        t.set("ratio_search", best.time > 0.0 ? found.time / best.time : 1.0);
        t.set("search_ms", found.ms);
        t.set("exact_ms", exact_ms);
        t.flush();
        std::printf("[bench] enhance gap seed %lu: two phases %.2f s, search %.2f s, optimum "
                    "%.2f s\n", (unsigned long)seed, found.start_time, found.time, best.time);
        std::fflush(stdout);
    }
    return t.failed() ? 1 : 0;
}

}  // namespace bench

}  // namespace coverage
