/* =========================================================================
    coverage_bench.cpp, headless benchmark of pipeline G

    1. Command line
       - Flags override single fields of the YAML config, --help lists them
       - Output files go to one folder, every mode writes <tag>_prepare.csv
         and <tag>_runs.csv
       - A file that cannot be written or a failed LKH call is reported and
         ends the invocation with an error code, so run_benchmarks.sh counts it

    2. Main runs
       - One planner per invocation, prepared once, then one run per seed
       - One CSV row per seed, cover and tour, one prepare row, and greedy
         variant rows in <tag>_greedy.csv when asked
       - The flown path and the coverage flag of every fine cell of the
         first seed when asked, for the coverage figure of the report

    3. Two-phase experiment
       - Tiny sub-instances, every minimal cover with its exact tour,
         two-phase cost against the joint optimum for a list of lambda
         values

    4. Tour scaling
       - Random subsets of candidate positions of growing size, every tour
         solver on the same Euclidean matrix

    5. Enhanced plan
       - Its experiments live in enhance_bench, picked by their flags here

    Usage:
       coverage_bench --config config/christ.yaml --runs 30 --tag main
   ========================================================================= */
#include "coverage_path_planning/tsp.hpp"
#include "coverage_path_planning/config.hpp"
#include "coverage_path_planning/planner.hpp"
#include "coverage_path_planning/geometry.hpp"
#include "coverage_path_planning/evaluator.hpp"
#include "coverage_path_planning/set_cover.hpp"
#include "coverage_path_planning/bench_shared.hpp"
#include "coverage_path_planning/joint_solver.hpp"
#include "coverage_path_planning/enhance_bench.hpp"

#include <map>
#include <cmath>
#include <tuple>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
#include <fstream>
#include <numeric>
#include <sstream>
#include <utility>
#include <algorithm>
#include <exception>
#include <filesystem>

namespace {

/* =========================================================================
    Constants of the benchmark, flag lists and the help text
   ========================================================================= */
using coverage::Clock;
using coverage::bench::BenchOptions;
using coverage::bench::CsvTable;
using coverage::bench::SubInstance;
using coverage::bench::STREAM_SALT;
using coverage::bench::cutSubInstance;
using coverage::bench::numberOrEmpty;
using coverage::bench::ratioOrEmpty;

const char* HELP_TEXT =
    "coverage_bench --config FILE [options]\n"
    "  --runs N                  seeds per invocation (30)\n"
    "  --seed0 S                 first seed (1)\n"
    "  --tag NAME                prefix of the output files (main)\n"
    "  --out DIR                 output folder (results/<model> in the package)\n"
    "  --patch-size R            patch edge in metres\n"
    "  --candidate-ratio R       sampled candidates per patch\n"
    "  --sampling NAME           normal_offset or uniform_shell\n"
    "  --no-seeding              normal_offset without per-patch seeding\n"
    "  --cone-angle DEG          half angle of the normal_offset cone\n"
    "  --greedy NAME             naive, lazy or bucket for the pipeline\n"
    "  --greedy-variants         time naive, lazy and bucket on every run\n"
    "  --no-lp --no-ilp          skip the LP bound or the ILP\n"
    "  --ilp-time S              ILP and LP time limit in seconds\n"
    "  --no-lkh                  skip LKH\n"
    "  --lkh-time S              LKH time limit in seconds\n"
    "  --exact-tsp               Held-Karp or DFJ on every cover\n"
    "  --exact-time S            DFJ time limit in seconds\n"
    "  --overlap                 viewpoints that see each fine cell, slower\n"
    "  --threads T               OpenMP threads\n"
    "  --save-plan FILE          first seed, flown path of the greedy cover as CSV\n"
    "  --save-coverage FILE      first seed, coverage flag of every fine cell, greedy cover\n"
    "  --two-phase N             two-phase experiment, N candidates per sub-instance\n"
    "  --region P                patches per sub-instance (12)\n"
    "  --tour-scaling LIST       tour solver times at the comma separated sizes\n"
    "  --enhance                 joint search and smooth flight against the plan with stops\n"
    "  --enhance-variants        the same, also with one part left out at a time\n"
    "  --enhance-gap N           joint search against the exact optimum, N candidates\n"
    "  --photo-speed V           top speed at a photo in metres per second\n"
    "  --search-moves N          moves of the joint search\n"
    "  --coverage-weight W       seconds one percent of unseen cells is worth\n"
    "  --save-flight FILE        first seed, states of both flights over time as CSV\n";

const std::vector<std::string> VALUE_FLAGS = {
    "--config", "--runs", "--seed0", "--tag", "--out", "--patch-size", "--candidate-ratio",
    "--sampling", "--cone-angle", "--greedy", "--ilp-time", "--lkh-time", "--exact-time",
    "--threads", "--save-plan", "--save-coverage", "--two-phase", "--region", "--tour-scaling",
    "--enhance-gap", "--photo-speed", "--search-moves", "--coverage-weight", "--save-flight"};
const std::vector<std::string> SWITCH_FLAGS = {
    "--no-seeding", "--greedy-variants", "--no-lp", "--no-ilp", "--no-lkh", "--exact-tsp",
    "--overlap", "--enhance", "--enhance-variants", "--help"};
const std::vector<double> JOINT_LAMBDAS = {0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0};
constexpr int SCALING_NEIGHBOURS = 10;          // K of the neighbour list 2-opt row
constexpr int SCALING_DFJ_LIMIT = 200;          // DFJ only up to X nodes


/* =========================================================================
    Command line parsing, false with a message in error on a bad flag
   ========================================================================= */
bool contains(const std::vector<std::string>& list, const std::string& s)
{
    return std::find(list.begin(), list.end(), s) != list.end();
}


bool parseArgs(int argc, char** argv, std::map<std::string, std::string>& args,
               std::string& error)
{
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (contains(SWITCH_FLAGS, flag)) {
            args[flag] = "1";
        } else if (contains(VALUE_FLAGS, flag)) {
            if (i + 1 >= argc) {
                error = "missing value after " + flag;
                return false;
            }
            args[flag] = argv[++i];
        } else {
            error = "unknown flag " + flag;
            return false;
        }
    }
    return true;
}


std::vector<int> parseSizes(const std::string& list)
{
    std::vector<int> sizes;
    std::stringstream s(list);
    std::string item;
    while (std::getline(s, item, ','))
        sizes.push_back(std::stoi(item));
    return sizes;
}


/* =========================================================================
    Flag overrides on top of the YAML config, throws on a bad number
   ========================================================================= */
void applyOverrides(const std::map<std::string, std::string>& args,
                    coverage::PlannerConfig& cfg, BenchOptions& opt)
{
    auto has = [&](const char* f) { return args.count(f) > 0; };
    auto value = [&](const char* f) { return args.at(f); };

    // Read the benchmark flags
    if (has("--runs"))
        opt.runs = std::stoi(value("--runs"));
    if (has("--seed0"))
        opt.seed0 = std::stoull(value("--seed0"));
    if (has("--tag"))
        opt.tag = value("--tag");
    if (has("--out"))
        opt.out_dir = value("--out");
    if (has("--save-plan"))
        opt.save_plan = value("--save-plan");
    if (has("--save-coverage"))
        opt.save_coverage = value("--save-coverage");
    if (has("--two-phase"))
        opt.two_phase_candidates = std::stoi(value("--two-phase"));
    if (has("--region"))
        opt.region_patches = std::stoi(value("--region"));
    if (has("--tour-scaling"))
        opt.tour_scaling = parseSizes(value("--tour-scaling"));
    if (has("--enhance-gap"))
        opt.enhance_gap_candidates = std::stoi(value("--enhance-gap"));
    if (has("--save-flight"))
        opt.save_flight = value("--save-flight");
    opt.greedy_variants = has("--greedy-variants");
    opt.enhance_variants = has("--enhance-variants");
    opt.enhance = has("--enhance") || opt.enhance_variants;

    // Read the planner flags
    if (has("--patch-size"))
        cfg.patch_size = std::stod(value("--patch-size"));
    if (has("--candidate-ratio"))
        cfg.candidate_ratio = std::stod(value("--candidate-ratio"));
    if (has("--sampling"))
        cfg.sampling = value("--sampling");
    if (has("--no-seeding"))
        cfg.per_patch_seeding = false;
    if (has("--cone-angle"))
        cfg.cone_angle_deg = std::stod(value("--cone-angle"));
    if (has("--greedy"))
        cfg.greedy = value("--greedy");
    if (has("--no-lp"))
        cfg.run_lp = false;
    if (has("--no-ilp"))
        cfg.run_ilp = false;
    if (has("--ilp-time"))
        cfg.ilp_time_limit = std::stod(value("--ilp-time"));
    if (has("--no-lkh"))
        cfg.run_lkh = false;
    if (has("--lkh-time"))
        cfg.lkh_time_limit = std::stod(value("--lkh-time"));
    if (has("--exact-tsp"))
        cfg.run_exact_tsp = true;
    if (has("--exact-time"))
        cfg.exact_tsp_time_limit = std::stod(value("--exact-time"));
    if (has("--overlap"))
        cfg.eval_overlap = true;
    if (has("--threads"))
        cfg.threads = std::stoi(value("--threads"));
    if (has("--photo-speed"))
        cfg.photo_speed = std::stod(value("--photo-speed"));
    if (has("--search-moves"))
        cfg.search_moves = std::stoll(value("--search-moves"));
    if (has("--coverage-weight"))
        cfg.coverage_weight = std::stod(value("--coverage-weight"));
}


/* =========================================================================
    Shared columns, the setting of the invocation first in every row
   ========================================================================= */
void setSettings(CsvTable& t, const coverage::PlannerConfig& cfg, const BenchOptions& opt)
{
    t.set("model", cfg.model_name);
    t.set("tag", opt.tag);
    t.set("patch_size", cfg.patch_size);
    t.set("candidate_ratio", cfg.candidate_ratio);
    t.set("sampling", cfg.sampling);
    t.set("seeding", cfg.per_patch_seeding);
    t.set("cone_angle_deg", cfg.cone_angle_deg);
    t.set("incidence_deg", cfg.incidence_max_deg);
    t.set("threads", cfg.threads);
}


void setRunColumns(CsvTable& t, const coverage::RunResult& r)
{
    t.set("seed", r.seed);
    t.set("m", r.patches);
    t.set("n", r.candidates);
    t.set("nnz", r.nnz);
    t.set("delta", r.delta);
    t.set("coverable", r.coverable);
    t.set("coverable_ratio", r.patches > 0 ? double(r.coverable) / r.patches : 0.0);
    t.set("draws", r.sample_stats.draws);
    t.set("rejected_clearance", r.sample_stats.rejected_clearance);
    t.set("rejected_reach", r.sample_stats.rejected_reach);
    t.set("rejected_visibility", r.sample_stats.rejected_visibility);
    t.set("seeded_patches", r.sample_stats.seeded_patches);
    t.set("pairs_tested", r.vis_stats.pairs_tested);
    t.set("dda_calls", r.vis_stats.dda_calls);
    t.set("dda_steps", r.vis_stats.dda_steps);
    t.set("sample_ms", r.sample_ms);
    t.set("visibility_ms", r.visibility_ms);
}


void writeRunRows(CsvTable& t, const coverage::PlannerConfig& cfg, const BenchOptions& opt,
                  const coverage::RunResult& r)
{
    // List the covers, the ILP cover also pays for its greedy warm start
    std::vector<std::tuple<const char*, const coverage::CoverSolution*, double>> covers = {
        {"greedy", &r.greedy, r.greedy.ms}};
    if (r.has_ilp)
        covers.emplace_back("ilp", &r.ilp, r.greedy.ms + r.ilp.ms);

    for (const auto& c : covers) {
        const coverage::CoverSolution& s = *std::get<1>(c);
        const double cover_total_ms = std::get<2>(c);
        std::vector<std::pair<const char*, const coverage::TourResult*>> tours = {
            {"nn_2opt", &s.nn_2opt}};
        if (cfg.run_lkh)
            tours.emplace_back("lkh", &s.lkh);
        for (const auto& tr : tours) {
            const coverage::TourResult& tour = *tr.second;
            setSettings(t, cfg, opt);
            setRunColumns(t, r);
            const bool is_ilp = std::string(std::get<0>(c)) == "ilp";
            const bool has_exact = !s.exact_method.empty();
            const bool has_overlap = s.overlap.covered > 0;
            const double seen = double(std::max<int64_t>(1, s.overlap.covered));
            t.set("lp_bound", numberOrEmpty(r.lp_ok, r.lp_bound));
            t.set("lp_ok", r.lp_ok);
            t.set("lp_ms", r.lp_ms);
            t.set("cover", std::get<0>(c));
            t.set("cover_ok", s.ok);
            t.set("cover_size", s.chosen.size());
            t.set("cover_ms", s.ms);
            t.set("cover_total_ms", cover_total_ms);
            t.set("gain_evaluations", s.gain_evaluations);
            t.set("pruned", s.pruned);
            t.set("ilp_optimal", numberOrEmpty(is_ilp, double(s.ilp_optimal)));
            t.set("ilp_bound", numberOrEmpty(is_ilp, s.ilp_bound));
            t.set("ilp_gap", numberOrEmpty(is_ilp, s.ilp_gap));
            t.set("matrix_ms", s.matrix_ms);
            t.set("mst", s.mst);
            t.set("double_tree", s.double_tree);
            t.set("exact_method", s.exact_method);
            t.set("exact_length", numberOrEmpty(has_exact && s.exact_optimal, s.exact_length));
            t.set("exact_bound", numberOrEmpty(has_exact, s.exact_bound));
            t.set("exact_optimal", numberOrEmpty(has_exact, double(s.exact_optimal)));
            t.set("exact_ms", numberOrEmpty(has_exact, s.exact_ms));
            t.set("tour", tr.first);
            t.set("tour_ok", tour.ok);
            t.set("length", tour.length);
            t.set("length_euclid", tour.length_euclid);
            t.set("length_safe", tour.length_safe);
            t.set("blocked_edges", tour.blocked_edges);
            t.set("unresolved_edges", tour.unresolved_edges);
            t.set("flight_time", tour.flight_time);
            t.set("flight_time_lb", tour.flight_time_lb);
            t.set("heading_turns", tour.heading_turns);
            t.set("yaw_turns", tour.yaw_turns);
            t.set("yaw_total_deg", tour.yaw_total_deg);
            t.set("tour_ms", tour.ms);
            t.set("safe_ms", tour.safe_ms);
            t.set("nn_length", tour.start_length);
            t.set("passes", tour.passes);
            t.set("moves", tour.moves);
            t.set("coverage", ratioOrEmpty(s.coverage));
            t.set("coverage_ms", s.coverage.ms);
            t.set("overlap", numberOrEmpty(has_overlap, double(s.overlap.repeated) / seen));
            t.set("views_per_cell", numberOrEmpty(has_overlap, double(s.overlap.sightings) / seen));
            t.set("overlap_ms", numberOrEmpty(has_overlap, s.overlap.ms));
            t.set("fc_planner_coverage", ratioOrEmpty(s.fc_planner));
            t.set("fc_planner_points", s.fc_planner.total);
            t.set("fc_planner_ms", s.fc_planner.ms);
            t.set("compute_ms", r.sample_ms + r.visibility_ms + cover_total_ms + s.matrix_ms +
                                    tour.ms + tour.safe_ms);
            t.set("peak_rss_mb", r.peak_rss_mb);
            t.flush();
        }
    }
}


/* =========================================================================
    Files of the first seed, false when one cannot be written
   ========================================================================= */
bool savePlan(const std::string& path, const coverage::RunResult& r)
{
    // Prefer the LKH tour of the greedy cover, fall back to NN plus 2-opt
    const coverage::CoverSolution& s = r.greedy;
    const coverage::TourResult& tour = s.lkh.ok ? s.lkh : s.nn_2opt;
    const int k = int(tour.order.size());
    if (!tour.ok || k < 2 || int(tour.legs.size()) != k)
        return false;

    // Start the closed path at the takeoff node
    const int first = int(std::find(tour.order.begin(), tour.order.end(), 0) - tour.order.begin());
    if (first == k)
        return false;
    std::ofstream f(path);
    f << "x,y,z,kind,yaw_deg,pitch_deg\n";
    auto point = [&f](const Eigen::Vector3d& p) {
        f << p.x() << "," << p.y() << "," << p.z() << ",";
    };
    point(tour.legs[size_t(first)].front());
    f << "takeoff,,\n";

    // Walk every leg once, a blocked edge adds its grid detour before the end node
    for (int e = 0; e < k; ++e) {
        const int q = (first + e) % k;
        const std::vector<Eigen::Vector3d>& leg = tour.legs[size_t(q)];
        for (size_t i = 1; i + 1 < leg.size(); ++i) {
            point(leg[i]);
            f << "detour,,\n";
        }
        const int node = tour.order[size_t((q + 1) % k)];
        point(leg.back());
        if (node == 0) {
            f << "takeoff,,\n";
            continue;
        }
        const coverage::Viewpoint& v = r.views[s.chosen[size_t(node - 1)]];
        f << "viewpoint," << v.yaw * 180.0 / M_PI << "," << v.pitch * 180.0 / M_PI << "\n";
    }
    f.flush();
    return bool(f);
}


bool saveCoverage(const std::string& path, const coverage::CoveragePlanner& planner,
                  const coverage::RunResult& r)
{
    // Score the greedy cover again and keep the first view of every fine cell
    std::vector<coverage::Viewpoint> views;
    views.reserve(r.greedy.chosen.size());
    for (const int j : r.greedy.chosen)
        views.push_back(r.views[j]);
    const coverage::CoverageResult cov = coverage::surfaceCoverage(
        planner.model(), planner.visibility(), views, planner.config().threads, true);

    // Write one flag per fine cell in the order of the model cloud
    std::string text = "covered\n";
    text.reserve(text.size() + 2 * cov.first_view.size());
    for (const int first : cov.first_view) {
        text += first >= 0 ? '1' : '0';
        text += '\n';
    }
    std::ofstream f(path);
    f << text;
    f.flush();
    return bool(f);
}


/* =========================================================================
    Two-phase experiment on tiny sub-instances
   ========================================================================= */
int runTwoPhase(const coverage::CoveragePlanner& planner, const BenchOptions& opt,
                const std::string& out)
{
    const coverage::PlannerConfig& cfg = planner.config();
    CsvTable t(out + "/" + opt.tag + "_runs.csv");

    for (int run = 0; run < opt.runs; ++run) {
        const uint64_t seed = opt.seed0 + uint64_t(run);
        const coverage::RunResult r = planner.sampleAndMatrix(seed);
        std::mt19937_64 rng(seed ^ STREAM_SALT);

        // Cut a small piece out of the run and measure it with straight distances
        SubInstance sub;
        if (!cutSubInstance(planner, r, opt.region_patches, opt.two_phase_candidates, rng, sub))
            continue;
        std::vector<Eigen::Vector3d> nodes = {sub.start};
        for (const coverage::Viewpoint& v : sub.views)
            nodes.push_back(v.position);
        const coverage::DistanceMatrix d = coverage::euclideanMatrix(nodes);

        // Enumerate the minimal covers with their exact tours
        const Clock::time_point t0 = Clock::now();
        std::vector<coverage::CoverTour> covers;
        std::string error;
        if (!coverage::enumerateMinimalCovers(sub.matrix, d, coverage::config::HELD_KARP_LIMIT,
                                              covers, error)) {
            std::printf("[bench] two-phase seed %lu skipped: %s\n", (unsigned long)seed,
                        error.c_str());
            continue;
        }
        const double enum_ms = coverage::elapsedMs(t0);

        // Find the two-phase solutions, the ILP optimum and the best tour among least covers
        coverage::IlpResult ilp = coverage::solveIlp(
            sub.matrix, coverage::greedyLazy(sub.matrix).chosen, cfg.ilp_time_limit);
        std::sort(ilp.chosen.begin(), ilp.chosen.end());
        int two = -1;
        int lex = -1;
        for (size_t q = 0; q < covers.size(); ++q) {
            if (covers[q].chosen == ilp.chosen)
                two = int(q);
            const size_t sz = covers[q].chosen.size();
            if (lex < 0 || sz < covers[lex].chosen.size() ||
                (sz == covers[lex].chosen.size() && covers[q].length < covers[lex].length))
                lex = int(q);
        }
        if (two < 0 || !ilp.optimal) {
            std::printf("[bench] two-phase seed %lu skipped: ILP cover not found\n",
                        (unsigned long)seed);
            continue;
        }

        // Write one row per lambda
        for (const double lambda : JOINT_LAMBDAS) {
            const int best = coverage::bestJoint(covers, lambda);
            const double j_two = covers[two].length + lambda * covers[two].chosen.size();
            const double j_lex = covers[lex].length + lambda * covers[lex].chosen.size();
            const double j_star = covers[best].length + lambda * covers[best].chosen.size();
            t.set("model", cfg.model_name);
            t.set("tag", opt.tag);
            t.set("seed", seed);
            t.set("patch_size", cfg.patch_size);
            t.set("candidates", sub.matrix.cols);
            t.set("rows", sub.matrix.coverableRows());
            t.set("minimal_covers", covers.size());
            t.set("enum_ms", enum_ms);
            t.set("lambda", lambda);
            t.set("s_two_phase", covers[two].chosen.size());
            t.set("l_two_phase", covers[two].length);
            t.set("j_two_phase", j_two);
            t.set("s_lex", covers[lex].chosen.size());
            t.set("l_lex", covers[lex].length);
            t.set("j_lex", j_lex);
            t.set("s_star", covers[best].chosen.size());
            t.set("l_star", covers[best].length);
            t.set("j_star", j_star);
            t.set("ratio_two_phase", j_star > 0.0 ? j_two / j_star : 1.0);
            t.set("ratio_lex", j_star > 0.0 ? j_lex / j_star : 1.0);
            t.flush();
        }
        std::printf("[bench] two-phase seed %lu: %d candidates, %d rows, %zu minimal covers, "
                    "%.1f ms\n", (unsigned long)seed, sub.matrix.cols, sub.matrix.coverableRows(),
                    covers.size(), enum_ms);
        std::fflush(stdout);
    }
    return t.failed() ? 1 : 0;
}


/* =========================================================================
    Tour scaling on random subsets of candidate positions
   ========================================================================= */
int runTourScaling(const coverage::CoveragePlanner& planner, const BenchOptions& opt,
                   const std::string& out)
{
    const coverage::PlannerConfig& cfg = planner.config();
    CsvTable t(out + "/" + opt.tag + "_runs.csv");
    bool failed = false;

    for (int run = 0; run < opt.runs; ++run) {
        const uint64_t seed = opt.seed0 + uint64_t(run);
        const coverage::RunResult r = planner.sampleAndMatrix(seed);
        std::mt19937_64 rng(seed ^ STREAM_SALT);
        for (const int k : opt.tour_scaling) {
            if (k < 2 || k - 1 > r.candidates)
                continue;

            // Draw k minus one candidates and add the start
            std::vector<int> idx(static_cast<size_t>(r.candidates));
            std::iota(idx.begin(), idx.end(), 0);
            std::shuffle(idx.begin(), idx.end(), rng);
            std::vector<Eigen::Vector3d> nodes = {cfg.start};
            for (int q = 0; q < k - 1; ++q)
                nodes.push_back(r.views[idx[q]].position);
            const coverage::DistanceMatrix d = coverage::euclideanMatrix(nodes);

            // Time every solver on the same matrix
            Clock::time_point t0 = Clock::now();
            const std::vector<int> nn = coverage::nearestNeighbour(d);
            const double nn_ms = coverage::elapsedMs(t0);
            auto improve = [&](int kn, coverage::TwoOptStats& st, double& ms) {
                std::vector<int> tour = nn;
                const Clock::time_point s0 = Clock::now();
                coverage::twoOpt(d, tour, kn, st);
                ms = coverage::elapsedMs(s0);
                return coverage::tourLength(d, tour);
            };
            coverage::TwoOptStats first_st;
            coverage::TwoOptStats knn_st;
            double first_ms = 0.0;
            double knn_ms = 0.0;
            const double first_len = improve(0, first_st, first_ms);
            const double knn_len = improve(SCALING_NEIGHBOURS, knn_st, knn_ms);
            t0 = Clock::now();
            const double mst = coverage::mstLength(d, nullptr);
            const double mst_ms = coverage::elapsedMs(t0);
            const double dt = coverage::tourLength(d, coverage::doubleTree(d));
            coverage::LkhResult lk;
            if (cfg.run_lkh)
                lk = coverage::solveLkh(d, planner.lkhBinary(), seed, cfg.lkh_time_limit);
            coverage::ExactTspResult ex;
            const bool has_exact = cfg.run_exact_tsp && k <= SCALING_DFJ_LIMIT;
            if (has_exact)
                ex = coverage::solveDfj(d, cfg.exact_tsp_time_limit);

            // Write one row per tour size, a failed LKH call keeps a zero flag
            t.set("model", cfg.model_name);
            t.set("tag", opt.tag);
            t.set("seed", seed);
            t.set("k", k);
            t.set("nn_length", coverage::tourLength(d, nn));
            t.set("nn_ms", nn_ms);
            t.set("first_length", first_len);
            t.set("first_ms", first_ms);
            t.set("first_passes", first_st.passes);
            t.set("first_moves", first_st.moves);
            t.set("knn_length", knn_len);
            t.set("knn_ms", knn_ms);
            t.set("knn_passes", knn_st.passes);
            t.set("knn_moves", knn_st.moves);
            t.set("mst", mst);
            t.set("mst_ms", mst_ms);
            t.set("double_tree", dt);
            t.set("lkh_ok", lk.ok);
            t.set("lkh_length", numberOrEmpty(lk.ok, lk.length));
            t.set("lkh_ms", numberOrEmpty(cfg.run_lkh, lk.ms));
            t.set("dfj_optimal", numberOrEmpty(has_exact, double(ex.optimal)));
            t.set("dfj_length", numberOrEmpty(has_exact && ex.optimal, ex.length));
            t.set("dfj_bound", numberOrEmpty(has_exact, ex.bound));
            t.set("dfj_ms", numberOrEmpty(has_exact, ex.ms));
            t.flush();
            std::printf("[bench] tour scaling seed %lu k %d: 2-opt %.1f ms, lkh %.1f ms\n",
                        (unsigned long)seed, k, first_ms, lk.ms);
            std::fflush(stdout);
            if (!lk.error.empty()) {
                std::fprintf(stderr, "[bench] seed %lu k %d: %s\n", (unsigned long)seed, k,
                             lk.error.c_str());
                failed = true;
            }
        }
    }
    return failed || t.failed() ? 1 : 0;
}

}  // namespace


int main(int argc, char** argv)
{
    // Parse the flags and load the config
    std::map<std::string, std::string> args;
    std::string error;
    if (!parseArgs(argc, argv, args, error)) {
        std::fprintf(stderr, "[bench] %s\n%s", error.c_str(), HELP_TEXT);
        return 2;
    }
    if (args.count("--help") || !args.count("--config")) {
        std::printf("%s", HELP_TEXT);
        return args.count("--help") ? 0 : 2;
    }
    coverage::PlannerConfig cfg;
    BenchOptions opt;
    try {
        cfg = coverage::loadConfig(coverage::resolvePath(args.at("--config")));
        applyOverrides(args, cfg, opt);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[bench] %s\n", e.what());
        return 2;
    }

    // Prepare the output folder and the planner
    namespace fs = std::filesystem;
    const std::string out = opt.out_dir.empty()
                                ? coverage::resolvePath("results/" + cfg.model_name)
                                : opt.out_dir;
    std::error_code ec;
    fs::create_directories(out, ec);
    if (ec) {
        std::fprintf(stderr, "[bench] cannot create %s\n", out.c_str());
        return 2;
    }
    coverage::CoveragePlanner planner(cfg);
    if (!planner.prepare(error)) {
        std::fprintf(stderr, "[bench] prepare failed: %s\n", error.c_str());
        return 1;
    }
    const coverage::PrepareStats& prep = planner.prepareStats();
    std::printf("[bench] %s r %.2f: %ld cells, %d patches, grid %ld free of %ld, prepare %.1f ms\n",
                cfg.model_name.c_str(), cfg.patch_size, long(prep.cells), prep.patches,
                long(prep.grid_free), long(prep.grid_cells),
                prep.load_ms + prep.patch_ms + prep.grid_ms + prep.fc_load_ms);
    {
        CsvTable t(out + "/" + opt.tag + "_prepare.csv");
        t.set("model", cfg.model_name);
        t.set("tag", opt.tag);
        t.set("patch_size", cfg.patch_size);
        t.set("cells", prep.cells);
        t.set("patches", prep.patches);
        t.set("grid_cells", prep.grid_cells);
        t.set("grid_free", prep.grid_free);
        t.set("grid_components", prep.grid_components);
        t.set("grid_reachable", prep.grid_reachable);
        t.set("fc_planner_points", prep.fc_points);
        t.set("occupancy_bytes", prep.occupancy_bytes);
        t.set("load_ms", prep.load_ms);
        t.set("patch_ms", prep.patch_ms);
        t.set("grid_ms", prep.grid_ms);
        t.set("fc_planner_load_ms", prep.fc_load_ms);
        t.flush();
        if (t.failed())
            return 1;
    }

    // Case A, one of the experiments replaces the main runs
    if (opt.two_phase_candidates > 0)
        return runTwoPhase(planner, opt, out);
    if (!opt.tour_scaling.empty())
        return runTourScaling(planner, opt, out);
    if (opt.enhance_gap_candidates > 0)
        return coverage::bench::runEnhanceGap(planner, opt, out);
    if (opt.enhance)
        return coverage::bench::runEnhance(planner, opt, out);

    // Case B, main runs, one row per seed, cover and tour
    CsvTable runs(out + "/" + opt.tag + "_runs.csv");
    CsvTable greedy(out + "/" + opt.tag + "_greedy.csv");
    coverage::RunOptions run_opt;
    run_opt.greedy_variants = opt.greedy_variants;
    bool failed = false;
    for (int run = 0; run < opt.runs; ++run) {
        const uint64_t seed = opt.seed0 + uint64_t(run);
        const Clock::time_point t0 = Clock::now();

        // Keep the flown path of the first seed when its plan is saved
        run_opt.keep_paths = run == 0 && !opt.save_plan.empty();
        const coverage::RunResult r = planner.run(seed, run_opt);
        writeRunRows(runs, cfg, opt, r);
        for (const coverage::GreedyVariant& v : r.greedy_variants) {
            setSettings(greedy, cfg, opt);
            setRunColumns(greedy, r);
            greedy.set("variant", v.name);
            greedy.set("size", v.result.chosen.size());
            greedy.set("size_pruned", v.size_pruned);
            greedy.set("ms", v.result.ms);
            greedy.set("gain_evaluations", v.result.gain_evaluations);
            greedy.set("same_as_lazy", v.same_as_lazy);
            greedy.flush();
        }
        if (run == 0 && !opt.save_plan.empty() && !savePlan(opt.save_plan, r)) {
            std::fprintf(stderr, "[bench] cannot save the plan to %s\n", opt.save_plan.c_str());
            failed = true;
        }
        if (run == 0 && !opt.save_coverage.empty() &&
            !saveCoverage(opt.save_coverage, planner, r)) {
            std::fprintf(stderr, "[bench] cannot save the coverage to %s\n",
                         opt.save_coverage.c_str());
            failed = true;
        }

        // Report a failed LKH call, its rows keep a zero flag
        for (const coverage::CoverSolution* s : {&r.greedy, &r.ilp}) {
            if (s->lkh.error.empty())
                continue;
            std::fprintf(stderr, "[bench] seed %lu: %s\n", (unsigned long)seed,
                         s->lkh.error.c_str());
            failed = true;
        }

        // Print one progress line per seed
        std::printf("[bench] %s seed %lu (%d/%d): m %d N %d nnz %ld P* %.3f | greedy %zu",
                    cfg.model_name.c_str(), (unsigned long)seed, run + 1, opt.runs, r.patches,
                    r.candidates, long(r.nnz),
                    r.patches > 0 ? double(r.coverable) / r.patches : 0.0, r.greedy.chosen.size());
        if (r.has_ilp)
            std::printf(" ilp %zu%s", r.ilp.chosen.size(), r.ilp.ilp_optimal ? " opt" : "");
        std::printf(" | L 2opt %.1f", r.greedy.nn_2opt.length_safe);
        if (r.greedy.lkh.ok)
            std::printf(" lkh %.1f", r.greedy.lkh.length_safe);
        std::printf(" | coverage %.2f%%", 100.0 * r.greedy.coverage.ratio);
        if (r.greedy.fc_planner.total > 0)
            std::printf(" fc-method %.2f%%", 100.0 * r.greedy.fc_planner.ratio);
        if (r.greedy.nn_2opt.unresolved_edges > 0)
            std::printf(" | %d edges without a path", r.greedy.nn_2opt.unresolved_edges);
        std::printf(" | %.1f s\n", coverage::elapsedMs(t0) / 1000.0);
        std::fflush(stdout);
    }
    if (failed || runs.failed() || greedy.failed())
        return 1;
    std::printf("[bench] wrote %s/%s_runs.csv\n", out.c_str(), opt.tag.c_str());
    return 0;
}
