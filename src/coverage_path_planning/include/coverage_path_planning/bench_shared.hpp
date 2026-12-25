/* =========================================================================
    bench_shared.hpp, pieces shared by the experiments of coverage_bench

    1. BenchOptions
       - Flags that steer the benchmark itself, the planner flags go to the
         config instead

    2. CsvTable, numberOrEmpty, ratioOrEmpty
       - Rows of one result file, a value that was not computed stays empty

    3. SubInstance, cutSubInstance
       - A few viewpoints around a random patch of one run, small enough for
         the exact solvers
   ========================================================================= */
#pragma once

#include "coverage_path_planning/camera.hpp"
#include "coverage_path_planning/planner.hpp"
#include "coverage_path_planning/evaluator.hpp"
#include "coverage_path_planning/visibility.hpp"

#include <random>
#include <string>
#include <vector>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <Eigen/Dense>

namespace coverage {

namespace bench {

constexpr uint64_t STREAM_SALT = 0x9E3779B97F4A7C15ULL;  // separates bench draws from sampling


/* =========================================================================
    BenchOptions, flags that steer the benchmark itself

    - Filled by coverage_bench, read by every experiment
   ========================================================================= */
struct BenchOptions {
    std::string out_dir = "";
    std::string tag = "main";
    int runs = 30;
    uint64_t seed0 = 1;
    bool greedy_variants = false;
    std::string save_plan = "";
    std::string save_coverage = "";
    int two_phase_candidates = 0;
    int region_patches = 12;                    // patches of a sub-instance
    std::vector<int> tour_scaling;
    bool enhance = false;
    bool enhance_variants = false;
    int enhance_gap_candidates = 0;
    std::string save_flight = "";
};


/* =========================================================================
    CsvTable, keyed rows written in insertion order

    - The first row fixes the header, later rows must repeat the same keys
    - A row that does not reach the file marks the table as failed, the
      first one is reported
   ========================================================================= */
class CsvTable {
public:
    // Construction
    explicit CsvTable(const std::string& path) : path_(path) {}

    // Main API
    template <typename T>
    void set(const std::string& key, const T& value)
    {
        std::ostringstream s;
        s.precision(10);
        s << value;
        keys_.push_back(key);
        values_.push_back(s.str());
    }
    void flush();
    bool failed() const { return failed_; }

private:
    // State
    std::string path_ = "";
    bool failed_ = false;
    std::ofstream out_;
    std::vector<std::string> header_;
    std::vector<std::string> keys_;
    std::vector<std::string> values_;
};


/* =========================================================================
    Number and coverage ratio as text, empty when the value was not computed
   ========================================================================= */
std::string numberOrEmpty(bool computed, double value);
std::string ratioOrEmpty(const CoverageResult& c);


/* =========================================================================
    SubInstance, a tiny cover and tour problem cut from one run

    - Rows are the coverable patches closest to a random one, columns a
      random choice of the viewpoints that see one of them
    - The start is one more of these viewpoints, or the start of the config
      when none is left
   ========================================================================= */
struct SubInstance {
    CoverMatrix matrix;
    std::vector<Viewpoint> views;               // one per column
    Eigen::Vector3d start = Eigen::Vector3d::Zero();
};


/* =========================================================================
    Cut one sub-instance, false when the run covers no patch at all
   ========================================================================= */
bool cutSubInstance(const CoveragePlanner& planner, const RunResult& r, int region_patches,
                    int candidates, std::mt19937_64& rng, SubInstance& sub);

}  // namespace bench

}  // namespace coverage
