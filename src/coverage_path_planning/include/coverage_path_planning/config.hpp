/* =========================================================================
    config.hpp, constants and run-time parameters of the coverage planner

    1. config namespace
       - Compile-time constants shared by every stage
       - Values that are fixed by the method, not tuned per model

    2. PlannerConfig
       - Every tunable of one model, read from a YAML file in config/
       - Paths are relative to the package source folder unless absolute
       - validate() reports the first inconsistent value before any stage,
         validateEnhance() does so for the values of the enhanced plan only

    3. loadConfig, resolvePath
       - loadConfig parses one YAML file, keys left out keep the default
       - resolvePath turns a package-relative path into an absolute one
   ========================================================================= */
#pragma once

#include <string>
#include <cstdint>
#include <Eigen/Dense>

namespace coverage {

namespace config {
// === Visibility ===
constexpr int FC_IMAGE_WIDTH = 640;             // X pixel width of the FC-Planner coverage image
constexpr int FC_IMAGE_HEIGHT = 480;            // X pixel height of the FC-Planner coverage image

// === Solvers ===
constexpr double LKH_COST_SCALE = 1000.0;       // metres to integer LKH cost, X units per metre
constexpr int HELD_KARP_LIMIT = 20;             // hard cap on Held-Karp nodes, memory grows as 2^X
constexpr int DFJ_MAX_ROUNDS = 1000;            // cap on subtour elimination rounds
constexpr int TWO_OPT_MAX_PASSES = 100000;      // cap on 2-opt passes
constexpr double TWO_OPT_EPS = 1e-9;            // minimum length gain of an accepted 2-opt move
constexpr int JOINT_MAX_CANDIDATES = 20;        // cap on candidates of the exact joint solver
constexpr int JOINT_TOUR_MAX_CANDIDATES = 16;   // the same with corners, memory grows as X^2 2^X
constexpr int HIGHS_THREADS = 4;                // X HiGHS threads, as the config threads

// === Paths ===
constexpr int PATH_ATTACH_RADIUS = 3;           // coarse cells searched for a free cell near a node
constexpr double BLOCKED_LEG_TIME = 5.0;        // seconds added to a leg off the open cells

// === Timing ===
constexpr double STAGE_WARN_MS = 120000.0;      // warn when one stage runs longer than X ms
}  // namespace config


/* =========================================================================
    PlannerConfig, every tunable of one model

    - Filled by loadConfig from config/<model>.yaml, the benchmark and the
      viz node may override single fields from the command line
    - Angles are stored in degrees as written in the YAML file
   ========================================================================= */
struct PlannerConfig {
    // === Model ===
    std::string model_name = "";
    std::string cloud_path = "";                // fine surface cells with normals
    std::string fc_cloud_path = "";             // dense cloud FC-Planner scores itself on
    double voxel_size = 0.1;                    // fine cell edge in metres
    double patch_size = 1.0;                    // patch edge, an integer multiple of voxel_size
    bool has_ground = false;
    double ground_z = 0.0;                      // ground plane height in the model frame
    double safe_height = 1.5;                   // minimum viewpoint height above the ground

    // === Camera ===
    double fov_h_deg = 75.0;
    double fov_v_deg = 55.0;
    double d_min = 0.0;                         // closest useful range in metres
    double d_max = 8.0;                         // farthest useful range in metres
    double fc_max_dist = 8.0;                   // range of the FC-Planner scoring
    double incidence_max_deg = 60.0;
    int occlusion_skip_cells = 2;               // Chebyshev radius ignored around the target
    bool fixed_pitch = false;                   // rigid camera, the yaw is its only free angle
    double pitch_fixed_deg = -15.0;
    double pitch_min_deg = -85.0;
    double pitch_max_deg = 70.0;

    // === Flight ===
    Eigen::Vector3d start = Eigen::Vector3d::Zero();
    double safe_radius = 3.0;                   // minimum viewpoint distance to the surface
    double v_max = 2.0;
    double a_max = 1.0;
    double path_clearance = 1.0;                // clearance of a free cell in the path grid
    double path_grid = 1.0;                     // edge of the coarse path grid in metres

    // === Sampling ===
    std::string sampling = "normal_offset";     // normal_offset or uniform_shell
    bool per_patch_seeding = true;
    double candidate_ratio = 2.0;               // candidates per patch
    double offset_min = 4.0;                    // camera distance range to the patch
    double offset_max = 7.2;
    double cone_angle_deg = 30.0;               // half angle of the cone around the reversed normal
    int max_tries = 8;                          // attempts per seeded patch

    // === Set cover ===
    std::string greedy = "lazy";                // naive, lazy or bucket
    bool prune = true;
    bool run_ilp = true;
    double ilp_time_limit = 60.0;
    bool run_lp = true;

    // === TSP ===
    bool run_lkh = true;
    std::string lkh_path = "";                  // empty means the copy in third_party
    double lkh_time_limit = 60.0;
    bool run_exact_tsp = false;
    double exact_tsp_time_limit = 60.0;
    int held_karp_max = 16;

    // === Enhanced plan ===
    double camera_rate_deg = 60.0;              // top turning rate of the camera per second
    double photo_speed = 2.0;                   // top speed while a photo is taken
    double flight_clearance = 1.0;              // least distance of the smooth flight to the model
    int64_t search_moves = 2000000;             // work of the joint search
    double temperature_start = 1.5;             // seconds a move may lose, first and last move
    double temperature_end = 0.02;
    double coverage_weight = 60.0;              // seconds one percent of unseen cells is worth
    double detail_size = 0.5;                   // edge of the patches that measure the coverage

    // === Evaluation ===
    bool eval_coverage = true;                  // coverage of the fine cells
    bool eval_overlap = false;                  // viewpoints per cell, slower than the coverage
    bool eval_fc_planner = true;                // coverage the way FC-Planner scores it
    double turn_angle_deg = 60.0;               // a direction change above X degrees is a turn

    // === Runtime ===
    int threads = 4;

    std::string validate() const;
    std::string validateEnhance() const;
};

PlannerConfig loadConfig(const std::string& path);
std::string resolvePath(const std::string& path);

}  // namespace coverage
