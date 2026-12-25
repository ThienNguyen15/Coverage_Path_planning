/* =========================================================================
    config.cpp, YAML loader and consistency checks of PlannerConfig

    1. loadConfig
       - Reads every section with typed getters, absent keys keep defaults
       - The ground key accepts a height or the word none
       - Throws std::runtime_error when the file cannot be parsed

    2. PlannerConfig::validate
       - Ranges, the patch size against the voxel size, strategy names
       - Path clearance large enough that an edge between two free grid
         cells keeps out of every surface cell

    3. PlannerConfig::validateEnhance
       - Ranges of the enhance section, apart from the base plan, which runs
         without them

    4. resolvePath
       - Relative paths are taken from the package source folder
   ========================================================================= */
#include "coverage_path_planning/config.hpp"

#include <cmath>
#include <sstream>
#include <stdexcept>
#include <yaml-cpp/yaml.h>

namespace coverage {

namespace {

/* =========================================================================
    Typed YAML getter, keeps the default when the key is absent
   ========================================================================= */
template <typename T>
void readKey(const YAML::Node& node, const char* key, T& value)
{
    if (node && node[key])
        value = node[key].as<T>();
}

}  // namespace


PlannerConfig loadConfig(const std::string& path)
{
    YAML::Node root;
    try {
        root = YAML::LoadFile(path);
    } catch (const YAML::Exception& e) {
        throw std::runtime_error("cannot read config " + path + ": " + e.what());
    }

    PlannerConfig cfg;
    try {
        // Read the model section, the ground is a height or none
        const YAML::Node model = root["model"];
        readKey(model, "name", cfg.model_name);
        readKey(model, "cloud", cfg.cloud_path);
        readKey(model, "fc_cloud", cfg.fc_cloud_path);
        readKey(model, "voxel_size", cfg.voxel_size);
        readKey(model, "patch_size", cfg.patch_size);
        readKey(model, "safe_height", cfg.safe_height);
        if (model && model["ground"]) {
            const YAML::Node ground = model["ground"];
            const bool none = ground.IsNull() || (ground.IsScalar() && ground.Scalar() == "none");
            cfg.has_ground = !none;
            if (!none)
                cfg.ground_z = ground.as<double>();
        }

        // Read the camera section
        const YAML::Node camera = root["camera"];
        readKey(camera, "fov_h_deg", cfg.fov_h_deg);
        readKey(camera, "fov_v_deg", cfg.fov_v_deg);
        readKey(camera, "d_min", cfg.d_min);
        readKey(camera, "d_max", cfg.d_max);
        readKey(camera, "fc_max_dist", cfg.fc_max_dist);
        readKey(camera, "incidence_max_deg", cfg.incidence_max_deg);
        readKey(camera, "occlusion_skip_cells", cfg.occlusion_skip_cells);
        readKey(camera, "fixed_pitch", cfg.fixed_pitch);
        readKey(camera, "pitch_fixed_deg", cfg.pitch_fixed_deg);
        readKey(camera, "pitch_min_deg", cfg.pitch_min_deg);
        readKey(camera, "pitch_max_deg", cfg.pitch_max_deg);

        // Read the flight section, start is a list of three numbers
        const YAML::Node flight = root["flight"];
        if (flight && flight["start"]) {
            const YAML::Node s = flight["start"];
            if (!s.IsSequence() || s.size() != 3)
                throw std::runtime_error("flight.start must be a list of three numbers");
            cfg.start = Eigen::Vector3d(s[0].as<double>(), s[1].as<double>(), s[2].as<double>());
        }
        readKey(flight, "safe_radius", cfg.safe_radius);
        readKey(flight, "v_max", cfg.v_max);
        readKey(flight, "a_max", cfg.a_max);
        readKey(flight, "path_clearance", cfg.path_clearance);
        readKey(flight, "path_grid", cfg.path_grid);

        // Read the sampling section
        const YAML::Node sampling = root["sampling"];
        readKey(sampling, "strategy", cfg.sampling);
        readKey(sampling, "per_patch_seeding", cfg.per_patch_seeding);
        readKey(sampling, "candidate_ratio", cfg.candidate_ratio);
        readKey(sampling, "offset_min", cfg.offset_min);
        readKey(sampling, "offset_max", cfg.offset_max);
        readKey(sampling, "cone_angle_deg", cfg.cone_angle_deg);
        readKey(sampling, "max_tries", cfg.max_tries);

        // Read the set cover section
        const YAML::Node cover = root["set_cover"];
        readKey(cover, "greedy", cfg.greedy);
        readKey(cover, "prune", cfg.prune);
        readKey(cover, "run_ilp", cfg.run_ilp);
        readKey(cover, "ilp_time_limit", cfg.ilp_time_limit);
        readKey(cover, "run_lp", cfg.run_lp);

        // Read the TSP section
        const YAML::Node tsp = root["tsp"];
        readKey(tsp, "run_lkh", cfg.run_lkh);
        readKey(tsp, "lkh_path", cfg.lkh_path);
        readKey(tsp, "lkh_time_limit", cfg.lkh_time_limit);
        readKey(tsp, "run_exact", cfg.run_exact_tsp);
        readKey(tsp, "exact_time_limit", cfg.exact_tsp_time_limit);
        readKey(tsp, "held_karp_max", cfg.held_karp_max);

        // Read the section of the enhanced plan
        const YAML::Node enhance = root["enhance"];
        readKey(enhance, "camera_rate_deg", cfg.camera_rate_deg);
        readKey(enhance, "photo_speed", cfg.photo_speed);
        readKey(enhance, "flight_clearance", cfg.flight_clearance);
        readKey(enhance, "search_moves", cfg.search_moves);
        readKey(enhance, "temperature_start", cfg.temperature_start);
        readKey(enhance, "temperature_end", cfg.temperature_end);
        readKey(enhance, "coverage_weight", cfg.coverage_weight);
        readKey(enhance, "detail_size", cfg.detail_size);

        // Read the evaluation and runtime sections
        const YAML::Node evaluation = root["evaluation"];
        readKey(evaluation, "coverage", cfg.eval_coverage);
        readKey(evaluation, "overlap", cfg.eval_overlap);
        readKey(evaluation, "fc_planner_coverage", cfg.eval_fc_planner);
        readKey(evaluation, "turn_angle_deg", cfg.turn_angle_deg);
        const YAML::Node runtime = root["runtime"];
        readKey(runtime, "threads", cfg.threads);
    } catch (const YAML::Exception& e) {
        throw std::runtime_error("bad value in config " + path + ": " + e.what());
    }
    return cfg;
}


std::string PlannerConfig::validate() const
{
    std::ostringstream err;
    const double ratio = patch_size / voxel_size;

    // Check the model scale
    if (voxel_size <= 0.0)
        err << "voxel_size must be positive";
    else if (patch_size < voxel_size || std::fabs(ratio - std::round(ratio)) > 1e-6)
        err << "patch_size must be an integer multiple of voxel_size";

    // Check the camera
    else if (fov_h_deg <= 0.0 || fov_h_deg >= 180.0 || fov_v_deg <= 0.0 || fov_v_deg >= 180.0)
        err << "fov_h_deg and fov_v_deg must lie in (0, 180)";
    else if (d_min < 0.0 || d_max <= d_min)
        err << "camera range needs 0 <= d_min < d_max";
    else if (incidence_max_deg <= 0.0 || incidence_max_deg > 90.0)
        err << "incidence_max_deg must lie in (0, 90]";
    else if (pitch_min_deg > pitch_max_deg)
        err << "pitch_min_deg must not exceed pitch_max_deg";
    else if (occlusion_skip_cells < 0)
        err << "occlusion_skip_cells must be non-negative";

    // Check the sampling
    else if (offset_min <= 0.0 || offset_max < offset_min || offset_max > d_max)
        err << "sampling offsets need 0 < offset_min <= offset_max <= d_max";
    else if (candidate_ratio <= 0.0 || max_tries < 1)
        err << "candidate_ratio must be positive and max_tries at least 1";
    else if (cone_angle_deg < 0.0 || cone_angle_deg > 90.0)
        err << "cone_angle_deg must lie in [0, 90]";
    else if (sampling != "normal_offset" && sampling != "uniform_shell")
        err << "sampling.strategy must be normal_offset or uniform_shell";

    // Check the solvers and the runtime
    else if (greedy != "naive" && greedy != "lazy" && greedy != "bucket")
        err << "set_cover.greedy must be naive, lazy or bucket";
    else if (held_karp_max < 2 || held_karp_max > config::HELD_KARP_LIMIT)
        err << "tsp.held_karp_max must lie in [2, " << config::HELD_KARP_LIMIT << "]";
    else if (safe_radius < 0.0 || path_clearance < 0.0 || path_grid <= 0.0)
        err << "flight clearances must be non-negative and path_grid positive";
    else if (path_clearance < 0.5 * std::sqrt(3.0) * (path_grid + voxel_size))
        err << "path_clearance must be at least sqrt(3) / 2 * (path_grid + voxel_size), "
               "otherwise a grid edge may cut a surface cell";
    else if (v_max <= 0.0 || a_max <= 0.0)
        err << "v_max and a_max must be positive";
    else if (turn_angle_deg <= 0.0 || turn_angle_deg >= 180.0)
        err << "evaluation.turn_angle_deg must lie in (0, 180)";
    else if (threads < 1)
        err << "runtime.threads must be at least 1";
    return err.str();
}


std::string PlannerConfig::validateEnhance() const
{
    std::ostringstream err;
    const double detail = detail_size / voxel_size;

    // Check the motion
    if (camera_rate_deg <= 0.0)
        err << "enhance.camera_rate_deg must be positive";
    else if (photo_speed <= 0.0 || photo_speed > v_max)
        err << "enhance.photo_speed must lie in (0, v_max]";
    else if (flight_clearance < 0.0 || flight_clearance >= safe_radius)
        err << "enhance.flight_clearance must be non-negative and below flight.safe_radius";

    // Check the search
    else if (search_moves < 1)
        err << "enhance.search_moves must be at least 1";
    else if (temperature_end <= 0.0 || temperature_start < temperature_end)
        err << "enhance temperatures need 0 < temperature_end <= temperature_start";
    else if (coverage_weight < 0.0)
        err << "enhance.coverage_weight must be non-negative";
    else if (detail_size < voxel_size || std::fabs(detail - std::round(detail)) > 1e-6)
        err << "enhance.detail_size must be an integer multiple of voxel_size";
    return err.str();
}


std::string resolvePath(const std::string& path)
{
    if (path.empty() || path.front() == '/')
        return path;
    return std::string(PACKAGE_SOURCE_DIR) + "/" + path;
}

}  // namespace coverage
