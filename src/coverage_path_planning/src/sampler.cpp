/* =========================================================================
    sampler.cpp, normal offset and uniform shell sampling

    1. ViewpointSampler::sample
       - Target size is the candidate ratio times the patch count
       - Total draws are capped by the target plus the patch count times
         the attempts per patch, the result may be short when the cap hits

    2. ViewpointSampler::normalOffset
       - Direction drawn uniformly on the spherical cap of half angle
         cone_angle_deg around the reversed normal, then split into yaw and
         pitch
       - A gimbal camera clamps the pitch and backs off along its optical
         axis, so the patch sits on the image centre whenever the pitch
         was not clamped
       - A rigid camera keeps its fixed pitch and takes the yaw of the
         horizontal part of that direction, its ray to the patch keeps the
         drawn elevation clamped to a band of the vertical field, so a
         roof sits low in the image at an incidence the rule accepts

    3. ViewpointSampler::uniformShell
       - Uniform position, aimed at the nearest fine cell, kept when that
         cell is visible from it

    4. ViewpointSampler::flyablePosition
       - Clearance to the ground and to the surface, then the free component
         of the start in the path grid
   ========================================================================= */
#include "coverage_path_planning/sampler.hpp"

#include <cmath>
#include <numeric>
#include <algorithm>

namespace coverage {

namespace {

constexpr double HORIZONTAL_EPS = 1e-6;         // below X the direction counts as vertical
constexpr double AIM_FIELD_SHARE = 0.8;         // share of the half field a rigid camera aims into

}  // namespace


ViewpointSampler::ViewpointSampler(const SurfaceModel& model, const VisibilityChecker& vis,
                                   const PathGrid& grid, const PlannerConfig& cfg)
    : model_(&model),
      vis_(&vis),
      grid_(&grid),
      cfg_(cfg),
      cos_cone_(std::cos(cfg.cone_angle_deg * M_PI / 180.0)),
      pitch_fixed_(cfg.pitch_fixed_deg * M_PI / 180.0),
      pitch_min_(cfg.pitch_min_deg * M_PI / 180.0),
      pitch_max_(cfg.pitch_max_deg * M_PI / 180.0),
      aim_band_(AIM_FIELD_SHARE * 0.5 * cfg.fov_v_deg * M_PI / 180.0)
{
    // Inflate the surface box by the camera range for the uniform shell
    shell_lo_ = model.boxMin() - Eigen::Vector3d::Constant(cfg.d_max);
    shell_hi_ = model.boxMax() + Eigen::Vector3d::Constant(cfg.d_max);
}


std::vector<Viewpoint> ViewpointSampler::sample(uint64_t seed, SampleStats& stats) const
{
    std::mt19937_64 rng(seed);
    const int m = int(model_->patches().size());
    const int target = std::max(1, int(std::lround(cfg_.candidate_ratio * m)));
    const uint64_t draw_cap = uint64_t(target + m) * uint64_t(cfg_.max_tries);
    std::vector<Viewpoint> views;
    views.reserve(size_t(target));
    Viewpoint v;

    // Case A, uniform shell, draw until the target or the cap
    if (cfg_.sampling == "uniform_shell") {
        while (int(views.size()) < target && stats.draws < draw_cap) {
            if (uniformShell(rng, v, stats))
                views.push_back(v);
        }
        return views;
    }

    // Case B, normal offset, seed every patch once in random order
    if (cfg_.per_patch_seeding) {
        std::vector<int> order(static_cast<size_t>(m));
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        for (const int pid : order) {
            if (int(views.size()) >= target)
                break;
            for (int t = 0; t < cfg_.max_tries; ++t) {
                if (normalOffset(pid, rng, v, stats)) {
                    views.push_back(v);
                    ++stats.seeded_patches;
                    break;
                }
            }
        }
    }

    // Fill with patches drawn in proportion to their cell count
    const std::vector<int>& cell_patch = model_->cellPatch();
    std::uniform_int_distribution<size_t> pick(0, cell_patch.size() - 1);
    while (int(views.size()) < target && stats.draws < draw_cap) {
        if (normalOffset(cell_patch[pick(rng)], rng, v, stats))
            views.push_back(v);
    }
    return views;
}


bool ViewpointSampler::normalOffset(int patch, std::mt19937_64& rng, Viewpoint& out,
                                    SampleStats& stats) const
{
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    const Patch& p = model_->patches()[patch];
    ++stats.draws;

    // Draw a direction on the spherical cap around the reversed normal
    const Eigen::Vector3d f0 = -p.normal;
    const double cos_a = 1.0 - unit(rng) * (1.0 - cos_cone_);
    const double sin_a = std::sqrt(std::max(0.0, 1.0 - cos_a * cos_a));
    const double beta = 2.0 * M_PI * unit(rng);
    const Eigen::Vector3d u = f0.unitOrthogonal();
    const Eigen::Vector3d w = f0.cross(u);
    const Eigen::Vector3d f = cos_a * f0 + sin_a * (std::cos(beta) * u + std::sin(beta) * w);

    // Split into yaw and pitch, a vertical direction gets a random yaw
    const double horizontal = std::hypot(f.x(), f.y());
    const double elevation = std::atan2(f.z(), horizontal);
    out.yaw = horizontal > HORIZONTAL_EPS ? std::atan2(f.y(), f.x())
                                          : 2.0 * M_PI * unit(rng) - M_PI;
    out.pitch = aimPitch(elevation);

    // Back off along the ray to the patch, the optical axis unless the camera is rigid
    const double ray_pitch = cfg_.fixed_pitch ? std::clamp(elevation, pitch_fixed_ - aim_band_,
                                                           pitch_fixed_ + aim_band_)
                                              : out.pitch;
    const double dist = cfg_.offset_min + (cfg_.offset_max - cfg_.offset_min) * unit(rng);
    out.position = p.center - dist * CameraModel::forward(out.yaw, ray_pitch);

    // Keep the candidate only when it is valid and sees its own patch
    int nearest = -1;
    double clearance = 0.0;
    if (!flyablePosition(out.position, nearest, clearance, stats))
        return false;
    if (!vis_->seesPatch(out, patch, stats.visibility)) {
        ++stats.rejected_visibility;
        return false;
    }
    return true;
}


bool ViewpointSampler::uniformShell(std::mt19937_64& rng, Viewpoint& out,
                                    SampleStats& stats) const
{
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    ++stats.draws;

    // Draw a position in the inflated box
    Eigen::Vector3d x;
    for (int a = 0; a < 3; ++a)
        x[a] = shell_lo_[a] + (shell_hi_[a] - shell_lo_[a]) * unit(rng);
    int nearest = -1;
    double dist = 0.0;
    if (!flyablePosition(x, nearest, dist, stats))
        return false;
    if (dist > cfg_.d_max) {
        ++stats.rejected_visibility;
        return false;
    }

    // Aim at the nearest fine cell and keep the candidate when it sees it
    const Eigen::Vector3d c = model_->cellCenters()[nearest].cast<double>();
    const Eigen::Vector3d n = model_->cellNormals()[nearest].cast<double>();
    const Eigen::Vector3d f = (c - x) / dist;
    out.position = x;
    out.yaw = std::atan2(f.y(), f.x());
    out.pitch = aimPitch(std::atan2(f.z(), std::hypot(f.x(), f.y())));
    const Eigen::Matrix3d rot = CameraModel::rotation(out.yaw, out.pitch);
    ++stats.visibility.pairs_tested;
    if (!vis_->visible(x, rot, c, n, model_->cellIndices()[nearest], stats.visibility)) {
        ++stats.rejected_visibility;
        return false;
    }
    return true;
}


bool ViewpointSampler::flyablePosition(const Eigen::Vector3d& x, int& nearest, double& distance,
                                       SampleStats& stats) const
{
    // Check the ground first, it needs no tree query
    const bool above = !cfg_.has_ground || x.z() >= cfg_.ground_z + cfg_.safe_height;
    if (!above || !model_->nearest().nearest(x, nearest, distance) ||
        distance < cfg_.safe_radius) {
        ++stats.rejected_clearance;
        return false;
    }

    // Reject a position the UAV cannot fly to, such as a closed cavity of the structure
    if (!grid_->reachable(x)) {
        ++stats.rejected_reach;
        return false;
    }
    return true;
}


double ViewpointSampler::aimPitch(double pitch) const
{
    // Use the fixed pitch of a rigid camera, otherwise clamp to the gimbal
    if (cfg_.fixed_pitch)
        return pitch_fixed_;
    return std::min(pitch_max_, std::max(pitch_min_, pitch));
}

}  // namespace coverage
