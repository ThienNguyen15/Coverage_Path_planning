/* =========================================================================
    visibility.cpp, rules R1 to R4 and the CSC and CSR visibility matrix

    1. CoverMatrix
       - buildRows transposes CSC into CSR with a counting pass, O(nnz),
         columns are visited in order so every row list comes out sorted

    2. VisibilityChecker::visible
       - Range on squared lengths, then incidence, then the frustum in the
         camera frame, then the DDA, each test only runs when the cheaper
         ones passed

    3. VisibilityChecker::buildMatrix
       - One column per viewpoint, dynamic OpenMP schedule because the
         number of nearby patches varies a lot between viewpoints
       - Columns are concatenated in viewpoint order after the loop
   ========================================================================= */
#include "coverage_path_planning/visibility.hpp"

#include <cmath>
#include <algorithm>

namespace coverage {

void CoverMatrix::buildRows()
{
    // Count the entries of every row
    row_start.assign(size_t(rows) + 1, 0);
    for (const int i : col_rows)
        ++row_start[size_t(i) + 1];
    for (int i = 0; i < rows; ++i)
        row_start[i + 1] += row_start[i];

    // Fill rows by scanning the columns in order
    row_cols.resize(col_rows.size());
    std::vector<int64_t> fill(row_start.begin(), row_start.end() - 1);
    for (int j = 0; j < cols; ++j) {
        for (int64_t k = col_start[j]; k < col_start[j + 1]; ++k)
            row_cols[fill[col_rows[k]]++] = j;
    }
}


int CoverMatrix::maxColumn() const
{
    int best = 0;
    for (int j = 0; j < cols; ++j)
        best = std::max(best, columnSize(j));
    return best;
}


int CoverMatrix::coverableRows() const
{
    int count = 0;
    for (int i = 0; i < rows; ++i)
        count += rowSize(i) > 0 ? 1 : 0;
    return count;
}


VisibilityChecker::VisibilityChecker(const SurfaceModel& model, const CameraModel& camera,
                                     const PlannerConfig& cfg)
    : VisibilityChecker(model, model.patches(), camera, cfg)
{
}


VisibilityChecker::VisibilityChecker(const SurfaceModel& model, const std::vector<Patch>& patches,
                                     const CameraModel& camera, const PlannerConfig& cfg)
    : model_(&model),
      patches_(&patches),
      camera_(camera),
      d_max_(cfg.d_max),
      d_min_sq_(cfg.d_min * cfg.d_min),
      d_max_sq_(cfg.d_max * cfg.d_max),
      cos_incidence_(std::cos(cfg.incidence_max_deg * M_PI / 180.0)),
      skip_(cfg.occlusion_skip_cells),
      threads_(cfg.threads)
{
    // Hash the patch representatives with the camera range as cell edge
    std::vector<Eigen::Vector3d> centers;
    centers.reserve(patches.size());
    for (const Patch& p : patches)
        centers.push_back(p.center);
    patch_hash_.build(centers, cfg.d_max);
}


bool VisibilityChecker::visible(const Eigen::Vector3d& eye, const Eigen::Matrix3d& rot,
                                const Eigen::Vector3d& target, const Eigen::Vector3d& normal,
                                const Eigen::Vector3i& target_cell, VisibilityStats& stats) const
{
    // Check R1, the range on squared lengths
    const Eigen::Vector3d d = target - eye;
    const double dist_sq = d.squaredNorm();
    if (dist_sq < d_min_sq_ || dist_sq > d_max_sq_)
        return false;

    // Check R3, camera in front of the surface and not too oblique
    if (-normal.dot(d) < cos_incidence_ * std::sqrt(dist_sq))
        return false;

    // Check R2, the four frustum planes in the camera frame
    if (!camera_.inFov(rot.transpose() * d))
        return false;

    // Check R4, no surface cell on the segment outside the target neighbourhood
    ++stats.dda_calls;
    return !model_->occupancy().rayBlocked(eye, target, model_->voxelSize(), target_cell, skip_,
                                           stats.dda_steps);
}


bool VisibilityChecker::seesPatch(const Viewpoint& v, int patch, VisibilityStats& stats) const
{
    const Patch& p = (*patches_)[patch];
    const Eigen::Matrix3d rot = CameraModel::rotation(v.yaw, v.pitch);
    ++stats.pairs_tested;
    return visible(v.position, rot, p.center, p.normal, p.cell, stats);
}


CoverMatrix VisibilityChecker::buildMatrix(const std::vector<Viewpoint>& views,
                                           VisibilityStats& stats) const
{
    const std::vector<Patch>& patches = *patches_;
    const int n = int(views.size());
    std::vector<std::vector<int>> columns(static_cast<size_t>(n));

    // Test the nearby patches of every viewpoint in parallel
    #pragma omp parallel num_threads(threads_)
    {
        VisibilityStats local;
        #pragma omp for schedule(dynamic, 16)
        for (int j = 0; j < n; ++j) {
            const Viewpoint& v = views[j];
            const Eigen::Matrix3d rot = CameraModel::rotation(v.yaw, v.pitch);
            std::vector<int>& col = columns[j];
            patch_hash_.forEachNear(v.position, [&](int i) {
                const Patch& p = patches[i];
                ++local.pairs_tested;
                if (visible(v.position, rot, p.center, p.normal, p.cell, local))
                    col.push_back(i);
            });
            std::sort(col.begin(), col.end());
        }
        #pragma omp critical
        stats.add(local);
    }

    // Concatenate the columns in viewpoint order
    CoverMatrix a;
    a.rows = int(patches.size());
    a.cols = n;
    a.col_start.assign(size_t(n) + 1, 0);
    for (int j = 0; j < n; ++j)
        a.col_start[j + 1] = a.col_start[j] + int64_t(columns[j].size());
    a.col_rows.resize(size_t(a.col_start[n]));
    for (int j = 0; j < n; ++j) {
        std::copy(columns[j].begin(), columns[j].end(), a.col_rows.begin() + a.col_start[j]);
        std::vector<int>().swap(columns[j]);
    }
    a.buildRows();
    return a;
}

}  // namespace coverage
