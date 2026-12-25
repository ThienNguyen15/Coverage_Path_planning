/* =========================================================================
    surface_model.cpp, loading the fine cells, grouping patches and the
    occupancy grid with its 3D-DDA walk

    1. OccupancyGrid::build, OccupancyGrid::rayBlocked
       - Bit array over the cell bounding box, O(|C| + B / 64)
       - Walk visits the cells crossed by the segment in order of the ray
         parameter, the Chebyshev distance to the end cell never grows

    2. SurfaceModel::load
       - Reads the PCD, checks that every point sits on a cell centre of
         the voxel grid with origin zero, builds the grid and the kd-tree

    3. SurfaceModel::groupPatches
       - Hash on the coarse cell and the signed main axis, O(|C|) expected
       - Second pass picks the cell closest to each patch centroid
   ========================================================================= */
#include "coverage_path_planning/point_io.hpp"
#include "coverage_path_planning/surface_model.hpp"

#include <cmath>
#include <limits>
#include <utility>
#include <algorithm>
#include <unordered_map>

namespace coverage {

void OccupancyGrid::build(const std::vector<Eigen::Vector3i>& cells)
{
    bits_.clear();
    if (cells.empty()) {
        dims_.setZero();
        return;
    }

    // Find the index bounding box
    Eigen::Vector3i lo = cells.front();
    Eigen::Vector3i hi = cells.front();
    for (const Eigen::Vector3i& c : cells) {
        lo = lo.cwiseMin(c);
        hi = hi.cwiseMax(c);
    }
    lo_ = lo;
    dims_ = hi - lo + Eigen::Vector3i::Ones();

    // Set one bit per occupied cell
    const uint64_t total = uint64_t(dims_.x()) * uint64_t(dims_.y()) * uint64_t(dims_.z());
    bits_.assign((total + 63) / 64, 0);
    for (const Eigen::Vector3i& c : cells) {
        const Eigen::Vector3i d = c - lo_;
        const uint64_t bit = (uint64_t(d.z()) * uint64_t(dims_.y()) + uint64_t(d.y())) *
                             uint64_t(dims_.x()) + uint64_t(d.x());
        bits_[bit >> 6] |= uint64_t(1) << (bit & 63);
    }
}


bool OccupancyGrid::rayBlocked(const Eigen::Vector3d& from, const Eigen::Vector3d& to, double edge,
                               const Eigen::Vector3i& end_cell, int skip, uint64_t& steps) const
{
    const double inf = std::numeric_limits<double>::infinity();
    const Eigen::Vector3d dir = to - from;
    Eigen::Vector3i cell = cellOf(from, edge);
    Eigen::Vector3i step = Eigen::Vector3i::Zero();
    Eigen::Vector3d t_max = Eigen::Vector3d::Constant(inf);
    Eigen::Vector3d t_delta = Eigen::Vector3d::Constant(inf);

    // Set the step and the ray parameter of the first face crossing per axis
    for (int a = 0; a < 3; ++a) {
        if (dir[a] > 0.0) {
            step[a] = 1;
            t_max[a] = ((cell[a] + 1) * edge - from[a]) / dir[a];
            t_delta[a] = edge / dir[a];
        } else if (dir[a] < 0.0) {
            step[a] = -1;
            t_max[a] = (cell[a] * edge - from[a]) / dir[a];
            t_delta[a] = -edge / dir[a];
        }
    }

    // Walk at most the Manhattan distance of cells plus a margin
    const int cap = (end_cell - cell).cwiseAbs().sum() + 3;
    for (int k = 0; k <= cap; ++k) {
        const int cheb = chebyshev(cell, end_cell);
        if (cheb <= skip)
            return false;
        if (occupied(cell))
            return true;
        if (cheb == 0)
            return false;

        // Step into the neighbour whose face the ray crosses first
        int a = 0;
        if (t_max[1] < t_max[a])
            a = 1;
        if (t_max[2] < t_max[a])
            a = 2;
        cell[a] += step[a];
        t_max[a] += t_delta[a];
        ++steps;
    }
    return false;
}


bool SurfaceModel::load(const PlannerConfig& cfg, std::string& error)
{
    SurfacePoints pts;
    if (!loadSurfaceCloud(resolvePath(cfg.cloud_path), pts, error))
        return false;

    voxel_size_ = cfg.voxel_size;
    centers_ = std::move(pts.positions);
    normals_ = std::move(pts.normals);
    indices_.resize(centers_.size());
    box_min_ = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
    box_max_ = -box_min_;

    // Check that each point is a cell centre of the grid with origin zero
    for (size_t i = 0; i < centers_.size(); ++i) {
        const Eigen::Vector3d p = centers_[i].cast<double>();
        const Eigen::Vector3i c = cellOf(p, voxel_size_);
        const Eigen::Vector3d off = p - (c.cast<double>() + Eigen::Vector3d::Constant(0.5)) *
                                        voxel_size_;
        if (off.cwiseAbs().maxCoeff() > 0.25 * voxel_size_) {
            error = cfg.cloud_path + " is not a cell-centre cloud of the configured voxel_size";
            return false;
        }
        indices_[i] = c;
        box_min_ = box_min_.cwiseMin(p);
        box_max_ = box_max_.cwiseMax(p);
    }

    occupancy_.build(indices_);
    nearest_.build(centers_);
    return true;
}


void SurfaceModel::buildPatches(double patch_size)
{
    patches_ = groupPatches(patch_size, cell_patch_);
}


std::vector<Patch> SurfaceModel::groupPatches(double patch_size,
                                              std::vector<int>& cell_patch) const
{
    const int kappa = std::max(1, int(std::lround(patch_size / voxel_size_)));
    const size_t n = centers_.size();

    // Group cells by coarse cell and signed main axis of the normal
    std::unordered_map<uint64_t, int> index;
    index.reserve(n / size_t(kappa * kappa) * 2 + 16);
    std::vector<Eigen::Vector3d> sum_pos;
    std::vector<Eigen::Vector3d> sum_nrm;
    std::vector<int> count;
    cell_patch.assign(n, -1);
    for (size_t i = 0; i < n; ++i) {
        const Eigen::Vector3i& c = indices_[i];
        const Eigen::Vector3i coarse(floorDiv(c.x(), kappa), floorDiv(c.y(), kappa),
                                     floorDiv(c.z(), kappa));
        const Eigen::Vector3f& nrm = normals_[i];
        int axis = 0;
        if (std::fabs(nrm.y()) > std::fabs(nrm[axis]))
            axis = 1;
        if (std::fabs(nrm.z()) > std::fabs(nrm[axis]))
            axis = 2;
        const uint64_t cls = uint64_t(2 * axis + (nrm[axis] < 0.0f ? 1 : 0));
        const uint64_t key = (packCell(coarse) << 3) | cls;

        const auto found = index.emplace(key, int(count.size()));
        if (found.second) {
            sum_pos.push_back(Eigen::Vector3d::Zero());
            sum_nrm.push_back(Eigen::Vector3d::Zero());
            count.push_back(0);
        }
        const int pid = found.first->second;
        cell_patch[i] = pid;
        sum_pos[pid] += centers_[i].cast<double>();
        sum_nrm[pid] += nrm.cast<double>();
        ++count[pid];
    }

    // Pick the cell closest to each centroid as the representative
    const size_t m = count.size();
    std::vector<Patch> patches(m);
    std::vector<double> best(m, std::numeric_limits<double>::infinity());
    for (size_t i = 0; i < n; ++i) {
        const int pid = cell_patch[i];
        const Eigen::Vector3d p = centers_[i].cast<double>();
        const double d2 = (p - sum_pos[pid] / double(count[pid])).squaredNorm();
        if (d2 < best[pid]) {
            best[pid] = d2;
            patches[pid].center = p;
            patches[pid].cell = indices_[i];
        }
    }
    for (size_t pid = 0; pid < m; ++pid)
        patches[pid].normal = sum_nrm[pid].normalized();
    return patches;
}

}  // namespace coverage
