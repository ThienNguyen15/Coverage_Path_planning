/* =========================================================================
    surface_model.hpp, fine surface cells, patches and the occupancy grid

    1. Patch
       - Fine cells sharing one coarse cell of edge r and one signed main
         axis of their normal, so the two faces of a thin wall split
       - Representative point is the cell closest to the patch centroid,
         the normal is the normalised mean of the cell normals

    2. OccupancyGrid
       - Dense bit array over the bounding box of the fine cells
       - occupied() is O(1), cells outside the box are free
       - rayBlocked() is the 3D-DDA of Amanatides and Woo along a segment,
         it reports the first occupied cell and gives up inside a Chebyshev
         radius of the end cell, a negative radius checks the end cell too

    3. SurfaceModel
       - Loads the fine cloud once, groups patches for a given r
       - groupPatches returns another grouping of the same cells and leaves
         the patches of the model alone
       - Owns the kd-tree used by clearance and nearest-cell queries
       - Read-only after build, safe to share between OpenMP threads
   ========================================================================= */
#pragma once

#include "coverage_path_planning/config.hpp"
#include "coverage_path_planning/geometry.hpp"
#include "coverage_path_planning/nearest_search.hpp"

#include <string>
#include <vector>
#include <Eigen/Dense>

namespace coverage {

/* =========================================================================
    Patch, the element the set cover has to cover

    - Built by SurfaceModel, its representative cell stands for the whole
      patch in the visibility matrix
   ========================================================================= */
struct Patch {
    Eigen::Vector3d center = Eigen::Vector3d::Zero();   // representative fine cell centre
    Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();  // normalised mean normal
    Eigen::Vector3i cell = Eigen::Vector3i::Zero();     // fine cell of the representative
};


/* =========================================================================
    OccupancyGrid, one bit per fine cell over the bounding box

    - Built by SurfaceModel, read by the visibility rule, the evaluator and
      the segment test of the path grid
   ========================================================================= */
class OccupancyGrid {
public:
    // Construction
    void build(const std::vector<Eigen::Vector3i>& cells);

    // Main API
    bool occupied(const Eigen::Vector3i& c) const
    {
        const Eigen::Vector3i d = c - lo_;
        if (d.x() < 0 || d.y() < 0 || d.z() < 0 || d.x() >= dims_.x() || d.y() >= dims_.y() ||
            d.z() >= dims_.z())
            return false;
        const uint64_t bit = (uint64_t(d.z()) * uint64_t(dims_.y()) + uint64_t(d.y())) *
                             uint64_t(dims_.x()) + uint64_t(d.x());
        return (bits_[bit >> 6] >> (bit & 63)) & 1u;
    }
    bool rayBlocked(const Eigen::Vector3d& from, const Eigen::Vector3d& to, double edge,
                    const Eigen::Vector3i& end_cell, int skip, uint64_t& steps) const;
    size_t bytes() const { return bits_.size() * sizeof(uint64_t); }

private:
    // State
    Eigen::Vector3i lo_ = Eigen::Vector3i::Zero();
    Eigen::Vector3i dims_ = Eigen::Vector3i::Zero();
    std::vector<uint64_t> bits_;
};


/* =========================================================================
    SurfaceModel, fine cells of one model and the patches built on them

    - Produced once per model by CoveragePlanner, consumed by every stage
   ========================================================================= */
class SurfaceModel {
public:
    // Construction
    bool load(const PlannerConfig& cfg, std::string& error);
    void buildPatches(double patch_size);

    // Main API
    std::vector<Patch> groupPatches(double patch_size, std::vector<int>& cell_patch) const;
    const std::vector<Eigen::Vector3f>& cellCenters() const { return centers_; }
    const std::vector<Eigen::Vector3f>& cellNormals() const { return normals_; }
    const std::vector<Eigen::Vector3i>& cellIndices() const { return indices_; }
    const std::vector<Patch>& patches() const { return patches_; }
    const std::vector<int>& cellPatch() const { return cell_patch_; }
    const OccupancyGrid& occupancy() const { return occupancy_; }
    const NearestSurface& nearest() const { return nearest_; }
    double voxelSize() const { return voxel_size_; }
    const Eigen::Vector3d& boxMin() const { return box_min_; }
    const Eigen::Vector3d& boxMax() const { return box_max_; }

private:
    // State
    double voxel_size_ = 0.1;
    std::vector<Eigen::Vector3f> centers_;
    std::vector<Eigen::Vector3f> normals_;
    std::vector<Eigen::Vector3i> indices_;
    std::vector<Patch> patches_;
    std::vector<int> cell_patch_;
    OccupancyGrid occupancy_;
    NearestSurface nearest_;
    Eigen::Vector3d box_min_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d box_max_ = Eigen::Vector3d::Zero();
};

}  // namespace coverage
