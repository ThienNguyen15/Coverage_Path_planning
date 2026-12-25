/* =========================================================================
    distance_field.cpp, lattice blocks filled on demand

    1. DistanceField::DistanceField
       - Marks every block within the limit of a surface cell as near, all
         others stay far

    2. DistanceField::at
       - Smaller of the surface distance and the height above the ground

    3. DistanceField::surfaceDistance
       - Eight corners of one lattice cell, all in the same block because a
         block also stores the first corners of its neighbours

    4. DistanceField::corner
       - kd-tree query on the first read of a corner, capped at the limit
   ========================================================================= */
#include "coverage_path_planning/geometry.hpp"
#include "coverage_path_planning/distance_field.hpp"

#include <cmath>
#include <limits>
#include <algorithm>

namespace coverage {

namespace {

constexpr double LATTICE = 0.25;                // lattice step in metres
constexpr int BLOCK = 8;                        // lattice cells per block edge
constexpr int CORNERS = BLOCK + 1;              // stored corners per block edge
constexpr double BLOCK_EDGE = BLOCK * LATTICE;
constexpr int FAR_BLOCK = -2;                   // no surface within the limit
constexpr int EMPTY_BLOCK = -1;                 // near the surface, not read yet

}  // namespace


DistanceField::DistanceField(const SurfaceModel& model, const PlannerConfig& cfg, double limit)
    : model_(&model), limit_(limit), has_ground_(cfg.has_ground), ground_z_(cfg.ground_z)
{
    // Cover the surface box with a margin of the limit
    const int reach = int(std::ceil(limit / BLOCK_EDGE));
    origin_ = model.boxMin() - Eigen::Vector3d::Constant((reach + 1) * BLOCK_EDGE);
    const Eigen::Vector3d size = model.boxMax() - origin_;
    for (int a = 0; a < 3; ++a)
        dims_[a] = int(std::ceil(size[a] / BLOCK_EDGE)) + reach + 1;
    slot_.assign(size_t(dims_.x()) * size_t(dims_.y()) * size_t(dims_.z()), FAR_BLOCK);

    // Mark the blocks around every surface cell, neighbours in a row share their block
    Eigen::Vector3i last = Eigen::Vector3i::Constant(-1);
    for (const Eigen::Vector3f& c : model.cellCenters()) {
        const Eigen::Vector3i b =
            ((c.cast<double>() - origin_) / BLOCK_EDGE).array().floor().cast<int>();
        if (b == last)
            continue;
        last = b;
        for (int dz = -reach; dz <= reach; ++dz) {
            for (int dy = -reach; dy <= reach; ++dy) {
                for (int dx = -reach; dx <= reach; ++dx)
                    slot_[size_t(blockIndex(b + Eigen::Vector3i(dx, dy, dz)))] = EMPTY_BLOCK;
            }
        }
    }
}


double DistanceField::at(const Eigen::Vector3d& p, Eigen::Vector3d& gradient)
{
    const double surface = surfaceDistance(p, gradient);
    const double height = p.z() - ground_z_;
    if (!has_ground_ || height >= surface)
        return surface;
    gradient = Eigen::Vector3d::UnitZ();
    return height;
}


double DistanceField::exact(const Eigen::Vector3d& p) const
{
    int index = 0;
    double distance = std::numeric_limits<double>::infinity();
    model_->nearest().nearest(p, index, distance);
    return has_ground_ ? std::min(distance, p.z() - ground_z_) : distance;
}


double DistanceField::surfaceDistance(const Eigen::Vector3d& p, Eigen::Vector3d& gradient)
{
    // Find the block, a far one is flat at the limit
    gradient.setZero();
    const Eigen::Vector3d q = (p - origin_) / LATTICE;
    const Eigen::Vector3i cell = q.array().floor().cast<int>();
    const Eigen::Vector3i b(floorDiv(cell.x(), BLOCK), floorDiv(cell.y(), BLOCK),
                            floorDiv(cell.z(), BLOCK));
    const int block = blockIndex(b);
    if (block < 0 || slot_[size_t(block)] == FAR_BLOCK)
        return limit_;

    // Read the eight corners
    double c[2][2][2];
    for (int x = 0; x < 2; ++x) {
        for (int y = 0; y < 2; ++y) {
            for (int z = 0; z < 2; ++z)
                c[x][y][z] = corner(block, cell, x, y, z);
        }
    }

    // Blend them along x, then y, then z, the differences give the gradient
    const Eigen::Vector3d u = q - cell.cast<double>();
    double along_x[2][2];
    double slope_x[2][2];
    for (int y = 0; y < 2; ++y) {
        for (int z = 0; z < 2; ++z) {
            slope_x[y][z] = c[1][y][z] - c[0][y][z];
            along_x[y][z] = c[0][y][z] + u.x() * slope_x[y][z];
        }
    }
    double along_y[2];
    double slope_y[2];
    double slope_xy[2];
    for (int z = 0; z < 2; ++z) {
        slope_y[z] = along_x[1][z] - along_x[0][z];
        along_y[z] = along_x[0][z] + u.y() * slope_y[z];
        slope_xy[z] = slope_x[0][z] + u.y() * (slope_x[1][z] - slope_x[0][z]);
    }
    gradient.x() = (slope_xy[0] + u.z() * (slope_xy[1] - slope_xy[0])) / LATTICE;
    gradient.y() = (slope_y[0] + u.z() * (slope_y[1] - slope_y[0])) / LATTICE;
    gradient.z() = (along_y[1] - along_y[0]) / LATTICE;
    return along_y[0] + u.z() * (along_y[1] - along_y[0]);
}


double DistanceField::corner(int block, const Eigen::Vector3i& base, int x, int y, int z)
{
    // Give the block its storage on the first read
    if (slot_[size_t(block)] == EMPTY_BLOCK) {
        slot_[size_t(block)] = int(values_.size());
        values_.resize(values_.size() + size_t(CORNERS * CORNERS * CORNERS),
                       std::numeric_limits<float>::quiet_NaN());
    }
    const int lx = base.x() - BLOCK * floorDiv(base.x(), BLOCK) + x;
    const int ly = base.y() - BLOCK * floorDiv(base.y(), BLOCK) + y;
    const int lz = base.z() - BLOCK * floorDiv(base.z(), BLOCK) + z;
    float& value = values_[size_t(slot_[size_t(block)]) +
                           size_t((lz * CORNERS + ly) * CORNERS + lx)];

    // Ask the kd-tree once per corner
    if (std::isnan(value)) {
        const Eigen::Vector3d p =
            origin_ + LATTICE * (base + Eigen::Vector3i(x, y, z)).cast<double>();
        int index = 0;
        double distance = limit_;
        model_->nearest().nearest(p, index, distance);
        value = float(std::min(distance, limit_));
    }
    return double(value);
}


int DistanceField::blockIndex(const Eigen::Vector3i& b) const
{
    if ((b.array() < 0).any() || (b.array() >= dims_.array()).any())
        return -1;
    return (b.z() * dims_.y() + b.y()) * dims_.x() + b.x();
}

}  // namespace coverage
