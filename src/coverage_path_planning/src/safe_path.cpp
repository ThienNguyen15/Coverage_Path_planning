/* =========================================================================
    safe_path.cpp, free cells, segment tests and A* grid paths

    1. PathGrid::build
       - Every fine cell blocks the coarse cells whose centre lies within
         the clearance, only the coarse cells a clearance away along each
         axis can qualify, so the pass is O(|C|) and gives the same free
         set as a nearest surface query per coarse cell

    2. PathGrid::labelComponents, PathGrid::reachable
       - Flood fill over the moves of A*, every cell enters the stack once
       - A position in a free cell takes the label of that cell, other
         positions attach to a free cell like the ends of a path

    3. PathGrid::segmentBlocked, PathGrid::segmentOpen, PathGrid::attach
       - Fine DDA that checks every cell including both end cells
       - Coarse DDA over the component labels, it takes as many steps per
         axis as the end cells lie apart, so it always ends in the last cell
       - A node attaches to the closest free cell within a small cube of
         coarse cells whose straight link to the node is not blocked

    4. PathGrid::pathLength
       - Moves to the neighbours of a cube with their true lengths, the
         straight line heuristic is consistent so A* returns a shortest
         grid path
       - Each cell is closed once, the loop is capped by the neighbour
         count times the cell count
   ========================================================================= */
#include "coverage_path_planning/geometry.hpp"
#include "coverage_path_planning/safe_path.hpp"

#include <cmath>
#include <queue>
#include <limits>
#include <utility>
#include <algorithm>
#include <functional>

namespace coverage {

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();
constexpr int NEIGHBOURS = 26;                  // face, edge and corner neighbours of a cube


/* =========================================================================
    Priority queue of A*, estimate and cell, the smallest estimate on top
   ========================================================================= */
using QueueEntry = std::pair<double, int>;
using MinQueue = std::priority_queue<QueueEntry, std::vector<QueueEntry>, std::greater<QueueEntry>>;


/* =========================================================================
    Neighbour offsets of a cube and their lengths in cells
   ========================================================================= */
struct NeighbourTable {
    Eigen::Vector3i offset[NEIGHBOURS];
    double length[NEIGHBOURS] = {};

    NeighbourTable()
    {
        int n = 0;
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0 && dz == 0)
                        continue;
                    offset[n] = Eigen::Vector3i(dx, dy, dz);
                    length[n] = std::sqrt(double(dx * dx + dy * dy + dz * dz));
                    ++n;
                }
            }
        }
    }
};

const NeighbourTable TABLE;

}  // namespace


void PathGrid::build(const SurfaceModel& model, const PlannerConfig& cfg)
{
    model_ = &model;
    edge_ = cfg.path_grid;
    has_ground_ = cfg.has_ground;
    ground_z_ = cfg.ground_z;

    // Cover the surface box and the start with a margin of the camera range
    const Eigen::Vector3d margin = Eigen::Vector3d::Constant(cfg.d_max + 2.0 * edge_);
    const Eigen::Vector3d lo = model.boxMin().cwiseMin(cfg.start) - margin;
    const Eigen::Vector3d hi = model.boxMax().cwiseMax(cfg.start) + margin;
    origin_ = lo;
    for (int a = 0; a < 3; ++a)
        dims_[a] = int(std::ceil((hi[a] - lo[a]) / edge_)) + 1;
    const int64_t total = int64_t(dims_.x()) * dims_.y() * dims_.z();
    free_.assign(size_t(total), 1);
    free_count_ = 0;

    // Block every coarse cell whose centre lies closer than the clearance to a fine cell
    const double clear_sq = cfg.path_clearance * cfg.path_clearance;
    const int reach = std::max(1, int(std::ceil(cfg.path_clearance / edge_ + 0.5)) - 1);
    for (const Eigen::Vector3f& pf : model.cellCenters()) {
        const Eigen::Vector3d p = pf.cast<double>();
        const Eigen::Vector3i c = cellIndexOf(p);
        for (int dz = -reach; dz <= reach; ++dz) {
            for (int dy = -reach; dy <= reach; ++dy) {
                for (int dx = -reach; dx <= reach; ++dx) {
                    const int idx = flatten(c + Eigen::Vector3i(dx, dy, dz));
                    if (idx >= 0 && free_[idx] && (centerOf(idx) - p).squaredNorm() < clear_sq)
                        free_[idx] = 0;
                }
            }
        }
    }

    // Block cells too close to the ground and count the free ones
    for (int64_t idx = 0; idx < total; ++idx) {
        if (has_ground_ && centerOf(int(idx)).z() < ground_z_ + cfg.path_clearance)
            free_[idx] = 0;
        free_count_ += free_[idx];
    }
    labelComponents(cfg.start);
}


void PathGrid::labelComponents(const Eigen::Vector3d& start)
{
    component_.assign(free_.size(), -1);
    component_count_ = 0;
    std::vector<int64_t> sizes;
    std::vector<int> stack;

    // Flood every free cell that has no label yet
    for (int first = 0; first < int(free_.size()); ++first) {
        if (!free_[first] || component_[first] >= 0)
            continue;
        int64_t size = 0;
        component_[first] = component_count_;
        stack.push_back(first);
        while (!stack.empty()) {
            const Eigen::Vector3i c = unflatten(stack.back());
            stack.pop_back();
            ++size;
            for (int n = 0; n < NEIGHBOURS; ++n) {
                const int v = flatten(c + TABLE.offset[n]);
                if (v < 0 || !free_[v] || component_[v] >= 0)
                    continue;
                component_[v] = component_count_;
                stack.push_back(v);
            }
        }
        sizes.push_back(size);
        ++component_count_;
    }

    // Keep the component the start attaches to
    const int cell = attach(start);
    start_component_ = cell >= 0 ? component_[cell] : -1;
    reachable_count_ = cell >= 0 ? sizes[size_t(start_component_)] : 0;
}


bool PathGrid::reachable(const Eigen::Vector3d& p) const
{
    // Read the label of the own cell, attach only when that cell is blocked
    int cell = flatten(cellIndexOf(p));
    if (cell < 0 || !free_[cell])
        cell = attach(p);
    return cell >= 0 && component_[cell] == start_component_;
}


bool PathGrid::segmentBlocked(const Eigen::Vector3d& a, const Eigen::Vector3d& b) const
{
    // Refuse an endpoint below the ground, the plane cannot cut a segment otherwise
    if (has_ground_ && (a.z() < ground_z_ || b.z() < ground_z_))
        return true;
    uint64_t steps = 0;
    const double rho = model_->voxelSize();
    return model_->occupancy().rayBlocked(a, b, rho, cellOf(b, rho), -1, steps);
}


bool PathGrid::segmentOpen(const Eigen::Vector3d& a, const Eigen::Vector3d& b) const
{
    Eigen::Vector3i cell = cellIndexOf(a);
    const Eigen::Vector3i to_go = cellIndexOf(b) - cell;
    Eigen::Vector3i left = to_go.cwiseAbs();

    // Set the ray parameter of the first face crossing of every axis that has steps to take
    Eigen::Vector3d t_max = Eigen::Vector3d::Constant(INF);
    Eigen::Vector3d t_delta = Eigen::Vector3d::Constant(INF);
    for (int k = 0; k < 3; ++k) {
        if (left[k] == 0)
            continue;
        const double face = origin_[k] + (cell[k] + (to_go[k] > 0 ? 1 : 0)) * edge_;
        t_max[k] = (face - a[k]) / (b[k] - a[k]);
        t_delta[k] = edge_ / std::fabs(b[k] - a[k]);
    }

    // Walk to the last cell, a blocked cell carries no label and never matches the start
    for (int steps = left.sum(); steps >= 0; --steps) {
        const int index = flatten(cell);
        if (index < 0 || component_[index] != start_component_ || start_component_ < 0)
            return false;
        if (steps == 0)
            return true;
        int axis = 0;
        t_max.minCoeff(&axis);
        cell[axis] += to_go[axis] > 0 ? 1 : -1;
        t_max[axis] = --left[axis] > 0 ? t_max[axis] + t_delta[axis] : INF;
    }
    return false;
}


double PathGrid::pathLength(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                            std::vector<Eigen::Vector3d>* path, bool& ok) const
{
    ok = false;
    const int sa = attach(a);
    const int sb = attach(b);
    if (sa < 0 || sb < 0)
        return 0.0;

    // Search the free cells with the straight line heuristic
    const size_t total = free_.size();
    std::vector<double> g(total, INF);
    std::vector<int> parent(total, -1);
    std::vector<char> closed(total, 0);
    const Eigen::Vector3d goal = centerOf(sb);
    MinQueue open;
    g[sa] = 0.0;
    open.emplace((centerOf(sa) - goal).norm(), sa);
    const int64_t cap = int64_t(NEIGHBOURS + 1) * int64_t(total);
    bool found = false;
    for (int64_t it = 0; it < cap && !open.empty(); ++it) {
        const int u = open.top().second;
        open.pop();
        if (closed[u])
            continue;
        closed[u] = 1;
        if (u == sb) {
            found = true;
            break;
        }
        const Eigen::Vector3i cu = unflatten(u);
        for (int n = 0; n < NEIGHBOURS; ++n) {
            const int v = flatten(cu + TABLE.offset[n]);
            if (v < 0 || !free_[v] || closed[v])
                continue;
            const double gv = g[u] + edge_ * TABLE.length[n];
            if (gv < g[v]) {
                g[v] = gv;
                parent[v] = u;
                open.emplace(gv + (centerOf(v) - goal).norm(), v);
            }
        }
    }
    if (!found)
        return 0.0;

    // Walk the parents back into a polyline from a to b
    if (path) {
        std::vector<Eigen::Vector3d> cells;
        for (int v = sb, it = 0; v >= 0 && size_t(it) < total; v = parent[v], ++it)
            cells.push_back(centerOf(v));
        path->clear();
        path->push_back(a);
        path->insert(path->end(), cells.rbegin(), cells.rend());
        path->push_back(b);
    }
    ok = true;
    return (a - centerOf(sa)).norm() + g[sb] + (goal - b).norm();
}


int PathGrid::attach(const Eigen::Vector3d& p) const
{
    // Gather the free cells of the small cube around the node, closest first
    const Eigen::Vector3i c = cellIndexOf(p);
    const int r = config::PATH_ATTACH_RADIUS;
    std::vector<std::pair<double, int>> near;
    for (int dz = -r; dz <= r; ++dz) {
        for (int dy = -r; dy <= r; ++dy) {
            for (int dx = -r; dx <= r; ++dx) {
                const int idx = flatten(c + Eigen::Vector3i(dx, dy, dz));
                if (idx >= 0 && free_[idx])
                    near.emplace_back((centerOf(idx) - p).squaredNorm(), idx);
            }
        }
    }
    std::sort(near.begin(), near.end());

    // Take the first one reachable by a straight unblocked link
    for (const auto& entry : near) {
        if (!segmentBlocked(p, centerOf(entry.second)))
            return entry.second;
    }
    return -1;
}


Eigen::Vector3d PathGrid::centerOf(int index) const
{
    const Eigen::Vector3d c = unflatten(index).cast<double>();
    return origin_ + (c + Eigen::Vector3d::Constant(0.5)) * edge_;
}


Eigen::Vector3i PathGrid::unflatten(int index) const
{
    return Eigen::Vector3i(index % dims_.x(), (index / dims_.x()) % dims_.y(),
                           index / (dims_.x() * dims_.y()));
}


Eigen::Vector3i PathGrid::cellIndexOf(const Eigen::Vector3d& p) const
{
    const Eigen::Vector3d q = (p - origin_) / edge_;
    return Eigen::Vector3i(int(std::floor(q.x())), int(std::floor(q.y())), int(std::floor(q.z())));
}


int PathGrid::flatten(const Eigen::Vector3i& c) const
{
    if ((c.array() < 0).any() || (c.array() >= dims_.array()).any())
        return -1;
    return (c.z() * dims_.y() + c.y()) * dims_.x() + c.x();
}

}  // namespace coverage
