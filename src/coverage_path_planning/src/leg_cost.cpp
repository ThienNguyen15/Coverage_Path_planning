/* =========================================================================
    leg_cost.cpp, time of a leg, of a corner and of a run of nodes

    1. LegCost::moveTime
       - Looks the leg up first, a miss computes it and takes the place of the
         leg that was there
       - Reads the leg from its lower node, so both directions take the same
         time

    2. LegCost::cornerTime
       - Half of one minus the cosine of the turn, the square of the sine of
         the half angle, zero for a straight pass and one for a turn back
       - Braking to the photo speed and speeding up again on a straight line
         loses the square of the missing share of the top speed

    3. LegCost::runTime
       - Corners at the inner nodes and the legs between them, the outer two
         nodes only give the directions, so the same nodes before and after
         a move give its change of the tour time
   ========================================================================= */
#include "coverage_path_planning/config.hpp"
#include "coverage_path_planning/leg_cost.hpp"

#include <cmath>
#include <algorithm>

namespace coverage {

namespace {

constexpr int TABLE_BITS = 18;                  // 2^X legs in the table
constexpr uint64_t HASH_FACTOR = 0x9E3779B97F4A7C15ULL;

}  // namespace


LegCost::LegCost(const std::vector<Viewpoint>& views, const Eigen::Vector3d& start,
                 const MotionLimits& limits, const PathGrid* grid)
    : nodes_(views), limits_(limits), grid_(grid), known_(size_t(1) << TABLE_BITS)
{
    Viewpoint home;
    home.position = start;
    nodes_.push_back(home);

    // Scale every corner by the time one stop costs on a straight line
    stop_time_ = limits.v_max / limits.a_max;
    const double missing = 1.0 - std::min(limits.photo_speed, limits.v_max) / limits.v_max;
    photo_share_ = missing * missing;
}


double LegCost::moveTime(int a, int b) const
{
    const size_t lo = size_t(std::min(a, b));
    const size_t hi = size_t(std::max(a, b));
    const uint64_t key = uint64_t(lo) * nodes_.size() + hi;
    KnownLeg& leg = known_[size_t((key * HASH_FACTOR) >> (64 - TABLE_BITS))];
    if (leg.key != key) {
        leg.key = key;
        leg.time = computeMove(nodes_[lo], nodes_[hi], int(hi) == startNode());
    }
    return leg.time;
}


double LegCost::computeMove(const Viewpoint& from, const Viewpoint& to, bool start_leg) const
{
    const double flight = (to.position - from.position).norm() / limits_.v_max;

    // Case A, a leg of the start turns no camera and may leave the open cells
    if (start_leg) {
        const bool blocked = grid_ && grid_->segmentBlocked(from.position, to.position);
        return flight + (blocked ? config::BLOCKED_LEG_TIME : 0.0);
    }

    // Case B, a leg between two viewpoints
    const double camera = cameraTurnTime(cameraChange(from, to), limits_.camera_rate);
    const bool open = !grid_ || grid_->segmentOpen(from.position, to.position);
    return std::max(flight, camera) + (open ? 0.0 : config::BLOCKED_LEG_TIME);
}


double LegCost::cornerTime(int a, int b, int c) const
{
    if (b == startNode())
        return stop_time_;
    const Eigen::Vector3d in = nodes_[size_t(b)].position - nodes_[size_t(a)].position;
    const Eigen::Vector3d out = nodes_[size_t(c)].position - nodes_[size_t(b)].position;
    const double lengths = std::sqrt(in.squaredNorm() * out.squaredNorm());
    const double share = lengths > 0.0 ? 0.5 * (1.0 - in.dot(out) / lengths) : 0.0;
    return stop_time_ * std::max(share, photo_share_);
}


double LegCost::runTime(const int* nodes, int count) const
{
    double time = cornerTime(nodes[0], nodes[1], nodes[2]);
    for (int i = 1; i + 2 < count; ++i)
        time += moveTime(nodes[i], nodes[i + 1]) +
                cornerTime(nodes[i], nodes[i + 1], nodes[i + 2]);
    return time;
}


double LegCost::tourTime(const std::vector<int>& order) const
{
    const size_t k = order.size();
    double time = 0.0;
    for (size_t i = 0; i < k; ++i) {
        const int a = order[i];
        const int b = order[(i + 1) % k];
        time += moveTime(a, b) + cornerTime(a, b, order[(i + 2) % k]);
    }
    return time;
}

}  // namespace coverage
