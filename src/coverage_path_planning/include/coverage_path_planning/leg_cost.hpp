/* =========================================================================
    leg_cost.hpp, flight time of a tour that takes its photos in flight

    1. LegCost
       - Nodes are the sampled viewpoints by index, the start comes after
         the last one
       - A leg takes the longer of its flight at the top speed and of the
         camera turn between its two viewpoints
       - A viewpoint costs a share of one full stop, the larger of the share
         lost to the change of the flight direction and of the share lost
         to the speed limit at a photo, the start always costs one stop
       - A leg that leaves the open cells of the path grid pays a fixed time
         for its detour, a leg of the start only when the structure cuts it,
         since the start may stand close to the ground
       - Every term reads at most three nodes in a row, so a local move of a
         tour changes a few terms only
       - A search asks for the same legs again and again, so the last legs
         computed are kept in a table with one place per hash of the pair
   ========================================================================= */
#pragma once

#include "coverage_path_planning/camera.hpp"
#include "coverage_path_planning/safe_path.hpp"
#include "coverage_path_planning/flight_model.hpp"

#include <vector>
#include <cstdint>
#include <Eigen/Dense>

namespace coverage {

/* =========================================================================
    LegCost, model of the flight time read by the joint search

    - Built by CoveragePlanner on the sampled viewpoints of one run, also
      read by the exact joint solver
    - A null grid means nothing in the way
    - Fills its table while it is read, one thread at a time
   ========================================================================= */
class LegCost {
public:
    // Construction
    LegCost(const std::vector<Viewpoint>& views, const Eigen::Vector3d& start,
            const MotionLimits& limits, const PathGrid* grid);

    // Main API
    int startNode() const { return int(nodes_.size()) - 1; }
    double distance(int a, int b) const
    {
        return (nodes_[size_t(b)].position - nodes_[size_t(a)].position).norm();
    }
    double moveTime(int a, int b) const;
    double cornerTime(int a, int b, int c) const;
    double runTime(const int* nodes, int count) const;
    double tourTime(const std::vector<int>& order) const;

private:
    struct KnownLeg {
        uint64_t key = UINT64_MAX;              // both nodes in one number
        double time = 0.0;
    };

    // Internal helpers
    double computeMove(const Viewpoint& from, const Viewpoint& to, bool start_leg) const;

    // State
    std::vector<Viewpoint> nodes_;
    MotionLimits limits_;
    const PathGrid* grid_ = nullptr;
    double stop_time_ = 0.0;                    // one stop on a straight line
    double photo_share_ = 0.0;                  // share of a stop every photo costs
    mutable std::vector<KnownLeg> known_;
};

}  // namespace coverage
