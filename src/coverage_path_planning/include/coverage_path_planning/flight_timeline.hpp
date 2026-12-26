/* =========================================================================
    flight_timeline.hpp, one flight as a function of time

    1. FlightSample
       - Position, velocity, acceleration and camera angles at one instant,
         with the progress along the path and over the viewpoints
       - On a leg that bends around the structure also the point further
         along the path, a view from behind the UAV looks at it

    2. FlightTimeline
       - From an evaluated tour: legs from the start node back to it, each
         flown rest to rest with the speed profile of the flight model, so the
         duration is the flight time of the tour
       - From a smooth flight: the states of its trajectory, the path is
         sampled at a fixed time step for drawing and for the length
       - Between two viewpoints the yaw takes the short way and eases in and
         out together with the pitch, the first and the last leg hold them
       - Read-only after construction
   ========================================================================= */
#pragma once

#include "coverage_path_planning/camera.hpp"
#include "coverage_path_planning/planner.hpp"
#include "coverage_path_planning/trajectory.hpp"
#include "coverage_path_planning/enhanced_planner.hpp"

#include <vector>
#include <Eigen/Dense>

namespace coverage {

constexpr double LOOK_AHEAD = 4.0;              // metres further along a bent leg

/* =========================================================================
    FlightSample, the UAV at one instant

    - Produced by FlightTimeline, drawn by coverage_viz_node
   ========================================================================= */
struct FlightSample {
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
    Eigen::Vector3d acceleration = Eigen::Vector3d::Zero();
    double yaw = 0.0;                           // camera angles in radians
    double pitch = 0.0;
    bool bent = false;                          // on a way around the structure, not at its end
    Eigen::Vector3d ahead = Eigen::Vector3d::Zero();
    double travelled = 0.0;                     // metres since the start
    size_t passed = 0;                          // vertices of the path already passed
    size_t reached = 0;                         // viewpoints already reached
};


/* =========================================================================
    FlightTimeline, the flight read at any time

    - Built by coverage_viz_node from a tour evaluated with its paths kept or
      from the smooth flight of an enhanced plan
   ========================================================================= */
class FlightTimeline {
public:
    // Construction
    FlightTimeline() = default;
    FlightTimeline(const TourResult& tour, const std::vector<Viewpoint>& stops, double v_max,
                   double a_max);
    FlightTimeline(const SmoothFlight& flight, const std::vector<Viewpoint>& stops);

    // Main API
    FlightSample at(double t) const;
    double duration() const { return start_time_.empty() ? 0.0 : start_time_.back(); }
    double length() const { return along_.empty() ? 0.0 : along_.back(); }
    double arrival(size_t view) const { return start_time_[view + 1]; }
    const std::vector<Viewpoint>& views() const { return views_; }
    const std::vector<Eigen::Vector3d>& path() const { return path_; }
    const std::vector<double>& along() const { return along_; }

private:
    // Internal helpers
    void readStopLeg(double local, size_t lo, size_t hi, FlightSample& s) const;
    void readTrajectory(double t, size_t lo, size_t hi, FlightSample& s) const;

    // State
    double v_max_ = 0.0;
    double a_max_ = 0.0;
    FlightTrajectory trajectory_;               // empty when the flight stops at every viewpoint
    std::vector<Viewpoint> views_;              // in the order they are reached
    std::vector<Eigen::Vector3d> path_;         // vertices of the whole flight
    std::vector<double> along_;                 // path length up to every vertex
    std::vector<double> vertex_time_;           // time of every vertex, only of a smooth flight
    std::vector<size_t> first_vertex_;          // vertex every leg starts at, then the last one
    std::vector<char> around_;                  // legs that lead around the structure
    std::vector<double> start_time_;            // start of every leg, then the end of the flight
};

}  // namespace coverage
