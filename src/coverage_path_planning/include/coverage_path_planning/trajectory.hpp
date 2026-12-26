/* =========================================================================
    trajectory.hpp, smooth flight through the viewpoints of a plan

    1. FlightState, FlightTrajectory
       - Pieces of degree five joined at the viewpoints and at inner points,
         read back at any time, with the start time of every leg

    2. TrajectoryStats, fitTrajectory
       - Minimises TrajectoryCost with the L-BFGS solver of GCOPTER, then
         slows the whole flight down until every limit holds exactly, which
         leaves the path as it is
       - Fits again with a heavier distance weight while the flight comes
         closer to the surface than the clearance

    3. FlightCheck, checkTrajectory
       - Reads the finished flight on dense samples, apart from the fit, and
         reports the peaks of every limit next to the smallest distance
   ========================================================================= */
#pragma once

#include "coverage_path_planning/safe_path.hpp"
#include "coverage_path_planning/flight_model.hpp"
#include "coverage_path_planning/distance_field.hpp"
#include "coverage_path_planning/trajectory_cost.hpp"

#include <string>
#include <vector>
#include <Eigen/Dense>

namespace coverage {

/* =========================================================================
    FlightState, the UAV at one instant of a smooth flight
   ========================================================================= */
struct FlightState {
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
    Eigen::Vector3d acceleration = Eigen::Vector3d::Zero();
};


/* =========================================================================
    FlightTrajectory, position over time in pieces of degree five

    - Produced by fitTrajectory, read by FlightTimeline and by the check
    - Leg l starts at node l of the request it was fitted to
   ========================================================================= */
class FlightTrajectory {
public:
    // Construction
    FlightTrajectory() = default;
    FlightTrajectory(const Eigen::MatrixX3d& coefficients, const Eigen::VectorXd& piece_times,
                     const std::vector<int>& first_piece, double stretch);

    // Main API
    FlightState at(double t) const;
    double duration() const { return begin_.empty() ? 0.0 : begin_.back(); }
    size_t legCount() const { return first_piece_.empty() ? 0 : first_piece_.size() - 1; }
    double legBegin(size_t leg) const { return begin_[size_t(first_piece_[leg])]; }

private:
    // State
    std::vector<Eigen::Matrix<double, 6, 3>> pieces_;       // rows by power of the local time
    std::vector<double> begin_;                 // start time of every piece, then the end
    std::vector<int> first_piece_;              // piece every leg starts with, then their number
};


/* =========================================================================
    TrajectoryStats, work of one fit

    - Written to the CSV files by coverage_bench
   ========================================================================= */
struct TrajectoryStats {
    int pieces = 0;
    int evaluations = 0;
    int rounds = 0;                             // fits until the clearance held
    double stretch = 1.0;                       // slow down of the whole flight
    double ms = 0.0;
};


/* =========================================================================
    FlightCheck, limits read from a finished flight
   ========================================================================= */
struct FlightCheck {
    double length = 0.0;
    double max_speed = 0.0;
    double max_acceleration = 0.0;
    double max_photo_speed = 0.0;               // over the viewpoints
    double mean_photo_speed = 0.0;
    double max_camera_rate = 0.0;               // radians per second
    double viewpoint_error = 0.0;               // metres a viewpoint is missed by
    double min_distance = 0.0;                  // to the surface, legs of the start left out
    int closed_samples = 0;                     // samples the UAV cannot reach from the start
};


/* =========================================================================
    Fit of a flight, false with a message in error, and its check
   ========================================================================= */
bool fitTrajectory(const FlightRequest& request, const MotionLimits& limits, double clearance,
                   DistanceField& field, FlightTrajectory& flight, TrajectoryStats& stats,
                   std::string& error);
FlightCheck checkTrajectory(const FlightTrajectory& flight, const FlightRequest& request,
                            const MotionLimits& limits, const DistanceField& field,
                            const PathGrid* grid);

}  // namespace coverage
