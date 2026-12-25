/* =========================================================================
    trajectory_cost.hpp, cost of a flight through fixed viewpoints

    1. FlightRequest
       - Nodes in flight order, camera change per leg and the bends of a leg
         that has to go around the structure

    2. TrajectoryCost
       - Pieces of degree five from MINCO of the GCOPTER library, the curve
         of least jerk for given piece times and inner points
       - Variables: one time per leg and the inner points of the legs, the
         viewpoints themselves never move
       - Leg times stay above the time at the top speed and above the camera
         turn by construction, whatever the variables are
       - Cost: flight time, a small weight on the jerk, and penalties on
         samples of every piece for speed, acceleration and distance to the
         surface, on every viewpoint also for the photo speed
       - Value and gradient in one pass, linear in the number of pieces
   ========================================================================= */
#pragma once

#include "coverage_path_planning/flight_model.hpp"
#include "coverage_path_planning/distance_field.hpp"

#include <memory>
#include <vector>
#include <Eigen/Dense>

namespace minco {
class MINCO_S3NU;
}

namespace coverage {

/* =========================================================================
    FlightRequest, the viewpoints one flight has to pass

    - Built by CoveragePlanner from a plan, leg l runs from node l to the
      next one, the first and the last node are the start
   ========================================================================= */
struct FlightRequest {
    std::vector<Eigen::Vector3d> nodes;
    std::vector<double> camera_change;                      // radians per leg
    std::vector<std::vector<Eigen::Vector3d>> detours;      // bends per leg, empty when straight
};


/* =========================================================================
    TrajectoryCost, objective of the trajectory fit

    - Built by fitTrajectory for one flight, not shared between threads
   ========================================================================= */
class TrajectoryCost {
public:
    // Construction
    TrajectoryCost(const FlightRequest& request, const MotionLimits& limits, double clearance,
                   DistanceField& field);
    ~TrajectoryCost();
    TrajectoryCost(const TrajectoryCost&) = delete;
    TrajectoryCost& operator=(const TrajectoryCost&) = delete;

    // Main API
    Eigen::VectorXd startPoint() const;
    double evaluate(const Eigen::VectorXd& x, Eigen::VectorXd& gradient);
    void raiseDistanceWeight(double factor) { distance_weight_ *= factor; }

    // Pieces of the last evaluation
    double stretch() const;
    const Eigen::MatrixX3d& coefficients() const;
    const Eigen::VectorXd& pieceTimes() const { return piece_time_; }
    const std::vector<int>& firstPiece() const { return first_piece_; }
    int evaluations() const { return evaluations_; }

private:
    // Internal helpers
    void addLeg(const FlightRequest& request, size_t leg);
    double piecePenalty(int piece);
    double photoPenalty();

    // State
    MotionLimits limits_;
    DistanceField* field_ = nullptr;
    std::unique_ptr<minco::MINCO_S3NU> spline_;
    double distance_weight_ = 0.0;
    double distance_kept_ = 0.0;                // distance asked from every leg between viewpoints
    double start_distance_ = 0.0;               // distance asked from the two legs of the start
    std::vector<double> least_time_;            // lower bound of every leg time
    std::vector<double> first_time_;            // leg times of the start point
    std::vector<int> first_piece_;              // piece every leg starts with, then their number
    std::vector<int> free_point_;               // inner points that may move
    Eigen::Matrix3Xd point_;                    // end of every piece but the last
    Eigen::VectorXd piece_time_;
    Eigen::MatrixX3d by_coefficient_;           // gradient by the piece coefficients
    Eigen::VectorXd by_piece_time_;             // gradient by the piece times, pieces held fixed
    Eigen::Matrix3Xd by_point_;
    Eigen::VectorXd by_time_;                   // full gradient by the piece times
    int evaluations_ = 0;
};

}  // namespace coverage
