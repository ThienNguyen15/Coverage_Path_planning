/* =========================================================================
    follow_view.hpp, camera rig of the RViz viewer

    1. view namespace
       - Fixed view of rviz/coverage.rviz and the tuning of the rig

    2. FollowView
       - RViz keeps its camera at a fixed distance and pitch behind the frame
         it follows, the rig moves that frame, so one RViz view first shows
         the whole model and then flies behind the UAV
       - The third person view of RViz also raises its camera, frame() undoes
         that, so camera() is the point RViz draws from
       - Follow mode looks where the camera of the UAV looks, and along the
         path on a leg that bends around the structure
       - Position and heading trail the UAV through critically damped springs,
         by the same flight time at any playback rate
       - The arm behind the UAV gets shorter where the structure would stand
         between the camera and the UAV
       - Used by one thread
   ========================================================================= */
#pragma once

#include "coverage_path_planning/nearest_search.hpp"
#include "coverage_path_planning/flight_timeline.hpp"

#include <cmath>
#include <Eigen/Dense>

namespace coverage {

namespace view {
// === RViz camera, same values as rviz/coverage.rviz ===
constexpr double DISTANCE = 5.0;
constexpr double PITCH = 0.3;                   // radian, looking down
constexpr double RAISE = 0.2;                   // fixed in RViz, share of the distance
constexpr double HALF_FOV = M_PI / 8.0;         // half of the vertical field of view

// === Overview ===
constexpr double MIN_ASPECT = 1.3;              // narrowest window the box still fits in
constexpr double FILL = 0.9;                    // share of the view the box may take
constexpr double SIDE_ANGLE = 0.45;             // radian turned away from the short axis

// === Follow mode ===
constexpr double LIFT = 0.08;                   // aim above the UAV, share of the arm
constexpr double CLEARANCE = 0.35;              // gap kept between the camera and the surface
constexpr double MIN_ARM = 1.0;                 // shortest distance behind the UAV
constexpr double PREVIEW = 0.8;                 // seconds the arm reacts ahead of a wall
constexpr int PREVIEW_STEPS = 4;
constexpr double TRAIL_TIME = 0.25;             // seconds of flight the camera trails the UAV
constexpr double MIN_WAY = 1.0;                 // level metres ahead that set a heading
constexpr double POSITION_RATE = 4.0;           // spring rates in 1/s
constexpr double HEADING_RATE = 2.0;
constexpr double ARM_IN_RATE = 4.0;
constexpr double ARM_OUT_RATE = 1.5;
constexpr double YAW_RATE = 1.0;                // fastest turn at normal speed in radian/s

// === Change between both ===
constexpr double BLEND_TIME = 3.0;              // seconds from the overview to the UAV
}  // namespace view


/* =========================================================================
    FollowView, the frame RViz follows

    - Owned by coverage_viz_node, which broadcasts frame() and yaw()
   ========================================================================= */
class FollowView {
public:
    // Construction
    explicit FollowView(const NearestSurface& surface) : surface_(&surface) {}

    // Main API
    void showBox(const Eigen::Vector3d& lo, const Eigen::Vector3d& hi,
                 const Eigen::Vector3d& start);
    void update(double dt, const FlightSample& uav, bool follow, double playback = 1.0);
    Eigen::Vector3d frame() const;
    Eigen::Vector3d camera() const;
    double yaw() const { return shown_.yaw; }
    double blend() const { return blend_; }

private:
    /* =====================================================================
        Pose, where the camera aims, from which side and how far away
       ===================================================================== */
    struct Pose {
        Eigen::Vector3d target = Eigen::Vector3d::Zero();
        double yaw = 0.0;
        double distance = view::DISTANCE;
    };

    // Internal helpers
    double freeArm(const Eigen::Vector3d& target, double yaw) const;

    // State
    const NearestSurface* surface_ = nullptr;
    Pose overview_;
    Pose follow_;
    Pose shown_;
    Eigen::Vector3d target_rate_ = Eigen::Vector3d::Zero();
    double yaw_rate_ = 0.0;
    double arm_rate_ = 0.0;
    double heading_ = 0.0;                      // side the follow mode turns to
    double blend_ = 0.0;                        // zero shows the overview, one follows the UAV
    bool primed_ = false;
};

}  // namespace coverage
