/* =========================================================================
    flight_model.hpp, time and turns of a path, motion of the camera

    1. legTime
       - Rest to rest time over a leg with bounded speed and acceleration

    2. LegState, legState
       - Travelled length, speed and acceleration of that leg at one instant

    3. yawChange
       - Smallest yaw angle between two viewpoints, in [0, pi]

    4. countTurns
       - Corners of a polyline whose direction changes by more than an angle
       - Repeated points carry no direction and are skipped

    5. MotionLimits
       - Speed, acceleration and camera limits of a flight without stops

    6. cameraChange, cameraTurnTime, cameraEase
       - Larger of the yaw and the pitch change between two viewpoints
       - Shortest time of that turn when the camera rests at both photos,
         its smooth profile peaks at a fixed multiple of the mean rate
       - Share of the turn done after a share of its time
   ========================================================================= */
#pragma once

#include "coverage_path_planning/camera.hpp"

#include <cmath>
#include <vector>
#include <Eigen/Dense>

namespace coverage {

/* =========================================================================
    LegState, motion along one leg at one instant

    - Returned by legState, FlightTimeline places it on the path
   ========================================================================= */
struct LegState {
    double travelled = 0.0;                     // metres since the start of the leg
    double speed = 0.0;
    double acceleration = 0.0;                  // along the leg, negative while braking
};


/* =========================================================================
    Speed profile of a leg and turns of a path
   ========================================================================= */
double legTime(double length, double v_max, double a_max);
LegState legState(double length, double t, double v_max, double a_max);
double yawChange(const Viewpoint& from, const Viewpoint& to);
int countTurns(const std::vector<Eigen::Vector3d>& path, double min_angle);


/* =========================================================================
    MotionLimits, what the UAV and its camera may do between two photos

    - Filled by CoveragePlanner from its config, read by LegCost and by the
      trajectory
   ========================================================================= */
struct MotionLimits {
    double v_max = 2.0;                         // top speed in metres per second
    double a_max = 1.0;
    double photo_speed = 2.0;                   // top speed while a photo is taken
    double camera_rate = M_PI / 3.0;            // top turning rate in radians per second
};


/* =========================================================================
    Camera turn between two viewpoints, at rest at both of them
   ========================================================================= */
double cameraChange(const Viewpoint& from, const Viewpoint& to);
double cameraTurnTime(double angle, double camera_rate);
double cameraEase(double share);

}  // namespace coverage
