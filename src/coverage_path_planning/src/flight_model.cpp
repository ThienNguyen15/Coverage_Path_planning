/* =========================================================================
    flight_model.cpp, time and turns of a path, motion of the camera

    1. legTime
       - Trapezoid speed profile, a triangle when the leg is too short to
         reach the top speed

    2. legState
       - Same profile read at one time, at rest before and after the leg

    3. countTurns
       - Compares cosines with a small margin, two face diagonals of a grid
         path can meet at the limit angle exactly, rounding must not decide

    4. cameraEase
       - Polynomial of degree five with zero rate and zero acceleration at
         both ends, its rate peaks half way
   ========================================================================= */
#include "coverage_path_planning/flight_model.hpp"

#include <cmath>
#include <algorithm>

namespace coverage {

namespace {

constexpr double COSINE_MARGIN = 1e-9;          // slack of the turn test
constexpr double POINT_EPS = 1e-9;              // below X metres two points are the same
constexpr double EASE_PEAK = 15.0 / 8.0;        // peak over mean rate of a camera turn

}  // namespace


double legTime(double length, double v_max, double a_max)
{
    if (length <= 0.0)
        return 0.0;
    if (length >= v_max * v_max / a_max)
        return length / v_max + v_max / a_max;
    return 2.0 * std::sqrt(length / a_max);
}


LegState legState(double length, double t, double v_max, double a_max)
{
    LegState state;
    if (length <= 0.0 || t <= 0.0)
        return state;
    const double total = legTime(length, v_max, a_max);
    if (t >= total) {
        state.travelled = length;
        return state;
    }

    // Find the top speed of the leg and the time to reach it
    const double top = std::min(v_max, std::sqrt(a_max * length));
    const double ramp = top / a_max;
    const double left = total - t;

    // Case A, speed up from rest
    if (t < ramp) {
        state.travelled = 0.5 * a_max * t * t;
        state.speed = a_max * t;
        state.acceleration = a_max;
        return state;
    }

    // Case B, brake to rest
    if (left < ramp) {
        state.travelled = length - 0.5 * a_max * left * left;
        state.speed = a_max * left;
        state.acceleration = -a_max;
        return state;
    }

    // Case C, cruise at the top speed
    state.travelled = 0.5 * top * ramp + top * (t - ramp);
    state.speed = top;
    return state;
}


double yawChange(const Viewpoint& from, const Viewpoint& to)
{
    return std::fabs(std::remainder(to.yaw - from.yaw, 2.0 * M_PI));
}


int countTurns(const std::vector<Eigen::Vector3d>& path, double min_angle)
{
    const double limit = std::cos(min_angle) - COSINE_MARGIN;
    int turns = 0;
    bool has_heading = false;
    Eigen::Vector3d heading = Eigen::Vector3d::Zero();
    for (size_t i = 1; i < path.size(); ++i) {
        const Eigen::Vector3d step = path[i] - path[i - 1];
        const double length = step.norm();
        if (length < POINT_EPS)
            continue;
        const Eigen::Vector3d next = step / length;
        if (has_heading && heading.dot(next) < limit)
            ++turns;
        heading = next;
        has_heading = true;
    }
    return turns;
}


double cameraChange(const Viewpoint& from, const Viewpoint& to)
{
    return std::max(yawChange(from, to), std::fabs(to.pitch - from.pitch));
}


double cameraTurnTime(double angle, double camera_rate)
{
    return EASE_PEAK * angle / camera_rate;
}


double cameraEase(double share)
{
    const double u = std::clamp(share, 0.0, 1.0);
    return u * u * u * (10.0 + u * (6.0 * u - 15.0));
}

}  // namespace coverage
