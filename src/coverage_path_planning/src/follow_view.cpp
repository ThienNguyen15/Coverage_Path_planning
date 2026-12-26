/* =========================================================================
    follow_view.cpp, overview, springs and arm of the camera rig

    1. FollowView::showBox
       - Looks across the long side of the box from the side of the start,
         just far enough for every corner to fit

    2. FollowView::update
       - Springs are solved exactly over a step, stable for any step size
       - The aim leads the UAV by its velocity, which cancels the lag of the
         spring down to the trail time
       - The heading spring sees a bounded error, which bounds its speed
       - The arm also fits the pose the springs reach a moment later, so it
         shortens before a wall moves in between
       - Distances blend on a log scale, so the camera closes in evenly

    3. FollowView::freeArm
       - Walks away from the UAV by the free distance to the surface until
         the camera would come too close to it
   ========================================================================= */
#include "coverage_path_planning/follow_view.hpp"

#include <algorithm>

namespace coverage {

namespace {

constexpr int MAX_ARM_STEPS = 64;               // cap on the walk behind the UAV
constexpr double ARM_EPS = 0.02;                // metre, the walk stops below this step


Eigen::Vector3d viewDirection(double yaw)
{
    return Eigen::Vector3d(std::cos(yaw) * std::cos(view::PITCH),
                           std::sin(yaw) * std::cos(view::PITCH), -std::sin(view::PITCH));
}


// Move a value towards its goal with a critically damped spring
template <typename T>
void spring(T& value, T& rate, const T& goal, double stiffness, double dt)
{
    const double decay = std::exp(-stiffness * dt);
    const T gap = value - goal;
    const T push = (rate + stiffness * gap) * dt;
    value = goal + (gap + push) * decay;
    rate = (rate - stiffness * push) * decay;
}

}  // namespace


void FollowView::showBox(const Eigen::Vector3d& lo, const Eigen::Vector3d& hi,
                         const Eigen::Vector3d& start)
{
    // Look along the short horizontal axis, from the side of the start point
    const Eigen::Vector3d size = hi - lo;
    overview_.target = 0.5 * (lo + hi);
    const Eigen::Vector3d side = start - overview_.target;
    if (size.x() >= size.y())
        overview_.yaw = side.y() > 0.0 ? -0.5 * M_PI : 0.5 * M_PI;
    else
        overview_.yaw = side.x() > 0.0 ? M_PI : 0.0;
    overview_.yaw += view::SIDE_ANGLE;

    // Step back until every corner fits
    const Eigen::Vector3d ahead = viewDirection(overview_.yaw);
    const Eigen::Vector3d left(-std::sin(overview_.yaw), std::cos(overview_.yaw), 0.0);
    const Eigen::Vector3d up = ahead.cross(left);
    const double tan_v = view::FILL * std::tan(view::HALF_FOV);
    const double tan_h = view::MIN_ASPECT * tan_v;
    overview_.distance = view::DISTANCE;
    for (int c = 0; c < 8; ++c) {
        const Eigen::Vector3d corner =
            0.5 * size.cwiseProduct(Eigen::Vector3d(c & 1 ? 1.0 : -1.0, c & 2 ? 1.0 : -1.0,
                                                    c & 4 ? 1.0 : -1.0));
        const double depth = corner.dot(ahead);
        overview_.distance = std::max({overview_.distance,
                                       std::fabs(corner.dot(left)) / tan_h - depth,
                                       std::fabs(corner.dot(up)) / tan_v - depth});
    }
    if (blend_ <= 0.0)
        shown_ = overview_;
}


void FollowView::update(double dt, const FlightSample& uav, bool follow, double playback)
{
    // Look with the camera of the UAV, or along a bent leg, a climb there holds the heading
    const Eigen::Vector2d way = (uav.ahead - uav.position).head<2>();
    if (!uav.bent)
        heading_ = uav.yaw;
    else if (way.norm() > view::MIN_WAY)
        heading_ = std::atan2(way.y(), way.x());

    // Start the springs at rest on the UAV
    if (!primed_) {
        follow_.target = uav.position;
        follow_.yaw = heading_;
        follow_.distance = freeArm(uav.position, heading_);
        primed_ = true;
    }

    // Trail the position, a fast playback needs stiffer springs
    const double boost = std::sqrt(std::max(1.0, playback));
    const double stiffness = boost * view::POSITION_RATE;
    const double lead = 2.0 * playback / stiffness - view::TRAIL_TIME;
    const Eigen::Vector3d aim = uav.position + lead * uav.velocity;
    spring(follow_.target, target_rate_, aim, stiffness, dt);

    // Trail the heading, a bounded error keeps the turn below the top rate
    const double reach = 2.0 * view::YAW_RATE / view::HEADING_RATE;
    const double turn =
        std::clamp(std::remainder(heading_ - follow_.yaw, 2.0 * M_PI), -reach, reach);
    const double facing = follow_.yaw + turn;
    spring(follow_.yaw, yaw_rate_, facing, boost * view::HEADING_RATE, dt);

    // Pull the camera in quickly, let it out slowly
    double arm = view::DISTANCE;
    for (int k = 0; k <= view::PREVIEW_STEPS; ++k) {
        const double soon = k * view::PREVIEW / (boost * view::PREVIEW_STEPS);
        arm = std::min(arm, freeArm(follow_.target + soon * target_rate_,
                                    follow_.yaw + soon * yaw_rate_));
    }
    const double arm_rate = arm < follow_.distance ? view::ARM_IN_RATE : view::ARM_OUT_RATE;
    spring(follow_.distance, arm_rate_, arm, boost * arm_rate, dt);

    // Pick the equal overview heading next to the follow heading, unseen at both ends
    if (blend_ <= 0.0 || blend_ >= 1.0)
        overview_.yaw = follow_.yaw - std::remainder(follow_.yaw - overview_.yaw, 2.0 * M_PI);

    // Blend the overview and the follow pose
    const double step = dt / view::BLEND_TIME;
    blend_ = std::clamp(blend_ + (follow ? step : -step), 0.0, 1.0);
    const double w = blend_ * blend_ * blend_ * (blend_ * (6.0 * blend_ - 15.0) + 10.0);
    const Eigen::Vector3d aim_above =
        follow_.target + view::LIFT * follow_.distance * Eigen::Vector3d::UnitZ();
    shown_.target = (1.0 - w) * overview_.target + w * aim_above;
    shown_.yaw = (1.0 - w) * overview_.yaw + w * follow_.yaw;
    shown_.distance = std::exp((1.0 - w) * std::log(overview_.distance) +
                               w * std::log(std::max(view::MIN_ARM, follow_.distance)));
}


Eigen::Vector3d FollowView::frame() const
{
    const Eigen::Vector3d ahead = viewDirection(shown_.yaw);
    const Eigen::Vector3d left(-std::sin(shown_.yaw), std::cos(shown_.yaw), 0.0);
    return camera() + view::DISTANCE * (ahead - view::RAISE * ahead.cross(left));
}


Eigen::Vector3d FollowView::camera() const
{
    return shown_.target - shown_.distance * viewDirection(shown_.yaw);
}


double FollowView::freeArm(const Eigen::Vector3d& target, double yaw) const
{
    const Eigen::Vector3d back = -viewDirection(yaw);
    double reach = 0.0;
    for (int k = 0; k < MAX_ARM_STEPS && reach < view::DISTANCE; ++k) {
        int index = -1;
        double gap = 0.0;
        if (!surface_->nearest(target + reach * back, index, gap))
            return view::DISTANCE;
        const double step = gap - view::CLEARANCE;
        if (step < ARM_EPS)
            break;
        reach += step;
    }
    return std::clamp(reach, view::MIN_ARM, view::DISTANCE);
}

}  // namespace coverage
