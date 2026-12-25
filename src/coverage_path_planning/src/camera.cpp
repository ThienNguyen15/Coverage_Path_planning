/* =========================================================================
    camera.cpp, rotation and pixel mapping of CameraModel

    1. rotation, forward
       - Columns of Rz(yaw) Ry(-pitch) are the forward, left and up axes

    2. pixelOf
       - Image split evenly in the tangent of the angle, as the projection
         of FC-Planner after its focal lengths cancel
   ========================================================================= */
#include "coverage_path_planning/camera.hpp"

#include <cmath>
#include <algorithm>

namespace coverage {

CameraModel::CameraModel(double fov_h_deg, double fov_v_deg, int width, int height)
    : tan_half_h_(std::tan(0.5 * fov_h_deg * M_PI / 180.0)),
      tan_half_v_(std::tan(0.5 * fov_v_deg * M_PI / 180.0)),
      width_(width),
      height_(height)
{
}


Eigen::Matrix3d CameraModel::rotation(double yaw, double pitch)
{
    const double cy = std::cos(yaw);
    const double sy = std::sin(yaw);
    const double cp = std::cos(pitch);
    const double sp = std::sin(pitch);
    Eigen::Matrix3d r;
    r << cy * cp, -sy, -cy * sp,
         sy * cp,  cy, -sy * sp,
         sp,      0.0,  cp;
    return r;
}


Eigen::Vector3d CameraModel::forward(double yaw, double pitch)
{
    return Eigen::Vector3d(std::cos(yaw) * std::cos(pitch), std::sin(yaw) * std::cos(pitch),
                           std::sin(pitch));
}


bool CameraModel::pixelOf(const Eigen::Vector3d& q, int& px, int& py) const
{
    if (!inFov(q))
        return false;
    const double u = q.y() / (q.x() * tan_half_h_);
    const double v = q.z() / (q.x() * tan_half_v_);
    px = std::min(width_ - 1, std::max(0, int(std::floor(0.5 * width_ * (u + 1.0)))));
    py = std::min(height_ - 1, std::max(0, int(std::floor(0.5 * height_ * (v + 1.0)))));
    return true;
}

}  // namespace coverage
