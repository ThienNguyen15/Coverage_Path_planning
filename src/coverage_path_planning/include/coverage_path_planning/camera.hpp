/* =========================================================================
    camera.hpp, pinhole camera in the FC-Planner body frame

    1. Viewpoint
       - Position, yaw and pitch in radians, positive pitch looks up

    2. CameraModel
       - Body frame x forward, y left, z up, rotation Rz(yaw) Ry(-pitch)
       - inFov tests the four frustum planes of FC-Planner insideFOV on a
         point already expressed in the camera frame
       - pixelOf maps a camera-frame point to the FC-Planner coverage image,
         the focal lengths cancel so only the FOV and image size matter
   ========================================================================= */
#pragma once

#include <Eigen/Dense>

namespace coverage {

/* =========================================================================
    Viewpoint, camera pose at one stop of the plan

    - Produced by the sampler, consumed by every later stage
   ========================================================================= */
struct Viewpoint {
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    double yaw = 0.0;
    double pitch = 0.0;
};


/* =========================================================================
    CameraModel, frustum test and pixel mapping

    - Shared by the visibility conditions, the sampler and the evaluator
    - Immutable after construction
   ========================================================================= */
class CameraModel {
public:
    // Construction
    CameraModel() = default;
    CameraModel(double fov_h_deg, double fov_v_deg, int width, int height);

    // Main API
    static Eigen::Matrix3d rotation(double yaw, double pitch);
    static Eigen::Vector3d forward(double yaw, double pitch);
    bool inFov(const Eigen::Vector3d& q) const
    {
        return q.x() > 0.0 && std::abs(q.y()) <= q.x() * tan_half_h_ &&
               std::abs(q.z()) <= q.x() * tan_half_v_;
    }
    bool pixelOf(const Eigen::Vector3d& q, int& px, int& py) const;
    double tanHalfH() const { return tan_half_h_; }
    double tanHalfV() const { return tan_half_v_; }
    int width() const { return width_; }
    int height() const { return height_; }

private:
    // State
    double tan_half_h_ = 1.0;
    double tan_half_v_ = 1.0;
    int width_ = 640;
    int height_ = 480;
};

}  // namespace coverage
