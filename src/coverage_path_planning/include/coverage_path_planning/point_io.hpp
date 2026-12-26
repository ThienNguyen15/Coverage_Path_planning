/* =========================================================================
    point_io.hpp, PCD reading behind a PCL-free interface

    1. SurfacePoints
       - Fine cell centres and unit normals of one surface cloud

    2. loadSurfaceCloud
       - Reads x y z and normal_x normal_y normal_z of a PCD file
       - Renormalises every normal, rejects clouds without normals

    3. loadPointCloud
       - Reads x y z only, used for the dense FC-Planner clouds
       - Accepts ascii, binary and binary_compressed PCD files
   ========================================================================= */
#pragma once

#include <string>
#include <vector>
#include <Eigen/Dense>

namespace coverage {

/* =========================================================================
    SurfacePoints, positions and normals under the same index

    - Filled by loadSurfaceCloud, consumed by SurfaceModel
   ========================================================================= */
struct SurfacePoints {
    std::vector<Eigen::Vector3f> positions;
    std::vector<Eigen::Vector3f> normals;
};


/* =========================================================================
    PCD readers, false with a message in error when a cloud is unusable
   ========================================================================= */
bool loadSurfaceCloud(const std::string& path, SurfacePoints& out, std::string& error);
bool loadPointCloud(const std::string& path, std::vector<Eigen::Vector3f>& out, std::string& error);

}  // namespace coverage
