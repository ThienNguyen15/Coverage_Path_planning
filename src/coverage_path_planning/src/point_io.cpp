/* =========================================================================
    point_io.cpp, PCL-backed PCD readers

    1. loadSurfaceCloud
       - Loads the blob first to check the normal fields exist, then
         converts to pcl::PointNormal so the rgb field is ignored

    2. loadPointCloud
       - Converts any PCD with x y z to plain float positions
   ========================================================================= */
#include "coverage_path_planning/point_io.hpp"

#include <algorithm>
#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <pcl/conversions.h>

namespace coverage {

namespace {

/* =========================================================================
    Field lookup in a PCD blob
   ========================================================================= */
bool hasField(const pcl::PCLPointCloud2& blob, const std::string& name)
{
    return std::any_of(blob.fields.begin(), blob.fields.end(),
                       [&](const pcl::PCLPointField& f) { return f.name == name; });
}

}  // namespace


bool loadSurfaceCloud(const std::string& path, SurfacePoints& out, std::string& error)
{
    pcl::PCLPointCloud2 blob;
    if (pcl::io::loadPCDFile(path, blob) != 0) {
        error = "cannot read " + path;
        return false;
    }
    if (!hasField(blob, "normal_x") || !hasField(blob, "normal_y") || !hasField(blob, "normal_z")) {
        error = path + " has no normal_x normal_y normal_z fields";
        return false;
    }

    // Convert to typed points, rgb and curvature are not used
    pcl::PointCloud<pcl::PointNormal> cloud;
    pcl::fromPCLPointCloud2(blob, cloud);
    out.positions.clear();
    out.normals.clear();
    out.positions.reserve(cloud.size());
    out.normals.reserve(cloud.size());
    for (const pcl::PointNormal& p : cloud.points) {
        Eigen::Vector3f n(p.normal_x, p.normal_y, p.normal_z);
        const float len = n.norm();
        if (!(len > 1e-6f)) {
            error = path + " holds a point with a zero normal";
            return false;
        }
        out.positions.emplace_back(p.x, p.y, p.z);
        out.normals.push_back(n / len);
    }
    if (out.positions.empty()) {
        error = path + " holds no points";
        return false;
    }
    return true;
}


bool loadPointCloud(const std::string& path, std::vector<Eigen::Vector3f>& out, std::string& error)
{
    pcl::PCLPointCloud2 blob;
    if (pcl::io::loadPCDFile(path, blob) != 0) {
        error = "cannot read " + path;
        return false;
    }
    pcl::PointCloud<pcl::PointXYZ> cloud;
    pcl::fromPCLPointCloud2(blob, cloud);
    out.clear();
    out.reserve(cloud.size());
    for (const pcl::PointXYZ& p : cloud.points)
        out.emplace_back(p.x, p.y, p.z);
    if (out.empty()) {
        error = path + " holds no points";
        return false;
    }
    return true;
}

}  // namespace coverage
