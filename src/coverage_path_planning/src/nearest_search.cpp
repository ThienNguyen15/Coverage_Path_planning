/* =========================================================================
    nearest_search.cpp, kd-tree of NearestSurface on pcl::KdTreeFLANN

    1. NearestSurface::Impl
       - Owns the cloud and the FLANN index, rebuilt by build()
   ========================================================================= */
#include "coverage_path_planning/nearest_search.hpp"

#include <cmath>
#include <pcl/point_types.h>
#include <pcl/kdtree/kdtree_flann.h>

namespace coverage {

/* =========================================================================
    NearestSurface::Impl, keeps the PCL types out of the header
   ========================================================================= */
struct NearestSurface::Impl {
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud = nullptr;
    pcl::KdTreeFLANN<pcl::PointXYZ> tree;
    bool ready = false;
};


NearestSurface::NearestSurface() : impl_(std::make_unique<Impl>()) {}


NearestSurface::~NearestSurface() = default;


void NearestSurface::build(const std::vector<Eigen::Vector3f>& points)
{
    impl_->cloud.reset(new pcl::PointCloud<pcl::PointXYZ>());
    impl_->cloud->points.reserve(points.size());
    for (const Eigen::Vector3f& p : points)
        impl_->cloud->points.emplace_back(p.x(), p.y(), p.z());
    impl_->cloud->width = uint32_t(impl_->cloud->points.size());
    impl_->cloud->height = 1;
    impl_->ready = !points.empty();
    if (impl_->ready)
        impl_->tree.setInputCloud(impl_->cloud);
}


bool NearestSurface::nearest(const Eigen::Vector3d& query, int& index, double& distance) const
{
    if (!impl_->ready)
        return false;
    pcl::PointXYZ q(float(query.x()), float(query.y()), float(query.z()));
    std::vector<int> idx(1);
    std::vector<float> sq(1);
    if (impl_->tree.nearestKSearch(q, 1, idx, sq) < 1)
        return false;
    index = idx[0];
    distance = std::sqrt(double(sq[0]));
    return true;
}

}  // namespace coverage
