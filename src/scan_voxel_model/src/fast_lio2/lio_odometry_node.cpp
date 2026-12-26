/* =========================================================================
    lio_odometry_node.cpp, Layer 1 FAST-LIO2 odometry for the voxel model builder

    1. Global State
       - Lidar and IMU buffers, timing stats, filter size parameters
       - kd-Tree instance, preprocessed cloud buffers

    2. Callbacks
       - standard_pcl_cbk, livox_pcl_cbk, imu_cbk
       - Each callback populates buffers under mtx_buffer

    3. sync_packages
       - Aligns lidar and IMU streams to common timestamp window

    4. lasermap_fov_segment, map_incremental
       - Maintains the ikd-Tree local map around the sensor, used for
         localisation only, Layer 2 keeps every voxel ever scanned

    5. h_share_model
       - Observation model for IESKF, computes point-to-plane residuals

    6. LioOdometryNode
       - Wall-clock timer drains every synced scan: preprocess, IMU propagate,
         IESKF update, map incremental
       - Hands each deskewed world-frame scan plus the scan-end lidar pose to
         Layer 2 as a RegisteredScan, intra-process and zero-copy
       - Debug outputs (path, registered scan, effective points) are off by
         default and enabled per parameter
   ========================================================================= */

#include <omp.h>
#include <ctime>
#include <math.h>
#include <mutex>
#include <atomic>
#include <chrono>
#include <thread>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <unistd.h>
#include <so3_math.h>
#include <sys/stat.h>
#include <filesystem>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <rclcpp/rclcpp.hpp>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <sensor_msgs/msg/imu.hpp>
#include <ikd-Tree/ikd_Tree.h>
#include <nav_msgs/msg/path.hpp>
#include <pcl/filters/voxel_grid.h>
#include <nav_msgs/msg/odometry.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <geometry_msgs/msg/vector3.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <livox_ros_driver2/msg/custom_msg.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>

#include "preprocess.h"
#include "imu_processing.hpp"
#include "scan_voxel_model/msg/registered_scan.hpp"

#define INIT_TIME           (0.1)
#define LASER_POINT_COV     (0.001)
#define PUBFRAME_PERIOD     (20)

/* =========================================================================
    Global state, shared across callbacks and main fusion loop
   ========================================================================= */
double kdtree_incremental_time = 0.0, kdtree_search_time = 0.0, kdtree_delete_time = 0.0;
double match_time = 0, solve_time = 0, solve_const_H_time = 0;
int    kdtree_size_st = 0, kdtree_size_end = 0, add_point_size = 0, kdtree_delete_counter = 0;
bool   time_sync_en = false, extrinsic_est_en = true, path_en = true;

float res_last[100000] = {0.0};
float DET_RANGE = 300.0f;
const float MOV_THRESHOLD = 1.5f;
double time_diff_lidar_to_imu = 0.0;

mutex mtx_buffer;
condition_variable sig_buffer;

string lid_topic, imu_topic;

double res_mean_last = 0.05, total_residual = 0.0;
double last_timestamp_lidar = 0, last_timestamp_imu = -1.0;
double gyr_cov = 0.1, acc_cov = 0.1, b_gyr_cov = 0.0001, b_acc_cov = 0.0001;
double filter_size_corner_min = 0, filter_size_surf_min = 0, filter_size_map_min = 0, fov_deg = 0;
double cube_len = 0, HALF_FOV_COS = 0, FOV_DEG = 0, total_distance = 0, lidar_end_time = 0, first_lidar_time = 0.0;
double timediff_lidar_wrt_imu = 0.0;  // Time sync between lidar and imu
double lidar_mean_scantime = 0.0;
int    effct_feat_num = 0, scan_count = 0, publish_count = 0;
int    feats_down_size = 0, NUM_MAX_ITERATIONS = 0, laserCloudValidNum = 0;
int    scan_num = 0;
bool   point_selected_surf[100000] = {0};
bool   lidar_pushed, flg_first_scan = true, flg_EKF_inited;
bool   scan_pub_en = false, dense_pub_en = false;
bool   effect_pub_en = false;
bool   is_first_lidar = true;
bool   timediff_set_flg = false;  // Time sync flag

// Layer 2 handoff: dense = every deskewed point, false = the surf-filter
// downsampled scan the IESKF matched against
bool     model_cloud_dense = true;

vector<vector<int>>  pointSearchInd_surf;
vector<BoxPointType> cub_needrm;
vector<PointVector>  Nearest_Points;
vector<double>       extrinT(3, 0.0);
vector<double>       extrinR(9, 0.0);
deque<double>                     time_buffer;
deque<PointCloudXYZI::Ptr>        lidar_buffer;
deque<sensor_msgs::msg::Imu::ConstSharedPtr> imu_buffer;

PointCloudXYZI::Ptr featsFromMap(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_undistort(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_body(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_world(new PointCloudXYZI());
PointCloudXYZI::Ptr normvec(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr laserCloudOri(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr corr_normvect(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr _featsArray;

// Reusable publish buffers (globals, publish functions are free functions)
// Retains heap capacity across frames: resize() is a no-op when capacity
// is already sufficient, avoiding per-frame heap allocation
PointCloudXYZI g_laserCloudWorld;

pcl::VoxelGrid<PointType> downSizeFilterSurf;
pcl::VoxelGrid<PointType> downSizeFilterMap;

KD_TREE<PointType> ikdtree;

V3F XAxisPoint_body(LIDAR_SP_LEN, 0.0, 0.0);
V3F XAxisPoint_world(LIDAR_SP_LEN, 0.0, 0.0);
V3D euler_cur;
V3D position_last(Zero3d);
V3D Lidar_T_wrt_IMU(Zero3d);
M3D Lidar_R_wrt_IMU(Eye3d);

/* =========================================================================
    EKF inputs and output
   ========================================================================= */
MeasureGroup Measures;
esekfom::esekf<state_ikfom, 12, input_ikfom> kf;
state_ikfom state_point;
vect3 pos_lid;

nav_msgs::msg::Path path;
nav_msgs::msg::Odometry odomAftMapped;
geometry_msgs::msg::Quaternion geoQuat;
geometry_msgs::msg::PoseStamped msg_body_pose;

shared_ptr<Preprocess> p_pre(new Preprocess());
shared_ptr<ImuProcess> p_imu(new ImuProcess());

BoxPointType LocalMap_Points;
bool Localmap_Initialized = false;

void pointBodyToWorld_ikfom(PointType const * const pi, PointType * const po, state_ikfom &s)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(s.rot * (s.offset_R_L_I*p_body + s.offset_T_L_I) + s.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}

void pointBodyToWorld(PointType const * const pi, PointType * const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}

template<typename T>
void pointBodyToWorld(const Matrix<T, 3, 1> &pi, Matrix<T, 3, 1> &po)
{
    V3D p_body(pi[0], pi[1], pi[2]);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po[0] = p_global(0);
    po[1] = p_global(1);
    po[2] = p_global(2);
}

void RGBpointBodyToWorld(PointType const * const pi, PointType * const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}

void points_cache_collect()
{
    PointVector points_history;
    ikdtree.acquire_removed_points(points_history);
}

void lasermap_fov_segment()
{
    cub_needrm.clear();
    kdtree_delete_counter = 0;
    kdtree_delete_time = 0.0;
    pointBodyToWorld(XAxisPoint_body, XAxisPoint_world);
    V3D pos_LiD = pos_lid;

    if (!Localmap_Initialized){
        for (int i = 0; i < 3; i++){
            LocalMap_Points.vertex_min[i] = pos_LiD(i) - cube_len / 2.0;
            LocalMap_Points.vertex_max[i] = pos_LiD(i) + cube_len / 2.0;
        }
        Localmap_Initialized = true;
        return;
    }

    float dist_to_map_edge[3][2];
    bool need_move = false;
    for (int i = 0; i < 3; i++){
        dist_to_map_edge[i][0] = fabs(pos_LiD(i) - LocalMap_Points.vertex_min[i]);
        dist_to_map_edge[i][1] = fabs(pos_LiD(i) - LocalMap_Points.vertex_max[i]);
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE || dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE)
            need_move = true;
    }

    if (!need_move) return;

    BoxPointType New_LocalMap_Points, tmp_boxpoints;
    New_LocalMap_Points = LocalMap_Points;
    float mov_dist = max((cube_len - 2.0 * MOV_THRESHOLD * DET_RANGE) * 0.5 * 0.9, double(DET_RANGE * (MOV_THRESHOLD -1)));

    for (int i = 0; i < 3; i++){
        tmp_boxpoints = LocalMap_Points;
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE){
            New_LocalMap_Points.vertex_max[i] -= mov_dist;
            New_LocalMap_Points.vertex_min[i] -= mov_dist;
            tmp_boxpoints.vertex_min[i] = LocalMap_Points.vertex_max[i] - mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        } else if (dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE){
            New_LocalMap_Points.vertex_max[i] += mov_dist;
            New_LocalMap_Points.vertex_min[i] += mov_dist;
            tmp_boxpoints.vertex_max[i] = LocalMap_Points.vertex_min[i] + mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        }
    }
    LocalMap_Points = New_LocalMap_Points;

    points_cache_collect();
    double delete_begin = omp_get_wtime();
    if(cub_needrm.size() > 0) kdtree_delete_counter = ikdtree.Delete_Point_Boxes(cub_needrm);
    kdtree_delete_time = omp_get_wtime() - delete_begin;
}

void standard_pcl_cbk(const sensor_msgs::msg::PointCloud2::UniquePtr msg)
{
    mtx_buffer.lock();
    scan_count++;
    double cur_time = get_time_sec(msg->header.stamp);

    if (!is_first_lidar && cur_time < last_timestamp_lidar)
    {
        std::cerr << "lidar loop back, clear buffer" << std::endl;
        lidar_buffer.clear();
    }
    if (is_first_lidar)
    {
        is_first_lidar = false;
    }

    PointCloudXYZI::Ptr ptr(new PointCloudXYZI());
    p_pre->process(msg, ptr);
    lidar_buffer.push_back(ptr);
    time_buffer.push_back(cur_time);
    last_timestamp_lidar = cur_time;
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

void livox_pcl_cbk(const livox_ros_driver2::msg::CustomMsg::UniquePtr msg)
{
    mtx_buffer.lock();
    double cur_time = get_time_sec(msg->header.stamp);
    scan_count++;

    if (!is_first_lidar && cur_time < last_timestamp_lidar)
    {
        std::cerr << "lidar loop back, clear buffer" << std::endl;
        lidar_buffer.clear();
    }
    if (is_first_lidar)
    {
        is_first_lidar = false;
    }
    last_timestamp_lidar = cur_time;

    if (!time_sync_en && abs(last_timestamp_imu - last_timestamp_lidar) > 10.0 && !imu_buffer.empty() && !lidar_buffer.empty())
    {
        printf("IMU and LiDAR not Synced, IMU time: %lf, lidar header time: %lf \n", last_timestamp_imu, last_timestamp_lidar);
    }

    if (time_sync_en && !timediff_set_flg && abs(last_timestamp_lidar - last_timestamp_imu) > 1 && !imu_buffer.empty())
    {
        timediff_set_flg = true;
        timediff_lidar_wrt_imu = last_timestamp_lidar + 0.1 - last_timestamp_imu;
        printf("Self sync IMU and LiDAR, time diff is %.10lf \n", timediff_lidar_wrt_imu);
    }

    PointCloudXYZI::Ptr ptr(new PointCloudXYZI());
    p_pre->process(msg, ptr);
    lidar_buffer.push_back(ptr);
    time_buffer.push_back(last_timestamp_lidar);

    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

void imu_cbk(const sensor_msgs::msg::Imu::UniquePtr msg_in)
{
    publish_count++;
    sensor_msgs::msg::Imu::SharedPtr msg(new sensor_msgs::msg::Imu(*msg_in));

    msg->header.stamp = get_ros_time(get_time_sec(msg_in->header.stamp) - time_diff_lidar_to_imu);
    if (abs(timediff_lidar_wrt_imu) > 0.1 && time_sync_en)
    {
        msg->header.stamp = rclcpp::Time(timediff_lidar_wrt_imu + get_time_sec(msg_in->header.stamp));
    }

    double timestamp = get_time_sec(msg->header.stamp);

    mtx_buffer.lock();

    if (timestamp < last_timestamp_imu)
    {
        std::cerr << "lidar loop back, clear buffer" << std::endl;
        imu_buffer.clear();
    }

    last_timestamp_imu = timestamp;
    imu_buffer.push_back(msg);
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

bool sync_packages(MeasureGroup &meas)
{
    if (lidar_buffer.empty() || imu_buffer.empty()) {
        return false;
    }

    /* =========================================================================
        Push a lidar scan
       ========================================================================= */
    if(!lidar_pushed)
    {
        meas.lidar = lidar_buffer.front();
        meas.lidar_beg_time = time_buffer.front();
        if (meas.lidar->points.size() <= 1)
        {
            lidar_end_time = meas.lidar_beg_time + lidar_mean_scantime;
            std::cerr << "Too few input point cloud!\n";
        }
        else if (meas.lidar->points.back().curvature / double(1000) < 0.5 * lidar_mean_scantime)
        {
            lidar_end_time = meas.lidar_beg_time + lidar_mean_scantime;
        }
        else
        {
            scan_num++;
            lidar_end_time = meas.lidar_beg_time + meas.lidar->points.back().curvature / double(1000);
            lidar_mean_scantime += (meas.lidar->points.back().curvature / double(1000) - lidar_mean_scantime) / scan_num;
        }

        meas.lidar_end_time = lidar_end_time;
        lidar_pushed = true;
    }

    if (last_timestamp_imu < lidar_end_time)
    {
        return false;
    }

    /* =========================================================================
        Push imu data, and pop from imu buffer
       ========================================================================= */
    double imu_time = get_time_sec(imu_buffer.front()->header.stamp);
    meas.imu.clear();
    while ((!imu_buffer.empty()) && (imu_time < lidar_end_time))
    {
        imu_time = get_time_sec(imu_buffer.front()->header.stamp);
        if(imu_time > lidar_end_time) break;
        meas.imu.push_back(imu_buffer.front());
        imu_buffer.pop_front();
    }

    lidar_buffer.pop_front();
    time_buffer.pop_front();
    lidar_pushed = false;
    return true;
}

void map_incremental()
{
    PointVector PointToAdd;
    PointVector PointNoNeedDownsample;
    PointToAdd.reserve(feats_down_size);
    PointNoNeedDownsample.reserve(feats_down_size);

    for (int i = 0; i < feats_down_size; i++)
    {
        pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));

        if (!Nearest_Points[i].empty() && flg_EKF_inited)
        {
            const PointVector &points_near = Nearest_Points[i];
            bool need_add = true;
            PointType mid_point;
            mid_point.x = floor(feats_down_world->points[i].x/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.y = floor(feats_down_world->points[i].y/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.z = floor(feats_down_world->points[i].z/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            float dist = calc_dist(feats_down_world->points[i], mid_point);

            if (fabs(points_near[0].x - mid_point.x) > 0.5 * filter_size_map_min &&
                fabs(points_near[0].y - mid_point.y) > 0.5 * filter_size_map_min &&
                fabs(points_near[0].z - mid_point.z) > 0.5 * filter_size_map_min){
                PointNoNeedDownsample.push_back(feats_down_world->points[i]);
                continue;
            }

            for (int readd_i = 0; readd_i < NUM_MATCH_POINTS; readd_i++)
            {
                if (points_near.size() < NUM_MATCH_POINTS) break;
                if (calc_dist(points_near[readd_i], mid_point) < dist)
                {
                    need_add = false;
                    break;
                }
            }
            if (need_add) PointToAdd.push_back(feats_down_world->points[i]);
        }
        else
        {
            PointToAdd.push_back(feats_down_world->points[i]);
        }
    }

    double st_time = omp_get_wtime();
    add_point_size = ikdtree.Add_Points(PointToAdd, true);
    ikdtree.Add_Points(PointNoNeedDownsample, false);
    add_point_size = PointToAdd.size() + PointNoNeedDownsample.size();
    kdtree_incremental_time = omp_get_wtime() - st_time;
}

void publish_frame_world(rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudFull)
{
    if(scan_pub_en)
    {
        PointCloudXYZI::Ptr laserCloudFullRes(dense_pub_en ? feats_undistort : feats_down_body);
        int size = laserCloudFullRes->points.size();

        // Reuse persistent global cloud to avoid per-frame heap allocation
        // resize() is a no-op when capacity is already sufficient
        g_laserCloudWorld.resize(size);

        for (int i = 0; i < size; i++)
        {
            RGBpointBodyToWorld(&laserCloudFullRes->points[i], &g_laserCloudWorld.points[i]);
        }

        // Publish via UniquePtr, enables zero-copy intra-process transport
        // When both nodes share a process with use_intra_process_comms(true),
        // the subscriber receives this exact heap allocation with no DDS
        // serialization, no CDR encode/decode, and no memcpy
        auto msg_ptr = std::make_unique<sensor_msgs::msg::PointCloud2>();
        pcl::toROSMsg(g_laserCloudWorld, *msg_ptr);
        msg_ptr->header.stamp = get_ros_time(lidar_end_time);
        msg_ptr->header.frame_id = "camera_init";
        pubLaserCloudFull->publish(std::move(msg_ptr));
        publish_count -= PUBFRAME_PERIOD;
    }
}

// Debug, points that produced a valid point-to-plane residual this scan
void publish_effect_world(rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudEffect)
{
    PointCloudXYZI laserCloudWorld(effct_feat_num, 1);
    for (int i = 0; i < effct_feat_num; i++)
    {
        RGBpointBodyToWorld(&laserCloudOri->points[i], &laserCloudWorld.points[i]);
    }

    auto msg_ptr = std::make_unique<sensor_msgs::msg::PointCloud2>();
    pcl::toROSMsg(laserCloudWorld, *msg_ptr);
    msg_ptr->header.stamp = get_ros_time(lidar_end_time);
    msg_ptr->header.frame_id = "camera_init";
    pubLaserCloudEffect->publish(std::move(msg_ptr));
}

/* =========================================================================
    publish_registered_scan, Layer 1 to Layer 2 handoff

    - Points are deskewed to scan end, so one pose places the whole scan,
      that pose is the lidar (not IMU) pose and its position is the raycast
      origin Layer 2 traces every ray from
    - Packs x y z intensity as float32 directly, 16 bytes per point instead
      of the 48-byte PointXYZINormal layout pcl::toROSMsg would emit
    - Published as unique_ptr, the intra-process subscriber in Layer 2 takes
      ownership of this exact allocation, no serialization and no copy
   ========================================================================= */
void publish_registered_scan(rclcpp::Publisher<scan_voxel_model::msg::RegisteredScan>::SharedPtr pubRegisteredScan)
{
    const PointCloudXYZI::Ptr &scan_body = model_cloud_dense ? feats_undistort : feats_down_body;
    const uint32_t size = static_cast<uint32_t>(scan_body->points.size());

    auto msg_ptr = std::make_unique<scan_voxel_model::msg::RegisteredScan>();
    msg_ptr->header.stamp = get_ros_time(lidar_end_time);
    msg_ptr->header.frame_id = "camera_init";

    msg_ptr->sensor_origin.x = pos_lid(0);
    msg_ptr->sensor_origin.y = pos_lid(1);
    msg_ptr->sensor_origin.z = pos_lid(2);
    const Eigen::Quaterniond q_lidar(state_point.rot.toRotationMatrix() *
                                     state_point.offset_R_L_I.toRotationMatrix());
    msg_ptr->sensor_orientation.x = q_lidar.x();
    msg_ptr->sensor_orientation.y = q_lidar.y();
    msg_ptr->sensor_orientation.z = q_lidar.z();
    msg_ptr->sensor_orientation.w = q_lidar.w();

    auto &cloud = msg_ptr->cloud;
    cloud.header = msg_ptr->header;
    cloud.height = 1;
    cloud.width = size;
    cloud.is_bigendian = false;
    cloud.is_dense = true;
    const char *field_names[4] = {"x", "y", "z", "intensity"};
    cloud.fields.resize(4);
    for (uint32_t f = 0; f < 4; f++)
    {
        cloud.fields[f].name = field_names[f];
        cloud.fields[f].offset = 4 * f;
        cloud.fields[f].datatype = sensor_msgs::msg::PointField::FLOAT32;
        cloud.fields[f].count = 1;
    }
    cloud.point_step = 16;
    cloud.row_step = cloud.point_step * size;
    cloud.data.resize(cloud.row_step);

    uint8_t *out = cloud.data.data();
    for (uint32_t i = 0; i < size; i++)
    {
        const PointType &pb = scan_body->points[i];
        const V3D p_body(pb.x, pb.y, pb.z);
        const V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);
        const float packed[4] = {static_cast<float>(p_global(0)), static_cast<float>(p_global(1)),
                                 static_cast<float>(p_global(2)), pb.intensity};
        std::memcpy(out + i * 16, packed, sizeof(packed));
    }

    pubRegisteredScan->publish(std::move(msg_ptr));
}

template<typename T>
void set_posestamp(T & out)
{
    out.pose.position.x = state_point.pos(0);
    out.pose.position.y = state_point.pos(1);
    out.pose.position.z = state_point.pos(2);
    out.pose.orientation.x = geoQuat.x;
    out.pose.orientation.y = geoQuat.y;
    out.pose.orientation.z = geoQuat.z;
    out.pose.orientation.w = geoQuat.w;
}

void publish_odometry(const rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubOdomAftMapped,
                      std::unique_ptr<tf2_ros::TransformBroadcaster> & tf_br)
{
    odomAftMapped.header.frame_id = "camera_init";
    odomAftMapped.child_frame_id = "body";
    odomAftMapped.header.stamp = get_ros_time(lidar_end_time);
    set_posestamp(odomAftMapped.pose);
    pubOdomAftMapped->publish(odomAftMapped);

    auto P = kf.get_P();
    for (int i = 0; i < 6; i++)
    {
        int k = i < 3 ? i + 3 : i - 3;
        odomAftMapped.pose.covariance[i*6 + 0] = P(k, 3);
        odomAftMapped.pose.covariance[i*6 + 1] = P(k, 4);
        odomAftMapped.pose.covariance[i*6 + 2] = P(k, 5);
        odomAftMapped.pose.covariance[i*6 + 3] = P(k, 0);
        odomAftMapped.pose.covariance[i*6 + 4] = P(k, 1);
        odomAftMapped.pose.covariance[i*6 + 5] = P(k, 2);
    }

    geometry_msgs::msg::TransformStamped trans;
    trans.header.frame_id = "camera_init";
    trans.child_frame_id = "body";
    trans.header.stamp = get_ros_time(lidar_end_time);
    trans.transform.translation.x = odomAftMapped.pose.pose.position.x;
    trans.transform.translation.y = odomAftMapped.pose.pose.position.y;
    trans.transform.translation.z = odomAftMapped.pose.pose.position.z;
    trans.transform.rotation.w = odomAftMapped.pose.pose.orientation.w;
    trans.transform.rotation.x = odomAftMapped.pose.pose.orientation.x;
    trans.transform.rotation.y = odomAftMapped.pose.pose.orientation.y;
    trans.transform.rotation.z = odomAftMapped.pose.pose.orientation.z;
    tf_br->sendTransform(trans);
}

void publish_path(rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pubPath)
{
    set_posestamp(msg_body_pose);
    msg_body_pose.header.stamp = get_ros_time(lidar_end_time);
    msg_body_pose.header.frame_id = "camera_init";

    static int jjj = 0;
    jjj++;
    if (jjj % 10 == 0)
    {
        path.poses.push_back(msg_body_pose);
        pubPath->publish(path);
    }
}

void h_share_model(state_ikfom &s, esekfom::dyn_share_datastruct<double> &ekfom_data)
{
    double match_start = omp_get_wtime();
    laserCloudOri->clear();
    corr_normvect->clear();
    total_residual = 0.0;

    #ifdef MP_EN
        omp_set_num_threads(MP_PROC_NUM);
        #pragma omp parallel for
    #endif
    for (int i = 0; i < feats_down_size; i++)
    {
        PointType &point_body  = feats_down_body->points[i];
        PointType &point_world = feats_down_world->points[i];

        V3D p_body(point_body.x, point_body.y, point_body.z);
        V3D p_global(s.rot * (s.offset_R_L_I*p_body + s.offset_T_L_I) + s.pos);
        point_world.x = p_global(0);
        point_world.y = p_global(1);
        point_world.z = p_global(2);
        point_world.intensity = point_body.intensity;

        vector<float> pointSearchSqDis(NUM_MATCH_POINTS);
        auto &points_near = Nearest_Points[i];

        if (ekfom_data.converge)
        {
            ikdtree.Nearest_Search(point_world, NUM_MATCH_POINTS, points_near, pointSearchSqDis);
            point_selected_surf[i] = points_near.size() < NUM_MATCH_POINTS ? false : pointSearchSqDis[NUM_MATCH_POINTS - 1] > 5 ? false : true;
        }

        if (!point_selected_surf[i]) continue;

        VF(4) pabcd;
        point_selected_surf[i] = false;
        if (esti_plane(pabcd, points_near, 0.1f))
        {
            float pd2 = pabcd(0) * point_world.x + pabcd(1) * point_world.y + pabcd(2) * point_world.z + pabcd(3);
            float s = 1 - 0.9 * fabs(pd2) / sqrt(p_body.norm());

            if (s > 0.9)
            {
                point_selected_surf[i] = true;
                normvec->points[i].x = pabcd(0);
                normvec->points[i].y = pabcd(1);
                normvec->points[i].z = pabcd(2);
                normvec->points[i].intensity = pd2;
                res_last[i] = abs(pd2);
            }
        }
    }

    effct_feat_num = 0;

    for (int i = 0; i < feats_down_size; i++)
    {
        if (point_selected_surf[i])
        {
            laserCloudOri->points[effct_feat_num] = feats_down_body->points[i];
            corr_normvect->points[effct_feat_num] = normvec->points[i];
            total_residual += res_last[i];
            effct_feat_num++;
        }
    }

    if (effct_feat_num < 1)
    {
        ekfom_data.valid = false;
        std::cerr << "No Effective Points!" << std::endl;
        return;
    }

    res_mean_last = total_residual / effct_feat_num;
    match_time += omp_get_wtime() - match_start;
    double solve_start_ = omp_get_wtime();

    ekfom_data.h_x = MatrixXd::Zero(effct_feat_num, 12);
    ekfom_data.h.resize(effct_feat_num);

    for (int i = 0; i < effct_feat_num; i++)
    {
        const PointType &laser_p = laserCloudOri->points[i];
        V3D point_this_be(laser_p.x, laser_p.y, laser_p.z);
        M3D point_be_crossmat;
        point_be_crossmat << SKEW_SYM_MATRX(point_this_be);
        V3D point_this = s.offset_R_L_I * point_this_be + s.offset_T_L_I;
        M3D point_crossmat;
        point_crossmat << SKEW_SYM_MATRX(point_this);

        const PointType &norm_p = corr_normvect->points[i];
        V3D norm_vec(norm_p.x, norm_p.y, norm_p.z);

        V3D C(s.rot.conjugate() * norm_vec);
        V3D A(point_crossmat * C);
        if (extrinsic_est_en)
        {
            V3D B(point_be_crossmat * s.offset_R_L_I.conjugate() * C);
            ekfom_data.h_x.block<1, 12>(i,0) << norm_p.x, norm_p.y, norm_p.z, VEC_FROM_ARRAY(A), VEC_FROM_ARRAY(B), VEC_FROM_ARRAY(C);
        }
        else
        {
            ekfom_data.h_x.block<1, 12>(i,0) << norm_p.x, norm_p.y, norm_p.z, VEC_FROM_ARRAY(A), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
        }

        ekfom_data.h(i) = -norm_p.intensity;
    }
    solve_time += omp_get_wtime() - solve_start_;
}

class LioOdometryNode : public rclcpp::Node
{
public:
    explicit LioOdometryNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions())
        : Node("lio_odometry", options),
          total_fusion_time_ms_(0.0),
          min_fusion_time_ms_(std::numeric_limits<double>::max()),
          max_fusion_time_ms_(0.0)
    {
        // Debug outputs, all off by default, the model build needs none of them
        this->declare_parameter<bool>("publish.path_en", false);
        this->declare_parameter<bool>("publish.scan_publish_en", false);
        this->declare_parameter<bool>("publish.dense_publish_en", true);
        this->declare_parameter<bool>("publish.effect_map_en", false);

        // Layer 2 handoff: dense deskewed scan (true) or the downsampled one
        this->declare_parameter<bool>("model_cloud_dense", true);
        // Timing log goes to <output_dir>/<dataset_name>, next to the model
        this->declare_parameter<string>("output_dir", "./models");
        this->declare_parameter<string>("dataset_name", "default");

        this->declare_parameter<int>("max_iteration", 4);
        this->declare_parameter<string>("common.lid_topic", "/livox/lidar");
        this->declare_parameter<string>("common.imu_topic", "/livox/imu");
        this->declare_parameter<bool>("common.time_sync_en", false);
        this->declare_parameter<double>("common.time_offset_lidar_to_imu", 0.0);
        this->declare_parameter<double>("filter_size_corner", 0.5);
        this->declare_parameter<double>("filter_size_surf", 0.5);
        this->declare_parameter<double>("filter_size_map", 0.5);
        this->declare_parameter<double>("cube_side_length", 200.);
        this->declare_parameter<float>("mapping.det_range", 300.);
        this->declare_parameter<double>("mapping.fov_degree", 180.);
        this->declare_parameter<double>("mapping.gyr_cov", 0.1);
        this->declare_parameter<double>("mapping.acc_cov", 0.1);
        this->declare_parameter<double>("mapping.b_gyr_cov", 0.0001);
        this->declare_parameter<double>("mapping.b_acc_cov", 0.0001);
        this->declare_parameter<double>("preprocess.blind", 0.01);
        this->declare_parameter<int>("preprocess.lidar_type", AVIA);
        this->declare_parameter<int>("preprocess.scan_line", 16);
        this->declare_parameter<int>("preprocess.timestamp_unit", US);
        this->declare_parameter<int>("preprocess.scan_rate", 10);
        this->declare_parameter<int>("point_filter_num", 2);
        this->declare_parameter<bool>("mapping.extrinsic_est_en", true);
        this->declare_parameter<vector<double>>("mapping.extrinsic_T", vector<double>());
        this->declare_parameter<vector<double>>("mapping.extrinsic_R", vector<double>());

        // Get parameters
        this->get_parameter_or<bool>("publish.path_en", path_en, false);
        this->get_parameter_or<bool>("publish.scan_publish_en", scan_pub_en, false);
        this->get_parameter_or<bool>("publish.dense_publish_en", dense_pub_en, true);
        this->get_parameter_or<bool>("publish.effect_map_en", effect_pub_en, false);
        this->get_parameter_or<bool>("model_cloud_dense", model_cloud_dense, true);
        output_dir_ = this->get_parameter("output_dir").as_string();
        dataset_name_ = this->get_parameter("dataset_name").as_string();
        this->get_parameter_or<int>("max_iteration", NUM_MAX_ITERATIONS, 4);
        this->get_parameter_or<string>("common.lid_topic", lid_topic, "/livox/lidar");
        this->get_parameter_or<string>("common.imu_topic", imu_topic, "/livox/imu");
        this->get_parameter_or<bool>("common.time_sync_en", time_sync_en, false);
        this->get_parameter_or<double>("common.time_offset_lidar_to_imu", time_diff_lidar_to_imu, 0.0);
        this->get_parameter_or<double>("filter_size_corner", filter_size_corner_min, 0.5);
        this->get_parameter_or<double>("filter_size_surf", filter_size_surf_min, 0.5);
        this->get_parameter_or<double>("filter_size_map", filter_size_map_min, 0.5);
        this->get_parameter_or<double>("cube_side_length", cube_len, 200.f);
        this->get_parameter_or<float>("mapping.det_range", DET_RANGE, 300.f);
        this->get_parameter_or<double>("mapping.fov_degree", fov_deg, 180.f);
        this->get_parameter_or<double>("mapping.gyr_cov", gyr_cov, 0.1);
        this->get_parameter_or<double>("mapping.acc_cov", acc_cov, 0.1);
        this->get_parameter_or<double>("mapping.b_gyr_cov", b_gyr_cov, 0.0001);
        this->get_parameter_or<double>("mapping.b_acc_cov", b_acc_cov, 0.0001);
        this->get_parameter_or<double>("preprocess.blind", p_pre->blind, 0.01);
        this->get_parameter_or<int>("preprocess.lidar_type", p_pre->lidar_type, AVIA);
        this->get_parameter_or<int>("preprocess.scan_line", p_pre->N_SCANS, 16);
        this->get_parameter_or<int>("preprocess.timestamp_unit", p_pre->time_unit, US);
        this->get_parameter_or<int>("preprocess.scan_rate", p_pre->SCAN_RATE, 10);
        this->get_parameter_or<int>("point_filter_num", p_pre->point_filter_num, 2);
        this->get_parameter_or<bool>("mapping.extrinsic_est_en", extrinsic_est_en, true);
        this->get_parameter_or<vector<double>>("mapping.extrinsic_T", extrinT, vector<double>());
        this->get_parameter_or<vector<double>>("mapping.extrinsic_R", extrinR, vector<double>());

        RCLCPP_INFO(this->get_logger(), "LiDAR type: %d", p_pre->lidar_type);

        path.header.stamp = this->get_clock()->now();
        path.header.frame_id = "camera_init";

        FOV_DEG = (fov_deg + 10.0) > 179.9 ? 179.9 : (fov_deg + 10.0);
        HALF_FOV_COS = cos((FOV_DEG) * 0.5 * PI_M / 180.0);

        _featsArray.reset(new PointCloudXYZI());

        memset(point_selected_surf, true, sizeof(point_selected_surf));
        memset(res_last, -1000.0f, sizeof(res_last));
        downSizeFilterSurf.setLeafSize(filter_size_surf_min, filter_size_surf_min, filter_size_surf_min);
        downSizeFilterMap.setLeafSize(filter_size_map_min, filter_size_map_min, filter_size_map_min);

        Lidar_T_wrt_IMU << VEC_FROM_ARRAY(extrinT);
        Lidar_R_wrt_IMU << MAT_FROM_ARRAY(extrinR);
        p_imu->set_extrinsic(Lidar_T_wrt_IMU, Lidar_R_wrt_IMU);
        p_imu->set_gyr_cov(V3D(gyr_cov, gyr_cov, gyr_cov));
        p_imu->set_acc_cov(V3D(acc_cov, acc_cov, acc_cov));
        p_imu->set_gyr_bias_cov(V3D(b_gyr_cov, b_gyr_cov, b_gyr_cov));
        p_imu->set_acc_bias_cov(V3D(b_acc_cov, b_acc_cov, b_acc_cov));

        fill(epsi, epsi + 23, 0.001);
        kf.init_dyn_share(get_f, df_dx, df_dw, h_share_model, NUM_MAX_ITERATIONS, epsi);

        /* =========================================================================
            Add MutuallyExclusive callback group to serialize all callbacks
            (sensor subscriptions + timer). Upstream FAST-LIO2 relies on global
            mutable state not designed for concurrent access; this group enforces
            single-threaded execution while Layer 2 runs on its own callback
            group via the shared executor.
           ========================================================================= */
        l1_cb_group_ = this->create_callback_group(
            rclcpp::CallbackGroupType::MutuallyExclusive);
        rclcpp::SubscriptionOptions sub_opts;
        sub_opts.callback_group = l1_cb_group_;

        // Explicit QoS, reliable for bag playback: a best-effort reader loses
        // a whole scan whenever one UDP fragment of a multi-MB PointCloud2 is
        // dropped (measured on urban2: half the RoboSense scans gone). The
        // deep history keeps samples queued while a long fusion tick holds
        // the callback group
        const rclcpp::QoS lidar_qos = rclcpp::QoS(rclcpp::KeepLast(LIDAR_QUEUE_DEPTH))
                                          .reliable().durability_volatile();
        const rclcpp::QoS imu_qos = rclcpp::QoS(rclcpp::KeepLast(IMU_QUEUE_DEPTH))
                                        .reliable().durability_volatile();

        if (p_pre->lidar_type == AVIA)
        {
            sub_pcl_livox_ = this->create_subscription<livox_ros_driver2::msg::CustomMsg>(
                lid_topic, lidar_qos, livox_pcl_cbk, sub_opts);
        }
        else
        {
            sub_pcl_pc_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
                lid_topic, lidar_qos, standard_pcl_cbk, sub_opts);
        }
        sub_imu_ = this->create_subscription<sensor_msgs::msg::Imu>(
            imu_topic, imu_qos, imu_cbk, sub_opts);

        // Layer 2 handoff, reliable and volatile for intra-process delivery
        pubRegisteredScan_ = this->create_publisher<scan_voxel_model::msg::RegisteredScan>(
            "/model_scan",
            rclcpp::QoS(rclcpp::KeepLast(MODEL_SCAN_QUEUE_DEPTH)).reliable().durability_volatile());

        // ROS2 Publishers
        pubLaserCloudFull_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/livox_processed", 20);
        pubLaserCloudEffect_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_effected", 20);
        pubOdomAftMapped_ = this->create_publisher<nav_msgs::msg::Odometry>("/odometry", 20);
        pubPath_ = this->create_publisher<nav_msgs::msg::Path>("/path", 20);
        tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

        // Timer for main processing loop (same callback group as sensor callbacks
        // so timer_callback and sensor callbacks never run concurrently).
        // WALL clock on purpose: during bag playback the sim clock freezes when
        // the bag ends, a ROS-time timer would then never drain the scans still
        // buffered and the tail of the dataset would be missing from the model
        auto period_ms = std::chrono::milliseconds(static_cast<int64_t>(1000.0 / 50.0));
        timer_ = this->create_wall_timer(period_ms,
                                         std::bind(&LioOdometryNode::timer_callback, this),
                                         l1_cb_group_);

        RCLCPP_INFO(this->get_logger(),
                    "LIO odometry initialized, lidar %s, imu %s -> /model_scan (%s cloud)",
                    lid_topic.c_str(), imu_topic.c_str(), model_cloud_dense ? "dense" : "downsampled");

        // Initialize logging
        initLogging();
    }

    ~LioOdometryNode()
    {
        writeSummary();
        if (fusion_log_file_.is_open())
        {
            fusion_log_file_.close();
        }
        printf("\n[Fusion] Log saved: %s\n", fusion_log_filename_.c_str());
    }

private:
    // Drain every synced scan, playback can deliver several scans between two
    // ticks and one scan per tick would fall further behind the bag each time
    void timer_callback()
    {
        while (sync_packages(Measures))
        {
            process_scan();
        }
    }

    void process_scan()
    {
        if (flg_first_scan)
        {
            first_lidar_time = Measures.lidar_beg_time;
            p_imu->first_lidar_time = first_lidar_time;
            flg_first_scan = false;
            return;
        }

        // Start timing for fusion process
        auto fusion_start = std::chrono::high_resolution_clock::now();

        match_time = 0;
        kdtree_search_time = 0.0;
        solve_time = 0;
        solve_const_H_time = 0;

        // IMU processing and motion undistortion
        auto imu_start = std::chrono::high_resolution_clock::now();
        p_imu->Process(Measures, kf, feats_undistort);
        state_point = kf.get_x();
        pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;
        auto imu_end = std::chrono::high_resolution_clock::now();
        double imu_time = std::chrono::duration<double, std::milli>(imu_end - imu_start).count();

        if (feats_undistort->empty() || (feats_undistort == NULL))
        {
            RCLCPP_WARN(this->get_logger(), "No point, skip this scan!");
            return;
        }

        flg_EKF_inited = (Measures.lidar_beg_time - first_lidar_time) < INIT_TIME ? false : true;

        // Segment local map in FOV
        lasermap_fov_segment();

        // Downsample feature points
        auto ds_start = std::chrono::high_resolution_clock::now();
        downSizeFilterSurf.setInputCloud(feats_undistort);
        downSizeFilterSurf.filter(*feats_down_body);
        feats_down_size = feats_down_body->points.size();
        auto ds_end = std::chrono::high_resolution_clock::now();
        double downsample_time = std::chrono::duration<double, std::milli>(ds_end - ds_start).count();

        // Initialize ikd-tree if needed
        if(ikdtree.Root_Node == nullptr)
        {
            RCLCPP_INFO(this->get_logger(), "Initializing ikd-tree...");
            if(feats_down_size > 5)
            {
                ikdtree.set_downsample_param(filter_size_map_min);
                feats_down_world->resize(feats_down_size);
                for(int i = 0; i < feats_down_size; i++)
                {
                    pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));
                }
                ikdtree.Build(feats_down_world->points);

                // The scan that seeds the ikd-Tree is placed by the initial
                // pose and belongs in the model like every later scan
                publish_registered_scan(pubRegisteredScan_);
            }
            return;
        }

        kdtree_size_st = ikdtree.size();

        if (feats_down_size < 5)
        {
            RCLCPP_WARN(this->get_logger(), "Too few points, skip this scan!");
            return;
        }

        normvec->resize(feats_down_size);
        feats_down_world->resize(feats_down_size);

        pointSearchInd_surf.resize(feats_down_size);
        Nearest_Points.resize(feats_down_size);

        // Iterated state estimation (IESKF update)
        auto ekf_start = std::chrono::high_resolution_clock::now();
        double solve_H_time = 0;
        kf.update_iterated_dyn_share_modified(LASER_POINT_COV, solve_H_time);
        state_point = kf.get_x();
        euler_cur = SO3ToEuler(state_point.rot);
        pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;
        geoQuat.x = state_point.rot.coeffs()[0];
        geoQuat.y = state_point.rot.coeffs()[1];
        geoQuat.z = state_point.rot.coeffs()[2];
        geoQuat.w = state_point.rot.coeffs()[3];
        auto ekf_end = std::chrono::high_resolution_clock::now();
        double ekf_time = std::chrono::duration<double, std::milli>(ekf_end - ekf_start).count();

        // Publish odometry
        publish_odometry(pubOdomAftMapped_, tf_broadcaster_);

        // Update ikd-tree with new points (local feedback mechanism)
        auto map_start = std::chrono::high_resolution_clock::now();
        map_incremental();
        auto map_end = std::chrono::high_resolution_clock::now();
        double map_time = std::chrono::duration<double, std::milli>(map_end - map_start).count();

        // End timing for fusion process
        auto fusion_end = std::chrono::high_resolution_clock::now();
        double fusion_total = std::chrono::duration<double, std::milli>(fusion_end - fusion_start).count();

        // Increment frame counter
        frame_num++;

        // Update statistics
        total_fusion_time_ms_ += fusion_total;
        if (fusion_total < min_fusion_time_ms_) min_fusion_time_ms_ = fusion_total;
        if (fusion_total > max_fusion_time_ms_) max_fusion_time_ms_ = fusion_total;
        double mean_time = total_fusion_time_ms_ / frame_num;

        // Get timestamp for logging
        double msg_timestamp = Measures.lidar_beg_time;

        // Log to file
        if (fusion_log_file_.is_open())
        {
            fusion_log_file_ << frame_num << ","
                             << feats_down_size << ","
                             << kdtree_size_st << ","
                             << fusion_total << ","
                             << imu_time << ","
                             << downsample_time << ","
                             << ekf_time << ","
                             << map_time << ","
                             << mean_time << ","
                             << std::fixed << std::setprecision(6) << msg_timestamp << "\n";

            if (frame_num % 100 == 0) fusion_log_file_.flush();
        }

        // Thread-safe logging through rclcpp; throttled to keep the
        // fusion hot path lean while still surfacing per-second stats.
        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
            "[Fusion] Frame %d: %.2f ms (IMU: %.2f, DS: %.2f, EKF: %.2f, Map: %.2f) | pts: %d | Mean: %.2f ms",
            frame_num, fusion_total, imu_time, downsample_time, ekf_time, map_time,
            feats_down_size, mean_time);

        // Layer 2 handoff, every processed scan goes into the model
        publish_registered_scan(pubRegisteredScan_);

        // Debug outputs
        if (path_en) publish_path(pubPath_);
        if (scan_pub_en) publish_frame_world(pubLaserCloudFull_);
        if (effect_pub_en) publish_effect_world(pubLaserCloudEffect_);
    }

    void initLogging()
    {
        // Timing log sits next to the model it produced
        const std::filesystem::path log_path = std::filesystem::path(output_dir_) / dataset_name_;

        // Create directory recursively
        std::error_code ec;
        std::filesystem::create_directories(log_path, ec);

        auto now = std::chrono::system_clock::now();
        auto time_t = std::chrono::system_clock::to_time_t(now);
        std::tm tm_buf{};
        localtime_r(&time_t, &tm_buf);

        std::ostringstream oss;
        oss << log_path.string() << "/fusion_"
            << std::put_time(&tm_buf, "%Y%m%d_%H%M%S") << ".log";
        fusion_log_filename_ = oss.str();

        fusion_log_file_.open(fusion_log_filename_, std::ios::out);

        if (fusion_log_file_.is_open())
        {
            RCLCPP_INFO(this->get_logger(), "Fusion log: %s", fusion_log_filename_.c_str());

            fusion_log_file_ << "# Fusion Engine (Layer 1) Timing Log\n";
            fusion_log_file_ << "# Time: " << std::put_time(&tm_buf, "%Y-%m-%d %H:%M:%S") << "\n";
            fusion_log_file_ << "#\n";
            fusion_log_file_ << "frame,pts,kdtree,t_total_ms,t_imu_ms,t_ds_ms,t_ekf_ms,t_map_ms,t_mean_ms,lidar_timestamp\n";
            fusion_log_file_ << std::fixed << std::setprecision(3);
            fusion_log_file_.flush();
        }
        else
        {
            RCLCPP_ERROR(this->get_logger(), "Failed to open fusion log: %s", fusion_log_filename_.c_str());
        }
    }

    void writeSummary()
    {
        if (!fusion_log_file_.is_open() || frame_num == 0) return;

        double mean_time = total_fusion_time_ms_ / frame_num;

        fusion_log_file_ << "\n# ========== SUMMARY ==========\n";
        fusion_log_file_ << "# Total Frames:      " << frame_num << "\n";
        fusion_log_file_ << "# Total Time:        " << total_fusion_time_ms_ << " ms\n";
        fusion_log_file_ << "# Mean Process Time: " << mean_time << " ms\n";
        fusion_log_file_ << "# Min Process Time:  " << min_fusion_time_ms_ << " ms\n";
        fusion_log_file_ << "# Max Process Time:  " << max_fusion_time_ms_ << " ms\n";
        fusion_log_file_ << "# ==============================\n";
        fusion_log_file_.flush();

        printf("\n============ FUSION SUMMARY ============\n");
        printf("Total Frames:      %d\n", frame_num);
        printf("Mean Process Time: %.3f ms\n", mean_time);
        printf("Min: %.3f ms | Max: %.3f ms\n", min_fusion_time_ms_, max_fusion_time_ms_);
        printf("========================================\n");
    }

    // Subscription and handoff history depths (KeepLast)
    static constexpr size_t LIDAR_QUEUE_DEPTH = 200;
    static constexpr size_t IMU_QUEUE_DEPTH = 4000;
    static constexpr size_t MODEL_SCAN_QUEUE_DEPTH = 200;

    // Publishers
    rclcpp::Publisher<scan_voxel_model::msg::RegisteredScan>::SharedPtr pubRegisteredScan_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudFull_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudEffect_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubOdomAftMapped_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pubPath_;

    // Subscribers
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_imu_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_pcl_pc_;
    rclcpp::Subscription<livox_ros_driver2::msg::CustomMsg>::SharedPtr sub_pcl_livox_;

    // TF and Timer
    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
    rclcpp::TimerBase::SharedPtr timer_;

    /* =========================================================================
        Add callback group binding all fusion callbacks to a single worker
       ========================================================================= */
    rclcpp::CallbackGroup::SharedPtr l1_cb_group_;

    // Internal variables
    int frame_num = 0;
    double epsi[23] = {0.001};

    // Logging
    std::string output_dir_;
    std::string dataset_name_;
    std::ofstream fusion_log_file_;
    std::string fusion_log_filename_;
    double total_fusion_time_ms_;
    double min_fusion_time_ms_;
    double max_fusion_time_ms_;
};

std::shared_ptr<rclcpp::Node> get_laser_mapping_node(const rclcpp::NodeOptions& options)
{
    return std::make_shared<LioOdometryNode>(options);
}
