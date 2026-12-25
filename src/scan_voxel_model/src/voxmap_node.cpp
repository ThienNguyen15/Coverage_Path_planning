/* =========================================================================
    voxmap_node.cpp, Layer 2 ROS 2 node wrapping VoxelHashMap

    1. VoxMapManager
       - Subscribes /model_scan from Layer 1 (intra-process, zero-copy):
         deskewed world-frame cloud plus the lidar pose at scan end
       - Raycasts every scan into the VoxelHashMap from the scan-end origin
       - Records the lidar trajectory for the TUM export
       - Wall-clock idle timer: once a scan was seen and none arrives for
         idle_timeout_sec, the bag is over, export the model then shut down
       - Export also runs from the destructor, so Ctrl+C saves the model
       - Publishes /livox_map changed voxels for RViz when enabled

    2. Factory
       - get_voxmap_node returns the Node for the composed executable
   ========================================================================= */

#include "scan_voxel_model/voxel_map.hpp"

#include <ctime>
#include <cmath>
#include <limits>
#include <algorithm>
#include <mutex>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <Eigen/Core>
#include <sys/stat.h>
#include <pcl/io/ply_io.h>
#include <pcl/io/pcd_io.h>
#include <rclcpp/rclcpp.hpp>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/register_point_struct.h>

#include "scan_voxel_model/msg/registered_scan.hpp"

using std::placeholders::_1;

/* =========================================================================
    PointVoxelModel, exported voxel: centre, colour, log-odds, hit count
    - rgb is the PCL packed colour, the PLY writer turns it into
      red green blue uchar properties, the PCD keeps the packed field
   ========================================================================= */
struct EIGEN_ALIGN16 PointVoxelModel {
  PCL_ADD_POINT4D;
  PCL_ADD_RGB;
  float log_odds;
  std::uint32_t hit_count;
  PCL_MAKE_ALIGNED_OPERATOR_NEW
};
POINT_CLOUD_REGISTER_POINT_STRUCT(PointVoxelModel,
    (float, x, x)
    (float, y, y)
    (float, z, z)
    (float, rgb, rgb)
    (float, log_odds, log_odds)
    (std::uint32_t, hit_count, hit_count)
)

/* =========================================================================
    axisRainbow, colour of the RViz AxisColor transformer (rainbow on)
    - value = 1 - (z - z_min) / (z_max - z_min): z_min red, then yellow,
      green, cyan, blue, z_max magenta, same as the CloudMap display
   ========================================================================= */
static void axisRainbow(float value, std::uint8_t &r, std::uint8_t &g, std::uint8_t &b) {
  value = std::min(std::max(value, 0.0f), 1.0f);
  const float h = value * 5.0f + 1.0f;
  const int i = static_cast<int>(std::floor(h));
  float f = h - static_cast<float>(i);
  if (!(i & 1))
    f = 1.0f - f;
  const float n = 1.0f - f;
  float c[3];
  if (i <= 1) {
    c[0] = n; c[1] = 0.0f; c[2] = 1.0f;
  } else if (i == 2) {
    c[0] = 0.0f; c[1] = n; c[2] = 1.0f;
  } else if (i == 3) {
    c[0] = 0.0f; c[1] = 1.0f; c[2] = n;
  } else if (i == 4) {
    c[0] = n; c[1] = 1.0f; c[2] = 0.0f;
  } else {
    c[0] = 1.0f; c[1] = n; c[2] = 0.0f;
  }
  r = static_cast<std::uint8_t>(c[0] * 255.0f + 0.5f);
  g = static_cast<std::uint8_t>(c[1] * 255.0f + 0.5f);
  b = static_cast<std::uint8_t>(c[2] * 255.0f + 0.5f);
}

/* =========================================================================
    TrajectorySample, lidar pose at scan end from Layer 1
   ========================================================================= */
struct TrajectorySample {
  double stamp;
  double tx, ty, tz;
  double qx, qy, qz, qw;
};

/* =========================================================================
    VoxMapManager, Layer 2 node

    - Layer 2 publishes /livox_map for RViz when publish_local_map is true
    - Subscribes Layer 1 scans already in the Layer 1 world frame
   ========================================================================= */
class VoxMapManager : public rclcpp::Node {
public:
  VoxMapManager(const rclcpp::NodeOptions &options = rclcpp::NodeOptions())
      : Node("voxel_model", options), total_process_time_ms_(0.0),
        total_update_time_ms_(0.0), total_publish_time_ms_(0.0),
        frame_count_(0), min_time_ms_(std::numeric_limits<double>::max()),
        max_time_ms_(0.0) {
    // Declare and read parameters, defaults live in common.hpp
    this->declare_parameter<bool>("publish_local_map", false);
    this->declare_parameter<int>("log_interval", 1);
    this->declare_parameter<std::string>("output_dir", "./models");
    this->declare_parameter<std::string>("dataset_name", "default");

    VoxelMapConfig cfg;
    cfg.resolution = this->declare_parameter<double>("voxel_resolution", VOXEL_RES);
    cfg.max_voxels = static_cast<size_t>(
        this->declare_parameter<int64_t>("max_voxels", MAX_VOXELS));
    cfg.prob_hit = static_cast<float>(this->declare_parameter<double>("prob_hit", PROB_HIT));
    cfg.prob_miss = static_cast<float>(this->declare_parameter<double>("prob_miss", PROB_MISS));
    cfg.clamp_min = static_cast<float>(this->declare_parameter<double>("clamp_min", CLAMP_MIN));
    cfg.clamp_max = static_cast<float>(this->declare_parameter<double>("clamp_max", CLAMP_MAX));
    cfg.occ_thresh = static_cast<float>(this->declare_parameter<double>("occ_thresh", OCC_THRESH));
    cfg.enable_ray_clearing = this->declare_parameter<bool>("enable_ray_clearing", ENABLE_RAY_CLEARING);
    export_min_log_odds_ = static_cast<float>(
        this->declare_parameter<double>("export_min_log_odds", EXPORT_MIN_LOG_ODDS));
    idle_timeout_sec_ = this->declare_parameter<double>("idle_timeout_sec", IDLE_TIMEOUT_SEC);

    publish_local_map_ = this->get_parameter("publish_local_map").as_bool();
    log_interval_ = this->get_parameter("log_interval").as_int();
    output_dir_ = this->get_parameter("output_dir").as_string();
    dataset_name_ = this->get_parameter("dataset_name").as_string();
    log_path_ = output_dir_ + "/" + dataset_name_;

    // Pool and hash table are allocated and reserved here, once
    voxel_map_ = std::make_unique<VoxelHashMap>(cfg);
    input_points_.reserve(INPUT_POINTS_RESERVE);
    trajectory_.reserve(TRAJECTORY_RESERVE);
    start_wall_ = std::chrono::steady_clock::now();
    last_scan_wall_ = start_wall_;

    RCLCPP_INFO(this->get_logger(),
        "Voxel model: res %.3f m, capacity %zu voxels, ray clearing %s, full-length rays, "
        "export log-odds >= %.2f",
        cfg.resolution, cfg.max_voxels, cfg.enable_ray_clearing ? "on" : "off",
        export_min_log_odds_);
    RCLCPP_INFO(this->get_logger(), "Log Interval: every %d frames", log_interval_);
    RCLCPP_INFO(this->get_logger(), "Idle timeout: %.1f seconds (wall clock)", idle_timeout_sec_);

    initLogging();

    // Scan callback and idle timer share one MutuallyExclusive group, so the
    // idle export can never run while a scan is being integrated
    compute_cb_group_ = this->create_callback_group(
        rclcpp::CallbackGroupType::MutuallyExclusive);
    rclcpp::SubscriptionOptions compute_opts;
    compute_opts.callback_group = compute_cb_group_;

    // === Subscribers ===
    // Explicit QoS. Intra-process delivery needs volatile durability, the
    // KeepLast depth is how many scans may queue while one is raycast
    sub_cloud_ = this->create_subscription<scan_voxel_model::msg::RegisteredScan>(
        "/model_scan",
        rclcpp::QoS(rclcpp::KeepLast(MODEL_SCAN_QUEUE_DEPTH)).reliable().durability_volatile(),
        std::bind(&VoxMapManager::cloudCallback, this, _1),
        compute_opts);

    // === Publishers ===
    pub_map_ =
        this->create_publisher<sensor_msgs::msg::PointCloud2>("/livox_map", 20);

    // === Timers ===
    // Wall timer on purpose: ros2 bag play --clock stops /clock with the last
    // message, sim time freezes and a ROS-time timer would never fire again
    idle_timer_ = this->create_wall_timer(
        std::chrono::seconds(1),
        std::bind(&VoxMapManager::idleCallback, this),
        compute_cb_group_);

    RCLCPP_INFO(this->get_logger(),
                "Voxel Map Manager (Layer 2) initialized. Output: %s", log_path_.c_str());
  }

  ~VoxMapManager() {
    writeSummary();
    exportModel("shutdown");
    if (log_file_.is_open()) {
      log_file_.close();
    }
    printf("\n[VoxMap] Log saved: %s\n", log_filename_.c_str());
  }

private:
  // Scans queued from Layer 1 while one is raycast
  static constexpr size_t MODEL_SCAN_QUEUE_DEPTH = 250;
  // Largest scan kept without reallocation (OS1-128 at 2048 columns = 262k)
  static constexpr size_t INPUT_POINTS_RESERVE = 400000;
  // Scan-end poses kept without reallocation, ~2.8 h of a 10 Hz lidar
  static constexpr size_t TRAJECTORY_RESERVE = 100000;

  // === Core Map ===
  std::unique_ptr<VoxelHashMap> voxel_map_;
  float export_min_log_odds_ = EXPORT_MIN_LOG_ODDS;
  double idle_timeout_sec_ = IDLE_TIMEOUT_SEC;

  // === ROS 2 Interfaces ===
  rclcpp::Subscription<scan_voxel_model::msg::RegisteredScan>::SharedPtr sub_cloud_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_map_;
  rclcpp::TimerBase::SharedPtr idle_timer_;
  rclcpp::CallbackGroup::SharedPtr compute_cb_group_;

  // Reusable scratch buffer for VoxelHashMap::getChangedPoints, retaining
  // capacity across frames avoids allocating a fresh vector every publish
  std::vector<PointLivox> changed_buf_;

  // === Parameters ===
  bool publish_local_map_;
  int log_interval_;
  std::string output_dir_;
  std::string dataset_name_;
  std::string log_path_;

  // === Activity Tracking ===
  bool received_scan_ = false;
  bool pool_full_warned_ = false;
  std::string last_frame_id_ = "camera_init";
  std::chrono::steady_clock::time_point start_wall_;
  std::chrono::steady_clock::time_point last_scan_wall_;
  std::mutex export_mutex_;
  bool export_done_ = false;

  // === Logging ===
  std::ofstream log_file_;
  std::string log_filename_;
  double total_process_time_ms_;
  double total_update_time_ms_;
  double total_publish_time_ms_;
  unsigned long frame_count_;
  double min_time_ms_;
  double max_time_ms_;

  // === PointCloud2 Field Cache ===
  // Cached on first message, reused every frame for fast extraction
  uint32_t cached_point_step_ = 0;
  uint32_t off_x_ = 0, off_y_ = 4, off_z_ = 8, off_intensity_ = 0;

  // === Persistent Buffers ===
  // clear() resets size to zero but retains backing memory, no heap alloc
  std::vector<PointLivox> input_points_;
  std::vector<TrajectorySample> trajectory_;

  /* =====================================================================
      exportModel, write the voxel model once

      - voxel_model.ply, voxel_model.pcd: centre x y z, colour by height
        (RViz AxisColor rainbow), log_odds, hit_count
        of every voxel with log_odds >= export_min_log_odds
      - voxel_model.yaml: resolution, grid origin, counts, run time
      - trajectory_tum.txt: lidar pose at every scan end
      - Called by the idle timer (then rclcpp::shutdown) and again by the
        destructor for the Ctrl+C path, only the first call writes
     ===================================================================== */
  bool exportModel(const char *reason) {
    std::lock_guard<std::mutex> lock(export_mutex_);
    if (export_done_)
      return false;
    export_done_ = true;

    if (!received_scan_) {
      printf("\n[VoxMap] No scan received, nothing to export (%s)\n", reason);
      fflush(stdout);
      return false;
    }

    try {
      printf("\n[VoxMap] Exporting voxel model (%s)...\n", reason);
      const auto voxels = voxel_map_->getModelVoxels(export_min_log_odds_);

      pcl::PointCloud<PointVoxelModel> pcl_cloud;
      pcl_cloud.reserve(voxels.size());
      for (const Voxel *v : voxels) {
        const Eigen::Vector3d c = voxel_map_->gridToWorld(v->index);
        PointVoxelModel pt;
        pt.x = static_cast<float>(c.x());
        pt.y = static_cast<float>(c.y());
        pt.z = static_cast<float>(c.z());
        pt.log_odds = v->log_odds;
        pt.hit_count = v->hit_count;
        pcl_cloud.push_back(pt);
      }

      // Colour by height like the RViz AxisColor display (axis Z, bounds
      // from the exported voxels)
      float z_min = std::numeric_limits<float>::max();
      float z_max = std::numeric_limits<float>::lowest();
      for (const PointVoxelModel &pt : pcl_cloud.points) {
        z_min = std::min(z_min, pt.z);
        z_max = std::max(z_max, pt.z);
      }
      const float z_range = std::max(z_max - z_min, 1e-3f);
      for (PointVoxelModel &pt : pcl_cloud.points) {
        axisRainbow(1.0f - (pt.z - z_min) / z_range, pt.r, pt.g, pt.b);
        pt.a = 255;
      }
      pcl_cloud.width = pcl_cloud.points.size();
      pcl_cloud.height = 1;
      pcl_cloud.is_dense = true;

      // Ensure log directory exists before writing
      mkdirRecursive(log_path_);

      if (pcl_cloud.empty()) {
        printf("[VoxMap] No voxel reaches log_odds >= %.2f, model files skipped\n",
               export_min_log_odds_);
      } else {
        // Save PCD first (smaller, faster) so at least one format survives if the
        // shutdown signal is re-raised and kills the process mid-PLY
        const std::string pcd_path = log_path_ + "/voxel_model.pcd";
        pcl::io::savePCDFileBinary(pcd_path, pcl_cloud);

        const std::string ply_path = log_path_ + "/voxel_model.ply";
        pcl::io::savePLYFileBinary(ply_path, pcl_cloud);
      }

      const double run_time_sec = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - start_wall_).count();
      writeMetadata(pcl_cloud.size(), run_time_sec);
      writeTrajectory();

      printf("[VoxMap] SUCCESS! %zu of %zu voxels (log_odds >= %.2f), "
             "%zu poses, %lu points dropped (pool full) to:\n -> %s\n",
             pcl_cloud.size(), voxel_map_->size(), export_min_log_odds_,
             trajectory_.size(),
             static_cast<unsigned long>(voxel_map_->pointsDroppedPoolFull()),
             log_path_.c_str());
    } catch (const std::exception &e) {
      fprintf(stderr, "[VoxMap] Failed to export the voxel model: %s\n", e.what());
      return false;
    }
    fflush(stdout);
    return true;
  }

  void writeMetadata(size_t voxels_exported, double run_time_sec) {
    std::ofstream out(log_path_ + "/voxel_model.yaml", std::ios::out | std::ios::trunc);
    out << std::setprecision(10);
    out << "dataset_name: \"" << dataset_name_ << "\"\n"
        << "resolution: " << voxel_map_->getResolution() << "\n"
        << "grid_origin: [0.0, 0.0, 0.0]\n"
        << "voxels_exported: " << voxels_exported << "\n"
        << "voxels_total: " << voxel_map_->size() << "\n"
        << "export_min_log_odds: " << export_min_log_odds_ << "\n"
        << "run_time_sec: " << run_time_sec << "\n"
        << "points_dropped_pool_full: " << voxel_map_->pointsDroppedPoolFull() << "\n";
  }

  void writeTrajectory() {
    std::ofstream out(log_path_ + "/trajectory_tum.txt", std::ios::out | std::ios::trunc);
    out << std::fixed;
    for (const TrajectorySample &t : trajectory_) {
      out << std::setprecision(9) << t.stamp << " "
          << std::setprecision(6) << t.tx << " " << t.ty << " " << t.tz << " "
          << std::setprecision(9) << t.qx << " " << t.qy << " " << t.qz << " " << t.qw << "\n";
    }
  }

  /* Helper: create directory tree recursively (like mkdir -p) */
  static void mkdirRecursive(const std::string &path) {
    std::string acc;
    for (size_t i = 0; i < path.size(); ++i) {
      acc += path[i];
      if (path[i] == '/' || i == path.size() - 1) {
        mkdir(acc.c_str(), 0755);
      }
    }
  }

  /* =====================================================================
      initLogging, open CSV timing log file in log_path_
     ===================================================================== */
  void initLogging() {
    mkdirRecursive(log_path_);

    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
    localtime_r(&time_t, &tm_buf);

    std::ostringstream oss;
    oss << log_path_ << "/voxmap_" << std::put_time(&tm_buf, "%Y%m%d_%H%M%S")
        << ".log";
    log_filename_ = oss.str();

    log_file_.open(log_filename_, std::ios::out);

    if (log_file_.is_open()) {
      RCLCPP_INFO(this->get_logger(), "Log file: %s", log_filename_.c_str());
      log_file_ << "# VoxMap Layer 2 Timing Log\n";
      log_file_ << "# Time: " << std::put_time(&tm_buf, "%Y-%m-%d %H:%M:%S") << "\n";
      log_file_ << "#\n";
      // Real CSV header row (not a comment) so parsers using csv.DictReader
      // can pick up column names directly, matches the order of the data
      // writes in cloudCallback
      log_file_ << "frame,input_pts,processed_pts,voxels,occupied,"
                << "update_ms,publish_ms,total_ms,"
                << "new_voxels,updated_voxels,pub_pts,timestamp\n";
      log_file_ << std::fixed << std::setprecision(3);
      log_file_.flush();
    }
  }

  /* =====================================================================
      writeSummary, append aggregate timing stats to log file on shutdown
     ===================================================================== */
  void writeSummary() {
    if (!log_file_.is_open() || frame_count_ == 0)
      return;

    double mean_total = total_process_time_ms_ / frame_count_;
    double mean_update = total_update_time_ms_ / frame_count_;
    double mean_publish = total_publish_time_ms_ / frame_count_;
    const unsigned long dropped =
        static_cast<unsigned long>(voxel_map_->pointsDroppedPoolFull());

    log_file_ << "\n# ========== SUMMARY ==========\n";
    log_file_ << "# Total Frames:          " << frame_count_ << "\n";
    log_file_ << "# Points Dropped (pool): " << dropped << "\n";
    log_file_ << "# Mean Update Time:      " << mean_update << " ms\n";
    log_file_ << "# Mean Publish Time:     " << mean_publish << " ms\n";
    log_file_ << "# Mean Total Time:       " << mean_total << " ms\n";
    log_file_ << "# Min Total Time:        " << min_time_ms_ << " ms\n";
    log_file_ << "# Max Total Time:        " << max_time_ms_ << " ms\n";
    log_file_ << "# ==============================\n";
    log_file_.flush();

    printf("\n============ VOXMAP SUMMARY ============\n");
    printf("Total Frames:      %lu\n", frame_count_);
    printf("Points Dropped:    %lu (pool full)\n", dropped);
    printf("Mean Update Time:  %.3f ms\n", mean_update);
    printf("Mean Publish Time: %.3f ms\n", mean_publish);
    printf("Mean Total Time:   %.3f ms\n", mean_total);
    printf("Min: %.3f ms | Max: %.3f ms\n", min_time_ms_, max_time_ms_);
    printf("========================================\n");
  }

  /* =====================================================================
      idleCallback, export and exit once the dataset has ended

      - Wall clock, ros2 bag play --clock freezes sim time when the bag
        ends, so ROS time cannot tell that no more scans are coming
     ===================================================================== */
  void idleCallback() {
    if (!received_scan_ || export_done_)
      return;

    const double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - last_scan_wall_).count();
    if (elapsed < idle_timeout_sec_)
      return;

    printf("[VoxMap] IDLE: no scan for %.1fs, exporting model\n", elapsed);
    fflush(stdout);
    exportModel("idle_timeout");

    // Files are on disk, now stop the executor, main() then exits
    rclcpp::shutdown();
  }

  /* =====================================================================
      cloudCallback, main raycasting pipeline

      - Extract world-frame points from the Layer 1 scan into persistent buffer
      - Run VoxelHashMap update with raycasting from the scan-end lidar origin
      - Publish changed voxels for RViz when enabled
      - Log per-frame timing stats
     ===================================================================== */
  void cloudCallback(scan_voxel_model::msg::RegisteredScan::UniquePtr msg) {
    // Model already written, a late scan would not be saved
    if (export_done_)
      return;

    const sensor_msgs::msg::PointCloud2 &cloud = msg->cloud;
    double msg_timestamp = rclcpp::Time(msg->header.stamp).seconds();

    last_scan_wall_ = std::chrono::steady_clock::now();
    last_frame_id_ = msg->header.frame_id;

    if (!received_scan_) {
      printf("[VoxMap] Data received. Starting...\n");

      printf("[VoxMap] Fields: ");
      for (const auto &f : cloud.fields) {
        printf("%s(off=%d,type=%d) ", f.name.c_str(), f.offset, f.datatype);
      }
      printf("\n");

      // Cache field offsets, never change between frames from same publisher
      cached_point_step_ = cloud.point_step;
      off_x_ = 0;
      off_y_ = 4;
      off_z_ = 8;
      off_intensity_ = 0;
      for (const auto &f : cloud.fields) {
        if (f.name == "x")
          off_x_ = f.offset;
        else if (f.name == "y")
          off_y_ = f.offset;
        else if (f.name == "z")
          off_z_ = f.offset;
        else if (f.name == "intensity")
          off_intensity_ = f.offset;
      }

      received_scan_ = true;
      if (log_file_.is_open())
        log_file_ << "# Session started\n";
    }

    // Lidar pose at scan end from Layer 1: raycast origin + trajectory sample
    const Eigen::Vector3d sensor_world(
        msg->sensor_origin.x, msg->sensor_origin.y, msg->sensor_origin.z);
    trajectory_.push_back(TrajectorySample{
        msg_timestamp, msg->sensor_origin.x, msg->sensor_origin.y, msg->sensor_origin.z,
        msg->sensor_orientation.x, msg->sensor_orientation.y,
        msg->sensor_orientation.z, msg->sensor_orientation.w});

    size_t num_points = cloud.width * cloud.height;
    if (num_points == 0) {
      return;
    }

    // Extract points with raw pointer stride, prefetcher-friendly
    // Persistent input_points_ retains capacity across frames
    const uint8_t *data_ptr = cloud.data.data();
    const uint32_t step = cached_point_step_;

    input_points_.clear();

    for (size_t i = 0; i < num_points; ++i) {
      const uint8_t *p = data_ptr + i * step;
      float x = *reinterpret_cast<const float *>(p + off_x_);
      float y = *reinterpret_cast<const float *>(p + off_y_);
      float z = *reinterpret_cast<const float *>(p + off_z_);
      float intensity = *reinterpret_cast<const float *>(p + off_intensity_);

      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
        continue;

      PointLivox pt;
      pt.x = static_cast<double>(x);
      pt.y = static_cast<double>(y);
      pt.z = static_cast<double>(z);
      pt.intensity = intensity;
      input_points_.push_back(pt);
    }

    if (input_points_.empty()) {
      return;
    }

    // Update voxel map with raycasting from sensor world position
    auto t0 = std::chrono::high_resolution_clock::now();
    voxel_map_->update(input_points_, sensor_world);

    auto t1 = std::chrono::high_resolution_clock::now();

    if (!pool_full_warned_ && voxel_map_->pointsDroppedPoolFull() > 0) {
      pool_full_warned_ = true;
      RCLCPP_WARN(this->get_logger(),
          "[VoxMap] Voxel pool full (%zu voxels): new voxels are refused from now on, "
          "dropped points are counted and reported at export",
          voxel_map_->config().max_voxels);
    }

    // Publish changed voxels, RViz accumulates with Decay Time set
    size_t pub_pts = 0;
    frame_count_++;

    if (publish_local_map_) {
      voxel_map_->getChangedPoints(changed_buf_);
      if (!changed_buf_.empty()) {
        pcl::PointCloud<pcl::PointXYZI> pcl_out;
        pcl_out.reserve(changed_buf_.size());

        for (const auto &p : changed_buf_) {
          pcl::PointXYZI pt;
          pt.x = p.x;
          pt.y = p.y;
          pt.z = p.z;
          pt.intensity = p.intensity;
          pcl_out.push_back(pt);
        }

        sensor_msgs::msg::PointCloud2 ros_msg;
        pcl::toROSMsg(pcl_out, ros_msg);
        ros_msg.header.stamp = msg->header.stamp;
        ros_msg.header.frame_id = last_frame_id_;
        pub_map_->publish(ros_msg);

        pub_pts = changed_buf_.size();
      }
    }

    auto t2 = std::chrono::high_resolution_clock::now();

    // === Timing and Logging ===
    std::chrono::duration<double, std::milli> update_elapsed = t1 - t0;
    std::chrono::duration<double, std::milli> publish_elapsed = t2 - t1;
    std::chrono::duration<double, std::milli> total_elapsed = t2 - t0;

    double update_ms = update_elapsed.count();
    double publish_ms = publish_elapsed.count();
    double total_ms = total_elapsed.count();

    total_process_time_ms_ += total_ms;
    total_update_time_ms_ += update_ms;
    total_publish_time_ms_ += publish_ms;
    if (total_ms < min_time_ms_)
      min_time_ms_ = total_ms;
    if (total_ms > max_time_ms_)
      max_time_ms_ = total_ms;
    double mean_time = total_process_time_ms_ / frame_count_;

    if (log_file_.is_open()) {
      // No space after comma, matches the CSV header written in initLogging
      // and keeps csv.DictReader from treating " input_pts" as a distinct field
      log_file_ << frame_count_ << "," << input_points_.size() << ","
                << voxel_map_->pointsProcessed() << "," << voxel_map_->size()
                << "," << voxel_map_->occupiedCount() << "," << update_ms
                << "," << publish_ms << "," << total_ms << ","
                << voxel_map_->newCount() << "," << voxel_map_->updatedCount()
                << "," << pub_pts << ","
                << std::fixed << std::setprecision(6) << msg_timestamp
                << std::setprecision(3) << "\n";

      if (frame_count_ % 100 == 0)
        log_file_.flush();
    }

    if (log_interval_ <= 1 || frame_count_ % log_interval_ == 0) {
      RCLCPP_INFO(this->get_logger(),
                  "[VoxMap] F%lu: %zu pts | upd %.1fms pub %.1fms = %.1fms | "
                  "%zu vox (%zu new %zu upd) | Mean: %.1fms",
                  frame_count_, input_points_.size(), update_ms, publish_ms,
                  total_ms, voxel_map_->size(), voxel_map_->newCount(),
                  voxel_map_->updatedCount(), mean_time);
    }

    last_scan_wall_ = std::chrono::steady_clock::now();
  }
};

/* =========================================================================
    Factory for composed pipeline
    Returns the Layer 2 Node for the executor
   ========================================================================= */
std::shared_ptr<rclcpp::Node>
get_voxmap_node(const rclcpp::NodeOptions &options) {
  return std::make_shared<VoxMapManager>(options);
}
