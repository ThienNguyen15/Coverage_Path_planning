/* =========================================================================
    coverage_viz_node.cpp, RViz viewer of one plan of pipeline G

    1. Message helpers
       - Cells as coloured clouds, shaded by their normal so the surface
         reads as a solid
       - Markers for paths, frustums, the UAV and its velocity

    2. VizPlan, SharedState
       - The planner and the plan handed from the worker thread to the
         timer, shared pointers swapped under a mutex and read as copies

    3. runPlanner
       - Worker body, prepares the planner, publishes the model, runs one
         seed and sorts the cells by the viewpoint that covers them first
       - Takes the plan the benchmark measures, or the enhanced plan that
         starts from it when asked

    4. CoverageVizNode
       - Draws the planned path from its start to its end, then flies it with
         the speed profile of the flight time in the report, or along the
         trajectory of the enhanced plan
       - Frame ground lies under the model for the grid, frame uav carries
         the drone, frame camera its view cone, and RViz follows frame view
       - Clouds and markers keep their history for a late RViz
       - Display only, timing runs use coverage_bench

    5. main
       - Single node, single executor
   ========================================================================= */
#include "coverage_path_planning/camera.hpp"
#include "coverage_path_planning/config.hpp"
#include "coverage_path_planning/planner.hpp"
#include "coverage_path_planning/evaluator.hpp"
#include "coverage_path_planning/follow_view.hpp"
#include "coverage_path_planning/flight_timeline.hpp"
#include "coverage_path_planning/enhanced_planner.hpp"

#include <cmath>
#include <mutex>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include <cstring>
#include <algorithm>
#include <functional>
#include <Eigen/Dense>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_msgs/msg/color_rgba.hpp>
#include <geometry_msgs/msg/point.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <tf2_ros/static_transform_broadcaster.h>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

namespace {

using sensor_msgs::msg::PointCloud2;
using std_msgs::msg::ColorRGBA;
using visualization_msgs::msg::Marker;
using visualization_msgs::msg::MarkerArray;

namespace viz {
// === Timing ===
constexpr int TICK_MS = 10;                     // period of the frames
constexpr int MARKER_TICKS = 2;                 // ticks between two updates of the flight markers
constexpr int STATUS_TICKS = 20;                // ticks between two updates of the status text
constexpr double MAX_STEP = 0.1;                // longest step in seconds after a stall
constexpr double SETTLE_TIME = 1.5;             // seconds for RViz to draw the model first
constexpr double TILT_TIME = 0.15;              // seconds the tilt lags behind the acceleration
constexpr double FLASH_TIME = 0.5;              // seconds the view cone lights up after a photo
constexpr int WAIT_LOG_MS = 5000;               // throttle of the waiting messages

// === Colours ===
const Eigen::Vector3f MODEL_COLOUR(0.62f, 0.66f, 0.74f);
const Eigen::Vector3f COVERED_COLOUR(0.07f, 0.68f, 0.80f);
const Eigen::Vector3f UNCOVERED_COLOUR(0.95f, 0.20f, 0.22f);
const Eigen::Vector3d LIGHT = Eigen::Vector3d(0.45, -0.55, 0.70).normalized();
constexpr float SHADE_DARK = 0.50f;             // brightness of a cell turned away from the light

// === Shapes ===
constexpr float COVERED_LIFT = 0.04f;           // metre in front of the model cells
constexpr double TOUR_LINE_FAR = 0.16;          // X metre lines in the overview
constexpr double TOUR_LINE_NEAR = 0.06;         // X metre lines next to the UAV
constexpr double FLOWN_FACTOR = 1.6;            // flown path over planned path width
constexpr double STOP_FAR = 0.55;               // X metre dots of the viewpoints in the overview
constexpr double STOP_NEAR = 0.25;
constexpr double FRUSTUM_LINE = 0.015;
constexpr float CONE_NEAR_ALPHA = 0.22f;        // the view cone fades from the lens to the surface
constexpr float CONE_FAR_ALPHA = 0.03f;
constexpr float CONE_FLASH_ALPHA = 0.30f;       // added to both at a photo
constexpr double ARROW_PER_SPEED = 0.6;         // metre of arrow per metre per second
constexpr double ARROW_MIN_SPEED = 0.05;
constexpr double GROUND_GAP = 1.0;              // metre from the lowest point to a floating grid

// === UAV, taken from the simulated X500 V2 ===
const char* const UAV_MESH = "package://coverage_path_planning/meshes/x500_v2.glb";
const Eigen::Vector3d LENS(0.1358, 0.0, -0.0456);
constexpr double ROTOR_ARM = 0.1774;
constexpr double ROTOR_HEIGHT = 0.053;
constexpr double ROTOR_RADIUS = 0.127;
constexpr int ROTOR_SECTORS = 36;
constexpr double GRAVITY = 9.81;
}  // namespace viz


/* =========================================================================
    Message helpers, cells and shapes as ROS messages
   ========================================================================= */
uint32_t shadedColour(const Eigen::Vector3f& base, const Eigen::Vector3f& normal)
{
    // Light the cell by its normal, a cell turned away keeps some brightness
    const float lit = 0.5f + 0.5f * normal.dot(viz::LIGHT.cast<float>());
    const Eigen::Vector3f c = 255.0f * (viz::SHADE_DARK + (1.0f - viz::SHADE_DARK) * lit) * base;
    return (uint32_t(c.x()) << 16) | (uint32_t(c.y()) << 8) | uint32_t(c.z());
}


PointCloud2 makeCloud(const coverage::SurfaceModel& model, const std::vector<int>& cells,
                      const Eigen::Vector3f& base, float lift, const std::string& frame_id)
{
    // Lay out x y z and a packed colour as four byte fields
    PointCloud2 msg;
    msg.header.frame_id = frame_id;
    msg.height = 1;
    msg.width = uint32_t(cells.size());
    msg.is_bigendian = false;
    msg.is_dense = true;
    msg.point_step = 4 * sizeof(float);
    msg.row_step = msg.point_step * msg.width;
    const char* names[4] = {"x", "y", "z", "rgb"};
    for (uint32_t a = 0; a < 4; ++a) {
        sensor_msgs::msg::PointField f;
        f.name = names[a];
        f.offset = a * sizeof(float);
        f.datatype = sensor_msgs::msg::PointField::FLOAT32;
        f.count = 1;
        msg.fields.push_back(f);
    }
    msg.data.resize(size_t(msg.row_step));
    uint8_t* out = msg.data.data();
    for (const int i : cells) {
        const Eigen::Vector3f& n = model.cellNormals()[size_t(i)];
        const Eigen::Vector3f p = model.cellCenters()[size_t(i)] + lift * n;
        const uint32_t rgb = shadedColour(base, n);
        std::memcpy(out, p.data(), 3 * sizeof(float));
        std::memcpy(out + 3 * sizeof(float), &rgb, sizeof(rgb));
        out += msg.point_step;
    }
    return msg;
}


geometry_msgs::msg::Point toPoint(const Eigen::Vector3d& p)
{
    geometry_msgs::msg::Point q;
    q.x = p.x();
    q.y = p.y();
    q.z = p.z();
    return q;
}


ColorRGBA toColour(float r, float g, float b, float a)
{
    ColorRGBA c;
    c.r = r;
    c.g = g;
    c.b = b;
    c.a = a;
    return c;
}


Marker makeMarker(const std::string& frame_id, const std::string& ns, int id, int type)
{
    Marker m;
    m.header.frame_id = frame_id;
    m.ns = ns;
    m.id = id;
    m.type = type;
    m.action = Marker::ADD;
    m.pose.orientation.w = 1.0;
    return m;
}


geometry_msgs::msg::TransformStamped makeFrame(const std::string& parent, const std::string& child,
                                               const Eigen::Vector3d& p,
                                               const Eigen::Quaterniond& q,
                                               const rclcpp::Time& stamp)
{
    geometry_msgs::msg::TransformStamped t;
    t.header.frame_id = parent;
    t.header.stamp = stamp;
    t.child_frame_id = child;
    t.transform.translation.x = p.x();
    t.transform.translation.y = p.y();
    t.transform.translation.z = p.z();
    t.transform.rotation.x = q.x();
    t.transform.rotation.y = q.y();
    t.transform.rotation.z = q.z();
    t.transform.rotation.w = q.w();
    return t;
}


/* =========================================================================
    VizPlan, everything the animation needs, built once by the worker
   ========================================================================= */
struct VizPlan {
    coverage::FlightTimeline flight;
    std::vector<PointCloud2> fresh;             // cells first covered by each viewpoint
    std::vector<double> covered;                // share of the surface covered after each viewpoint
    std::vector<double> range;                  // distance to the surface along the camera axis
    PointCloud2 uncovered;
    std::string summary = "";
    std::string name = "";                      // methods and seed, as the benchmark names them
};


/* =========================================================================
    SharedState, hand-over point between the worker and the timer

    - planner is set once the model is ready, plan once the run is over, both
      under mtx, neither is modified after the hand-over
   ========================================================================= */
struct SharedState {
    std::mutex mtx;
    std::shared_ptr<const coverage::CoveragePlanner> planner = nullptr;
    std::shared_ptr<const VizPlan> plan = nullptr;
    std::atomic<bool> stop{false};
    std::atomic<bool> failed{false};
};


/* =========================================================================
    Worker body and its helper

    - Free functions on shared pointers only, so a detached worker never
      touches a destroyed node
   ========================================================================= */
double surfaceRange(const coverage::SurfaceModel& model, const coverage::Viewpoint& v, double d_max)
{
    // Walk along the camera axis by the free distance to the surface
    const Eigen::Vector3d ahead = coverage::CameraModel::forward(v.yaw, v.pitch);
    double range = 0.0;
    while (range < d_max) {
        int index = -1;
        double gap = 0.0;
        if (!model.nearest().nearest(v.position + range * ahead, index, gap) ||
            gap < model.voxelSize())
            break;
        range += gap;
    }
    return std::min(range, d_max);
}


void runPlanner(std::shared_ptr<SharedState> state, coverage::PlannerConfig cfg, uint64_t seed,
                std::string cover, std::string tour, bool enhance, std::string frame_id,
                rclcpp::Logger logger, rclcpp::Publisher<PointCloud2>::SharedPtr model_pub)
{
    // Prepare the model and publish its fine cells
    auto planner = std::make_shared<coverage::CoveragePlanner>(cfg);
    std::string error;
    if (!planner->prepare(error)) {
        RCLCPP_ERROR(logger, "Prepare failed: %s", error.c_str());
        state->failed = true;
        return;
    }
    if (state->stop || !rclcpp::ok())
        return;
    const coverage::SurfaceModel& model = planner->model();
    const size_t count = model.cellCenters().size();
    {
        std::lock_guard<std::mutex> lock(state->mtx);
        state->planner = planner;
    }
    std::vector<int> all(count);
    for (size_t i = 0; i < count; ++i)
        all[i] = int(i);
    try {
        model_pub->publish(makeCloud(model, all, viz::MODEL_COLOUR, 0.0f, frame_id));
    } catch (const std::exception& e) {
        RCLCPP_WARN(logger, "Model not published: %s", e.what());
        return;
    }
    RCLCPP_INFO(logger, "Model %s: %zu cells, %d patches, planning seed %lu",
                cfg.model_name.c_str(), count, planner->prepareStats().patches,
                (unsigned long)seed);

    // Run one seed and pick the requested cover and tour
    coverage::RunOptions opt;
    opt.keep_paths = true;
    opt.keep_matrix = enhance;
    const coverage::RunResult r = planner->run(seed, opt);
    if (state->stop || !rclcpp::ok())
        return;
    const bool use_ilp = cover == "ilp" && r.has_ilp;
    const coverage::CoverSolution& sol = use_ilp ? r.ilp : r.greedy;
    const bool use_lkh = tour == "lkh" && sol.lkh.ok;
    const coverage::TourResult& t = use_lkh ? sol.lkh : sol.nn_2opt;
    std::string method = use_ilp ? "ILP" : "Greedy";
    method += use_lkh ? " + LKH" : " + NN + 2-opt";
    auto plan = std::make_shared<VizPlan>();
    if (enhance) {
        // Case A, search viewpoints and tour again from this plan and fly without stops
        coverage::EnhancedPlanner enhanced(*planner);
        coverage::EnhancedPlan e;
        if (enhanced.prepare(e.error))
            e = enhanced.plan(r, coverage::flightOrder(r, sol, t));
        if (!e.ok) {
            RCLCPP_ERROR(logger, "Enhanced plan failed: %s", e.error.c_str());
            state->failed = true;
            return;
        }
        plan->flight = coverage::FlightTimeline(e.flight, e.stops);
        method = "Joint search + MINCO";
    } else {
        // Case B, fly the plan of the benchmark with a stop at every viewpoint
        std::vector<coverage::Viewpoint> stops;
        for (const int j : sol.chosen)
            stops.push_back(r.views[size_t(j)]);
        plan->flight = coverage::FlightTimeline(t, stops, cfg.v_max, cfg.a_max);
    }

    // Group the cells by the first viewpoint of the tour that covers them
    const std::vector<coverage::Viewpoint>& views = plan->flight.views();
    const coverage::CoverageResult cov =
        coverage::surfaceCoverage(model, planner->visibility(), views, cfg.threads, true);
    std::vector<std::vector<int>> fresh(views.size());
    std::vector<int> uncovered;
    for (size_t i = 0; i < count; ++i) {
        if (cov.first_view[i] >= 0)
            fresh[size_t(cov.first_view[i])].push_back(int(i));
        else
            uncovered.push_back(int(i));
    }
    size_t covered = 0;
    for (size_t v = 0; v < views.size(); ++v) {
        covered += fresh[v].size();
        plan->covered.push_back(double(covered) / double(count));
        plan->range.push_back(surfaceRange(model, views[v], cfg.d_max));
        plan->fresh.push_back(
            makeCloud(model, fresh[v], viz::COVERED_COLOUR, viz::COVERED_LIFT, frame_id));
    }
    plan->uncovered =
        makeCloud(model, uncovered, viz::UNCOVERED_COLOUR, viz::COVERED_LIFT, frame_id);
    char text[256];
    std::snprintf(text, sizeof(text),
                  "%s: %zu views, safe length %.1f m, flight %.1f s, coverage %.2f %%",
                  method.c_str(), views.size(), plan->flight.length(), plan->flight.duration(),
                  100.0 * cov.ratio);
    plan->summary = text;
    plan->name = method + ", seed " + std::to_string(seed);

    // Hand the plan over to the timer
    std::lock_guard<std::mutex> lock(state->mtx);
    state->plan = plan;
}


/* =========================================================================
    CoverageVizNode, plays one plan in RViz

    - PLANNING shows the model, REVEAL draws the planned path, APPROACH moves
      the view to the UAV, FLIGHT flies the plan, DONE returns to the overview
   ========================================================================= */
class CoverageVizNode : public rclcpp::Node {
public:
    // Construction
    CoverageVizNode() : Node("coverage_viz_node")
    {
        // Read the parameters, rate may change during the flight
        const std::string config_path = declare_parameter<std::string>("config", "");
        const int64_t seed = declare_parameter<int64_t>("seed", 1);
        const std::string cover = declare_parameter<std::string>("set_cover", "greedy");
        const std::string tour = declare_parameter<std::string>("tour", "lkh");
        const bool enhance = declare_parameter<bool>("enhance", false);
        frame_id_ = declare_parameter<std::string>("frame_id", "map");
        frustum_depth_ = declare_parameter<double>("frustum_depth", 0.8);
        reveal_time_ = std::max(0.1, declare_parameter<double>("reveal_time", 5.0));
        declare_parameter<double>("rate", 1.0);

        // Load the config the benchmark uses, the parameters of the node only pick one of its runs
        coverage::PlannerConfig cfg;
        try {
            cfg = coverage::loadConfig(coverage::resolvePath(config_path));
        } catch (const std::exception& e) {
            RCLCPP_FATAL(get_logger(), "Cannot load config: %s", e.what());
            throw;
        }

        // Skip the stages the display does not show, the ILP and LP run up to their time limit
        cfg.run_ilp = cover == "ilp";
        cfg.run_lp = false;
        cfg.run_lkh = tour == "lkh";
        cfg.run_exact_tsp = false;
        lens_ = coverage::CameraModel(cfg.fov_h_deg, cfg.fov_v_deg,
                                      coverage::config::FC_IMAGE_WIDTH,
                                      coverage::config::FC_IMAGE_HEIGHT);

        // Create the publishers, latched topics keep their last message, history topics all
        const rclcpp::QoS latched = rclcpp::QoS(1).reliable().transient_local();
        const rclcpp::QoS history = rclcpp::QoS(rclcpp::KeepAll()).reliable().transient_local();
        const rclcpp::QoS stream = rclcpp::QoS(10).reliable();
        model_pub_ = create_publisher<PointCloud2>("/coverage/model", latched);
        uncovered_pub_ = create_publisher<PointCloud2>("/coverage/uncovered", latched);
        covered_pub_ = create_publisher<PointCloud2>("/coverage/covered", history);
        tour_pub_ = create_publisher<MarkerArray>("/coverage/tour", latched);
        frustum_pub_ = create_publisher<MarkerArray>("/coverage/frustums", history);
        uav_pub_ = create_publisher<MarkerArray>("/coverage/uav", latched);
        flight_pub_ = create_publisher<MarkerArray>("/coverage/flight", stream);
        velocity_pub_ =
            create_publisher<geometry_msgs::msg::TwistStamped>("/coverage/velocity", stream);
        status_pub_ = create_publisher<std_msgs::msg::String>("/coverage/status", latched);
        frames_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
        ground_frame_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(*this);

        // Start the worker and the animation timer in its own callback group
        worker_ = std::thread(runPlanner, state_, cfg, uint64_t(seed), cover, tour, enhance,
                              frame_id_, get_logger(), model_pub_);
        anim_cb_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        last_tick_ = std::chrono::steady_clock::now();
        timer_ = create_wall_timer(std::chrono::milliseconds(viz::TICK_MS),
                                   std::bind(&CoverageVizNode::animation_callback, this),
                                   anim_cb_group_);
    }

    ~CoverageVizNode() override
    {
        // Ask the worker to stop and detach it, it holds only shared state
        state_->stop = true;
        if (worker_.joinable())
            worker_.detach();
    }

private:
    enum class Phase { PLANNING, REVEAL, APPROACH, FLIGHT, DONE };

    // Internal helpers
    void animation_callback()
    {
        // Measure the wall time since the last tick
        const std::chrono::steady_clock::time_point tick = std::chrono::steady_clock::now();
        const double dt =
            std::min(viz::MAX_STEP, std::chrono::duration<double>(tick - last_tick_).count());
        last_tick_ = tick;
        ++ticks_;

        // Wait for the model, then for the plan
        if (!takeModel())
            return;
        if (!plan_)
            takePlan();
        const rclcpp::Time stamp = now();
        const double rate = std::max(0.0, get_parameter("rate").as_double());

        // Advance the phase of the animation
        switch (phase_) {
        case Phase::PLANNING:
            if (plan_ && rvizIsReady(dt))
                startReveal();
            break;
        case Phase::REVEAL:
            elapsed_ += dt;
            revealTour(std::min(1.0, elapsed_ / reveal_time_), stamp);
            if (elapsed_ >= reveal_time_)
                phase_ = Phase::APPROACH;
            break;
        case Phase::APPROACH:
            if (view_->blend() >= 1.0) {
                phase_ = Phase::FLIGHT;
                RCLCPP_INFO(get_logger(), "Flight started, playback rate %.1f", rate);
            }
            break;
        case Phase::FLIGHT:
            fly(rate * dt, stamp);
            break;
        case Phase::DONE:
            break;
        }

        // Move the UAV and the view, then the markers around the UAV
        const bool follow = phase_ == Phase::APPROACH || phase_ == Phase::FLIGHT;
        updateFrames(dt, rate, follow, stamp);
        if (plan_ && phase_ != Phase::PLANNING && ticks_ % viz::MARKER_TICKS == 0)
            publishFlight(dt, stamp);
        if (ticks_ % viz::STATUS_TICKS == 0)
            publishStatus(rate);
    }

    bool takeModel()
    {
        if (planner_)
            return true;
        {
            std::lock_guard<std::mutex> lock(state_->mtx);
            planner_ = state_->planner;
        }
        if (!planner_) {
            if (state_->failed)
                timer_->cancel();
            return false;
        }

        // Lay the grid under the model, and under every viewpoint when there is no ground
        const coverage::PlannerConfig& cfg = planner_->config();
        const Eigen::Vector3d& lo = planner_->model().boxMin();
        const Eigen::Vector3d& hi = planner_->model().boxMax();
        Eigen::Vector3d ground = 0.5 * (lo + hi);
        ground.z() = cfg.has_ground ? cfg.ground_z : lo.z() - cfg.offset_max - viz::GROUND_GAP;
        ground_frame_->sendTransform(
            makeFrame(frame_id_, "ground", ground, Eigen::Quaterniond::Identity(), now()));

        // Show the whole model from the side of the start point
        view_ = std::make_unique<coverage::FollowView>(planner_->model().nearest());
        view_->showBox(lo, hi, cfg.start);
        sample_.position = cfg.start;
        return true;
    }

    void takePlan()
    {
        {
            std::lock_guard<std::mutex> lock(state_->mtx);
            plan_ = state_->plan;
        }
        if (!plan_) {
            if (!state_->failed)
                RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), viz::WAIT_LOG_MS,
                                     "Waiting for the plan...");
            return;
        }
        RCLCPP_INFO(get_logger(), "%s", plan_->summary.c_str());

        // Fit the overview to the model and the path
        Eigen::Vector3d lo = planner_->model().boxMin();
        Eigen::Vector3d hi = planner_->model().boxMax();
        for (const Eigen::Vector3d& p : plan_->flight.path()) {
            lo = lo.cwiseMin(p);
            hi = hi.cwiseMax(p);
        }
        view_->showBox(lo, hi, planner_->config().start);
        sample_ = plan_->flight.at(0.0);
    }

    bool rvizIsReady(double dt)
    {
        // Hold the animation until RViz listens and has drawn the model
        if (tour_pub_->get_subscription_count() == 0) {
            RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), viz::WAIT_LOG_MS,
                                 "Plan ready, waiting for RViz...");
            elapsed_ = 0.0;
            return false;
        }
        elapsed_ += dt;
        return elapsed_ >= viz::SETTLE_TIME;
    }

    void startReveal()
    {
        phase_ = Phase::REVEAL;
        elapsed_ = 0.0;

        // Allocate the markers once, the ticks only change their fields
        const std::vector<Eigen::Vector3d>& path = plan_->flight.path();
        planned_ = makeMarker(frame_id_, "path", 0, Marker::LINE_STRIP);
        planned_.color = toColour(0.62f, 0.72f, 0.92f, 0.85f);
        planned_.points.reserve(path.size() + 1);
        stops_ = makeMarker(frame_id_, "viewpoints", 0, Marker::SPHERE_LIST);
        stops_.color = toColour(0.80f, 0.87f, 1.0f, 1.0f);
        stops_.points.reserve(plan_->flight.views().size());
        flown_ = makeMarker(frame_id_, "flown", 0, Marker::LINE_STRIP);
        flown_.color = toColour(1.0f, 1.0f, 1.0f, 1.0f);
        flown_.points.reserve(path.size() + 1);
        uav_pub_->publish(uavMarkers());
    }

    void revealTour(double share, const rclcpp::Time& stamp)
    {
        // Draw the path up to this share of its length, with the viewpoints passed so far
        const coverage::FlightTimeline& flight = plan_->flight;
        const double reach = share * flight.length();
        growPath(planned_, reach);
        while (stops_.points.size() < flight.views().size() &&
               stopAlong(stops_.points.size()) <= reach)
            stops_.points.push_back(toPoint(flight.views()[stops_.points.size()].position));
        if (ticks_ % viz::MARKER_TICKS == 0 || share >= 1.0)
            publishTour(stamp);
    }

    double stopAlong(size_t view) const
    {
        return plan_->flight.at(plan_->flight.arrival(view)).travelled;
    }

    void growPath(Marker& line, double reach) const
    {
        // Keep the vertices already passed and end the line at the reached length
        const std::vector<Eigen::Vector3d>& path = plan_->flight.path();
        const std::vector<double>& along = plan_->flight.along();
        if (!line.points.empty())
            line.points.pop_back();
        size_t v = line.points.size();
        while (v < path.size() && along[v] <= reach)
            line.points.push_back(toPoint(path[v++]));
        Eigen::Vector3d tip = path[std::min(v, path.size() - 1)];
        if (v > 0 && v < path.size()) {
            const double u = (reach - along[v - 1]) / (along[v] - along[v - 1]);
            tip = path[v - 1] + u * (path[v] - path[v - 1]);
        }
        line.points.push_back(toPoint(tip));
    }

    void publishTour(const rclcpp::Time& stamp)
    {
        // Keep the lines equally thin on the screen in the overview and next to the UAV
        const double w = view_->blend();
        planned_.header.stamp = stamp;
        planned_.scale.x = (1.0 - w) * viz::TOUR_LINE_FAR + w * viz::TOUR_LINE_NEAR;
        stops_.header.stamp = stamp;
        stops_.scale.x = (1.0 - w) * viz::STOP_FAR + w * viz::STOP_NEAR;
        stops_.scale.y = stops_.scale.x;
        stops_.scale.z = stops_.scale.x;
        tour_msg_.markers.resize(2);
        tour_msg_.markers[0] = planned_;
        tour_msg_.markers[1] = stops_;

        // Start the planned line at the UAV, two lines at one place would flicker
        if (flown_.points.size() > 1) {
            std::vector<geometry_msgs::msg::Point>& line = tour_msg_.markers[0].points;
            line.erase(line.begin(), line.begin() + long(flown_.points.size()) - 2);
            line.front() = flown_.points.back();
        }
        tour_pub_->publish(tour_msg_);
    }

    void fly(double step, const rclcpp::Time& stamp)
    {
        // Move along the timeline and show the photo of every viewpoint reached on the way
        const size_t before = sample_.reached;
        flight_time_ = std::min(flight_time_ + step, plan_->flight.duration());
        sample_ = plan_->flight.at(flight_time_);
        for (size_t v = before; v < sample_.reached; ++v) {
            covered_pub_->publish(plan_->fresh[v]);
            MarkerArray frustum;
            frustum.markers.push_back(frustumMarker(plan_->flight.views()[v], int(v), stamp));
            frustum_pub_->publish(frustum);
            flash_ = 1.0;
        }

        // Let the tilt follow the acceleration
        const double gain = 1.0 - std::exp(-step / viz::TILT_TIME);
        tilt_ += gain * (sample_.acceleration - tilt_);
        if (flight_time_ < plan_->flight.duration())
            return;
        phase_ = Phase::DONE;
        tilt_.setZero();
        uncovered_pub_->publish(plan_->uncovered);
        RCLCPP_INFO(get_logger(), "Flight done, %u cells left uncovered", plan_->uncovered.width);
    }

    void updateFrames(double dt, double rate, bool follow, const rclcpp::Time& stamp)
    {
        // Tilt the thrust axis into the acceleration and hang the lens on the planned position
        const Eigen::Quaterniond heading(Eigen::AngleAxisd(sample_.yaw, Eigen::Vector3d::UnitZ()));
        const Eigen::Vector3d thrust =
            (tilt_ + viz::GRAVITY * Eigen::Vector3d::UnitZ()).normalized();
        const Eigen::Quaterniond tilt =
            Eigen::Quaterniond(1.0 + thrust.z(), -thrust.y(), thrust.x(), 0.0).normalized();
        const Eigen::Quaterniond body = tilt * heading;
        view_->update(dt, sample_, follow, rate);
        frame_msgs_.clear();
        frame_msgs_.push_back(makeFrame(frame_id_, "uav", sample_.position - body * viz::LENS,
                                        body, stamp));
        frame_msgs_.push_back(
            makeFrame(frame_id_, "camera", sample_.position,
                      Eigen::Quaterniond(
                          coverage::CameraModel::rotation(sample_.yaw, sample_.pitch)), stamp));
        frame_msgs_.push_back(
            makeFrame(frame_id_, "view", view_->frame(),
                      Eigen::Quaterniond(
                          Eigen::AngleAxisd(view_->yaw(), Eigen::Vector3d::UnitZ())), stamp));
        frames_->sendTransform(frame_msgs_);
    }

    void publishFlight(double dt, const rclcpp::Time& stamp)
    {
        // Send the path every time, RViz turns a line to the camera only when it receives it
        growPath(flown_, sample_.travelled);
        if (phase_ != Phase::REVEAL)
            publishTour(stamp);
        flash_ = std::max(0.0, flash_ - viz::MARKER_TICKS * dt / viz::FLASH_TIME);

        // Refresh the flown path, the view cone and the velocity arrow
        flown_.header.stamp = stamp;
        flown_.scale.x = viz::FLOWN_FACTOR * planned_.scale.x;
        flight_msg_.markers.clear();
        flight_msg_.markers.push_back(flown_);
        coneMarkers(flight_msg_);
        flight_msg_.markers.push_back(velocityMarker(stamp));
        flight_pub_->publish(flight_msg_);
        geometry_msgs::msg::TwistStamped twist;
        twist.header.frame_id = frame_id_;
        twist.header.stamp = stamp;
        twist.twist.linear.x = sample_.velocity.x();
        twist.twist.linear.y = sample_.velocity.y();
        twist.twist.linear.z = sample_.velocity.z();
        velocity_pub_->publish(twist);
    }

    void publishStatus(double rate)
    {
        // Write one label and one value per line, the HUD draws them as two columns
        std_msgs::msg::String msg;
        if (!plan_) {
            msg.data = "Status\tPlanning";
        } else {
            const int now_s = int(flight_time_);
            const int all_s = int(plan_->flight.duration());
            const double share = sample_.reached > 0 ? plan_->covered[sample_.reached - 1] : 0.0;
            char text[256];
            std::snprintf(text, sizeof(text),
                          "Plan\t%s\nViewpoint\t%zu / %zu\nCoverage\t%.1f %%\n"
                          "Flight time\t%d:%02d / %d:%02d\nDistance\t%.0f / %.0f m\n"
                          "Playback\t%.3gx",
                          plan_->name.c_str(), sample_.reached, plan_->flight.views().size(),
                          100.0 * share, now_s / 60, now_s % 60, all_s / 60, all_s % 60,
                          sample_.travelled, plan_->flight.length(), rate);
            msg.data = text;
        }
        status_pub_->publish(msg);
    }

    Marker frustumMarker(const coverage::Viewpoint& v, int id, const rclcpp::Time& stamp) const
    {
        // Build the apex and the far corners in the world frame
        Marker m = makeMarker(frame_id_, "frustum", id, Marker::LINE_LIST);
        m.header.stamp = stamp;
        m.scale.x = viz::FRUSTUM_LINE;
        m.color = toColour(0.55f, 0.80f, 1.0f, 0.8f);
        const Eigen::Matrix3d rot = coverage::CameraModel::rotation(v.yaw, v.pitch);
        Eigen::Vector3d corner[4];
        for (int c = 0; c < 4; ++c)
            corner[c] = v.position + rot * coneCorner(c, frustum_depth_);

        // Link the apex to every corner and the corners to each other
        for (int c = 0; c < 4; ++c) {
            m.points.push_back(toPoint(v.position));
            m.points.push_back(toPoint(corner[c]));
            m.points.push_back(toPoint(corner[c]));
            m.points.push_back(toPoint(corner[(c + 1) % 4]));
        }
        return m;
    }

    Eigen::Vector3d coneCorner(int c, double depth) const
    {
        const double y = c == 0 || c == 3 ? 1.0 : -1.0;
        const double z = c < 2 ? 1.0 : -1.0;
        return depth * Eigen::Vector3d(1.0, y * lens_.tanHalfH(), z * lens_.tanHalfV());
    }

    void coneMarkers(MarkerArray& out) const
    {
        // Show the cone during the flight only
        Marker faces = makeMarker("camera", "cone", 0, Marker::TRIANGLE_LIST);
        Marker edges = makeMarker("camera", "cone_edge", 0, Marker::LINE_LIST);
        if (phase_ != Phase::FLIGHT) {
            faces.action = Marker::DELETE;
            edges.action = Marker::DELETE;
            out.markers.push_back(faces);
            out.markers.push_back(edges);
            return;
        }

        // Reach the surface at both viewpoints of the leg, ease in between
        const std::vector<double>& range = plan_->range;
        const size_t next = std::min(sample_.reached, range.size() - 1);
        const size_t last = sample_.reached > 0 ? sample_.reached - 1 : 0;
        const double from = sample_.reached > 0 ? plan_->flight.arrival(last) : 0.0;
        const double to = sample_.reached < range.size() ? plan_->flight.arrival(next) : from;
        const double u =
            to > from ? std::clamp((flight_time_ - from) / (to - from), 0.0, 1.0) : 1.0;
        const double depth = range[last] + u * (range[next] - range[last]);
        faces.frame_locked = true;
        edges.frame_locked = true;
        faces.scale.x = 1.0;
        faces.scale.y = 1.0;
        faces.scale.z = 1.0;
        edges.scale.x = viz::FRUSTUM_LINE;
        edges.color = toColour(0.85f, 0.95f, 1.0f, 0.9f);
        const float flash = viz::CONE_FLASH_ALPHA * float(flash_);
        const ColorRGBA near = toColour(0.75f, 0.92f, 1.0f, viz::CONE_NEAR_ALPHA + flash);
        const ColorRGBA far = toColour(0.75f, 0.92f, 1.0f, viz::CONE_FAR_ALPHA + flash);
        const geometry_msgs::msg::Point apex = toPoint(Eigen::Vector3d::Zero());
        for (int c = 0; c < 4; ++c) {
            const geometry_msgs::msg::Point a = toPoint(coneCorner(c, depth));
            const geometry_msgs::msg::Point b = toPoint(coneCorner((c + 1) % 4, depth));
            faces.points.insert(faces.points.end(), {apex, a, b});
            faces.colors.insert(faces.colors.end(), {near, far, far});
            edges.points.insert(edges.points.end(), {apex, a, a, b});
        }
        out.markers.push_back(faces);
        out.markers.push_back(edges);
    }

    Marker velocityMarker(const rclcpp::Time& stamp) const
    {
        // Point the arrow along the motion, hide it at a stop
        Marker m = makeMarker(frame_id_, "velocity", 0, Marker::ARROW);
        m.header.stamp = stamp;
        if (sample_.velocity.norm() < viz::ARROW_MIN_SPEED) {
            m.action = Marker::DELETE;
            return m;
        }
        m.scale.x = 0.035;
        m.scale.y = 0.10;
        m.scale.z = 0.14;
        m.color = toColour(1.0f, 1.0f, 1.0f, 1.0f);
        m.points.push_back(toPoint(sample_.position));
        m.points.push_back(toPoint(sample_.position + viz::ARROW_PER_SPEED * sample_.velocity));
        return m;
    }

    MarkerArray uavMarkers() const
    {
        // Draw the body once, it moves with its frame
        MarkerArray out;
        Marker body = makeMarker("uav", "body", 0, Marker::MESH_RESOURCE);
        body.frame_locked = true;
        body.mesh_resource = viz::UAV_MESH;
        body.mesh_use_embedded_materials = true;
        body.scale.x = 1.0;
        body.scale.y = 1.0;
        body.scale.z = 1.0;
        out.markers.push_back(body);

        // Draw turning rotors as four clear discs
        Marker discs = makeMarker("uav", "rotors", 0, Marker::TRIANGLE_LIST);
        discs.frame_locked = true;
        discs.scale = body.scale;
        discs.color = toColour(0.80f, 0.86f, 0.95f, 0.30f);
        for (int r = 0; r < 4; ++r) {
            const Eigen::Vector3d hub(r < 2 ? viz::ROTOR_ARM : -viz::ROTOR_ARM,
                                      r % 2 == 0 ? viz::ROTOR_ARM : -viz::ROTOR_ARM,
                                      viz::ROTOR_HEIGHT);
            for (int k = 0; k < viz::ROTOR_SECTORS; ++k) {
                const double a = 2.0 * M_PI * k / viz::ROTOR_SECTORS;
                const double b = 2.0 * M_PI * (k + 1) / viz::ROTOR_SECTORS;
                discs.points.push_back(toPoint(hub));
                discs.points.push_back(toPoint(
                    hub + viz::ROTOR_RADIUS * Eigen::Vector3d(std::cos(a), std::sin(a), 0.0)));
                discs.points.push_back(toPoint(
                    hub + viz::ROTOR_RADIUS * Eigen::Vector3d(std::cos(b), std::sin(b), 0.0)));
            }
        }
        out.markers.push_back(discs);
        return out;
    }

    // State, touched by the timer callback only except state_
    std::shared_ptr<SharedState> state_ = std::make_shared<SharedState>();
    std::shared_ptr<const coverage::CoveragePlanner> planner_ = nullptr;
    std::shared_ptr<const VizPlan> plan_ = nullptr;
    std::unique_ptr<coverage::FollowView> view_ = nullptr;
    std::thread worker_;
    coverage::CameraModel lens_;
    std::string frame_id_ = "map";
    double frustum_depth_ = 0.8;
    double reveal_time_ = 5.0;
    Phase phase_ = Phase::PLANNING;
    std::chrono::steady_clock::time_point last_tick_;
    int64_t ticks_ = 0;
    double elapsed_ = 0.0;                      // seconds in the current phase
    double flight_time_ = 0.0;
    double flash_ = 0.0;                        // one at a photo, then fades
    coverage::FlightSample sample_;
    Eigen::Vector3d tilt_ = Eigen::Vector3d::Zero();
    Marker planned_;
    Marker stops_;
    Marker flown_;
    MarkerArray tour_msg_;
    MarkerArray flight_msg_;
    std::vector<geometry_msgs::msg::TransformStamped> frame_msgs_;
    rclcpp::CallbackGroup::SharedPtr anim_cb_group_ = nullptr;
    rclcpp::TimerBase::SharedPtr timer_ = nullptr;
    std::unique_ptr<tf2_ros::TransformBroadcaster> frames_ = nullptr;
    std::unique_ptr<tf2_ros::StaticTransformBroadcaster> ground_frame_ = nullptr;
    rclcpp::Publisher<PointCloud2>::SharedPtr model_pub_ = nullptr;
    rclcpp::Publisher<PointCloud2>::SharedPtr covered_pub_ = nullptr;
    rclcpp::Publisher<PointCloud2>::SharedPtr uncovered_pub_ = nullptr;
    rclcpp::Publisher<MarkerArray>::SharedPtr tour_pub_ = nullptr;
    rclcpp::Publisher<MarkerArray>::SharedPtr frustum_pub_ = nullptr;
    rclcpp::Publisher<MarkerArray>::SharedPtr uav_pub_ = nullptr;
    rclcpp::Publisher<MarkerArray>::SharedPtr flight_pub_ = nullptr;
    rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr velocity_pub_ = nullptr;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_ = nullptr;
};

}  // namespace


int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<CoverageVizNode>());
    rclcpp::shutdown();
    return 0;
}
