/* =========================================================================
    test_enhanced_planner.cpp, the enhanced method from the base plan to the
    flight shown in the viewer

    1. Plan
       - Covers every coverable patch, keeps every limit of the flight and
         takes less time than the base plan with its stops
       - Same seed, same plan
       - A start plan that is no cover is refused, and so is a flight that
         comes closer to the box than its clearance
       - The fine patches hold every surface cell once

    2. Flight around the structure
       - Two viewpoints on opposite sides of a closed box get a detour, the
         flight keeps its distance on the whole way
       - A leg that only comes too close to an edge of the box gets one too,
         a leg of the start stays straight there

    3. Timeline of a smooth flight
       - Takes the time of the trajectory, passes every viewpoint with the
         camera angles of the plan and moves forward all the time
       - Turns the camera with the profile its rate limit is checked for
       - Looks ahead only on the leg around the structure

    4. Config
       - Every bad value of the enhance section is refused by its name, the
         base plan does not read the section
   ========================================================================= */
#include "cloud_fixture.hpp"
#include "coverage_path_planning/config.hpp"
#include "coverage_path_planning/planner.hpp"
#include "coverage_path_planning/set_cover.hpp"
#include "coverage_path_planning/flight_model.hpp"
#include "coverage_path_planning/flight_timeline.hpp"
#include "coverage_path_planning/enhanced_planner.hpp"

#include <cmath>
#include <memory>
#include <string>
#include <vector>
#include <numeric>
#include <utility>
#include <algorithm>
#include <functional>
#include <gtest/gtest.h>

namespace {

constexpr uint64_t SEED = 1;
constexpr int STEPS = 4000;                     // samples of a flight
constexpr double TOL = 1e-6;
constexpr double DEG = M_PI / 180.0;
constexpr double EASED_QUARTER = 0.103515625;   // share of a camera turn after a quarter of it


/* =========================================================================
    Closed box with both planners, shared by every test
   ========================================================================= */
class EnhancedBox : public ::testing::Test {
protected:
    void SetUp() override
    {
        cfg_.model_name = "box";
        cfg_.cloud_path = fixture::writeCloud("coverage_test_enhanced_box.pcd",
                                              fixture::hollowBox(60, 0), 0.2);
        cfg_.voxel_size = 0.2;
        cfg_.patch_size = 2.0;
        cfg_.start = Eigen::Vector3d(-5.0, 6.1, 6.1);
        cfg_.path_clearance = 1.1;
        cfg_.run_ilp = false;
        cfg_.run_lp = false;
        cfg_.run_lkh = false;
        cfg_.threads = 2;
        cfg_.detail_size = 0.6;
        cfg_.search_moves = 60000;
        base_ = std::make_unique<coverage::CoveragePlanner>(cfg_);
        enhanced_ = std::make_unique<coverage::EnhancedPlanner>(*base_);
        std::string error;
        ASSERT_TRUE(base_->prepare(error)) << error;
        ASSERT_TRUE(enhanced_->prepare(error)) << error;
    }

    coverage::RunResult baseRun() const
    {
        coverage::RunOptions opt;
        opt.keep_matrix = true;
        return base_->run(SEED, opt);
    }

    // Return viewpoints on opposite sides of the box, both look at it
    static std::vector<coverage::Viewpoint> oppositeStops()
    {
        std::vector<coverage::Viewpoint> stops(2);
        stops[0].position = Eigen::Vector3d(-4.0, 9.0, 6.0);
        stops[1].position = Eigen::Vector3d(16.0, 9.0, 6.0);
        stops[1].yaw = M_PI;
        stops[1].pitch = 10.0 * DEG;
        return stops;
    }

    // State
    coverage::PlannerConfig cfg_;
    std::unique_ptr<coverage::CoveragePlanner> base_ = nullptr;
    std::unique_ptr<coverage::EnhancedPlanner> enhanced_ = nullptr;
};

}  // namespace


TEST_F(EnhancedBox, CoversFliesFasterAndKeepsItsLimits)
{
    const coverage::RunResult run = baseRun();
    const coverage::TourResult& tour = run.greedy.nn_2opt;
    ASSERT_TRUE(tour.ok);
    const std::vector<int> start = coverage::flightOrder(run, run.greedy, tour);
    ASSERT_EQ(start.size(), run.greedy.chosen.size() + 1);
    const coverage::EnhancedPlan plan = enhanced_->plan(run, start);
    ASSERT_TRUE(plan.ok) << plan.error;

    // Check the cover, the start comes first and is no candidate
    std::vector<int> chosen(plan.search.order.begin() + 1, plan.search.order.end());
    EXPECT_EQ(plan.search.order.front(), run.candidates);
    EXPECT_TRUE(coverage::isCover(run.matrix, chosen));
    ASSERT_EQ(plan.stops.size(), chosen.size());
    for (size_t i = 0; i < chosen.size(); ++i)
        EXPECT_EQ(plan.stops[i].position, run.views[size_t(chosen[i])].position);

    // Check the limits and the gain over the plan that stops at every viewpoint
    const coverage::FlightCheck& check = plan.flight.check;
    EXPECT_LE(check.max_speed, cfg_.v_max + TOL);
    EXPECT_LE(check.max_acceleration, cfg_.a_max + TOL);
    EXPECT_LE(check.max_photo_speed, cfg_.photo_speed + TOL);
    EXPECT_LE(check.max_camera_rate, cfg_.camera_rate_deg * DEG + TOL);
    EXPECT_GE(check.min_distance, cfg_.flight_clearance);
    EXPECT_LE(check.viewpoint_error, TOL);
    EXPECT_LT(plan.flight.trajectory.duration(), tour.flight_time);
    EXPECT_GE(plan.coverage.ratio, run.greedy.coverage.ratio);
}


TEST_F(EnhancedBox, SameSeedGivesTheSamePlan)
{
    const coverage::RunResult run = baseRun();
    const std::vector<int> start = coverage::flightOrder(run, run.greedy, run.greedy.nn_2opt);
    const coverage::EnhancedPlan first = enhanced_->plan(run, start);
    const coverage::EnhancedPlan second = enhanced_->plan(run, start);
    EXPECT_EQ(first.search.order, second.search.order);
    EXPECT_EQ(first.flight.trajectory.duration(), second.flight.trajectory.duration());
}


TEST_F(EnhancedBox, RefusesAStartPlanThatIsNoCover)
{
    const coverage::RunResult run = baseRun();
    std::vector<int> start = coverage::flightOrder(run, run.greedy, run.greedy.nn_2opt);
    start.resize(start.size() / 2);
    const coverage::EnhancedPlan plan = enhanced_->plan(run, start);
    EXPECT_FALSE(plan.ok);
    EXPECT_NE(plan.error.find("cover"), std::string::npos);
}


TEST_F(EnhancedBox, RefusesAFlightThatComesTooClose)
{
    // Pull every viewpoint closer to the box than the clearance, no trajectory can keep away
    coverage::RunResult run = baseRun();
    const std::vector<int> start = coverage::flightOrder(run, run.greedy, run.greedy.nn_2opt);
    for (coverage::Viewpoint& view : run.views) {
        const Eigen::Vector3d side = view.position.cwiseMax(0.0).cwiseMin(12.0);
        view.position = side + 0.5 * cfg_.flight_clearance * (view.position - side).normalized();
    }
    const coverage::EnhancedPlan plan = enhanced_->plan(run, start);
    ASSERT_TRUE(plan.flight.ok) << plan.flight.error;
    EXPECT_LT(plan.flight.check.min_distance, cfg_.flight_clearance);
    EXPECT_FALSE(plan.ok);
    EXPECT_NE(plan.error.find("flight_clearance"), std::string::npos);
}


TEST_F(EnhancedBox, FinePatchesHoldEveryCell)
{
    const coverage::DetailCover detail = enhanced_->detailCover(oppositeStops());
    EXPECT_EQ(int(detail.cells.size()), enhanced_->detailPatches());
    EXPECT_EQ(std::accumulate(detail.cells.begin(), detail.cells.end(), int64_t(0)),
              int64_t(base_->model().cellCenters().size()));
}


TEST_F(EnhancedBox, FliesAroundTheBox)
{
    const std::vector<coverage::Viewpoint> stops = oppositeStops();
    const coverage::SmoothFlight flight = enhanced_->fly(stops);
    ASSERT_TRUE(flight.ok) << flight.error;
    EXPECT_EQ(flight.unresolved, 0);

    // Expect detours between the viewpoints and on the way home, none on the way out
    EXPECT_EQ(flight.detours, 2);
    EXPECT_TRUE(flight.request.detours[0].empty());
    EXPECT_FALSE(flight.request.detours[1].empty());
    EXPECT_FALSE(flight.request.detours[2].empty());
    EXPECT_GE(flight.check.min_distance, cfg_.flight_clearance);

    // Expect the camera to turn between the viewpoints only
    EXPECT_NEAR(flight.request.camera_change[0], 0.0, TOL);
    EXPECT_NEAR(flight.request.camera_change[1], M_PI, TOL);
    EXPECT_NEAR(flight.request.camera_change[2], 0.0, TOL);
    for (int k = 0; k <= STEPS; ++k) {
        const Eigen::Vector3d p =
            flight.trajectory.at(flight.trajectory.duration() * k / STEPS).position;
        const bool inside = (p.array() > 0.0).all() && (p.array() < 12.0).all();
        EXPECT_FALSE(inside) << p.transpose();
    }
}


TEST_F(EnhancedBox, KeepsAwayFromAnEdgeItPasses)
{
    // Pass the same edge twice on straight legs that no cell cuts but that leave the open cells
    std::vector<coverage::Viewpoint> stops(2);
    stops[0].position = Eigen::Vector3d(2.0, -3.2, 6.1);
    stops[1].position = Eigen::Vector3d(-3.2, 2.0, 6.1);
    const std::vector<Eigen::Vector3d> nodes = {cfg_.start, stops[0].position, stops[1].position};
    for (size_t l = 0; l < 2; ++l) {
        ASSERT_FALSE(base_->grid().segmentBlocked(nodes[l], nodes[l + 1])) << l;
        ASSERT_FALSE(base_->grid().segmentOpen(nodes[l], nodes[l + 1])) << l;
    }

    const coverage::SmoothFlight flight = enhanced_->fly(stops);
    ASSERT_TRUE(flight.ok) << flight.error;
    EXPECT_TRUE(flight.request.detours[0].empty());
    EXPECT_FALSE(flight.request.detours[1].empty());
    EXPECT_GE(flight.check.min_distance, cfg_.flight_clearance);
}


TEST_F(EnhancedBox, TimelineFollowsTheSmoothFlight)
{
    const std::vector<coverage::Viewpoint> stops = oppositeStops();
    const coverage::SmoothFlight flight = enhanced_->fly(stops);
    ASSERT_TRUE(flight.ok) << flight.error;
    const coverage::FlightTimeline timeline(flight, stops);
    EXPECT_NEAR(timeline.duration(), flight.trajectory.duration(), TOL);
    EXPECT_NEAR(timeline.length(), flight.check.length, 1e-3 * timeline.length());

    // Pass every viewpoint with its camera angles, without a stop
    for (size_t i = 0; i < stops.size(); ++i) {
        const coverage::FlightSample s = timeline.at(timeline.arrival(i));
        coverage::Viewpoint camera;
        camera.yaw = s.yaw;
        camera.pitch = s.pitch;
        EXPECT_NEAR((s.position - stops[i].position).norm(), 0.0, TOL) << i;
        EXPECT_NEAR(coverage::cameraChange(camera, stops[i]), 0.0, TOL) << i;
        EXPECT_GT(s.velocity.norm(), 0.1) << i;
        EXPECT_EQ(s.reached, i + 1) << i;
        EXPECT_EQ(timeline.at(timeline.arrival(i) - 0.01).reached, i) << i;
    }

    // Turn the camera slowly first, the way its rate limit assumes
    const double quarter = 0.75 * timeline.arrival(0) + 0.25 * timeline.arrival(1);
    const double yaw = timeline.at(quarter).yaw - stops[0].yaw;
    EXPECT_NEAR(std::fabs(std::remainder(yaw, 2.0 * M_PI)), EASED_QUARTER * M_PI, TOL);

    // Move forward all the time, look ahead only on the two legs around the box
    double travelled = 0.0;
    double turned = 0.0;
    const double dt = timeline.duration() / STEPS;
    coverage::FlightSample last = timeline.at(0.0);
    for (int k = 1; k <= STEPS; ++k) {
        const coverage::FlightSample s = timeline.at(k * dt);
        const double way = (s.position - last.position).norm();
        EXPECT_GE(s.travelled, travelled - TOL);
        EXPECT_NEAR(s.travelled - travelled, way, 2e-3);
        EXPECT_LE((s.position - timeline.path()[s.passed]).norm(), 0.5 + TOL);
        const double end = timeline.at(s.reached < 2 ? timeline.arrival(s.reached)
                                                     : timeline.duration()).travelled;
        EXPECT_EQ(s.bent, s.reached > 0 && s.travelled + coverage::LOOK_AHEAD < end) << k;
        turned = std::max(turned, std::fabs(std::remainder(s.yaw - last.yaw, 2.0 * M_PI)) / dt);
        travelled = s.travelled;
        last = s;
    }
    EXPECT_NEAR(travelled, timeline.length(), TOL);
    EXPECT_LE(turned, cfg_.camera_rate_deg * DEG + TOL);
    EXPECT_NEAR((last.position - cfg_.start).norm(), 0.0, TOL);
}


TEST(EnhanceConfig, RefusesEveryBadValueByItsName)
{
    using Change = std::function<void(coverage::PlannerConfig&)>;
    const std::vector<std::pair<std::string, Change>> bad = {
        {"camera_rate_deg", [](coverage::PlannerConfig& c) { c.camera_rate_deg = 0.0; }},
        {"photo_speed", [](coverage::PlannerConfig& c) { c.photo_speed = 0.0; }},
        {"photo_speed", [](coverage::PlannerConfig& c) { c.photo_speed = c.v_max + 0.1; }},
        {"flight_clearance", [](coverage::PlannerConfig& c) { c.flight_clearance = -0.1; }},
        {"flight_clearance", [](coverage::PlannerConfig& c) { c.flight_clearance = 3.0; }},
        {"search_moves", [](coverage::PlannerConfig& c) { c.search_moves = 0; }},
        {"temperature", [](coverage::PlannerConfig& c) { c.temperature_end = 0.0; }},
        {"temperature", [](coverage::PlannerConfig& c) { c.temperature_start = 0.01; }},
        {"coverage_weight", [](coverage::PlannerConfig& c) { c.coverage_weight = -1.0; }},
        {"detail_size", [](coverage::PlannerConfig& c) { c.detail_size = 0.55; }}};
    EXPECT_EQ(coverage::PlannerConfig().validateEnhance(), "");
    for (const auto& entry : bad) {
        coverage::PlannerConfig cfg;
        entry.second(cfg);
        EXPECT_NE(cfg.validateEnhance().find(entry.first), std::string::npos) << entry.first;
        EXPECT_EQ(cfg.validate(), "") << entry.first;
    }
}
