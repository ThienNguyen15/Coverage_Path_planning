/* =========================================================================
    test_flight.cpp, reachable viewpoints, flight time, turns and timeline
    of a tour

    1. Reachability
       - The inside of a closed box is out of reach, an opening connects it
       - Both sampling strategies keep only viewpoints in reach of the start
       - A tour over the closed box has no edge without a grid path
       - A start without a free cell nearby is refused

    2. Flight time
       - Trapezoid and triangle profile of a straight leg
       - The state inside a leg starts and ends at rest, keeps the speed and
         acceleration limits, and its speed adds up to the length
       - A square tour takes the time of its legs, a large yaw change between
         two close viewpoints adds nothing

    3. Turns
       - Yaw changes wrap around the half turn
       - Corners above the angle count, the limit angle itself does not,
         repeated points are skipped
       - Heading and yaw turns of a square tour, whatever node it starts at

    4. Timeline
       - Takes the flight time of the tour, starts and ends at the start node
         and stops at every viewpoint with the camera angles of the plan
       - A leg with a corner keeps the path and the speed limit
       - A bent leg names the point further along it, up to its last metres
       - The yaw turns the short way
   ========================================================================= */
#include "cloud_fixture.hpp"
#include "coverage_path_planning/config.hpp"
#include "coverage_path_planning/planner.hpp"
#include "coverage_path_planning/sampler.hpp"
#include "coverage_path_planning/safe_path.hpp"
#include "coverage_path_planning/flight_model.hpp"
#include "coverage_path_planning/surface_model.hpp"
#include "coverage_path_planning/flight_timeline.hpp"

#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <gtest/gtest.h>

namespace {

constexpr int BOX_CELLS = 60;                   // box edge in cells of BOX_RHO metres
constexpr double BOX_RHO = 0.2;
constexpr uint64_t SEED = 1;
constexpr double TOL = 1e-9;
constexpr double DEG = M_PI / 180.0;
constexpr double V_MAX = 2.0;
constexpr double A_MAX = 1.0;
constexpr int STEPS = 2000;                     // samples of a leg or of a flight
const Eigen::Vector3d BOX_CENTRE(6.1, 6.1, 6.1);


/* =========================================================================
    Config of the hollow box and stops of a square tour in front of it
   ========================================================================= */
coverage::PlannerConfig boxConfig(const std::string& cloud)
{
    coverage::PlannerConfig cfg;
    cfg.model_name = "box";
    cfg.cloud_path = cloud;
    cfg.voxel_size = BOX_RHO;
    cfg.patch_size = 2.0;
    cfg.start = Eigen::Vector3d(-5.0, 6.1, 6.1);
    cfg.path_clearance = 1.1;
    cfg.run_ilp = false;
    cfg.run_lp = false;
    cfg.run_lkh = false;
    cfg.threads = 2;
    return cfg;
}


coverage::Viewpoint pose(double yaw_deg)
{
    coverage::Viewpoint v;
    v.yaw = yaw_deg * DEG;
    return v;
}


// Return three corners of the square, the start of the box config is the fourth
std::vector<coverage::Viewpoint> squareStops()
{
    std::vector<coverage::Viewpoint> stops = {pose(0.0), pose(170.0), pose(-60.0)};
    stops[0].position = Eigen::Vector3d(-5.0, 7.1, 6.1);
    stops[1].position = Eigen::Vector3d(-5.0, 7.1, 7.1);
    stops[2].position = Eigen::Vector3d(-5.0, 6.1, 7.1);
    return stops;
}

}  // namespace


TEST(Reachability, InsideOfClosedBoxIsOutOfReach)
{
    const coverage::PlannerConfig cfg = boxConfig(fixture::writeCloud(
        "coverage_test_closed_box.pcd", fixture::hollowBox(BOX_CELLS, 0), BOX_RHO));
    coverage::SurfaceModel model;
    std::string error;
    ASSERT_TRUE(model.load(cfg, error)) << error;
    coverage::PathGrid grid;
    grid.build(model, cfg);
    EXPECT_TRUE(grid.startAttached());
    EXPECT_EQ(grid.componentCount(), 2);
    EXPECT_FALSE(grid.reachable(BOX_CENTRE));
    EXPECT_TRUE(grid.reachable(Eigen::Vector3d(-4.0, 2.0, 9.0)));
    EXPECT_LT(grid.reachableCount(), grid.freeCount());
}


TEST(Reachability, OpeningConnectsTheInside)
{
    const coverage::PlannerConfig cfg = boxConfig(fixture::writeCloud(
        "coverage_test_open_box.pcd", fixture::hollowBox(BOX_CELLS, 12), BOX_RHO));
    coverage::SurfaceModel model;
    std::string error;
    ASSERT_TRUE(model.load(cfg, error)) << error;
    coverage::PathGrid grid;
    grid.build(model, cfg);
    EXPECT_EQ(grid.componentCount(), 1);
    EXPECT_TRUE(grid.reachable(BOX_CENTRE));
    EXPECT_EQ(grid.reachableCount(), grid.freeCount());
}


TEST(Reachability, SamplerKeepsOnlyViewpointsInReach)
{
    coverage::PlannerConfig cfg = boxConfig(fixture::writeCloud(
        "coverage_test_closed_box.pcd", fixture::hollowBox(BOX_CELLS, 0), BOX_RHO));
    coverage::SurfaceModel model;
    std::string error;
    ASSERT_TRUE(model.load(cfg, error)) << error;
    model.buildPatches(cfg.patch_size);
    const coverage::CameraModel cam(cfg.fov_h_deg, cfg.fov_v_deg, 640, 480);
    const coverage::VisibilityChecker vis(model, cam, cfg);
    coverage::PathGrid grid;
    grid.build(model, cfg);
    for (const char* strategy : {"normal_offset", "uniform_shell"}) {
        cfg.sampling = strategy;
        const coverage::ViewpointSampler sampler(model, vis, grid, cfg);
        coverage::SampleStats stats;
        const std::vector<coverage::Viewpoint> views = sampler.sample(SEED, stats);
        EXPECT_FALSE(views.empty()) << strategy;
        EXPECT_GT(stats.rejected_reach, 0u) << strategy;
        for (const coverage::Viewpoint& v : views)
            EXPECT_TRUE(grid.reachable(v.position)) << strategy;
    }
}


TEST(Reachability, StartWithoutAFreeCellIsRefused)
{
    coverage::PlannerConfig cfg = boxConfig(fixture::writeCloud(
        "coverage_test_closed_box.pcd", fixture::hollowBox(BOX_CELLS, 0), BOX_RHO));
    cfg.start = Eigen::Vector3d(0.1, 6.1, 6.1);
    coverage::CoveragePlanner planner(cfg);
    std::string error;
    EXPECT_FALSE(planner.prepare(error));
    EXPECT_NE(error.find("start"), std::string::npos) << error;
}


TEST(Reachability, TourOverClosedBoxHasAPathForEveryEdge)
{
    const std::string cloud = fixture::writeCloud(
        "coverage_test_closed_box.pcd", fixture::hollowBox(BOX_CELLS, 0), BOX_RHO);
    coverage::CoveragePlanner planner(boxConfig(cloud));
    std::string error;
    ASSERT_TRUE(planner.prepare(error)) << error;
    const coverage::RunResult r = planner.run(SEED, coverage::RunOptions());
    ASSERT_TRUE(r.greedy.nn_2opt.ok);
    ASSERT_GT(r.greedy.chosen.size(), 1u);
    EXPECT_EQ(r.greedy.nn_2opt.unresolved_edges, 0);
}


TEST(FlightModel, LegTimeFollowsTheTrapezoid)
{
    EXPECT_NEAR(coverage::legTime(0.0, 2.0, 1.0), 0.0, TOL);
    EXPECT_NEAR(coverage::legTime(1.0, 2.0, 1.0), 2.0, TOL);
    EXPECT_NEAR(coverage::legTime(4.0, 2.0, 1.0), 4.0, TOL);
    EXPECT_NEAR(coverage::legTime(10.0, 2.0, 1.0), 7.0, TOL);
}


TEST(FlightModel, LegStateFollowsTheTrapezoid)
{
    for (const double length : {0.5, 1.0, 4.0, 10.0, 37.3}) {
        const double total = coverage::legTime(length, V_MAX, A_MAX);
        const double dt = total / STEPS;
        coverage::LegState last = coverage::legState(length, 0.0, V_MAX, A_MAX);
        EXPECT_NEAR(last.travelled, 0.0, TOL);
        EXPECT_NEAR(last.speed, 0.0, TOL);
        double summed = 0.0;
        double peak = 0.0;
        for (int k = 1; k <= STEPS; ++k) {
            const coverage::LegState now = coverage::legState(length, k * dt, V_MAX, A_MAX);
            EXPECT_GE(now.travelled, last.travelled - TOL);
            EXPECT_LE(now.speed, V_MAX + TOL);
            EXPECT_LE(std::fabs(now.speed - last.speed), A_MAX * dt + TOL);
            EXPECT_LE(std::fabs(now.acceleration), A_MAX + TOL);
            summed += 0.5 * (now.speed + last.speed) * dt;
            peak = std::max(peak, now.speed);
            last = now;
        }
        EXPECT_NEAR(last.travelled, length, TOL);
        EXPECT_NEAR(last.speed, 0.0, TOL);
        EXPECT_NEAR(summed, length, 1e-3 * length);
        EXPECT_NEAR(peak, std::min(V_MAX, std::sqrt(A_MAX * length)), 2.0 * A_MAX * dt);
    }

    // Stay at the end once the leg is over
    const coverage::LegState after = coverage::legState(4.0, 99.0, V_MAX, A_MAX);
    EXPECT_NEAR(after.travelled, 4.0, TOL);
    EXPECT_NEAR(after.speed, 0.0, TOL);
}


TEST(FlightModel, YawChangeTakesTheShortWay)
{
    EXPECT_NEAR(coverage::yawChange(pose(170.0), pose(-170.0)), 20.0 * DEG, TOL);
    EXPECT_NEAR(coverage::yawChange(pose(-170.0), pose(170.0)), 20.0 * DEG, TOL);
    EXPECT_NEAR(coverage::yawChange(pose(0.0), pose(180.0)), 180.0 * DEG, TOL);
}


TEST(FlightModel, TurnsCountCornersAboveTheAngle)
{
    const double limit = 60.0 * DEG;
    auto bend = [](double deg) {
        const Eigen::Vector3d corner(2.0, 0.0, 0.0);
        const Eigen::Vector3d out(std::cos(deg * DEG), std::sin(deg * DEG), 0.0);
        return std::vector<Eigen::Vector3d>{Eigen::Vector3d::Zero(), corner, corner + 3.0 * out};
    };
    EXPECT_EQ(coverage::countTurns({}, limit), 0);
    EXPECT_EQ(coverage::countTurns(bend(0.0), limit), 0);
    EXPECT_EQ(coverage::countTurns(bend(45.0), limit), 0);
    EXPECT_EQ(coverage::countTurns(bend(60.0), limit), 0);
    EXPECT_EQ(coverage::countTurns(bend(61.0), limit), 1);
    EXPECT_EQ(coverage::countTurns(bend(180.0), limit), 1);

    // Check two face diagonals of a grid path, they meet at the limit angle exactly
    EXPECT_EQ(coverage::countTurns({{0, 0, 0}, {1, 1, 0}, {2, 1, 1}}, limit), 0);

    // Repeat the corner, the empty segment must not hide or add a turn
    std::vector<Eigen::Vector3d> repeated = bend(90.0);
    repeated.insert(repeated.begin() + 1, repeated[1]);
    EXPECT_EQ(coverage::countTurns(repeated, limit), 1);
}


TEST(FlightModel, SquareTourTimeAndTurns)
{
    coverage::PlannerConfig cfg = boxConfig(fixture::writeCloud(
        "coverage_test_closed_box.pcd", fixture::hollowBox(BOX_CELLS, 0), BOX_RHO));
    cfg.turn_angle_deg = 60.0;
    coverage::CoveragePlanner planner(cfg);
    std::string error;
    ASSERT_TRUE(planner.prepare(error)) << error;
    const std::vector<std::vector<int>> orders = {{0, 1, 2, 3}, {2, 3, 0, 1}};
    for (const std::vector<int>& order : orders) {
        coverage::TourResult tour;
        tour.ok = true;
        tour.order = order;
        planner.evaluateTour(tour, squareStops(), false);
        EXPECT_NEAR(tour.length_safe, 4.0, TOL);
        EXPECT_NEAR(tour.flight_time, 8.0, TOL);
        EXPECT_NEAR(tour.flight_time_lb, 2.0, TOL);
        EXPECT_EQ(tour.heading_turns, 3);
        EXPECT_EQ(tour.yaw_turns, 2);
        EXPECT_NEAR(tour.yaw_total_deg, 300.0, 1e-6);
    }
}


TEST(FlightTimeline, StopsAtEveryViewpointOfTheSquareTour)
{
    coverage::CoveragePlanner planner(boxConfig(fixture::writeCloud(
        "coverage_test_closed_box.pcd", fixture::hollowBox(BOX_CELLS, 0), BOX_RHO)));
    std::string error;
    ASSERT_TRUE(planner.prepare(error)) << error;
    const std::vector<coverage::Viewpoint> stops = squareStops();
    const std::vector<std::vector<int>> orders = {{0, 1, 2, 3}, {2, 3, 0, 1}};
    for (const std::vector<int>& order : orders) {
        coverage::TourResult tour;
        tour.ok = true;
        tour.order = order;
        planner.evaluateTour(tour, stops, true);
        const coverage::FlightTimeline flight(tour, stops, V_MAX, A_MAX);
        EXPECT_NEAR(flight.duration(), tour.flight_time, TOL);
        EXPECT_NEAR(flight.length(), tour.length_safe, TOL);
        ASSERT_EQ(flight.views().size(), stops.size());

        // Check the start, every stop and the return
        const coverage::FlightSample first = flight.at(0.0);
        const coverage::FlightSample last = flight.at(flight.duration());
        EXPECT_NEAR((first.position - planner.config().start).norm(), 0.0, TOL);
        EXPECT_NEAR((last.position - planner.config().start).norm(), 0.0, TOL);
        EXPECT_EQ(first.reached, 0u);
        EXPECT_EQ(last.reached, stops.size());
        for (size_t i = 0; i < stops.size(); ++i) {
            const coverage::FlightSample s = flight.at(flight.arrival(i));
            EXPECT_NEAR((s.position - stops[i].position).norm(), 0.0, TOL) << i;
            EXPECT_NEAR(s.velocity.norm(), 0.0, TOL) << i;
            EXPECT_NEAR(coverage::yawChange(pose(s.yaw / DEG), stops[i]), 0.0, TOL) << i;
            EXPECT_NEAR(s.pitch, stops[i].pitch, TOL) << i;
            EXPECT_EQ(s.reached, i + 1) << i;
            EXPECT_EQ(flight.at(flight.arrival(i) - 0.01).reached, i) << i;
        }
    }
}


TEST(FlightTimeline, KeepsThePathAndTheSpeedOnABentLeg)
{
    const Eigen::Vector3d a(0.0, 0.0, 0.0);
    const Eigen::Vector3d corner(3.0, 0.0, 0.0);
    const Eigen::Vector3d b(3.0, 4.0, 0.0);
    std::vector<coverage::Viewpoint> stops = {pose(0.0)};
    stops[0].position = b;
    coverage::TourResult tour;
    tour.ok = true;
    tour.order = {0, 1};
    tour.legs = {{a, corner, b}, {b, a}};
    const coverage::FlightTimeline flight(tour, stops, V_MAX, A_MAX);
    EXPECT_NEAR(flight.length(), 12.0, TOL);
    EXPECT_NEAR(flight.duration(),
                coverage::legTime(7.0, V_MAX, A_MAX) + coverage::legTime(5.0, V_MAX, A_MAX), TOL);
    const double dt = flight.duration() / STEPS;
    coverage::FlightSample last = flight.at(0.0);
    for (int k = 1; k <= STEPS; ++k) {
        const coverage::FlightSample s = flight.at(k * dt);
        EXPECT_LE(s.velocity.norm(), V_MAX + TOL);
        EXPECT_LE((s.position - last.position).norm(), V_MAX * dt + TOL);
        if (s.reached == 0) {
            const bool on_first = std::fabs(s.position.y()) < TOL && s.position.x() < 3.0 + TOL;
            const bool on_second = std::fabs(s.position.x() - 3.0) < TOL;
            EXPECT_TRUE(on_first || on_second) << s.position.transpose();
            EXPECT_EQ(s.passed, s.travelled < 3.0 ? 1u : 2u);
        }
        last = s;
    }
}


TEST(FlightTimeline, LooksAheadOnABentLegOnly)
{
    const Eigen::Vector3d a(0.0, 0.0, 0.0);
    const Eigen::Vector3d corner(6.0, 0.0, 0.0);
    const Eigen::Vector3d b(6.0, 8.0, 0.0);
    std::vector<coverage::Viewpoint> stops = {pose(0.0)};
    stops[0].position = b;
    coverage::TourResult tour;
    tour.ok = true;
    tour.order = {0, 1};
    tour.legs = {{a, corner, b}, {b, a}};
    const coverage::FlightTimeline flight(tour, stops, V_MAX, A_MAX);
    for (int k = 0; k <= STEPS; ++k) {
        const coverage::FlightSample s = flight.at(k * flight.duration() / STEPS);
        const double reach = s.travelled + coverage::LOOK_AHEAD;
        EXPECT_EQ(s.bent, reach < 14.0) << s.travelled;
        if (!s.bent)
            continue;
        const Eigen::Vector3d expected =
            reach < 6.0 ? Eigen::Vector3d(reach, 0.0, 0.0) : Eigen::Vector3d(6.0, reach - 6.0, 0.0);
        EXPECT_NEAR((s.ahead - expected).norm(), 0.0, TOL) << s.travelled;
    }
}


TEST(FlightTimeline, TurnsTheShortWay)
{
    std::vector<coverage::Viewpoint> stops = {pose(170.0), pose(-170.0)};
    stops[0].position = Eigen::Vector3d(4.0, 0.0, 0.0);
    stops[1].position = Eigen::Vector3d(4.0, 4.0, 0.0);
    stops[1].pitch = 20.0 * DEG;
    const Eigen::Vector3d start(0.0, 0.0, 0.0);
    coverage::TourResult tour;
    tour.ok = true;
    tour.order = {0, 1, 2};
    tour.legs = {{start, stops[0].position},
                 {stops[0].position, stops[1].position},
                 {stops[1].position, start}};
    const coverage::FlightTimeline flight(tour, stops, V_MAX, A_MAX);
    const double half = 0.5 * (flight.arrival(0) + flight.arrival(1));
    const coverage::FlightSample middle = flight.at(half);
    EXPECT_NEAR(coverage::yawChange(pose(middle.yaw / DEG), pose(180.0)), 0.0, 1e-6);
    EXPECT_NEAR(middle.pitch, 10.0 * DEG, 1e-6);

    // Hold the first angles before the first stop, the last ones on the way back
    EXPECT_NEAR(coverage::yawChange(pose(flight.at(0.5).yaw / DEG), stops[0]), 0.0, TOL);
    EXPECT_NEAR(coverage::yawChange(pose(flight.at(flight.duration()).yaw / DEG), stops[1]), 0.0,
                TOL);
}
