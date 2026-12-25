/* =========================================================================
    test_joint_search.cpp, flight time without stops, the search for
    viewpoints and tour together and its exact optimum

    1. Leg cost
       - A straight pass costs nothing, a turn back costs one full stop, the
         start always costs one
       - Without speed at the photos the tour time is the length plus one
         stop distance per node, over the top speed
       - Time lost at a corner bounds a flown corner of constant acceleration
       - A long camera turn sets the leg time, the yaw takes the short way
       - The same tour backwards takes the same time
       - A leg through the structure costs extra, also a leg of the start

    2. Exact optimum
       - Equals the best tour over every cover and every order
       - A viewpoint nobody needs can still save time, three small corners
         instead of a turn back

    3. Joint search
       - Every plan is a cover with a tour from the start, its reported time
         is the time of its tour and its cost never exceeds the start plan
       - Same seed, same plan
       - Reaches the exact optimum on small instances
       - Keeps the viewpoints when it may only reorder them
       - The coverage weight pays for viewpoints that see more fine cells
   ========================================================================= */
#include "cloud_fixture.hpp"
#include "cover_fixture.hpp"
#include "coverage_path_planning/config.hpp"
#include "coverage_path_planning/leg_cost.hpp"
#include "coverage_path_planning/safe_path.hpp"
#include "coverage_path_planning/set_cover.hpp"
#include "coverage_path_planning/flight_model.hpp"
#include "coverage_path_planning/joint_search.hpp"
#include "coverage_path_planning/joint_solver.hpp"
#include "coverage_path_planning/surface_model.hpp"

#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <gtest/gtest.h>

namespace {

constexpr double TOL = 1e-9;
constexpr double DEG = M_PI / 180.0;


/* =========================================================================
    Limits of the tests and viewpoints given by position and yaw
   ========================================================================= */
coverage::MotionLimits limitsWithPhotoSpeed(double photo_speed)
{
    coverage::MotionLimits limits;
    limits.v_max = 2.0;
    limits.a_max = 1.0;
    limits.photo_speed = photo_speed;
    limits.camera_rate = 60.0 * DEG;
    return limits;
}


coverage::Viewpoint viewAt(double x, double y, double z, double yaw_deg)
{
    coverage::Viewpoint v;
    v.position = Eigen::Vector3d(x, y, z);
    v.yaw = yaw_deg * DEG;
    return v;
}


// Return the greedy cover in selection order, the start node first
std::vector<int> greedyPlan(const fixture::PlanInstance& inst, int start_node)
{
    std::vector<int> order = {start_node};
    for (const int j : coverage::greedyLazy(inst.matrix).chosen)
        order.push_back(j);
    return order;
}


// Return the viewpoints of a plan in ascending order
std::vector<int> chosenOf(const std::vector<int>& order)
{
    std::vector<int> chosen(order.begin() + 1, order.end());
    std::sort(chosen.begin(), chosen.end());
    return chosen;
}


// Return the least tour time over every cover and every order
double bruteForceTime(const fixture::PlanInstance& inst, const coverage::LegCost& cost)
{
    double best = 1e300;
    const int n = inst.matrix.cols;
    for (int mask = 1; mask < (1 << n); ++mask) {
        std::vector<int> chosen;
        for (int j = 0; j < n; ++j) {
            if ((mask >> j) & 1)
                chosen.push_back(j);
        }
        if (!coverage::isCover(inst.matrix, chosen))
            continue;
        do {
            std::vector<int> order = {cost.startNode()};
            order.insert(order.end(), chosen.begin(), chosen.end());
            best = std::min(best, cost.tourTime(order));
        } while (std::next_permutation(chosen.begin(), chosen.end()));
    }
    return best;
}

}  // namespace


TEST(LegCost, CornerCostsBetweenNothingAndOneStop)
{
    const coverage::MotionLimits limits = limitsWithPhotoSpeed(2.0);
    const double stop = limits.v_max / limits.a_max;
    const double r = 20.0;
    for (const double turn : {0.0, 30.0, 60.0, 90.0, 135.0, 180.0}) {
        const std::vector<coverage::Viewpoint> views = {
            viewAt(-r, 0.0, 0.0, 0.0), viewAt(0.0, 0.0, 0.0, 0.0),
            viewAt(r * std::cos(turn * DEG), r * std::sin(turn * DEG), 0.0, 0.0)};
        const coverage::LegCost cost(views, Eigen::Vector3d(0.0, 0.0, 50.0), limits, nullptr);
        const double half = std::sin(0.5 * turn * DEG);
        EXPECT_NEAR(cost.cornerTime(0, 1, 2), stop * half * half, TOL) << turn;

        // Fly the corner with constant acceleration, it must not take longer
        EXPECT_LE(stop * half * half * half, cost.cornerTime(0, 1, 2) + TOL) << turn;
        EXPECT_NEAR(cost.cornerTime(0, cost.startNode(), 2), stop, TOL);
    }
}


TEST(LegCost, SlowPhotosCostAsMuchAsBrakingAndSpeedingUp)
{
    const std::vector<coverage::Viewpoint> views = {
        viewAt(-9.0, 0.0, 0.0, 0.0), viewAt(0.0, 0.0, 0.0, 0.0), viewAt(9.0, 0.0, 0.0, 0.0)};
    for (const double photo : {0.0, 0.5, 1.0, 1.5, 2.0}) {
        const coverage::MotionLimits limits = limitsWithPhotoSpeed(photo);
        const coverage::LegCost cost(views, Eigen::Vector3d(0.0, 0.0, 50.0), limits, nullptr);
        const double ramp = (limits.v_max - photo) / limits.a_max;
        const double length = (limits.v_max + photo) * ramp;
        EXPECT_NEAR(cost.cornerTime(0, 1, 2), 2.0 * ramp - length / limits.v_max, TOL) << photo;
    }
}


TEST(LegCost, StopAtEveryPhotoGivesTheJointObjective)
{
    const fixture::PlanInstance inst = fixture::randomInstance(12, 8, 60.0, 3);
    coverage::MotionLimits limits = limitsWithPhotoSpeed(0.0);
    limits.camera_rate = 1e9;
    const coverage::LegCost cost(inst.views, inst.start, limits, nullptr);
    const std::vector<int> order = {cost.startNode(), 3, 7, 1, 9, 4};
    double length = 0.0;
    for (size_t i = 0; i < order.size(); ++i)
        length += cost.distance(order[i], order[(i + 1) % order.size()]);
    const double lambda = limits.v_max * limits.v_max / limits.a_max;
    EXPECT_NEAR(cost.tourTime(order), (length + lambda * double(order.size())) / limits.v_max, TOL);
}


TEST(LegCost, CameraTurnSetsTheTimeOfAShortLeg)
{
    const coverage::MotionLimits limits = limitsWithPhotoSpeed(2.0);
    std::vector<coverage::Viewpoint> views = {
        viewAt(0.0, 0.0, 0.0, 170.0), viewAt(2.0, 0.0, 0.0, -130.0), viewAt(4.0, 0.0, 0.0, -130.0)};
    views[2].pitch = -80.0 * DEG;
    const coverage::LegCost cost(views, Eigen::Vector3d(50.0, 0.0, 0.0), limits, nullptr);
    EXPECT_NEAR(cost.moveTime(0, 1), 1.875 * 60.0 / 60.0, TOL);
    EXPECT_NEAR(cost.moveTime(1, 2), 1.875 * 80.0 / 60.0, TOL);
    EXPECT_NEAR(cost.moveTime(0, cost.startNode()), 25.0, TOL);
}


TEST(LegCost, BackwardsTakesTheSameTime)
{
    const fixture::PlanInstance inst = fixture::randomInstance(20, 9, 30.0, 5);
    const coverage::LegCost cost(inst.views, inst.start, limitsWithPhotoSpeed(1.6), nullptr);
    std::vector<int> order = {cost.startNode(), 2, 19, 4, 8, 11, 0, 15};
    const double forward = cost.tourTime(order);
    std::reverse(order.begin() + 1, order.end());
    EXPECT_NEAR(cost.tourTime(order), forward, TOL);

    // Read a run of the tour and check it against the sum of its parts
    const std::vector<int> run = {2, 19, 4, 8, 11};
    const double parts = cost.cornerTime(2, 19, 4) + cost.moveTime(19, 4) +
                         cost.cornerTime(19, 4, 8) + cost.moveTime(4, 8) +
                         cost.cornerTime(4, 8, 11);
    EXPECT_NEAR(cost.runTime(run.data(), int(run.size())), parts, TOL);
}


TEST(LegCost, LegThroughTheStructureCostsExtra)
{
    coverage::PlannerConfig cfg;
    cfg.cloud_path = fixture::writeCloud("coverage_test_leg_box.pcd",
                                         fixture::hollowBox(60, 0), 0.2);
    cfg.voxel_size = 0.2;
    cfg.start = Eigen::Vector3d(-5.0, 6.1, 6.1);
    cfg.path_clearance = 1.1;
    coverage::SurfaceModel model;
    std::string error;
    ASSERT_TRUE(model.load(cfg, error)) << error;
    coverage::PathGrid grid;
    grid.build(model, cfg);

    // Keep one leg outside, send one through the box and let one graze a face
    const std::vector<coverage::Viewpoint> views = {
        viewAt(-4.0, 2.0, 6.0, 0.0), viewAt(-4.0, 10.0, 6.0, 0.0), viewAt(16.0, 10.0, 6.0, 0.0),
        viewAt(16.0, -0.6, 6.0, 0.0), viewAt(-4.0, -0.6, 6.0, 0.0)};
    const coverage::LegCost cost(views, cfg.start, limitsWithPhotoSpeed(2.0), &grid);
    EXPECT_TRUE(grid.segmentOpen(views[0].position, views[1].position));
    EXPECT_FALSE(grid.segmentOpen(views[1].position, views[2].position));
    EXPECT_FALSE(grid.segmentOpen(views[3].position, views[4].position));
    EXPECT_FALSE(grid.segmentBlocked(views[3].position, views[4].position));
    EXPECT_NEAR(cost.moveTime(0, 1), 4.0, TOL);
    EXPECT_NEAR(cost.moveTime(1, 2), 10.0 + coverage::config::BLOCKED_LEG_TIME, TOL);

    // Let a leg of the start graze a closed cell, but not cut the structure
    const double way = cost.distance(cost.startNode(), 2) / 2.0;
    EXPECT_NEAR(cost.moveTime(cost.startNode(), 2), way + coverage::config::BLOCKED_LEG_TIME, TOL);
    EXPECT_NEAR(cost.moveTime(cost.startNode(), 4), cost.distance(cost.startNode(), 4) / 2.0, TOL);

    // Refuse the inside of the box and everything outside the grid
    EXPECT_FALSE(grid.segmentOpen(Eigen::Vector3d(6.1, 6.1, 6.1), Eigen::Vector3d(6.1, 7.1, 6.1)));
    EXPECT_FALSE(grid.segmentOpen(views[0].position, Eigen::Vector3d(-400.0, 2.0, 6.0)));
}


TEST(JointTour, EqualsTheBestCoverAndOrder)
{
    for (uint64_t seed = 1; seed <= 12; ++seed) {
        const fixture::PlanInstance inst = fixture::randomInstance(7, 6, 25.0, seed);
        for (const double photo : {2.0, 1.0}) {
            const coverage::LegCost cost(inst.views, inst.start, limitsWithPhotoSpeed(photo),
                                         nullptr);
            coverage::JointTour best;
            std::string error;
            ASSERT_TRUE(coverage::solveJointTour(inst.matrix, cost, best, error)) << error;
            EXPECT_NEAR(best.time, bruteForceTime(inst, cost), 1e-9) << seed;
            EXPECT_NEAR(best.time, cost.tourTime(best.order), 1e-9) << seed;
            EXPECT_EQ(best.order.front(), cost.startNode());
            EXPECT_TRUE(coverage::isCover(inst.matrix, chosenOf(best.order)));
        }
    }
}


TEST(JointTour, ViewpointNobodyNeedsCanSaveTime)
{
    // Place three viewpoints on half a hexagon far from the start, the middle one sees all
    const double e = 0.2;
    const double far = 200.0;
    fixture::PlanInstance inst;
    inst.views = {viewAt(far, 0.0, 0.0, 0.0),
                  viewAt(far + e * std::cos(60.0 * DEG), e * std::sin(60.0 * DEG), 0.0, 0.0),
                  viewAt(far, 2.0 * e * std::sin(60.0 * DEG), 0.0, 0.0)};
    inst.matrix = fixture::fromColumns(2, {{0}, {0, 1}, {1}});
    const coverage::LegCost cost(inst.views, inst.start, limitsWithPhotoSpeed(2.0), nullptr);
    coverage::JointTour best;
    std::string error;
    ASSERT_TRUE(coverage::solveJointTour(inst.matrix, cost, best, error)) << error;
    EXPECT_EQ(chosenOf(best.order), std::vector<int>({0, 1, 2}));
    EXPECT_LT(best.time, cost.tourTime({cost.startNode(), 1}));
    EXPECT_LT(best.time, cost.tourTime({cost.startNode(), 0, 2}));
}


TEST(JointTour, RefusesTooManyCandidates)
{
    const int n = coverage::config::JOINT_TOUR_MAX_CANDIDATES + 1;
    const fixture::PlanInstance inst = fixture::randomInstance(n, 5, 25.0, 1);
    const coverage::LegCost cost(inst.views, inst.start, limitsWithPhotoSpeed(2.0), nullptr);
    coverage::JointTour best;
    std::string error;
    EXPECT_FALSE(coverage::solveJointTour(inst.matrix, cost, best, error));
    EXPECT_FALSE(error.empty());
}


TEST(JointSearch, KeepsACoverAndNeverEndsAboveTheStartPlan)
{
    for (uint64_t seed = 1; seed <= 6; ++seed) {
        const fixture::PlanInstance inst = fixture::randomInstance(80, 50, 40.0, seed);
        const coverage::LegCost cost(inst.views, inst.start, limitsWithPhotoSpeed(1.5), nullptr);
        const std::vector<int> start = greedyPlan(inst, cost.startNode());
        double last = cost.tourTime(start);
        for (const int64_t moves : {0, 1, 50, 20000}) {
            coverage::JointSearchOptions opt;
            opt.moves = moves;
            const coverage::JointPlan plan =
                coverage::searchJoint(inst.matrix, nullptr, cost, start, opt, seed);
            ASSERT_TRUE(plan.ok);
            EXPECT_TRUE(coverage::isCover(inst.matrix, chosenOf(plan.order)));
            EXPECT_EQ(plan.order.front(), cost.startNode());
            const std::vector<int> chosen = chosenOf(plan.order);
            EXPECT_TRUE(std::adjacent_find(chosen.begin(), chosen.end()) == chosen.end());
            EXPECT_NEAR(plan.start_time, cost.tourTime(start), TOL);
            EXPECT_NEAR(plan.time, cost.tourTime(plan.order), TOL);
            EXPECT_LE(plan.time, plan.start_time + TOL);
            EXPECT_TRUE(moves > 0 || plan.order == start);
            last = plan.time;
        }
        EXPECT_LT(last, 0.8 * cost.tourTime(start)) << seed;
    }
}


TEST(JointSearch, SameSeedGivesTheSamePlan)
{
    const fixture::PlanInstance inst = fixture::randomInstance(80, 50, 40.0, 2);
    const coverage::LegCost cost(inst.views, inst.start, limitsWithPhotoSpeed(2.0), nullptr);
    const std::vector<int> start = greedyPlan(inst, cost.startNode());
    coverage::JointSearchOptions opt;
    opt.moves = 5000;
    const coverage::JointPlan a = coverage::searchJoint(inst.matrix, nullptr, cost, start, opt, 7);
    const coverage::JointPlan b = coverage::searchJoint(inst.matrix, nullptr, cost, start, opt, 7);
    const coverage::JointPlan c = coverage::searchJoint(inst.matrix, nullptr, cost, start, opt, 8);
    EXPECT_EQ(a.order, b.order);
    EXPECT_EQ(a.accepted, b.accepted);
    EXPECT_NE(a.accepted, c.accepted);
}


TEST(JointSearch, ReachesTheOptimumOfSmallInstances)
{
    for (uint64_t seed = 1; seed <= 20; ++seed) {
        const fixture::PlanInstance inst = fixture::randomInstance(11, 8, 25.0, seed);
        const coverage::LegCost cost(inst.views, inst.start, limitsWithPhotoSpeed(2.0), nullptr);
        coverage::JointTour best;
        std::string error;
        ASSERT_TRUE(coverage::solveJointTour(inst.matrix, cost, best, error)) << error;
        coverage::JointSearchOptions opt;
        opt.moves = 40000;
        const coverage::JointPlan plan = coverage::searchJoint(
            inst.matrix, nullptr, cost, greedyPlan(inst, cost.startNode()), opt, seed);
        EXPECT_GE(plan.time, best.time - TOL) << seed;
        EXPECT_LE(plan.time, 1.001 * best.time) << seed;
    }
}


TEST(JointSearch, OrderOnlyKeepsTheViewpoints)
{
    const fixture::PlanInstance inst = fixture::randomInstance(80, 50, 40.0, 4);
    const coverage::LegCost cost(inst.views, inst.start, limitsWithPhotoSpeed(2.0), nullptr);
    const std::vector<int> start = greedyPlan(inst, cost.startNode());
    coverage::JointSearchOptions opt;
    opt.moves = 20000;
    opt.change_viewpoints = false;
    const coverage::JointPlan plan =
        coverage::searchJoint(inst.matrix, nullptr, cost, start, opt, 1);
    EXPECT_EQ(chosenOf(plan.order), chosenOf(start));
    EXPECT_LT(plan.time, plan.start_time);
}


TEST(JointSearch, CoverageWeightPaysForFineCells)
{
    // Let the far viewpoint see every fine cell and the near one a tenth of them
    fixture::PlanInstance inst;
    inst.views = {viewAt(4.0, 0.0, 0.0, 0.0), viewAt(12.0, 0.0, 0.0, 0.0)};
    inst.matrix = fixture::fromColumns(1, {{0}, {0}});
    coverage::DetailCover detail;
    detail.matrix = fixture::fromColumns(3, {{0}, {0, 1}});
    detail.cells = {100, 800, 100};
    const coverage::LegCost cost(inst.views, inst.start, limitsWithPhotoSpeed(2.0), nullptr);
    coverage::JointSearchOptions opt;
    opt.moves = 2000;
    opt.coverage_weight = 0.01;
    const std::vector<int> start = {cost.startNode(), 0};
    const coverage::JointPlan cheap =
        coverage::searchJoint(inst.matrix, &detail, cost, start, opt, 1);
    EXPECT_EQ(chosenOf(cheap.order), std::vector<int>({0}));
    EXPECT_NEAR(cheap.unseen, 90.0, TOL);
    opt.coverage_weight = 1.0;
    const coverage::JointPlan full =
        coverage::searchJoint(inst.matrix, &detail, cost, start, opt, 1);
    EXPECT_EQ(chosenOf(full.order).back(), 1);
    EXPECT_NEAR(full.unseen, 10.0, TOL);
    EXPECT_NEAR(full.start_unseen, 90.0, TOL);
}
