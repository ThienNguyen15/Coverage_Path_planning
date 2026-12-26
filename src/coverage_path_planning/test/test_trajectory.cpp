/* =========================================================================
    test_trajectory.cpp, distance to the surface and the smooth flight
    through the viewpoints

    1. Distance field
       - Close to the exact distance near a surface, flat beyond its limit
       - The gradient is the slope of the returned value
       - The ground counts as a surface

    2. Trajectory cost
       - The gradient matches central differences in every variable

    3. Smooth flight
       - Meets every viewpoint and starts and ends at rest, position, speed
         and acceleration are continuous
       - Keeps the speed, acceleration, photo and camera limits, read by
         differences of the positions
       - On a straight row of viewpoints it takes the time of one stop more
         than the flight at the top speed, up to a small share
       - Keeps its distance to a corner of the box and follows a detour
         around it, stays off the inside
   ========================================================================= */
#include "cloud_fixture.hpp"
#include "coverage_path_planning/config.hpp"
#include "coverage_path_planning/safe_path.hpp"
#include "coverage_path_planning/trajectory.hpp"
#include "coverage_path_planning/flight_model.hpp"
#include "coverage_path_planning/surface_model.hpp"
#include "coverage_path_planning/distance_field.hpp"
#include "coverage_path_planning/trajectory_cost.hpp"

#include <cmath>
#include <random>
#include <string>
#include <vector>
#include <algorithm>
#include <gtest/gtest.h>

namespace {

constexpr double TOL = 1e-6;
constexpr double DEG = M_PI / 180.0;
constexpr double CLEARANCE = 1.0;
constexpr double FAR = 60.0;                    // metres between the box and free flights


/* =========================================================================
    Closed box with its path grid, shared by every test
   ========================================================================= */
class SmoothFlight : public ::testing::Test {
protected:
    void SetUp() override
    {
        cfg_.cloud_path = fixture::writeCloud("coverage_test_smooth_box.pcd",
                                              fixture::hollowBox(60, 0), 0.2);
        cfg_.voxel_size = 0.2;
        cfg_.start = Eigen::Vector3d(-5.0, 6.1, 6.1);
        cfg_.path_clearance = 1.1;
        std::string error;
        ASSERT_TRUE(model_.load(cfg_, error)) << error;
        grid_.build(model_, cfg_);
    }

    // Return a random walk of viewpoints beside the box, first and last node at the start
    static coverage::FlightRequest randomRequest(int stops, uint64_t seed)
    {
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> u(-1.0, 1.0);
        coverage::FlightRequest request;
        Eigen::Vector3d p(-FAR, 0.0, 0.0);
        request.nodes.push_back(p);
        for (int i = 0; i < stops; ++i) {
            p += Eigen::Vector3d(4.0 * u(rng), 4.0 * u(rng), 2.0 * u(rng));
            request.nodes.push_back(p);
        }
        request.nodes.push_back(request.nodes.front());
        request.camera_change.assign(request.nodes.size() - 1, 0.0);
        for (size_t l = 1; l + 1 < request.camera_change.size(); ++l)
            request.camera_change[l] = 1.2 * std::fabs(u(rng));
        request.detours.resize(request.nodes.size() - 1);
        return request;
    }

    coverage::PlannerConfig cfg_;
    coverage::SurfaceModel model_;
    coverage::PathGrid grid_;
    coverage::MotionLimits limits_;
};

}  // namespace


TEST_F(SmoothFlight, FieldFollowsTheDistance)
{
    coverage::DistanceField field(model_, cfg_, 1.6);
    std::mt19937_64 rng(3);
    std::uniform_real_distribution<double> u(-3.0, 15.0);
    int near = 0;
    for (int k = 0; k < 4000; ++k) {
        const Eigen::Vector3d p(u(rng), u(rng), u(rng));
        Eigen::Vector3d gradient;
        const double d = field.at(p, gradient);
        const double exact = field.exact(p);
        EXPECT_LE(d, 1.6 + TOL);
        if (exact < 1.1) {
            EXPECT_NEAR(d, exact, 0.12) << p.transpose();
            ++near;

            // Compare the gradient with differences inside the same lattice cell
            const double step = 1e-6;
            for (int a = 0; a < 3; ++a) {
                Eigen::Vector3d q = p;
                Eigen::Vector3d unused;
                q[a] += step;
                EXPECT_NEAR((field.at(q, unused) - d) / step, gradient[a], 1e-3);
            }
        }
        if (exact > 2.6) {
            EXPECT_NEAR(d, 1.6, TOL);
            EXPECT_NEAR(gradient.norm(), 0.0, TOL);
        }
    }
    EXPECT_GT(near, 200);
}


TEST_F(SmoothFlight, FieldSeesTheGround)
{
    cfg_.has_ground = true;
    cfg_.ground_z = -4.0;
    coverage::DistanceField field(model_, cfg_, 1.6);
    Eigen::Vector3d gradient;
    EXPECT_NEAR(field.at(Eigen::Vector3d(-30.0, 2.0, -3.3), gradient), 0.7, TOL);
    EXPECT_NEAR((gradient - Eigen::Vector3d::UnitZ()).norm(), 0.0, TOL);
    EXPECT_NEAR(field.exact(Eigen::Vector3d(-30.0, 2.0, -3.3)), 0.7, TOL);
}


TEST_F(SmoothFlight, CostGradientMatchesDifferences)
{
    // Lead the flight along a face of the box, tight limits switch every penalty on
    coverage::FlightRequest request = randomRequest(12, 4);
    for (Eigen::Vector3d& p : request.nodes)
        p = Eigen::Vector3d(-1.1, 6.0, 6.0) + 0.6 * (p - Eigen::Vector3d(-FAR, 0.0, 0.0));
    limits_.photo_speed = 0.6;
    coverage::DistanceField field(model_, cfg_, 1.6);
    coverage::TrajectoryCost cost(request, limits_, CLEARANCE, field);
    Eigen::VectorXd x = cost.startPoint();
    std::mt19937_64 rng(1);
    std::uniform_real_distribution<double> u(-0.2, 0.2);
    for (Eigen::Index i = 0; i < x.size(); ++i)
        x[i] += u(rng);
    Eigen::VectorXd gradient;
    cost.evaluate(x, gradient);
    ASSERT_EQ(gradient.size(), x.size());
    const double scale = gradient.cwiseAbs().maxCoeff();
    EXPECT_GT(scale, 1.0);
    for (Eigen::Index i = 0; i < x.size(); ++i) {
        const double step = 1e-6;
        Eigen::VectorXd unused;
        Eigen::VectorXd shifted = x;
        shifted[i] += step;
        const double above = cost.evaluate(shifted, unused);
        shifted[i] -= 2.0 * step;
        const double below = cost.evaluate(shifted, unused);
        EXPECT_NEAR((above - below) / (2.0 * step), gradient[i], 2e-5 * scale) << i;
    }
}


TEST_F(SmoothFlight, KeepsEveryLimitAndMeetsTheViewpoints)
{
    for (const double photo : {2.0, 0.8}) {
        const coverage::FlightRequest request = randomRequest(25, 11);
        limits_.photo_speed = photo;
        coverage::DistanceField field(model_, cfg_, 1.6);
        coverage::FlightTrajectory flight;
        coverage::TrajectoryStats stats;
        std::string error;
        ASSERT_TRUE(coverage::fitTrajectory(request, limits_, CLEARANCE, field, flight, stats,
                                            error)) << error;
        ASSERT_EQ(flight.legCount(), request.nodes.size() - 1);

        // Meet every viewpoint, at rest at both ends
        for (size_t l = 0; l < flight.legCount(); ++l) {
            const coverage::FlightState s = flight.at(flight.legBegin(l));
            EXPECT_NEAR((s.position - request.nodes[l]).norm(), 0.0, TOL) << l;
            EXPECT_LE(s.velocity.norm(), (l > 0 ? photo : 0.0) + TOL) << l;
            const double time = flight.legBegin(l + 1) - flight.legBegin(l);
            EXPECT_LE(coverage::cameraTurnTime(request.camera_change[l], limits_.camera_rate),
                      time + TOL);
        }
        EXPECT_NEAR(flight.at(0.0).velocity.norm(), 0.0, TOL);
        const coverage::FlightState last = flight.at(flight.duration());
        EXPECT_NEAR(last.velocity.norm(), 0.0, TOL);
        EXPECT_NEAR((last.position - request.nodes.back()).norm(), 0.0, TOL);

        // Read speed and acceleration from the positions alone
        const double dt = 0.004;
        double top_speed = 0.0;
        for (double t = dt; t < flight.duration() - dt; t += dt) {
            const Eigen::Vector3d a = flight.at(t - dt).position;
            const Eigen::Vector3d b = flight.at(t).position;
            const Eigen::Vector3d c = flight.at(t + dt).position;
            const Eigen::Vector3d speed = (c - a) / (2.0 * dt);
            EXPECT_LE(speed.norm(), limits_.v_max + 1e-4);
            EXPECT_LE(((a - 2.0 * b + c) / (dt * dt)).norm(), limits_.a_max + 1e-3);
            EXPECT_NEAR((flight.at(t).velocity - speed).norm(), 0.0, 1e-4);
            top_speed = std::max(top_speed, speed.norm());
        }
        EXPECT_GT(top_speed, 0.5 * limits_.v_max);

        // Read the same limits from the check of the benchmark
        const coverage::FlightCheck check =
            coverage::checkTrajectory(flight, request, limits_, field, &grid_);
        EXPECT_LE(check.max_speed, limits_.v_max + TOL);
        EXPECT_LE(check.max_acceleration, limits_.a_max + TOL);
        EXPECT_LE(check.max_photo_speed, photo + TOL);
        EXPECT_LE(check.max_camera_rate, limits_.camera_rate + TOL);
        EXPECT_LE(check.viewpoint_error, TOL);
        EXPECT_GE(check.length, 0.0);
    }
}


TEST_F(SmoothFlight, StraightRowCostsOneStop)
{
    coverage::FlightRequest request;
    for (int i = 0; i <= 10; ++i)
        request.nodes.emplace_back(-FAR, 6.0 * i, 0.0);
    request.camera_change.assign(10, 0.0);
    request.detours.resize(10);
    coverage::DistanceField field(model_, cfg_, 1.6);
    coverage::FlightTrajectory flight;
    coverage::TrajectoryStats stats;
    std::string error;
    ASSERT_TRUE(coverage::fitTrajectory(request, limits_, CLEARANCE, field, flight, stats, error))
        << error;
    const double least = 60.0 / limits_.v_max + limits_.v_max / limits_.a_max;
    EXPECT_GE(flight.duration(), least - TOL);
    EXPECT_LE(flight.duration(), 1.05 * least);
}


TEST_F(SmoothFlight, KeepsItsDistanceToTheBox)
{
    // Pass an edge of the box so closely that the straight leg would break the clearance
    coverage::FlightRequest request;
    request.nodes = {Eigen::Vector3d(-5.0, 6.0, 6.0), Eigen::Vector3d(-4.0, -1.0, 6.0),
                     Eigen::Vector3d(4.0, -4.0, 6.0), Eigen::Vector3d(-3.0, 3.0, 6.0),
                     Eigen::Vector3d(-5.0, 6.0, 6.0)};
    request.camera_change.assign(4, 0.0);
    request.detours.resize(4);
    coverage::DistanceField field(model_, cfg_, 1.6);
    coverage::FlightTrajectory flight;
    coverage::TrajectoryStats stats;
    std::string error;
    double straight = 1e9;
    for (int k = 0; k <= 200; ++k) {
        const double u = k / 200.0;
        straight = std::min(straight, field.exact((1.0 - u) * request.nodes[2] +
                                                  u * request.nodes[3]));
    }
    ASSERT_LT(straight, 0.8 * CLEARANCE);
    ASSERT_TRUE(coverage::fitTrajectory(request, limits_, CLEARANCE, field, flight, stats, error))
        << error;
    const coverage::FlightCheck check =
        coverage::checkTrajectory(flight, request, limits_, field, &grid_);
    EXPECT_GE(check.min_distance, CLEARANCE);
    EXPECT_EQ(check.closed_samples, 0);
}


TEST_F(SmoothFlight, FollowsADetourAroundTheBox)
{
    // Fly from one side of the box to the other, the grid path gives the bends
    coverage::FlightRequest request;
    const Eigen::Vector3d left(-4.0, 6.0, 6.0);
    const Eigen::Vector3d right(16.0, 6.0, 6.0);
    request.nodes = {cfg_.start, left, right, cfg_.start};
    request.camera_change.assign(3, 0.0);
    request.detours.resize(3);
    for (size_t l = 0; l < 3; ++l) {
        if (!grid_.segmentBlocked(request.nodes[l], request.nodes[l + 1]))
            continue;
        bool ok = false;
        std::vector<Eigen::Vector3d> path;
        grid_.pathLength(request.nodes[l], request.nodes[l + 1], &path, ok);
        ASSERT_TRUE(ok);
        request.detours[l].assign(path.begin() + 1, path.end() - 1);
    }
    ASSERT_FALSE(request.detours[1].empty());
    coverage::DistanceField field(model_, cfg_, 1.6);
    coverage::FlightTrajectory flight;
    coverage::TrajectoryStats stats;
    std::string error;
    ASSERT_TRUE(coverage::fitTrajectory(request, limits_, CLEARANCE, field, flight, stats, error))
        << error;
    const coverage::FlightCheck check =
        coverage::checkTrajectory(flight, request, limits_, field, &grid_);
    EXPECT_GE(check.min_distance, CLEARANCE);
    EXPECT_EQ(check.closed_samples, 0);
    EXPECT_LE(check.max_speed, limits_.v_max + TOL);
    EXPECT_LE(check.max_acceleration, limits_.a_max + TOL);
}
