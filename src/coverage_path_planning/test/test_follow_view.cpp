/* =========================================================================
    test_follow_view.cpp, camera rig of the RViz viewer

    1. Overview
       - RViz draws from the point the rig plans
       - Every corner of the box lies inside the view
       - The camera stands on the side of the start point

    2. Follow mode
       - In free space the camera trails the UAV at the distance of the view
       - The UAV stays near the centre of the view at any playback rate
       - A wall behind the UAV pulls the camera in front of the wall
       - On a bent leg the camera looks along the path, a climb holds the
         heading
       - A half turn of the UAV turns the camera smoothly and without
         overshoot, a jump of the UAV never makes the camera jump
   ========================================================================= */
#include "cloud_fixture.hpp"
#include "coverage_path_planning/config.hpp"
#include "coverage_path_planning/follow_view.hpp"
#include "coverage_path_planning/surface_model.hpp"

#include <cmath>
#include <string>
#include <algorithm>
#include <gtest/gtest.h>

namespace {

constexpr int BOX_CELLS = 60;                   // box edge in cells of BOX_RHO metres
constexpr double BOX_RHO = 0.2;
constexpr double DT = 0.01;                     // period of the viewer timer
constexpr int SETTLE = 2000;                    // steps until every spring is at rest
constexpr double V_MAX = 2.0;
const Eigen::Vector3d BOX_CENTRE(6.0, 6.0, 6.0);


/* =========================================================================
    Surface of a closed box with an edge of X metres and one corner at the
    origin
   ========================================================================= */
void loadBox(coverage::SurfaceModel& model)
{
    coverage::PlannerConfig cfg;
    cfg.model_name = "box";
    cfg.cloud_path = fixture::writeCloud("coverage_test_follow_box.pcd",
                                         fixture::hollowBox(BOX_CELLS, 0), BOX_RHO);
    cfg.voxel_size = BOX_RHO;
    std::string error;
    ASSERT_TRUE(model.load(cfg, error)) << error;
}


// UAV at rest with its camera turned by the yaw in radians
coverage::FlightSample hover(const Eigen::Vector3d& position, double yaw)
{
    coverage::FlightSample s;
    s.position = position;
    s.yaw = yaw;
    return s;
}


Eigen::Vector3d aheadOf(const coverage::FollowView& view)
{
    const double p = coverage::view::PITCH;
    return Eigen::Vector3d(std::cos(view.yaw()) * std::cos(p), std::sin(view.yaw()) * std::cos(p),
                           -std::sin(p));
}


// Camera of the third person view of RViz, which stands a fifth of its distance too high
Eigen::Vector3d rvizCamera(const coverage::FollowView& view)
{
    const Eigen::Vector3d ahead = aheadOf(view);
    const Eigen::Vector3d left = Eigen::Vector3d::UnitZ().cross(ahead).normalized();
    return view.frame() + coverage::view::DISTANCE * (0.2 * ahead.cross(left) - ahead);
}


void settle(coverage::FollowView& view, const coverage::FlightSample& uav)
{
    for (int k = 0; k < SETTLE; ++k)
        view.update(DT, uav, true);
}

}  // namespace


TEST(FollowView, OverviewShowsTheWholeBox)
{
    coverage::SurfaceModel model;
    loadBox(model);
    const Eigen::Vector3d lo(-40.0, -30.0, -20.0);
    const Eigen::Vector3d hi(30.0, 30.0, 20.0);
    for (const Eigen::Vector3d& start : {Eigen::Vector3d(0.0, 50.0, 0.0),
                                         Eigen::Vector3d(0.0, -50.0, 0.0),
                                         Eigen::Vector3d(-5.0, 0.0, 0.0)}) {
        coverage::FollowView view(model.nearest());
        view.showBox(lo, hi, start);
        view.update(DT, hover(start, 0.0), false);
        const Eigen::Vector3d eye = view.camera();
        const Eigen::Vector3d ahead = aheadOf(view);
        const Eigen::Vector3d left = Eigen::Vector3d::UnitZ().cross(ahead).normalized();
        const Eigen::Vector3d up = ahead.cross(left);
        EXPECT_NEAR((rvizCamera(view) - eye).norm(), 0.0, 1e-9);
        for (int c = 0; c < 8; ++c) {
            const Eigen::Vector3d corner(c & 1 ? hi.x() : lo.x(), c & 2 ? hi.y() : lo.y(),
                                         c & 4 ? hi.z() : lo.z());
            const Eigen::Vector3d d = corner - eye;
            const double depth = d.dot(ahead);
            EXPECT_GT(depth, 0.0);
            EXPECT_LE(std::fabs(d.dot(up)) / depth, std::tan(coverage::view::HALF_FOV));
            EXPECT_LE(std::fabs(d.dot(left)) / depth,
                      coverage::view::MIN_ASPECT * std::tan(coverage::view::HALF_FOV));
        }
        const Eigen::Vector3d centre = 0.5 * (lo + hi);
        if (std::fabs(start.y() - centre.y()) > 1.0) {
            EXPECT_GT((eye - centre).y() * (start - centre).y(), 0.0);
        }
    }
}


TEST(FollowView, TrailsTheUavInFreeSpace)
{
    coverage::SurfaceModel model;
    loadBox(model);
    coverage::FollowView view(model.nearest());
    const Eigen::Vector3d uav(-30.0, 6.0, 6.0);
    view.showBox(Eigen::Vector3d::Zero(), 2.0 * BOX_CENTRE, uav);
    settle(view, hover(uav, 0.0));
    const Eigen::Vector3d eye = view.camera();
    EXPECT_NEAR((eye - uav).norm(), coverage::view::DISTANCE,
                coverage::view::LIFT * coverage::view::DISTANCE);
    EXPECT_LT(eye.x(), uav.x() - 0.8 * coverage::view::DISTANCE);
    EXPECT_NEAR(eye.y(), uav.y(), 1e-3);
    EXPECT_GT(eye.z(), uav.z());
    EXPECT_NEAR(view.yaw(), 0.0, 1e-3);
}


TEST(FollowView, KeepsAFlyingUavNearTheCentreAtAnyRate)
{
    coverage::SurfaceModel model;
    loadBox(model);
    for (const double rate : {1.0, 5.0, 20.0}) {
        coverage::FollowView view(model.nearest());
        coverage::FlightSample uav = hover(Eigen::Vector3d(-60.0, -200.0, 6.0), 0.0);
        view.showBox(Eigen::Vector3d::Zero(), 2.0 * BOX_CENTRE, uav.position);
        settle(view, uav);

        // Fly across the view at the top speed
        uav.velocity = Eigen::Vector3d(0.0, V_MAX, 0.0);
        for (int k = 0; k < SETTLE / 4; ++k) {
            uav.position += rate * DT * uav.velocity;
            view.update(DT, uav, true, rate);
        }
        const Eigen::Vector3d eye = view.camera();
        const double off = std::acos((uav.position - eye).normalized().dot(aheadOf(view)));
        EXPECT_NEAR((rvizCamera(view) - eye).norm(), 0.0, 1e-9);
        EXPECT_LE(off, 0.5 * coverage::view::HALF_FOV) << rate;
    }
}


TEST(FollowView, LooksAlongABentLegAndHoldsInAClimb)
{
    coverage::SurfaceModel model;
    loadBox(model);
    coverage::FollowView view(model.nearest());
    coverage::FlightSample uav = hover(Eigen::Vector3d(-40.0, 6.0, 6.0), 0.0);
    view.showBox(Eigen::Vector3d::Zero(), 2.0 * BOX_CENTRE, uav.position);
    settle(view, uav);
    uav.bent = true;
    uav.ahead = uav.position + Eigen::Vector3d(0.0, 4.0, 0.0);
    settle(view, uav);
    EXPECT_NEAR(view.yaw(), 0.5 * M_PI, 1e-3);
    uav.ahead = uav.position + Eigen::Vector3d(0.0, 0.0, 4.0);
    settle(view, uav);
    EXPECT_NEAR(view.yaw(), 0.5 * M_PI, 1e-3);
    uav.bent = false;
    settle(view, uav);
    EXPECT_NEAR(view.yaw(), 0.0, 1e-3);
}


TEST(FollowView, StaysInFrontOfAWallBehindTheUav)
{
    coverage::SurfaceModel model;
    loadBox(model);
    coverage::FollowView view(model.nearest());

    // Turn the UAV away from the box, so the full arm would end inside the box
    const Eigen::Vector3d uav(-3.0, 6.0, 6.0);
    view.showBox(Eigen::Vector3d::Zero(), 2.0 * BOX_CENTRE, uav);
    settle(view, hover(uav, M_PI));
    const Eigen::Vector3d eye = view.camera();
    EXPECT_LT(eye.x(), 0.0);
    EXPECT_GT(eye.x(), uav.x() + 1.0);
    int index = -1;
    double gap = 0.0;
    ASSERT_TRUE(model.nearest().nearest(eye, index, gap));
    EXPECT_GE(gap, 0.9 * coverage::view::CLEARANCE);
}


TEST(FollowView, TurnsSmoothlyAndNeverJumps)
{
    coverage::SurfaceModel model;
    loadBox(model);
    coverage::FollowView view(model.nearest());
    Eigen::Vector3d uav(-40.0, 6.0, 6.0);
    view.showBox(Eigen::Vector3d::Zero(), 2.0 * BOX_CENTRE, uav);
    settle(view, hover(uav, 0.0));

    // Turn the UAV by almost half a turn and move it to the next stop at once
    const double goal = 3.0;
    uav += Eigen::Vector3d(0.0, 4.0, 0.0);
    double yaw = view.yaw();
    double rate = 0.0;
    Eigen::Vector3d eye = view.camera();
    for (int k = 0; k < SETTLE; ++k) {
        view.update(DT, hover(uav, goal), true);
        const double next = (view.yaw() - yaw) / DT;
        EXPECT_LE(next, coverage::view::YAW_RATE + 1e-6);
        EXPECT_GE(next, -1e-6);
        EXPECT_LE(std::fabs(next - rate) / DT, 8.0);
        EXPECT_LE(view.yaw(), goal + 1e-3);
        EXPECT_LE((view.camera() - eye).norm() / DT, 16.0);
        yaw = view.yaw();
        rate = next;
        eye = view.camera();
    }
    EXPECT_NEAR(yaw, goal, 1e-2);
}
