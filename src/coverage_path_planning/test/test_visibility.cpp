/* =========================================================================
    test_visibility.cpp, camera frame, frustum, pixel mapping, DDA, the four
    visibility conditions and the counts of the coverage evaluator

    1. Camera
       - Axes of Rz(yaw) Ry(-pitch), positive pitch looks up, frustum
         edges included, pixel index of the FC-Planner image

    2. OccupancyGrid::rayBlocked
       - Wall in front of the target, skip radius around the target, rays
         outside the grid box

    3. VisibilityChecker
       - Range, incidence, frustum and occlusion on a small written cloud

    4. ViewpointSampler
       - A rigid camera pitched down seeds every patch of a floor, which it
         cannot do with the patch on its optical axis

    5. Evaluator
       - Covered cells, cells seen twice or more and all sightings equal a
         brute force over every cell and viewpoint
   ========================================================================= */
#include "cloud_fixture.hpp"
#include "coverage_path_planning/camera.hpp"
#include "coverage_path_planning/config.hpp"
#include "coverage_path_planning/sampler.hpp"
#include "coverage_path_planning/evaluator.hpp"
#include "coverage_path_planning/safe_path.hpp"
#include "coverage_path_planning/visibility.hpp"
#include "coverage_path_planning/surface_model.hpp"

#include <cmath>
#include <string>
#include <vector>
#include <gtest/gtest.h>

namespace {

using fixture::CellSpec;
using fixture::writeCloud;
using coverage::CameraModel;

constexpr double TOL = 1e-12;


/* =========================================================================
    Wall and floor of one cell layer, config of the checks on them
   ========================================================================= */
// Build a wall on the plane x index zero, normals toward plus x
std::vector<CellSpec> wallCells(int half)
{
    std::vector<CellSpec> cells;
    for (int y = -half; y <= half; ++y) {
        for (int z = -half; z <= half; ++z)
            cells.push_back({Eigen::Vector3i(0, y, z), Eigen::Vector3f(1.0f, 0.0f, 0.0f)});
    }
    return cells;
}


// Build a floor on the plane z index zero, normals toward plus z
std::vector<CellSpec> floorCells(int half)
{
    std::vector<CellSpec> cells;
    for (int x = -half; x <= half; ++x) {
        for (int y = -half; y <= half; ++y)
            cells.push_back({Eigen::Vector3i(x, y, 0), Eigen::Vector3f(0.0f, 0.0f, 1.0f)});
    }
    return cells;
}


coverage::PlannerConfig testConfig(const std::string& cloud)
{
    coverage::PlannerConfig cfg;
    cfg.cloud_path = cloud;
    cfg.voxel_size = 0.1;
    cfg.patch_size = 0.1;
    cfg.d_min = 0.0;
    cfg.d_max = 8.0;
    cfg.incidence_max_deg = 60.0;
    cfg.occlusion_skip_cells = 2;
    cfg.threads = 2;
    return cfg;
}

}  // namespace


TEST(Camera, AxesFollowYawAndPitch)
{
    // Check the identity pose and the column meaning of the rotation
    EXPECT_TRUE(CameraModel::rotation(0.0, 0.0).isApprox(Eigen::Matrix3d::Identity(), TOL));
    for (const double yaw : {-2.0, -0.4, 0.0, 1.1, 3.0}) {
        for (const double pitch : {-1.2, -0.3, 0.0, 0.5, 1.0}) {
            const Eigen::Matrix3d r = CameraModel::rotation(yaw, pitch);
            EXPECT_TRUE(r.col(0).isApprox(CameraModel::forward(yaw, pitch), TOL));
            const Eigen::Vector3d left(-std::sin(yaw), std::cos(yaw), 0.0);
            EXPECT_TRUE(r.col(1).isApprox(left, TOL));
            EXPECT_NEAR(r.determinant(), 1.0, TOL);
            EXPECT_TRUE((r.transpose() * r).isApprox(Eigen::Matrix3d::Identity(), 1e-12));
        }
    }

    // Check that a positive pitch looks up and a yaw of a quarter turn looks along y
    EXPECT_GT(CameraModel::forward(0.0, 0.3).z(), 0.0);
    EXPECT_TRUE(CameraModel::forward(M_PI / 2.0, 0.0).isApprox(Eigen::Vector3d::UnitY(), 1e-12));
}


TEST(Camera, FrustumAndPixels)
{
    const CameraModel cam(75.0, 55.0, 640, 480);
    const double th = std::tan(0.5 * 75.0 * M_PI / 180.0);
    const double tv = std::tan(0.5 * 55.0 * M_PI / 180.0);

    // Check points inside, on the edge and behind the camera
    EXPECT_TRUE(cam.inFov(Eigen::Vector3d(5.0, 0.0, 0.0)));
    EXPECT_TRUE(cam.inFov(Eigen::Vector3d(2.0, 2.0 * th, 0.0)));
    EXPECT_FALSE(cam.inFov(Eigen::Vector3d(2.0, 2.0 * th * 1.001, 0.0)));
    EXPECT_FALSE(cam.inFov(Eigen::Vector3d(2.0, 0.0, 2.0 * tv * 1.001)));
    EXPECT_FALSE(cam.inFov(Eigen::Vector3d(-1.0, 0.0, 0.0)));

    // Check the centre, the clamped edges and the FC-Planner formula
    int px = 0;
    int py = 0;
    ASSERT_TRUE(cam.pixelOf(Eigen::Vector3d(3.0, 0.0, 0.0), px, py));
    EXPECT_EQ(px, 320);
    EXPECT_EQ(py, 240);
    ASSERT_TRUE(cam.pixelOf(Eigen::Vector3d(1.0, th, tv), px, py));
    EXPECT_EQ(px, 639);
    EXPECT_EQ(py, 479);
    ASSERT_TRUE(cam.pixelOf(Eigen::Vector3d(1.0, -th, -tv), px, py));
    EXPECT_EQ(px, 0);
    EXPECT_EQ(py, 0);
    const Eigen::Vector3d q(4.0, 1.3, -0.7);
    ASSERT_TRUE(cam.pixelOf(q, px, py));
    EXPECT_EQ(px, int(std::floor(320.0 * (q.y() / (q.x() * th) + 1.0))));
    EXPECT_EQ(py, int(std::floor(240.0 * (q.z() / (q.x() * tv) + 1.0))));
}


TEST(Occupancy, DdaWallSkipAndOutside)
{
    // Build a wall at x index ten and a target cell behind it
    const double rho = 0.1;
    std::vector<Eigen::Vector3i> cells;
    for (int y = -5; y <= 5; ++y) {
        for (int z = -5; z <= 5; ++z)
            cells.emplace_back(10, y, z);
    }
    cells.emplace_back(20, 0, 0);
    coverage::OccupancyGrid grid;
    grid.build(cells);
    uint64_t steps = 0;
    const Eigen::Vector3d eye(0.05, 0.05, 0.05);
    const Eigen::Vector3d behind(2.05, 0.05, 0.05);

    // Check that the wall blocks the target behind it but not a target on it
    EXPECT_TRUE(grid.rayBlocked(eye, behind, rho, Eigen::Vector3i(20, 0, 0), 2, steps));
    EXPECT_FALSE(grid.rayBlocked(eye, Eigen::Vector3d(1.05, 0.05, 0.05), rho,
                                 Eigen::Vector3i(10, 0, 0), 0, steps));
    EXPECT_GT(steps, 0u);

    // Check the skip radius, an occluder inside it is ignored and one cell further is not
    coverage::OccupancyGrid near;
    near.build({Eigen::Vector3i(18, 0, 0), Eigen::Vector3i(20, 0, 0)});
    EXPECT_FALSE(near.rayBlocked(eye, behind, rho, Eigen::Vector3i(20, 0, 0), 2, steps));
    EXPECT_TRUE(near.rayBlocked(eye, behind, rho, Eigen::Vector3i(20, 0, 0), 1, steps));

    // Check that a negative radius also tests the target cell itself
    coverage::OccupancyGrid lone;
    lone.build({Eigen::Vector3i(20, 0, 0)});
    EXPECT_FALSE(lone.rayBlocked(eye, behind, rho, Eigen::Vector3i(20, 0, 0), 0, steps));
    EXPECT_TRUE(lone.rayBlocked(eye, behind, rho, Eigen::Vector3i(20, 0, 0), -1, steps));

    // Check rays that stay outside the grid box
    EXPECT_FALSE(grid.rayBlocked(Eigen::Vector3d(-5.0, 3.0, 3.0), Eigen::Vector3d(-1.0, 3.0, 3.0),
                                 rho, Eigen::Vector3i(-10, 30, 30), 0, steps));
}


TEST(Visibility, FourConditionsOnAWall)
{
    // Load a wall facing plus x
    const std::string path = writeCloud("coverage_test_wall.pcd", wallCells(10), 0.1);
    coverage::PlannerConfig cfg = testConfig(path);
    coverage::SurfaceModel model;
    std::string error;
    ASSERT_TRUE(model.load(cfg, error)) << error;
    model.buildPatches(cfg.patch_size);
    const CameraModel cam(cfg.fov_h_deg, cfg.fov_v_deg, 640, 480);
    const coverage::VisibilityChecker vis(model, cam, cfg);
    coverage::VisibilityStats stats;
    const Eigen::Vector3d target(0.05, 0.05, 0.05);
    const Eigen::Vector3d normal = Eigen::Vector3d::UnitX();
    const Eigen::Vector3i cell(0, 0, 0);
    auto sees = [&](const Eigen::Vector3d& eye) {
        const Eigen::Vector3d f = (target - eye).normalized();
        const double yaw = std::atan2(f.y(), f.x());
        const double pitch = std::atan2(f.z(), std::hypot(f.x(), f.y()));
        return vis.visible(eye, CameraModel::rotation(yaw, pitch), target, normal, cell, stats);
    };

    // Check the head-on view, the range, the back side and a grazing view
    EXPECT_TRUE(sees(Eigen::Vector3d(5.0, 0.05, 0.05)));
    EXPECT_FALSE(sees(Eigen::Vector3d(9.0, 0.05, 0.05)));
    EXPECT_FALSE(sees(Eigen::Vector3d(-5.0, 0.05, 0.05)));
    EXPECT_FALSE(sees(Eigen::Vector3d(1.0, 5.05, 0.05)));
    EXPECT_TRUE(sees(Eigen::Vector3d(4.0, 3.05, 0.05)));

    // Check the frustum, the same eye looking away misses the target
    EXPECT_FALSE(vis.visible(Eigen::Vector3d(5.0, 0.05, 0.05), CameraModel::rotation(0.0, 0.0),
                             target, normal, cell, stats));
}


TEST(Visibility, OccluderBetweenEyeAndWall)
{
    // Load the wall with a block of cells between the eye and the target
    std::vector<CellSpec> cells = wallCells(10);
    for (int y = -2; y <= 2; ++y) {
        for (int z = -2; z <= 2; ++z)
            cells.push_back({Eigen::Vector3i(30, y, z), Eigen::Vector3f(1.0f, 0.0f, 0.0f)});
    }
    const std::string path = writeCloud("coverage_test_occluder.pcd", cells, 0.1);
    coverage::PlannerConfig cfg = testConfig(path);
    coverage::SurfaceModel model;
    std::string error;
    ASSERT_TRUE(model.load(cfg, error)) << error;
    model.buildPatches(cfg.patch_size);
    const CameraModel cam(cfg.fov_h_deg, cfg.fov_v_deg, 640, 480);
    const coverage::VisibilityChecker vis(model, cam, cfg);
    coverage::VisibilityStats stats;
    const Eigen::Vector3d target(0.05, 0.05, 0.05);
    const Eigen::Matrix3d look = CameraModel::rotation(M_PI, 0.0);

    // Check that the block hides the target and that a side view still sees it
    EXPECT_FALSE(vis.visible(Eigen::Vector3d(6.0, 0.05, 0.05), look, target,
                             Eigen::Vector3d::UnitX(), Eigen::Vector3i(0, 0, 0), stats));
    const Eigen::Vector3d side(5.0, 3.05, 0.05);
    const Eigen::Vector3d f = (target - side).normalized();
    EXPECT_TRUE(vis.visible(side, CameraModel::rotation(std::atan2(f.y(), f.x()), 0.0), target,
                            Eigen::Vector3d::UnitX(), Eigen::Vector3i(0, 0, 0), stats));
    EXPECT_GT(stats.dda_calls, 0u);
}


TEST(Visibility, MatrixColumnsMatchSinglePairs)
{
    // Load the wall and build a matrix for a few viewpoints
    const std::string path = writeCloud("coverage_test_matrix.pcd", wallCells(10), 0.1);
    coverage::PlannerConfig cfg = testConfig(path);
    cfg.patch_size = 0.5;
    coverage::SurfaceModel model;
    std::string error;
    ASSERT_TRUE(model.load(cfg, error)) << error;
    model.buildPatches(cfg.patch_size);
    const CameraModel cam(cfg.fov_h_deg, cfg.fov_v_deg, 640, 480);
    const coverage::VisibilityChecker vis(model, cam, cfg);
    std::vector<coverage::Viewpoint> views;
    for (const double y : {-1.0, 0.0, 1.0}) {
        coverage::Viewpoint v;
        v.position = Eigen::Vector3d(3.0, y, 0.0);
        v.yaw = M_PI;
        views.push_back(v);
    }
    coverage::VisibilityStats stats;
    const coverage::CoverMatrix a = vis.buildMatrix(views, stats);

    // Compare every column against the single pair test, then the CSR transpose
    ASSERT_EQ(a.cols, 3);
    ASSERT_EQ(a.rows, int(model.patches().size()));
    for (int j = 0; j < a.cols; ++j) {
        std::vector<int> expected;
        for (int i = 0; i < a.rows; ++i) {
            coverage::VisibilityStats s;
            if (vis.seesPatch(views[j], i, s))
                expected.push_back(i);
        }
        const std::vector<int> got(a.col_rows.begin() + a.col_start[j],
                                   a.col_rows.begin() + a.col_start[j + 1]);
        EXPECT_EQ(got, expected);
    }
    int64_t total = 0;
    for (int i = 0; i < a.rows; ++i)
        total += a.rowSize(i);
    EXPECT_EQ(total, a.nnz());
    EXPECT_GT(a.coverableRows(), 0);
}


TEST(Sampler, RigidCameraSeedsAFloor)
{
    // Load a floor and set up the rigid camera of the simulated UAV
    const std::string path = writeCloud("coverage_test_floor.pcd", floorCells(10), 0.1);
    coverage::PlannerConfig cfg = testConfig(path);
    cfg.patch_size = 0.5;
    cfg.fov_h_deg = 73.0;
    cfg.fov_v_deg = 58.0;
    cfg.d_max = 6.0;
    cfg.fixed_pitch = true;
    cfg.pitch_fixed_deg = -15.0;
    cfg.pitch_min_deg = -15.0;
    cfg.pitch_max_deg = -15.0;
    cfg.safe_radius = 2.0;
    cfg.offset_min = 3.0;
    cfg.offset_max = 5.4;
    cfg.cone_angle_deg = 30.0;
    cfg.candidate_ratio = 1.0;
    cfg.start = Eigen::Vector3d(0.0, 0.0, 3.0);
    coverage::SurfaceModel model;
    std::string error;
    ASSERT_TRUE(model.load(cfg, error)) << error;
    model.buildPatches(cfg.patch_size);
    const CameraModel cam(cfg.fov_h_deg, cfg.fov_v_deg, 640, 480);
    const coverage::VisibilityChecker vis(model, cam, cfg);
    coverage::PathGrid grid;
    grid.build(model, cfg);
    const coverage::ViewpointSampler sampler(model, vis, grid, cfg);

    // Check that every patch gets a seed and every candidate keeps the fixed pitch
    coverage::SampleStats stats;
    const std::vector<coverage::Viewpoint> views = sampler.sample(1, stats);
    const int m = int(model.patches().size());
    EXPECT_EQ(stats.seeded_patches, m);
    ASSERT_EQ(int(views.size()), m);
    for (const coverage::Viewpoint& v : views)
        EXPECT_NEAR(v.pitch, -15.0 * M_PI / 180.0, TOL);

    // Check that the patch on the optical axis would break the incidence rule
    const coverage::Patch& p = model.patches()[0];
    const Eigen::Vector3d eye = p.center - 4.0 * CameraModel::forward(0.0, views[0].pitch);
    coverage::VisibilityStats s;
    EXPECT_FALSE(vis.visible(eye, CameraModel::rotation(0.0, views[0].pitch), p.center, p.normal,
                             p.cell, s));
}


TEST(Evaluator, OverlapMatchesBruteForce)
{
    // Point a narrow camera at neighbouring spots of a wall, the views overlap in part
    const std::string path = writeCloud("coverage_test_overlap.pcd", wallCells(10), 0.1);
    coverage::PlannerConfig cfg = testConfig(path);
    cfg.fov_h_deg = 14.0;
    cfg.fov_v_deg = 14.0;
    coverage::SurfaceModel model;
    std::string error;
    ASSERT_TRUE(model.load(cfg, error)) << error;
    model.buildPatches(cfg.patch_size);
    const CameraModel cam(cfg.fov_h_deg, cfg.fov_v_deg, 640, 480);
    const coverage::VisibilityChecker vis(model, cam, cfg);
    std::vector<coverage::Viewpoint> views;
    for (const double y : {-0.4, 0.0, 0.3}) {
        coverage::Viewpoint v;
        v.position = Eigen::Vector3d(4.0, y, 0.05);
        v.yaw = M_PI;
        views.push_back(v);
    }

    // Count the viewpoints of every cell one pair at a time
    int64_t covered = 0;
    int64_t repeated = 0;
    int64_t sightings = 0;
    const int64_t total = int64_t(model.cellCenters().size());
    for (int64_t i = 0; i < total; ++i) {
        int seen = 0;
        for (const coverage::Viewpoint& v : views) {
            coverage::VisibilityStats s;
            seen += vis.visible(v.position, CameraModel::rotation(v.yaw, v.pitch),
                                model.cellCenters()[i].cast<double>(),
                                model.cellNormals()[i].cast<double>(), model.cellIndices()[i], s);
        }
        covered += seen > 0;
        repeated += seen > 1;
        sightings += seen;
    }
    ASSERT_GT(total, covered);
    ASSERT_GT(covered, repeated);
    ASSERT_GT(sightings, covered + repeated);

    const coverage::OverlapResult got = coverage::viewOverlap(model, vis, views, 2);
    EXPECT_EQ(got.covered, covered);
    EXPECT_EQ(got.repeated, repeated);
    EXPECT_EQ(got.sightings, sightings);
    EXPECT_EQ(coverage::surfaceCoverage(model, vis, views, 2, false).covered, covered);
}
