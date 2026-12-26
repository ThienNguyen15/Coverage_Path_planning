/* =========================================================================
    evaluator.cpp, coverage and overlap of the chosen views on the fine
    cells, coverage on the FC-Planner cloud

    1. surfaceCoverage
       - Parallel over cells, each cell writes only its own entry
       - Nearby views are sorted by list position before testing, so the
         first success is the earliest view in the list

    2. viewOverlap
       - Parallel over cells, the three counters are sums, so the result
         does not depend on the thread count

    3. fcPlannerCoverage
       - Parallel over views, every thread flags the points its views see in
         its own array, a point counts once over the arrays
   ========================================================================= */
#include "coverage_path_planning/geometry.hpp"
#include "coverage_path_planning/evaluator.hpp"
#include "coverage_path_planning/spatial_hash.hpp"

#include <omp.h>
#include <cmath>
#include <limits>
#include <utility>
#include <algorithm>

namespace coverage {

namespace {

/* =========================================================================
    ViewIndex, hashed view positions with their rotations
   ========================================================================= */
struct ViewIndex {
    std::vector<Eigen::Vector3d> pos;
    std::vector<Eigen::Matrix3d> rot;
    SpatialHash hash;

    ViewIndex(const std::vector<Viewpoint>& views, double range)
    {
        pos.reserve(views.size());
        rot.reserve(views.size());
        for (const Viewpoint& v : views) {
            pos.push_back(v.position);
            rot.push_back(CameraModel::rotation(v.yaw, v.pitch));
        }
        hash.build(pos, range);
    }
};

}  // namespace


CoverageResult surfaceCoverage(const SurfaceModel& model, const VisibilityChecker& vis,
                               const std::vector<Viewpoint>& views, int threads, bool keep_map)
{
    const Clock::time_point t0 = Clock::now();
    CoverageResult res;
    const std::vector<Eigen::Vector3f>& centers = model.cellCenters();
    const std::vector<Eigen::Vector3f>& normals = model.cellNormals();
    const std::vector<Eigen::Vector3i>& indices = model.cellIndices();
    const int64_t n = int64_t(centers.size());
    std::vector<int> first(size_t(n), -1);
    const ViewIndex index(views, vis.maxRange());

    // Test the nearby views of every cell in list order
    int64_t covered = 0;
    #pragma omp parallel num_threads(threads) reduction(+ : covered)
    {
        std::vector<int> near;
        VisibilityStats stats;
        #pragma omp for schedule(dynamic, 1024)
        for (int64_t i = 0; i < n; ++i) {
            const Eigen::Vector3d c = centers[i].cast<double>();
            const Eigen::Vector3d nrm = normals[i].cast<double>();
            near.clear();
            index.hash.forEachNear(c, [&](int j) { near.push_back(j); });
            std::sort(near.begin(), near.end());
            for (const int j : near) {
                if (vis.visible(index.pos[j], index.rot[j], c, nrm, indices[i], stats)) {
                    first[i] = j;
                    ++covered;
                    break;
                }
            }
        }
    }

    res.total = n;
    res.covered = covered;
    res.ratio = n > 0 ? double(covered) / double(n) : 0.0;
    if (keep_map)
        res.first_view = std::move(first);
    res.ms = elapsedMs(t0);
    return res;
}


OverlapResult viewOverlap(const SurfaceModel& model, const VisibilityChecker& vis,
                          const std::vector<Viewpoint>& views, int threads)
{
    const Clock::time_point t0 = Clock::now();
    const std::vector<Eigen::Vector3f>& centers = model.cellCenters();
    const std::vector<Eigen::Vector3f>& normals = model.cellNormals();
    const std::vector<Eigen::Vector3i>& indices = model.cellIndices();
    const int64_t n = int64_t(centers.size());
    const ViewIndex index(views, vis.maxRange());

    // Count every nearby view that sees the cell
    int64_t covered = 0;
    int64_t repeated = 0;
    int64_t sightings = 0;
    #pragma omp parallel num_threads(threads) reduction(+ : covered, repeated, sightings)
    {
        VisibilityStats stats;
        #pragma omp for schedule(dynamic, 1024)
        for (int64_t i = 0; i < n; ++i) {
            const Eigen::Vector3d c = centers[i].cast<double>();
            const Eigen::Vector3d nrm = normals[i].cast<double>();
            int seen = 0;
            index.hash.forEachNear(c, [&](int j) {
                seen += vis.visible(index.pos[j], index.rot[j], c, nrm, indices[i], stats);
            });
            covered += seen > 0;
            repeated += seen > 1;
            sightings += seen;
        }
    }

    OverlapResult res;
    res.covered = covered;
    res.repeated = repeated;
    res.sightings = sightings;
    res.ms = elapsedMs(t0);
    return res;
}


CoverageResult fcPlannerCoverage(const std::vector<Eigen::Vector3f>& points,
                                 const CameraModel& camera, double max_dist,
                                 const std::vector<Viewpoint>& views, int threads)
{
    const Clock::time_point t0 = Clock::now();
    CoverageResult res;
    const int64_t n = int64_t(points.size());
    const int workers = std::max(1, threads);
    const double inf = std::numeric_limits<double>::infinity();

    // Hash the points with the FC-Planner range as cell edge
    std::vector<Eigen::Vector3d> pts(points.size());
    for (size_t i = 0; i < points.size(); ++i)
        pts[i] = points[i].cast<double>();
    SpatialHash hash;
    hash.build(pts, max_dist);
    std::vector<std::vector<char>> seen(size_t(workers), std::vector<char>(size_t(n), 0));

    // Render every view into a nearest point image
    const int w = camera.width();
    const int h = camera.height();
    const double max_sq = max_dist * max_dist;
    const int views_n = int(views.size());
    #pragma omp parallel num_threads(workers)
    {
        std::vector<double> depth(size_t(w) * size_t(h), inf);
        std::vector<int> winner(size_t(w) * size_t(h), -1);
        std::vector<int> touched;
        std::vector<char>& mine = seen[size_t(omp_get_thread_num())];
        #pragma omp for schedule(dynamic, 4)
        for (int v = 0; v < views_n; ++v) {
            const Eigen::Vector3d& x = views[v].position;
            const Eigen::Matrix3d rot = CameraModel::rotation(views[v].yaw, views[v].pitch);
            touched.clear();
            hash.forEachNear(x, [&](int i) {
                const Eigen::Vector3d d = pts[i] - x;
                const double dist_sq = d.squaredNorm();
                int px = 0;
                int py = 0;
                if (dist_sq > max_sq || !camera.pixelOf(rot.transpose() * d, px, py))
                    return;
                const int pix = py * w + px;
                const double dist = std::sqrt(dist_sq);
                if (winner[pix] < 0)
                    touched.push_back(pix);
                const bool closer = dist < depth[pix] || (dist == depth[pix] && i < winner[pix]);
                if (winner[pix] < 0 || closer) {
                    depth[pix] = dist;
                    winner[pix] = i;
                }
            });

            // Flag the winners as seen, then clear the touched pixels
            for (const int pix : touched) {
                mine[winner[pix]] = 1;
                winner[pix] = -1;
                depth[pix] = inf;
            }
        }
    }

    // Count every point that any thread flagged
    int64_t covered = 0;
    for (int64_t i = 0; i < n; ++i) {
        bool any = false;
        for (int t = 0; t < workers && !any; ++t)
            any = seen[t][i] != 0;
        covered += any;
    }
    res.total = n;
    res.covered = covered;
    res.ratio = n > 0 ? double(covered) / double(n) : 0.0;
    res.ms = elapsedMs(t0);
    return res;
}

}  // namespace coverage
