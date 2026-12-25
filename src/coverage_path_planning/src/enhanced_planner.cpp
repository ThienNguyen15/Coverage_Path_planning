/* =========================================================================
    enhanced_planner.cpp, steps of the enhanced method in their order

    1. EnhancedPlanner::prepare
       - Groups the surface cells into fine patches and counts the cells of
         each, the visibility rule stays the one of the base planner

    2. EnhancedPlanner::plan
       - Fine visibility, joint search, smooth flight, coverage, every stage
         timed against the budget
       - A flight that still breaks its clearance after the last round of the
         fit makes the plan fail

    3. EnhancedPlanner::routeLegs
       - Straight legs stay straight while they keep to the open cells, legs
         of the start while nothing cuts them, the others get the bends of a
         grid path, routed in parallel
   ========================================================================= */
#include "coverage_path_planning/config.hpp"
#include "coverage_path_planning/geometry.hpp"
#include "coverage_path_planning/safe_path.hpp"
#include "coverage_path_planning/distance_field.hpp"
#include "coverage_path_planning/enhanced_planner.hpp"

#include <cmath>
#include <algorithm>

namespace coverage {

namespace {

constexpr double FIELD_REACH = 0.6;             // metres beyond the clearance the field is exact

}  // namespace


EnhancedPlanner::EnhancedPlanner(const CoveragePlanner& base) : base_(&base)
{
    const PlannerConfig& cfg = base.config();
    limits_.v_max = cfg.v_max;
    limits_.a_max = cfg.a_max;
    limits_.photo_speed = cfg.photo_speed;
    limits_.camera_rate = cfg.camera_rate_deg * M_PI / 180.0;
}


bool EnhancedPlanner::prepare(std::string& error)
{
    const PlannerConfig& cfg = base_->config();
    error = cfg.validateEnhance();
    if (!error.empty())
        return false;

    // Group the surface cells into fine patches and count the cells of each
    const Clock::time_point t0 = Clock::now();
    std::vector<int> cell_patch;
    detail_patches_ = base_->model().groupPatches(cfg.detail_size, cell_patch);
    detail_cells_.assign(detail_patches_.size(), 0);
    for (const int pid : cell_patch)
        ++detail_cells_[size_t(pid)];
    detail_vis_ = std::make_unique<VisibilityChecker>(base_->model(), detail_patches_,
                                                      base_->camera(), cfg);
    prepare_ms_ = elapsedMs(t0);
    warnStage("fine patches", prepare_ms_);
    return true;
}


EnhancedPlan EnhancedPlanner::plan(const RunResult& run, const std::vector<int>& start_order) const
{
    EnhancedPlan p;

    // Find what every sampled viewpoint sees of the fine patches
    const Clock::time_point t0 = Clock::now();
    const DetailCover detail = detailCover(run.views);
    p.detail_ms = elapsedMs(t0);
    warnStage("fine visibility", p.detail_ms);

    // Search the viewpoints and their order together
    const LegCost cost = legCost(run.views, limits_.photo_speed);
    p.search = searchJoint(run.matrix, &detail, cost, start_order, searchOptions(), run.seed);
    warnStage("joint search", p.search.ms);
    if (!p.search.ok) {
        p.error = "the start plan of the joint search is not a cover";
        return p;
    }
    p.stops = stopsInOrder(run.views, p.search.order);

    // Fly through them without stops, refuse a flight that no round of the fit kept away
    p.flight = fly(p.stops);
    const bool kept = p.flight.check.min_distance >= base_->config().flight_clearance;
    p.ok = p.flight.ok && kept;
    p.error = p.flight.error;
    if (p.flight.ok && !kept)
        p.error = "the flight comes closer to the structure than enhance.flight_clearance";

    // Score the viewpoints like the base plan
    base_->scoreViews(p.stops, p.coverage, p.overlap, p.fc_planner);
    return p;
}


DetailCover EnhancedPlanner::detailCover(const std::vector<Viewpoint>& views) const
{
    DetailCover detail;
    VisibilityStats stats;
    detail.matrix = detail_vis_->buildMatrix(views, stats);
    detail.cells = detail_cells_;
    return detail;
}


LegCost EnhancedPlanner::legCost(const std::vector<Viewpoint>& views, double photo_speed) const
{
    MotionLimits limits = limits_;
    limits.photo_speed = photo_speed;
    return LegCost(views, base_->config().start, limits, &base_->grid());
}


JointSearchOptions EnhancedPlanner::searchOptions() const
{
    const PlannerConfig& cfg = base_->config();
    JointSearchOptions opt;
    opt.moves = cfg.search_moves;
    opt.temperature_start = cfg.temperature_start;
    opt.temperature_end = cfg.temperature_end;
    opt.coverage_weight = cfg.coverage_weight;
    return opt;
}


SmoothFlight EnhancedPlanner::fly(const std::vector<Viewpoint>& stops) const
{
    // Lead blocked legs around the structure, then fit the trajectory
    SmoothFlight flight;
    const Clock::time_point t0 = Clock::now();
    const PlannerConfig& cfg = base_->config();
    routeLegs(stops, flight);
    DistanceField field(base_->model(), cfg, cfg.flight_clearance + FIELD_REACH);
    flight.ok = fitTrajectory(flight.request, limits_, cfg.flight_clearance, field,
                              flight.trajectory, flight.stats, flight.error);
    flight.ms = elapsedMs(t0);
    warnStage("trajectory", flight.ms);

    // Read the limits back from the finished flight
    if (flight.ok)
        flight.check = checkTrajectory(flight.trajectory, flight.request, limits_, field,
                                       &base_->grid());
    return flight;
}


void EnhancedPlanner::routeLegs(const std::vector<Viewpoint>& stops, SmoothFlight& flight) const
{
    // List the nodes from the start back to it and the camera change of every leg
    FlightRequest& request = flight.request;
    request.nodes = base_->tourNodes(stops);
    request.nodes.push_back(base_->config().start);
    const int legs = int(request.nodes.size()) - 1;
    request.camera_change.assign(size_t(legs), 0.0);
    for (int l = 1; l + 1 < legs; ++l)
        request.camera_change[size_t(l)] = cameraChange(stops[size_t(l - 1)], stops[size_t(l)]);

    // Route the legs that cannot stay straight
    request.detours.resize(size_t(legs));
    const PathGrid& grid = base_->grid();
    int detours = 0;
    int unresolved = 0;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(base_->config().threads) \
        reduction(+ : detours, unresolved)
    for (int l = 0; l < legs; ++l) {
        const Eigen::Vector3d& a = request.nodes[size_t(l)];
        const Eigen::Vector3d& b = request.nodes[size_t(l + 1)];
        const bool start_leg = l == 0 || l + 1 == legs;
        if (start_leg ? !grid.segmentBlocked(a, b) : grid.segmentOpen(a, b))
            continue;
        bool ok = false;
        std::vector<Eigen::Vector3d> path;
        grid.pathLength(a, b, &path, ok);
        if (!ok) {
            ++unresolved;
            continue;
        }
        ++detours;
        request.detours[size_t(l)].assign(path.begin() + 1, path.end() - 1);
    }
    flight.detours = detours;
    flight.unresolved = unresolved;
}


std::vector<int> flightOrder(const RunResult& run, const CoverSolution& cover,
                             const TourResult& tour)
{
    // Turn the tour until the start comes first, node j + 1 is the j-th chosen viewpoint
    std::vector<int> nodes = tour.order;
    std::rotate(nodes.begin(), std::find(nodes.begin(), nodes.end(), 0), nodes.end());
    std::vector<int> order;
    order.reserve(nodes.size());
    for (const int node : nodes)
        order.push_back(node == 0 ? int(run.views.size()) : cover.chosen[size_t(node - 1)]);
    return order;
}


std::vector<Viewpoint> stopsInOrder(const std::vector<Viewpoint>& views,
                                    const std::vector<int>& order)
{
    std::vector<Viewpoint> stops;
    stops.reserve(order.size());
    for (const int j : order) {
        if (j < int(views.size()))
            stops.push_back(views[size_t(j)]);
    }
    return stops;
}

}  // namespace coverage
