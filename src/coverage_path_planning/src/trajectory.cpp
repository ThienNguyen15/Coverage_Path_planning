/* =========================================================================
    trajectory.cpp, fit, stretch and check of a smooth flight

    1. FlightTrajectory
       - Stretching the time by a factor divides the coefficient of the k-th
         power by the k-th power of that factor, the path stays the same
       - Binary search of the piece by time

    2. fitTrajectory
       - L-BFGS stops when the cost hardly falls over a few iterations, a
         stop of its line search keeps the last point it accepted
       - Rounds with a growing distance weight are capped

    3. checkTrajectory
       - Peaks over samples a fixed time apart, the camera peak follows from
         its profile, a viewpoint error is read at the time of the viewpoint
   ========================================================================= */
#include "coverage_path_planning/geometry.hpp"
#include "coverage_path_planning/trajectory.hpp"

#include <cmath>
#include <limits>
#include <algorithm>
#include <gcopter/lbfgs.hpp>

namespace coverage {

namespace {

constexpr int LBFGS_MEMORY = 32;                // corrections kept by the solver
constexpr int LBFGS_PAST = 5;                   // iterations the stop test looks back
constexpr double LBFGS_DELTA = 1e-5;            // relative decrease that stops the solver
constexpr int LBFGS_ITERATIONS = 6000;
constexpr int LBFGS_LINE_SEARCH = 128;
constexpr double LBFGS_MIN_STEP = 1e-32;
constexpr int MAX_ROUNDS = 4;                   // fits with a growing distance weight
constexpr double WEIGHT_GROWTH = 10.0;
constexpr double SAMPLE_TIME = 0.02;            // seconds between two samples of the check


/* =========================================================================
    Callback of the L-BFGS solver
   ========================================================================= */
double evaluateCost(void* cost, const Eigen::VectorXd& x, Eigen::VectorXd& gradient)
{
    return static_cast<TrajectoryCost*>(cost)->evaluate(x, gradient);
}


/* =========================================================================
    Smallest distance to the surface between the first and the last viewpoint
   ========================================================================= */
double leastDistance(const FlightTrajectory& flight, const DistanceField& field)
{
    double least = std::numeric_limits<double>::infinity();
    if (flight.legCount() < 3)
        return least;
    const double begin = flight.legBegin(1);
    const double end = flight.legBegin(flight.legCount() - 1);
    const int steps = std::max(1, int(std::ceil((end - begin) / SAMPLE_TIME)));
    for (int s = 0; s <= steps; ++s)
        least = std::min(least,
                         field.exact(flight.at(begin + (end - begin) * s / steps).position));
    return least;
}

}  // namespace


FlightTrajectory::FlightTrajectory(const Eigen::MatrixX3d& coefficients,
                                   const Eigen::VectorXd& piece_times,
                                   const std::vector<int>& first_piece, double stretch)
    : first_piece_(first_piece)
{
    begin_.push_back(0.0);
    for (Eigen::Index i = 0; i < piece_times.size(); ++i) {
        Eigen::Matrix<double, 6, 3> piece = coefficients.block<6, 3>(6 * i, 0);
        double scale = 1.0;
        for (int power = 0; power < 6; ++power) {
            piece.row(power) /= scale;
            scale *= stretch;
        }
        pieces_.push_back(piece);
        begin_.push_back(begin_.back() + stretch * piece_times[i]);
    }
}


FlightState FlightTrajectory::at(double t) const
{
    FlightState state;
    if (pieces_.empty())
        return state;

    // Find the piece flown at this time and the time inside it
    const double clamped = std::clamp(t, 0.0, duration());
    const auto after = std::upper_bound(begin_.begin(), begin_.end() - 1, clamped);
    const size_t i = size_t(after - begin_.begin()) - 1;
    const double u = clamped - begin_[i];
    const Eigen::Matrix<double, 6, 3>& c = pieces_[i];

    // Sum the powers from the highest one down
    Eigen::RowVector3d p = c.row(5);
    Eigen::RowVector3d v = 5.0 * c.row(5);
    Eigen::RowVector3d a = 20.0 * c.row(5);
    for (int power = 4; power >= 0; --power) {
        p = p * u + c.row(power);
        if (power >= 1)
            v = v * u + double(power) * c.row(power);
        if (power >= 2)
            a = a * u + double(power * (power - 1)) * c.row(power);
    }
    state.position = p.transpose();
    state.velocity = v.transpose();
    state.acceleration = a.transpose();
    return state;
}


bool fitTrajectory(const FlightRequest& request, const MotionLimits& limits, double clearance,
                   DistanceField& field, FlightTrajectory& flight, TrajectoryStats& stats,
                   std::string& error)
{
    const Clock::time_point t0 = Clock::now();
    const size_t legs = request.nodes.size() - 1;
    if (request.nodes.size() < 3 || request.camera_change.size() != legs ||
        request.detours.size() != legs) {
        error = "a flight needs a viewpoint, and a camera change and a detour list per leg";
        return false;
    }
    TrajectoryCost cost(request, limits, clearance, field);
    Eigen::VectorXd x = cost.startPoint();
    Eigen::VectorXd gradient;
    lbfgs::lbfgs_parameter_t param;
    param.mem_size = LBFGS_MEMORY;
    param.past = LBFGS_PAST;
    param.delta = LBFGS_DELTA;
    param.g_epsilon = 0.0;
    param.max_iterations = LBFGS_ITERATIONS;
    param.max_linesearch = LBFGS_LINE_SEARCH;
    param.min_step = LBFGS_MIN_STEP;

    // Fit until the flight keeps its distance, every round starts from the last one
    for (int round = 0; round < MAX_ROUNDS; ++round) {
        double value = 0.0;
        lbfgs::lbfgs_optimize(x, value, evaluateCost, nullptr, nullptr, &cost, param);
        if (!std::isfinite(cost.evaluate(x, gradient))) {
            error = "the fit of the trajectory diverged";
            return false;
        }
        stats.rounds = round + 1;
        stats.stretch = cost.stretch();
        flight = FlightTrajectory(cost.coefficients(), cost.pieceTimes(), cost.firstPiece(),
                                  stats.stretch);
        if (leastDistance(flight, field) >= clearance)
            break;
        cost.raiseDistanceWeight(WEIGHT_GROWTH);
    }
    stats.pieces = int(cost.pieceTimes().size());
    stats.evaluations = cost.evaluations();
    stats.ms = elapsedMs(t0);
    return true;
}


FlightCheck checkTrajectory(const FlightTrajectory& flight, const FlightRequest& request,
                            const MotionLimits& limits, const DistanceField& field,
                            const PathGrid* grid)
{
    FlightCheck check;
    check.min_distance = leastDistance(flight, field);

    // Read the peaks and the cells of the whole flight
    const int steps = std::max(1, int(std::ceil(flight.duration() / SAMPLE_TIME)));
    Eigen::Vector3d last = request.nodes.front();
    for (int s = 0; s <= steps; ++s) {
        const FlightState state = flight.at(flight.duration() * s / steps);
        check.length += (state.position - last).norm();
        last = state.position;
        check.max_speed = std::max(check.max_speed, state.velocity.norm());
        check.max_acceleration = std::max(check.max_acceleration, state.acceleration.norm());
        if (grid && !grid->reachable(state.position))
            ++check.closed_samples;
    }

    // Read the state at every viewpoint and the camera on every leg
    const size_t legs = flight.legCount();
    for (size_t l = 0; l < legs; ++l) {
        const FlightState state = flight.at(flight.legBegin(l));
        const double miss = (state.position - request.nodes[l]).norm();
        check.viewpoint_error = std::max(check.viewpoint_error, miss);
        const double time = flight.legBegin(l + 1) - flight.legBegin(l);
        const double turn = cameraTurnTime(request.camera_change[l], limits.camera_rate);
        check.max_camera_rate = std::max(check.max_camera_rate, limits.camera_rate * turn / time);
        if (l == 0)
            continue;
        check.max_photo_speed = std::max(check.max_photo_speed, state.velocity.norm());
        check.mean_photo_speed += state.velocity.norm() / double(legs - 1);
    }
    return check;
}

}  // namespace coverage
