/* =========================================================================
    trajectory_cost.cpp, flight time, jerk and penalties with their gradient

    1. TrajectoryCost::TrajectoryCost
       - Splits a straight leg into X equal pieces and a detour into pieces
         of a few metres, the inner points start evenly along the leg

    2. TrajectoryCost::evaluate
       - Leg time is its lower bound plus a smooth positive function of its
         variable, shared evenly by the pieces of the leg
       - The library solves the banded system of the pieces and carries the
         gradient back to the inner points and the piece times

    3. TrajectoryCost::piecePenalty
       - Trapezoid sum over evenly spaced samples of a one-sided smooth
         penalty, zero while the limit holds

    4. TrajectoryCost::stretch
       - Least factor on all times that makes every limit hold exactly, the
         peaks come from the roots of polynomials, not from samples
   ========================================================================= */
#include "coverage_path_planning/trajectory_cost.hpp"

#include <cmath>
#include <algorithm>
#include <gcopter/minco.hpp>

namespace coverage {

namespace {

using Vector6d = Eigen::Matrix<double, 6, 1>;

constexpr double JERK_WEIGHT = 0.01;            // seconds per unit of squared jerk
constexpr double SPEED_WEIGHT = 30.0;
constexpr double ACCELERATION_WEIGHT = 60.0;
constexpr double PHOTO_WEIGHT = 60.0;
constexpr double DISTANCE_WEIGHT = 200.0;
constexpr double DISTANCE_MARGIN = 0.05;        // metres asked on top of the clearance
constexpr double START_SLACK = 0.02;            // metres a start leg may lose
constexpr double HINGE_WIDTH = 0.02;            // smooth part of a penalty
constexpr int SAMPLES = 12;                     // sample intervals per piece
constexpr int LEG_PIECES = 2;                   // pieces of a straight leg
constexpr double DETOUR_PIECE = 3.0;            // metres of a detour per piece


/* =========================================================================
    One-sided penalty and the map from any number to a positive one
   ========================================================================= */
double hinge(double excess, double& slope)
{
    // Case A, the limit holds
    if (excess <= 0.0) {
        slope = 0.0;
        return 0.0;
    }

    // Case B, a straight line beyond the smooth part
    if (excess >= HINGE_WIDTH) {
        slope = 1.0;
        return excess - 0.5 * HINGE_WIDTH;
    }

    // Case C, a polynomial that joins both with two continuous derivatives
    const double u = excess / HINGE_WIDTH;
    slope = u * u * (3.0 - 2.0 * u);
    return HINGE_WIDTH * u * u * u * (1.0 - 0.5 * u);
}


double positive(double x)
{
    return x > 0.0 ? 1.0 + x * (1.0 + 0.5 * x) : 1.0 / (1.0 - x * (1.0 - 0.5 * x));
}


double positiveSlope(double x)
{
    if (x > 0.0)
        return 1.0 + x;
    const double value = positive(x);
    return (1.0 - x) * value * value;
}


double positiveInverse(double value)
{
    return value > 1.0 ? std::sqrt(2.0 * value - 1.0) - 1.0 : 1.0 - std::sqrt(2.0 / value - 1.0);
}

}  // namespace


TrajectoryCost::TrajectoryCost(const FlightRequest& request, const MotionLimits& limits,
                               double clearance, DistanceField& field)
    : limits_(limits),
      field_(&field),
      spline_(std::make_unique<minco::MINCO_S3NU>()),
      distance_weight_(DISTANCE_WEIGHT),
      distance_kept_(clearance + DISTANCE_MARGIN)
{
    // Ask the legs of the start only for the distance the start itself has
    start_distance_ =
        std::min(distance_kept_, field.exact(request.nodes.front()) - START_SLACK);

    // Cut every leg into pieces, the last piece needs no end point
    for (size_t leg = 0; leg + 1 < request.nodes.size(); ++leg)
        addLeg(request, leg);
    const int pieces = int(point_.cols());
    first_piece_.push_back(pieces);
    point_.conservativeResize(Eigen::NoChange, pieces - 1);
    piece_time_.resize(pieces);

    // Start and end the flight at rest
    Eigen::Matrix3d head = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d tail = Eigen::Matrix3d::Zero();
    head.col(0) = request.nodes.front();
    tail.col(0) = request.nodes.back();
    spline_->setConditions(head, tail, pieces);
}


TrajectoryCost::~TrajectoryCost() = default;


void TrajectoryCost::addLeg(const FlightRequest& request, size_t leg)
{
    // Measure the way of the leg, straight or over its bends
    std::vector<Eigen::Vector3d> way = {request.nodes[leg]};
    way.insert(way.end(), request.detours[leg].begin(), request.detours[leg].end());
    way.push_back(request.nodes[leg + 1]);
    std::vector<double> along(way.size(), 0.0);
    for (size_t q = 1; q < way.size(); ++q)
        along[q] = along[q - 1] + (way[q] - way[q - 1]).norm();
    const double length = along.back();
    const int pieces = request.detours[leg].empty()
                           ? LEG_PIECES
                           : std::max(LEG_PIECES, int(std::ceil(length / DETOUR_PIECE)));

    // Place the end points of its pieces evenly on that way
    const int first = int(point_.cols());
    first_piece_.push_back(first);
    point_.conservativeResize(Eigen::NoChange, first + pieces);
    size_t next = 1;
    for (int q = 1; q < pieces; ++q) {
        const double reach = length * q / pieces;
        while (next + 1 < way.size() && along[next] < reach)
            ++next;
        const double step = along[next] - along[next - 1];
        const double share = step > 0.0 ? (reach - along[next - 1]) / step : 0.0;
        point_.col(first + q - 1) = way[next - 1] + share * (way[next] - way[next - 1]);
        free_point_.push_back(first + q - 1);
    }
    point_.col(first + pieces - 1) = request.nodes[leg + 1];

    // Bound the leg time by the top speed and by the camera, start a little above
    const double straight = (request.nodes[leg + 1] - request.nodes[leg]).norm();
    least_time_.push_back(std::max(straight / limits_.v_max,
                                   cameraTurnTime(request.camera_change[leg],
                                                  limits_.camera_rate)));
    first_time_.push_back(std::max(1.15 * least_time_.back() + 0.05,
                                   0.75 * legTime(length, limits_.v_max, limits_.a_max)));
}


Eigen::VectorXd TrajectoryCost::startPoint() const
{
    const size_t legs = least_time_.size();
    Eigen::VectorXd x(Eigen::Index(legs + 3 * free_point_.size()));
    for (size_t l = 0; l < legs; ++l)
        x[Eigen::Index(l)] = positiveInverse(first_time_[l] - least_time_[l]);
    for (size_t q = 0; q < free_point_.size(); ++q)
        x.segment<3>(Eigen::Index(legs + 3 * q)) = point_.col(free_point_[q]);
    return x;
}


double TrajectoryCost::evaluate(const Eigen::VectorXd& x, Eigen::VectorXd& gradient)
{
    // Turn the variables into piece times and inner points
    ++evaluations_;
    const size_t legs = least_time_.size();
    for (size_t l = 0; l < legs; ++l) {
        const int count = first_piece_[l + 1] - first_piece_[l];
        const double time = least_time_[l] + positive(x[Eigen::Index(l)]);
        piece_time_.segment(first_piece_[l], count).setConstant(time / count);
    }
    for (size_t q = 0; q < free_point_.size(); ++q)
        point_.col(free_point_[q]) = x.segment<3>(Eigen::Index(legs + 3 * q));

    // Fit the pieces, count the flight time and the jerk
    double jerk = 0.0;
    spline_->setParameters(point_, piece_time_);
    spline_->getEnergy(jerk);
    spline_->getEnergyPartialGradByCoeffs(by_coefficient_);
    spline_->getEnergyPartialGradByTimes(by_piece_time_);
    by_coefficient_ *= JERK_WEIGHT;
    by_piece_time_ *= JERK_WEIGHT;
    by_piece_time_.array() += 1.0;
    double cost = piece_time_.sum() + JERK_WEIGHT * jerk;

    // Add what every piece and every photo breaks
    for (int i = 0; i < int(piece_time_.size()); ++i)
        cost += piecePenalty(i);
    cost += photoPenalty();

    // Carry the gradient back to the variables
    spline_->propogateGrad(by_coefficient_, by_piece_time_, by_point_, by_time_);
    gradient.resize(x.size());
    for (size_t l = 0; l < legs; ++l) {
        const int count = first_piece_[l + 1] - first_piece_[l];
        gradient[Eigen::Index(l)] = by_time_.segment(first_piece_[l], count).sum() / count *
                                    positiveSlope(x[Eigen::Index(l)]);
    }
    for (size_t q = 0; q < free_point_.size(); ++q)
        gradient.segment<3>(Eigen::Index(legs + 3 * q)) = by_point_.col(free_point_[q]);
    return cost;
}


double TrajectoryCost::piecePenalty(int piece)
{
    const Eigen::Matrix<double, 6, 3> c = spline_->getCoeffs().block<6, 3>(6 * piece, 0);
    const double time = piece_time_[piece];
    const size_t legs = least_time_.size();
    const bool at_start = piece < first_piece_[1] || piece >= first_piece_[legs - 1];
    const double distance_asked = at_start ? start_distance_ : distance_kept_;
    double cost = 0.0;
    for (int s = 0; s <= SAMPLES; ++s) {
        // Read the state at the sample, every row of the basis is one derivative
        const double share = double(s) / SAMPLES;
        const double t = share * time;
        const double t2 = t * t;
        const double t3 = t2 * t;
        const double t4 = t2 * t2;
        const Vector6d b0 = (Vector6d() << 1.0, t, t2, t3, t4, t4 * t).finished();
        const Vector6d b1 =
            (Vector6d() << 0.0, 1.0, 2.0 * t, 3.0 * t2, 4.0 * t3, 5.0 * t4).finished();
        const Vector6d b2 = (Vector6d() << 0.0, 0.0, 2.0, 6.0 * t, 12.0 * t2, 20.0 * t3).finished();
        const Vector6d b3 = (Vector6d() << 0.0, 0.0, 0.0, 6.0, 24.0 * t, 60.0 * t2).finished();
        const Eigen::Vector3d position = c.transpose() * b0;
        const Eigen::Vector3d velocity = c.transpose() * b1;
        const Eigen::Vector3d acceleration = c.transpose() * b2;
        const Eigen::Vector3d jerk = c.transpose() * b3;

        // Add one broken limit, direction is the slope of its excess by the state it reads
        const double weight = (s == 0 || s == SAMPLES ? 0.5 : 1.0) / SAMPLES;
        double broken = 0.0;
        double by_time = 0.0;
        auto penalise = [&](double excess, double factor, const Eigen::Vector3d& direction,
                            const Vector6d& basis, const Eigen::Vector3d& rate) {
            double slope = 0.0;
            const double value = hinge(excess, slope);
            if (value <= 0.0)
                return;
            const Eigen::Vector3d pull = factor * slope * direction;
            by_coefficient_.block<6, 3>(6 * piece, 0) +=
                (weight * time) * basis * pull.transpose();
            broken += factor * value;
            by_time += pull.dot(rate);
        };
        penalise(velocity.squaredNorm() - limits_.v_max * limits_.v_max, SPEED_WEIGHT,
                 2.0 * velocity, b1, acceleration);
        penalise(acceleration.squaredNorm() - limits_.a_max * limits_.a_max, ACCELERATION_WEIGHT,
                 2.0 * acceleration, b2, jerk);
        Eigen::Vector3d away;
        const double distance = field_->at(position, away);
        penalise(distance_asked - distance, distance_weight_, -away, b0, velocity);
        cost += weight * time * broken;
        by_piece_time_[piece] += weight * (broken + share * time * by_time);
    }
    return cost;
}


double TrajectoryCost::photoPenalty()
{
    // Skip the check when photos are allowed at the top speed
    if (limits_.photo_speed >= limits_.v_max)
        return 0.0;
    double cost = 0.0;
    for (size_t l = 1; l < least_time_.size(); ++l) {
        const int row = 6 * first_piece_[l] + 1;
        const Eigen::Vector3d velocity = spline_->getCoeffs().row(row).transpose();
        double slope = 0.0;
        cost += PHOTO_WEIGHT * hinge(velocity.squaredNorm() -
                                         limits_.photo_speed * limits_.photo_speed, slope);
        by_coefficient_.row(row) += 2.0 * PHOTO_WEIGHT * slope * velocity.transpose();
    }
    return cost;
}


double TrajectoryCost::stretch() const
{
    Trajectory<5> pieces;
    spline_->getTrajectory(pieces);
    double factor = std::max({1.0, pieces.getMaxVelRate() / limits_.v_max,
                              std::sqrt(pieces.getMaxAccRate() / limits_.a_max)});
    for (size_t l = 1; l < least_time_.size() && limits_.photo_speed > 0.0; ++l) {
        const double speed = spline_->getCoeffs().row(6 * first_piece_[l] + 1).norm();
        factor = std::max(factor, speed / limits_.photo_speed);
    }
    return factor;
}


const Eigen::MatrixX3d& TrajectoryCost::coefficients() const
{
    return spline_->getCoeffs();
}

}  // namespace coverage
