/* =========================================================================
    flight_timeline.cpp, legs joined into one path and read back by time

    1. FlightTimeline::FlightTimeline
       - A tour starts at the start node whatever node the order begins with,
         leg lengths come from the vertices, equal to the evaluated ones
       - A smooth flight already runs from the start back to it, its vertices
         lie close enough to follow every curve on the screen

    2. FlightTimeline::at
       - Binary search of the leg by time
       - A stop leg finds the segment by length, a smooth one by time

    3. vertexAfter
       - First vertex of a leg beyond a path length or a time
   ========================================================================= */
#include "coverage_path_planning/flight_model.hpp"
#include "coverage_path_planning/flight_timeline.hpp"

#include <cmath>
#include <algorithm>

namespace coverage {

namespace {

constexpr double VERTEX_TIME = 0.25;            // seconds between two vertices of a smooth path


/* =========================================================================
    Vertex reached next inside a leg, marks rise from vertex to vertex
   ========================================================================= */
size_t vertexAfter(const std::vector<double>& marks, double reach, size_t lo, size_t hi)
{
    const auto begin = marks.begin();
    const size_t next = size_t(std::upper_bound(begin + long(lo), begin + long(hi), reach) - begin);
    return std::max(next, lo + 1);
}

}  // namespace


FlightTimeline::FlightTimeline(const TourResult& tour, const std::vector<Viewpoint>& stops,
                               double v_max, double a_max)
    : v_max_(v_max), a_max_(a_max)
{
    const size_t k = tour.order.size();
    if (!tour.ok || k < 2 || tour.legs.size() != k)
        return;
    const size_t first =
        size_t(std::find(tour.order.begin(), tour.order.end(), 0) - tour.order.begin());

    // Join the legs, every leg starts at the last vertex of the one before
    start_time_.push_back(0.0);
    for (size_t e = 0; e < k; ++e) {
        const size_t at = (first + e) % k;
        const std::vector<Eigen::Vector3d>& leg = tour.legs[at];
        if (path_.empty()) {
            path_.push_back(leg.front());
            along_.push_back(0.0);
        }
        first_vertex_.push_back(path_.size() - 1);
        const double begin = along_.back();
        for (size_t q = 1; q < leg.size(); ++q) {
            along_.push_back(along_.back() + (leg[q] - path_.back()).norm());
            path_.push_back(leg[q]);
        }
        around_.push_back(leg.size() > 2);
        start_time_.push_back(start_time_.back() + legTime(along_.back() - begin, v_max, a_max));
        const int node = tour.order[(at + 1) % k];
        if (node > 0)
            views_.push_back(stops[size_t(node) - 1]);
    }
    first_vertex_.push_back(path_.size() - 1);
}


FlightTimeline::FlightTimeline(const SmoothFlight& flight, const std::vector<Viewpoint>& stops)
{
    if (!flight.ok)
        return;
    trajectory_ = flight.trajectory;
    views_ = stops;

    // Sample every leg evenly, its last vertex is the next node
    path_.push_back(trajectory_.at(0.0).position);
    along_.push_back(0.0);
    vertex_time_.push_back(0.0);
    start_time_.push_back(0.0);
    for (size_t l = 0; l < trajectory_.legCount(); ++l) {
        const double begin = trajectory_.legBegin(l);
        const double time = trajectory_.legBegin(l + 1) - begin;
        const int steps = std::max(1, int(std::ceil(time / VERTEX_TIME)));
        first_vertex_.push_back(path_.size() - 1);
        for (int q = 1; q <= steps; ++q) {
            vertex_time_.push_back(q == steps ? begin + time : begin + time * q / steps);
            const Eigen::Vector3d p = trajectory_.at(vertex_time_.back()).position;
            along_.push_back(along_.back() + (p - path_.back()).norm());
            path_.push_back(p);
        }
        around_.push_back(!flight.request.detours[l].empty());
        start_time_.push_back(vertex_time_.back());
    }
    first_vertex_.push_back(path_.size() - 1);
}


FlightSample FlightTimeline::at(double t) const
{
    FlightSample s;
    if (path_.empty())
        return s;

    // Find the leg flown at this time and the state inside it
    const size_t legs = start_time_.size() - 1;
    const size_t after = size_t(std::upper_bound(start_time_.begin(), start_time_.end(), t) -
                                start_time_.begin());
    const size_t leg = std::min(std::max(after, size_t(1)) - 1, legs - 1);
    const size_t lo = first_vertex_[leg];
    const size_t hi = first_vertex_[leg + 1];
    const double local = t - start_time_[leg];
    const bool smooth = trajectory_.legCount() > 0;
    if (smooth)
        readTrajectory(t, lo, hi, s);
    else
        readStopLeg(local, lo, hi, s);

    // Look ahead on a leg around the structure until its last metres
    const double reach = s.travelled + LOOK_AHEAD;
    s.bent = around_[leg] && reach < along_[hi];
    if (s.bent) {
        const size_t w = vertexAfter(along_, reach, lo, hi);
        const double u = (reach - along_[w - 1]) / (along_[w] - along_[w - 1]);
        s.ahead = path_[w - 1] + u * (path_[w] - path_[w - 1]);
    }

    // Ease the camera angles from the last viewpoint to the next one
    s.reached = std::min(leg, views_.size());
    if (views_.empty())
        return s;
    const Viewpoint& from = views_[leg > 0 ? leg - 1 : 0];
    const Viewpoint& to = views_[std::min(leg, views_.size() - 1)];
    const double time = start_time_[leg + 1] - start_time_[leg];
    const double u = time > 0.0 ? std::clamp(local / time, 0.0, 1.0) : 1.0;
    const double ease = smooth ? cameraEase(u) : u * u * (3.0 - 2.0 * u);
    s.yaw = from.yaw + ease * std::remainder(to.yaw - from.yaw, 2.0 * M_PI);
    s.pitch = from.pitch + ease * (to.pitch - from.pitch);
    return s;
}


void FlightTimeline::readStopLeg(double local, size_t lo, size_t hi, FlightSample& s) const
{
    // Place the state of the leg on the segment of the path
    const LegState state = legState(along_[hi] - along_[lo], local, v_max_, a_max_);
    s.travelled = along_[lo] + state.travelled;
    s.passed = vertexAfter(along_, s.travelled, lo, hi);
    const size_t v = std::min(s.passed, path_.size() - 1);
    const Eigen::Vector3d segment = path_[v] - path_[v - 1];
    const double length = segment.norm();
    s.position = path_[v];
    if (length > 0.0) {
        const Eigen::Vector3d dir = segment / length;
        s.position = path_[v - 1] + (s.travelled - along_[v - 1]) * dir;
        s.velocity = state.speed * dir;
        s.acceleration = state.acceleration * dir;
    }
}


void FlightTimeline::readTrajectory(double t, size_t lo, size_t hi, FlightSample& s) const
{
    // Take the exact state, share the way between two vertices by time so it never shrinks
    const FlightState state = trajectory_.at(t);
    s.position = state.position;
    s.velocity = state.velocity;
    s.acceleration = state.acceleration;
    s.passed = vertexAfter(vertex_time_, t, lo, hi);
    const size_t v = s.passed;
    const double span = vertex_time_[v] - vertex_time_[v - 1];
    const double share =
        span > 0.0 ? std::clamp((t - vertex_time_[v - 1]) / span, 0.0, 1.0) : 1.0;
    s.travelled = along_[v - 1] + share * (along_[v] - along_[v - 1]);
}

}  // namespace coverage
