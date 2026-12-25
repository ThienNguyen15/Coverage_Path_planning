/* =========================================================================
    geometry.hpp, integer cell keys and small helpers shared by all stages

    1. floorDiv
       - Integer division rounding toward minus infinity, so negative cell
         indices fall into the right coarse cell

    2. packCell
       - Packs a signed cell index into one 64-bit key, X bits per axis
       - Key of the coarse cell in the patch grouping

    3. chebyshev, cellOf
       - Infinity norm between two cell indices
       - Cell index of a point for a given cell edge

    4. elapsedMs
       - Milliseconds since a steady_clock time point, for stage timing
   ========================================================================= */
#pragma once

#include <cmath>
#include <chrono>
#include <cstdint>
#include <Eigen/Dense>

namespace coverage {

constexpr int CELL_KEY_BITS = 20;                                       // bits per axis
constexpr int64_t CELL_KEY_OFFSET = int64_t(1) << (CELL_KEY_BITS - 1);  // shift to unsigned

/* =========================================================================
    Clock, time source of every stage time, the system clock may jump
   ========================================================================= */
using Clock = std::chrono::steady_clock;


/* =========================================================================
    Cell index arithmetic and the stage timer
   ========================================================================= */
inline int floorDiv(int a, int b)
{
    int q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0)))
        --q;
    return q;
}


inline uint64_t packCell(const Eigen::Vector3i& c)
{
    const uint64_t mask = (uint64_t(1) << CELL_KEY_BITS) - 1;
    const uint64_t x = uint64_t(int64_t(c.x()) + CELL_KEY_OFFSET) & mask;
    const uint64_t y = uint64_t(int64_t(c.y()) + CELL_KEY_OFFSET) & mask;
    const uint64_t z = uint64_t(int64_t(c.z()) + CELL_KEY_OFFSET) & mask;
    return (x << (2 * CELL_KEY_BITS)) | (y << CELL_KEY_BITS) | z;
}


inline int chebyshev(const Eigen::Vector3i& a, const Eigen::Vector3i& b)
{
    return (a - b).cwiseAbs().maxCoeff();
}


inline Eigen::Vector3i cellOf(const Eigen::Vector3d& p, double edge)
{
    return Eigen::Vector3i(int(std::floor(p.x() / edge)), int(std::floor(p.y() / edge)),
                           int(std::floor(p.z() / edge)));
}


inline double elapsedMs(const Clock::time_point& t0)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

}  // namespace coverage
