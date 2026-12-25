/* =========================================================================
    cover_fixture.hpp, small visibility matrices shared by the unit tests

    1. fromColumns
       - Matrix from the row list of every column, in any order

    2. PlanInstance, randomInstance
       - Random viewpoints in a box above the start, each sees a few rows
         that lie close together, every row is seen at least once
   ========================================================================= */
#pragma once

#include "coverage_path_planning/camera.hpp"
#include "coverage_path_planning/visibility.hpp"

#include <cmath>
#include <random>
#include <vector>
#include <algorithm>
#include <Eigen/Dense>

namespace fixture {

/* =========================================================================
    PlanInstance, sampled viewpoints with the rows they see
   ========================================================================= */
struct PlanInstance {
    std::vector<coverage::Viewpoint> views;
    coverage::CoverMatrix matrix;
    Eigen::Vector3d start = Eigen::Vector3d::Zero();
};


/* =========================================================================
    Matrices given column by column and random instances
   ========================================================================= */
inline coverage::CoverMatrix fromColumns(int rows, std::vector<std::vector<int>> columns)
{
    coverage::CoverMatrix a;
    a.rows = rows;
    a.cols = int(columns.size());
    a.col_start.assign(columns.size() + 1, 0);
    for (size_t j = 0; j < columns.size(); ++j) {
        std::vector<int>& col = columns[j];
        std::sort(col.begin(), col.end());
        a.col_rows.insert(a.col_rows.end(), col.begin(), col.end());
        a.col_start[j + 1] = int64_t(a.col_rows.size());
    }
    a.buildRows();
    return a;
}


inline PlanInstance randomInstance(int candidates, int rows, double box, uint64_t seed)
{
    PlanInstance inst;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::uniform_int_distribution<int> any(0, candidates - 1);
    std::vector<std::vector<int>> columns(static_cast<size_t>(candidates));
    for (int j = 0; j < candidates; ++j) {
        coverage::Viewpoint v;
        v.position = box * Eigen::Vector3d(u(rng), u(rng), u(rng));
        v.yaw = M_PI * (2.0 * u(rng) - 1.0);
        v.pitch = 0.5 * (2.0 * u(rng) - 1.0);
        inst.views.push_back(v);
        const int first = int(u(rng) * rows);
        const int count = 1 + int(3.0 * u(rng));
        for (int q = 0; q < count; ++q)
            columns[size_t(j)].push_back((first + q) % rows);
        std::sort(columns[size_t(j)].begin(), columns[size_t(j)].end());
        columns[size_t(j)].erase(std::unique(columns[size_t(j)].begin(), columns[size_t(j)].end()),
                                 columns[size_t(j)].end());
    }

    // Give every row nobody sees to one viewpoint
    for (int i = 0; i < rows; ++i) {
        bool seen = false;
        for (const std::vector<int>& col : columns)
            seen = seen || std::find(col.begin(), col.end(), i) != col.end();
        if (!seen)
            columns[size_t(any(rng))].push_back(i);
    }
    inst.matrix = fromColumns(rows, columns);
    inst.start = Eigen::Vector3d(0.5 * box, -0.2 * box, 0.0);
    return inst;
}

}  // namespace fixture
