/* =========================================================================
    test_two_phase.cpp, error of the two-phase method against the joint
    optimum

    1. Counterexample of the report
       - Start and two cheap viewpoints on a small triangle, one viewpoint
         far away that sees both patches, two-phase pays the long detour

    2. Minimal covers suffice
       - On random tiny instances the best minimal cover equals the best
         cover over every subset, tours solved by Held-Karp
   ========================================================================= */
#include "coverage_path_planning/tsp.hpp"
#include "coverage_path_planning/set_cover.hpp"
#include "coverage_path_planning/visibility.hpp"
#include "coverage_path_planning/joint_solver.hpp"

#include <cmath>
#include <random>
#include <string>
#include <vector>
#include <algorithm>
#include <gtest/gtest.h>

namespace {

/* =========================================================================
    Matrix helper, columns given as sorted row lists
   ========================================================================= */
coverage::CoverMatrix fromColumns(int rows, const std::vector<std::vector<int>>& columns)
{
    coverage::CoverMatrix a;
    a.rows = rows;
    a.cols = int(columns.size());
    a.col_start.assign(columns.size() + 1, 0);
    for (size_t j = 0; j < columns.size(); ++j) {
        a.col_rows.insert(a.col_rows.end(), columns[j].begin(), columns[j].end());
        a.col_start[j + 1] = int64_t(a.col_rows.size());
    }
    a.buildRows();
    return a;
}

}  // namespace


TEST(TwoPhase, CounterexampleOfTheReport)
{
    // Place the start and b1, b2 on a triangle of side delta, a at distance D
    const double delta = 1.0;
    const double far = 100.0;
    const double lambda = 1.0;
    const std::vector<Eigen::Vector3d> nodes = {
        Eigen::Vector3d(0.0, 0.0, 0.0),
        Eigen::Vector3d(far, 0.0, 0.0),
        Eigen::Vector3d(delta, 0.0, 0.0),
        Eigen::Vector3d(0.5 * delta, 0.5 * std::sqrt(3.0) * delta, 0.0)};
    const coverage::DistanceMatrix d = coverage::euclideanMatrix(nodes);

    // Let candidate a see both patches, b1 and b2 one each
    const coverage::CoverMatrix a = fromColumns(2, {{0, 1}, {0}, {1}});
    const coverage::IlpResult ilp = coverage::solveIlp(a, {}, 10.0);
    ASSERT_TRUE(ilp.optimal);
    ASSERT_EQ(ilp.chosen, std::vector<int>({0}));

    // Enumerate the minimal covers and compare both costs
    std::vector<coverage::CoverTour> covers;
    std::string error;
    ASSERT_TRUE(coverage::enumerateMinimalCovers(a, d, 16, covers, error)) << error;
    ASSERT_EQ(covers.size(), 2u);
    double j_two = -1.0;
    for (const coverage::CoverTour& c : covers) {
        if (c.chosen == ilp.chosen)
            j_two = c.length + lambda * double(c.chosen.size());
    }
    const int best = coverage::bestJoint(covers, lambda);
    ASSERT_GE(best, 0);
    const double j_star = covers[best].length + lambda * double(covers[best].chosen.size());
    EXPECT_NEAR(j_two, 2.0 * far + lambda, 1e-9);
    EXPECT_NEAR(j_star, 3.0 * delta + 2.0 * lambda, 1e-9);
    EXPECT_EQ(covers[best].chosen, std::vector<int>({1, 2}));

    // Check that a large lambda makes the two-phase cover optimal again
    const int heavy = coverage::bestJoint(covers, 1000.0);
    EXPECT_EQ(covers[heavy].chosen, ilp.chosen);
}


TEST(TwoPhase, MinimalCoversSuffice)
{
    for (uint64_t seed = 1; seed <= 15; ++seed) {
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> u(0.0, 30.0);
        std::bernoulli_distribution keep(0.35);
        const int n = 7;
        const int rows = 6;

        // Draw a random instance where every row has a candidate
        std::vector<std::vector<int>> columns(static_cast<size_t>(n));
        for (int i = 0; i < rows; ++i) {
            bool seen = false;
            for (int j = 0; j < n; ++j) {
                if (keep(rng)) {
                    columns[j].push_back(i);
                    seen = true;
                }
            }
            if (!seen)
                columns[i % n].push_back(i);
        }
        const coverage::CoverMatrix a = fromColumns(rows, columns);
        std::vector<Eigen::Vector3d> nodes;
        for (int v = 0; v <= n; ++v)
            nodes.emplace_back(u(rng), u(rng), 0.0);
        const coverage::DistanceMatrix d = coverage::euclideanMatrix(nodes);

        std::vector<coverage::CoverTour> covers;
        std::string error;
        ASSERT_TRUE(coverage::enumerateMinimalCovers(a, d, 16, covers, error)) << error;
        for (const double lambda : {0.0, 3.0, 30.0}) {
            const int best = coverage::bestJoint(covers, lambda);
            ASSERT_GE(best, 0);
            const double j_min = covers[best].length + lambda * double(covers[best].chosen.size());

            // Search every cover, minimal or not, with exact tours
            double j_all = 1e300;
            for (int mask = 1; mask < (1 << n); ++mask) {
                std::vector<int> chosen;
                for (int j = 0; j < n; ++j) {
                    if ((mask >> j) & 1)
                        chosen.push_back(j);
                }
                if (!coverage::isCover(a, chosen))
                    continue;
                const int k = int(chosen.size()) + 1;
                coverage::DistanceMatrix sub(k, k);
                std::vector<int> node = {0};
                for (const int j : chosen)
                    node.push_back(j + 1);
                for (int p = 0; p < k; ++p) {
                    for (int q = 0; q < k; ++q)
                        sub(p, q) = d(node[p], node[q]);
                }
                std::vector<int> tour;
                double length = 0.0;
                ASSERT_TRUE(coverage::heldKarp(sub, tour, length));
                j_all = std::min(j_all, length + lambda * double(chosen.size()));
            }
            EXPECT_NEAR(j_min, j_all, 1e-9) << "seed " << seed << " lambda " << lambda;
        }
    }
}
