/* =========================================================================
    test_tsp.cpp, tour heuristics against exact optima and bounds

    1. Exact solvers
       - Held-Karp equals brute force, DFJ equals Held-Karp

    2. Heuristics and bounds
       - 2-opt returns a local optimum no longer than its start tour
       - MST below the optimum, double tree within twice the MST, nearest
         neighbour within its logarithmic bound
       - Neighbour lists return valid tours that start at node 0

    3. LKH
       - Same length as Held-Karp up to the integer cost rounding, skipped
         when the binary is missing
   ========================================================================= */
#include "coverage_path_planning/tsp.hpp"

#include <cmath>
#include <random>
#include <vector>
#include <numeric>
#include <algorithm>
#include <filesystem>
#include <gtest/gtest.h>

namespace {

/* =========================================================================
    Random instances and their optimum by brute force
   ========================================================================= */
coverage::DistanceMatrix randomMatrix(int k, uint64_t seed)
{
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 100.0);
    std::vector<Eigen::Vector3d> pts;
    for (int i = 0; i < k; ++i)
        pts.emplace_back(u(rng), u(rng), 0.3 * u(rng));
    return coverage::euclideanMatrix(pts);
}


double bruteForce(const coverage::DistanceMatrix& d)
{
    const int k = int(d.rows());
    std::vector<int> perm(static_cast<size_t>(k));
    std::iota(perm.begin(), perm.end(), 0);
    double best = coverage::tourLength(d, perm);
    while (std::next_permutation(perm.begin() + 1, perm.end()))
        best = std::min(best, coverage::tourLength(d, perm));
    return best;
}

}  // namespace


TEST(Tsp, HeldKarpEqualsBruteForce)
{
    for (int k = 2; k <= 9; ++k) {
        const coverage::DistanceMatrix d = randomMatrix(k, 10 + k);
        std::vector<int> tour;
        double length = 0.0;
        ASSERT_TRUE(coverage::heldKarp(d, tour, length));
        EXPECT_TRUE(coverage::isTour(tour, k));
        EXPECT_NEAR(length, coverage::tourLength(d, tour), 1e-9);
        EXPECT_NEAR(length, bruteForce(d), 1e-9) << "k " << k;
    }
}


TEST(Tsp, DfjEqualsHeldKarp)
{
    for (uint64_t seed = 1; seed <= 4; ++seed) {
        const int k = 10 + int(seed);
        const coverage::DistanceMatrix d = randomMatrix(k, 50 + seed);
        std::vector<int> tour;
        double opt = 0.0;
        ASSERT_TRUE(coverage::heldKarp(d, tour, opt));
        const coverage::ExactTspResult ex = coverage::solveDfj(d, 60.0);
        ASSERT_TRUE(ex.optimal);
        EXPECT_TRUE(coverage::isTour(ex.tour, k));
        EXPECT_NEAR(ex.length, opt, 1e-6 * opt);
        EXPECT_LE(ex.bound, ex.length + 1e-6 * opt);
    }
}


TEST(Tsp, HeuristicsAndBounds)
{
    for (uint64_t seed = 1; seed <= 10; ++seed) {
        const int k = 8 + int(seed % 5);
        const coverage::DistanceMatrix d = randomMatrix(k, 100 + seed);
        std::vector<int> best;
        double opt = 0.0;
        ASSERT_TRUE(coverage::heldKarp(d, best, opt));

        // Check nearest neighbour against its bound and 2-opt against its start
        const std::vector<int> nn = coverage::nearestNeighbour(d);
        ASSERT_TRUE(coverage::isTour(nn, k));
        const double nn_len = coverage::tourLength(d, nn);
        EXPECT_LE(nn_len, 0.5 * (std::ceil(std::log2(double(k))) + 1.0) * opt + 1e-9);
        std::vector<int> two = nn;
        coverage::TwoOptStats stats;
        coverage::twoOpt(d, two, 0, stats);
        ASSERT_TRUE(coverage::isTour(two, k));
        EXPECT_TRUE(coverage::isTwoOptLocalOptimum(d, two));
        EXPECT_LE(coverage::tourLength(d, two), nn_len + 1e-9);
        EXPECT_GE(coverage::tourLength(d, two), opt - 1e-9);
        EXPECT_GE(stats.passes, 1u);

        // Check the MST bound and the double tree guarantee
        const double mst = coverage::mstLength(d, nullptr);
        const double dt = coverage::tourLength(d, coverage::doubleTree(d));
        EXPECT_LE(mst, opt + 1e-9);
        EXPECT_LE(dt, 2.0 * mst + 1e-9);
        EXPECT_TRUE(coverage::isTour(coverage::doubleTree(d), k));
    }
}


TEST(Tsp, TwoOptNeighbourLists)
{
    for (uint64_t seed = 1; seed <= 6; ++seed) {
        const int k = 60;
        const coverage::DistanceMatrix d = randomMatrix(k, 300 + seed);
        const std::vector<int> nn = coverage::nearestNeighbour(d);
        const double nn_len = coverage::tourLength(d, nn);

        // Check neighbour lists, a valid tour from the start no longer than the input
        std::vector<int> knn = nn;
        coverage::TwoOptStats ks;
        coverage::twoOpt(d, knn, 8, ks);
        ASSERT_TRUE(coverage::isTour(knn, k));
        EXPECT_EQ(knn.front(), 0);
        EXPECT_LE(coverage::tourLength(d, knn), nn_len + 1e-9);
        EXPECT_GE(ks.passes, 1u);
    }
}


TEST(Tsp, LkhMatchesHeldKarp)
{
    const std::string binary = LKH_DEFAULT_PATH;
    if (!std::filesystem::exists(binary))
        GTEST_SKIP() << "LKH binary not found at " << binary;
    for (uint64_t seed = 1; seed <= 3; ++seed) {
        const int k = 12;
        const coverage::DistanceMatrix d = randomMatrix(k, 500 + seed);
        std::vector<int> tour;
        double opt = 0.0;
        ASSERT_TRUE(coverage::heldKarp(d, tour, opt));
        const coverage::LkhResult lk = coverage::solveLkh(d, binary, seed, 30.0);
        ASSERT_TRUE(lk.ok) << lk.error;
        EXPECT_TRUE(coverage::isTour(lk.tour, k));
        EXPECT_GE(lk.length, opt - 1e-9);
        EXPECT_LE(lk.length, opt + 1e-3 * k);
    }
}


TEST(Tsp, SmallToursAreTrivial)
{
    for (int k = 0; k <= 3; ++k) {
        const coverage::DistanceMatrix d = randomMatrix(k, 7);
        const std::vector<int> nn = coverage::nearestNeighbour(d);
        EXPECT_TRUE(coverage::isTour(nn, k));
        std::vector<int> two = nn;
        coverage::TwoOptStats stats;
        coverage::twoOpt(d, two, 0, stats);
        EXPECT_EQ(two, nn);
        const coverage::ExactTspResult ex = coverage::solveDfj(d, 5.0);
        EXPECT_TRUE(ex.optimal);
    }
}
