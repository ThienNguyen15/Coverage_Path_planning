/* =========================================================================
    test_set_cover.cpp, greedy variants, pruning, ILP and LP

    1. Tight instance of the greedy bound
       - Two rows of X elements, greedy takes the X nested blocks while the
         optimum takes the two rows

    2. Random instances
       - Lazy greedy repeats the naive selection sequence exactly
       - Every variant returns a cover within the harmonic bound of the ILP
       - Pruning leaves a cover where every column is needed
   ========================================================================= */
#include "coverage_path_planning/set_cover.hpp"
#include "coverage_path_planning/visibility.hpp"

#include <cmath>
#include <random>
#include <vector>
#include <algorithm>
#include <gtest/gtest.h>

namespace {

/* =========================================================================
    Matrix helpers, columns given as row lists
   ========================================================================= */
coverage::CoverMatrix fromColumns(int rows, const std::vector<std::vector<int>>& columns)
{
    coverage::CoverMatrix a;
    a.rows = rows;
    a.cols = int(columns.size());
    a.col_start.assign(columns.size() + 1, 0);
    for (size_t j = 0; j < columns.size(); ++j) {
        std::vector<int> col = columns[j];
        std::sort(col.begin(), col.end());
        a.col_rows.insert(a.col_rows.end(), col.begin(), col.end());
        a.col_start[j + 1] = int64_t(a.col_rows.size());
    }
    a.buildRows();
    return a;
}


coverage::CoverMatrix randomMatrix(int rows, int cols, double density, uint64_t seed)
{
    std::mt19937_64 rng(seed);
    std::bernoulli_distribution keep(density);
    std::vector<std::vector<int>> columns(static_cast<size_t>(cols));
    for (int j = 0; j < cols; ++j) {
        for (int i = 0; i < rows; ++i) {
            if (keep(rng))
                columns[j].push_back(i);
        }
    }
    return fromColumns(rows, columns);
}


// Build two full rows and k blocks across both, each block twice as wide as the last
coverage::CoverMatrix tightInstance(int k)
{
    const int width = (1 << k) - 1;
    std::vector<std::vector<int>> columns(2);
    for (int c = 0; c < width; ++c) {
        columns[0].push_back(c);
        columns[1].push_back(width + c);
    }
    int first = 0;
    for (int i = 1; i <= k; ++i) {
        std::vector<int> block;
        for (int c = first; c < first + (1 << (i - 1)); ++c) {
            block.push_back(c);
            block.push_back(width + c);
        }
        first += 1 << (i - 1);
        columns.push_back(block);
    }
    return fromColumns(2 * width, columns);
}


double harmonic(int n)
{
    double h = 0.0;
    for (int i = 1; i <= n; ++i)
        h += 1.0 / i;
    return h;
}

}  // namespace


TEST(SetCover, TightInstanceOfTheGreedyBound)
{
    for (const int k : {3, 5, 7}) {
        const coverage::CoverMatrix a = tightInstance(k);

        // Check that every greedy variant takes the k blocks, largest first
        for (const char* name : {"naive", "lazy", "bucket"}) {
            coverage::CoverResult g = coverage::greedyByName(a, name);
            ASSERT_TRUE(coverage::isCover(a, g.chosen)) << name;
            EXPECT_EQ(int(g.chosen.size()), k) << name;
            EXPECT_EQ(g.chosen.front(), 1 + k) << name;
            EXPECT_EQ(coverage::pruneRedundant(a, g.chosen), 0) << name;
        }

        // Check that the ILP finds the two rows and the LP bound stays below
        const coverage::IlpResult ilp = coverage::solveIlp(a, {}, 60.0);
        ASSERT_TRUE(ilp.solved);
        EXPECT_TRUE(ilp.optimal);
        EXPECT_EQ(ilp.chosen, std::vector<int>({0, 1}));
        bool ok = false;
        const double lp = coverage::solveLp(a, 60.0, ok);
        ASSERT_TRUE(ok);
        EXPECT_LE(lp, 2.0 + 1e-9);
    }
}


TEST(SetCover, LazyRepeatsNaive)
{
    for (uint64_t seed = 1; seed <= 20; ++seed) {
        const coverage::CoverMatrix a = randomMatrix(150, 80, 0.06, seed);
        const coverage::CoverResult naive = coverage::greedyNaive(a);
        const coverage::CoverResult lazy = coverage::greedyLazy(a);
        EXPECT_EQ(naive.chosen, lazy.chosen) << "seed " << seed;
        EXPECT_LE(lazy.gain_evaluations, naive.gain_evaluations);
    }
}


TEST(SetCover, VariantsWithinTheHarmonicBound)
{
    for (uint64_t seed = 1; seed <= 10; ++seed) {
        const coverage::CoverMatrix a = randomMatrix(120, 60, 0.08, 100 + seed);
        const coverage::IlpResult ilp = coverage::solveIlp(a, {}, 60.0);
        ASSERT_TRUE(ilp.optimal);
        const double bound = harmonic(a.maxColumn()) * ilp.objective;
        bool ok = false;
        const double lp = coverage::solveLp(a, 60.0, ok);
        ASSERT_TRUE(ok);
        EXPECT_LE(std::ceil(lp - 1e-9), ilp.objective);
        for (const char* name : {"naive", "lazy", "bucket"}) {
            const coverage::CoverResult g = coverage::greedyByName(a, name);
            ASSERT_TRUE(coverage::isCover(a, g.chosen)) << name;
            EXPECT_LE(double(g.chosen.size()), bound + 1e-9) << name;
            EXPECT_GE(double(g.chosen.size()), ilp.objective) << name;
        }
    }
}


TEST(SetCover, PruneLeavesAMinimalCover)
{
    for (uint64_t seed = 1; seed <= 20; ++seed) {
        const coverage::CoverMatrix a = randomMatrix(100, 70, 0.1, 200 + seed);
        std::vector<int> chosen = coverage::greedyBucket(a).chosen;
        const std::vector<int> before = chosen;
        const int removed = coverage::pruneRedundant(a, chosen);
        EXPECT_EQ(int(before.size()) - removed, int(chosen.size()));
        ASSERT_TRUE(coverage::isCover(a, chosen));

        // Check that dropping any single column breaks the cover
        for (size_t t = 0; t < chosen.size(); ++t) {
            std::vector<int> less = chosen;
            less.erase(less.begin() + long(t));
            EXPECT_FALSE(coverage::isCover(a, less)) << "seed " << seed << " column " << chosen[t];
        }
    }
}


TEST(SetCover, RowsWithoutCandidatesAreIgnored)
{
    // Leave row two without a column, it must not block the cover or the ILP
    const coverage::CoverMatrix a = fromColumns(3, {{0}, {1}, {0, 1}});
    EXPECT_EQ(a.coverableRows(), 2);
    const coverage::CoverResult g = coverage::greedyLazy(a);
    EXPECT_EQ(g.chosen, std::vector<int>({2}));
    const coverage::IlpResult ilp = coverage::solveIlp(a, g.chosen, 10.0);
    ASSERT_TRUE(ilp.optimal);
    EXPECT_EQ(ilp.chosen.size(), 1u);
}
