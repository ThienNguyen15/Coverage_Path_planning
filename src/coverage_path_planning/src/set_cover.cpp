/* =========================================================================
    set_cover.cpp, greedy variants, pruning and the HiGHS models

    1. Shared helpers
       - markUncovered flags the coverable rows, coverColumn marks the rows
         of one column and returns how many were new

    2. greedyNaive, greedyLazy, greedyBucket
       - Naive scans every column each round, strict comparison keeps the
         smallest index among the largest gains
       - Lazy pops the heap, refreshes the gain and selects when the fresh
         key still beats the next stale key, gains only fall so stale keys
         are upper bounds
       - Bucket moves a column to the head of the next lower list each
         time one of its rows gets covered

    3. pruneRedundant, isCover
       - Row counts over the chosen columns, a column goes when every row
         it covers is counted at least twice

    4. coverModel, solveIlp, solveLp
       - Covering rows over the coverable patches only, renumbered densely
       - HiGHS output silenced, time limit per call
   ========================================================================= */
#include "coverage_path_planning/config.hpp"
#include "coverage_path_planning/geometry.hpp"
#include "coverage_path_planning/set_cover.hpp"

#include <queue>
#include <limits>
#include <Highs.h>
#include <utility>
#include <functional>

namespace coverage {

namespace {

/* =========================================================================
    Row flags shared by the greedy variants

    - Rows no candidate sees start covered so they never count as gain
   ========================================================================= */
int markUncovered(const CoverMatrix& a, std::vector<char>& covered)
{
    covered.assign(size_t(a.rows), 1);
    int remaining = 0;
    for (int i = 0; i < a.rows; ++i) {
        if (a.rowSize(i) > 0) {
            covered[i] = 0;
            ++remaining;
        }
    }
    return remaining;
}


int coverColumn(const CoverMatrix& a, int j, std::vector<char>& covered)
{
    int fresh = 0;
    for (int64_t k = a.col_start[j]; k < a.col_start[j + 1]; ++k) {
        const int i = a.col_rows[k];
        if (!covered[i]) {
            covered[i] = 1;
            ++fresh;
        }
    }
    return fresh;
}


int columnGain(const CoverMatrix& a, int j, const std::vector<char>& covered)
{
    int gain = 0;
    for (int64_t k = a.col_start[j]; k < a.col_start[j + 1]; ++k)
        gain += covered[a.col_rows[k]] ? 0 : 1;
    return gain;
}


/* =========================================================================
    HiGHS covering model, one column per candidate

    - integer selects binaries for the ILP, otherwise the LP relaxation
    - Returns false when the matrix does not fit the HiGHS index type
   ========================================================================= */
bool coverModel(const CoverMatrix& a, bool integer, HighsLp& lp)
{
    // Renumber the coverable rows densely
    std::vector<int> row_id(size_t(a.rows), -1);
    int rows = 0;
    for (int i = 0; i < a.rows; ++i) {
        if (a.rowSize(i) > 0)
            row_id[i] = rows++;
    }
    if (a.nnz() > int64_t(std::numeric_limits<HighsInt>::max()))
        return false;

    // Fill costs, bounds and the column-wise matrix
    lp.num_col_ = a.cols;
    lp.num_row_ = rows;
    lp.col_cost_.assign(size_t(a.cols), 1.0);
    lp.col_lower_.assign(size_t(a.cols), 0.0);
    lp.col_upper_.assign(size_t(a.cols), 1.0);
    lp.row_lower_.assign(size_t(rows), 1.0);
    lp.row_upper_.assign(size_t(rows), kHighsInf);
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = a.cols;
    lp.a_matrix_.num_row_ = rows;
    lp.a_matrix_.start_.resize(size_t(a.cols) + 1);
    for (int j = 0; j <= a.cols; ++j)
        lp.a_matrix_.start_[j] = HighsInt(a.col_start[j]);
    lp.a_matrix_.index_.resize(size_t(a.nnz()));
    for (int64_t k = 0; k < a.nnz(); ++k)
        lp.a_matrix_.index_[k] = row_id[a.col_rows[k]];
    lp.a_matrix_.value_.assign(size_t(a.nnz()), 1.0);
    if (integer)
        lp.integrality_.assign(size_t(a.cols), HighsVarType::kInteger);
    return true;
}

}  // namespace


CoverResult greedyNaive(const CoverMatrix& a)
{
    const Clock::time_point t0 = Clock::now();
    CoverResult res;
    std::vector<char> covered;
    int remaining = markUncovered(a, covered);

    // Recompute every gain each round, keep the smallest index on ties
    for (int round = 0; round < a.cols && remaining > 0; ++round) {
        int best = -1;
        int best_gain = 0;
        for (int j = 0; j < a.cols; ++j) {
            const int g = columnGain(a, j, covered);
            ++res.gain_evaluations;
            if (g > best_gain) {
                best_gain = g;
                best = j;
            }
        }
        if (best < 0)
            break;
        res.chosen.push_back(best);
        remaining -= coverColumn(a, best, covered);
    }
    res.ms = elapsedMs(t0);
    return res;
}


CoverResult greedyLazy(const CoverMatrix& a)
{
    const Clock::time_point t0 = Clock::now();
    CoverResult res;
    std::vector<char> covered;
    int remaining = markUncovered(a, covered);

    // Seed the heap with the column sizes, key is gain then minus index
    std::vector<std::pair<int, int>> keys;
    keys.reserve(size_t(a.cols));
    for (int j = 0; j < a.cols; ++j) {
        if (a.columnSize(j) > 0)
            keys.emplace_back(a.columnSize(j), -j);
    }
    std::priority_queue<std::pair<int, int>> heap(std::less<std::pair<int, int>>(),
                                                  std::move(keys));

    // Refresh the top, select it when it still beats the next stale key
    const uint64_t cap = uint64_t(a.nnz()) + 2 * uint64_t(a.cols) + 1;
    for (uint64_t it = 0; it < cap && remaining > 0 && !heap.empty(); ++it) {
        const int j = -heap.top().second;
        heap.pop();
        const int g = columnGain(a, j, covered);
        ++res.gain_evaluations;
        if (g == 0)
            continue;
        const std::pair<int, int> key(g, -j);
        if (heap.empty() || key > heap.top()) {
            res.chosen.push_back(j);
            remaining -= coverColumn(a, j, covered);
        } else {
            heap.push(key);
        }
    }
    res.ms = elapsedMs(t0);
    return res;
}


CoverResult greedyBucket(const CoverMatrix& a)
{
    const Clock::time_point t0 = Clock::now();
    CoverResult res;
    std::vector<char> covered;
    int remaining = markUncovered(a, covered);

    // Build one doubly linked list per gain, ascending index inside a list
    const int delta = a.maxColumn();
    std::vector<int> gain(size_t(a.cols), 0);
    std::vector<int> head(size_t(delta) + 1, -1);
    std::vector<int> next(size_t(a.cols), -1);
    std::vector<int> prev(size_t(a.cols), -1);
    std::vector<char> taken(size_t(a.cols), 0);
    auto unlink = [&](int j) {
        if (prev[j] >= 0)
            next[prev[j]] = next[j];
        else
            head[gain[j]] = next[j];
        if (next[j] >= 0)
            prev[next[j]] = prev[j];
    };
    auto pushFront = [&](int j) {
        prev[j] = -1;
        next[j] = head[gain[j]];
        if (next[j] >= 0)
            prev[next[j]] = j;
        head[gain[j]] = j;
    };
    for (int j = a.cols - 1; j >= 0; --j) {
        gain[j] = a.columnSize(j);
        pushFront(j);
    }

    // Take the head of the highest non-empty list, lower the gains it touches
    int top = delta;
    for (int round = 0; round < a.cols && remaining > 0; ++round) {
        while (top > 0 && head[top] < 0)
            --top;
        if (top == 0)
            break;
        const int j = head[top];
        unlink(j);
        taken[j] = 1;
        res.chosen.push_back(j);
        for (int64_t k = a.col_start[j]; k < a.col_start[j + 1]; ++k) {
            const int i = a.col_rows[k];
            if (covered[i])
                continue;
            covered[i] = 1;
            --remaining;
            for (int64_t q = a.row_start[i]; q < a.row_start[i + 1]; ++q) {
                const int other = a.row_cols[q];
                if (taken[other])
                    continue;
                unlink(other);
                --gain[other];
                pushFront(other);
                ++res.gain_evaluations;
            }
        }
    }
    res.ms = elapsedMs(t0);
    return res;
}


CoverResult greedyByName(const CoverMatrix& a, const std::string& name)
{
    if (name == "naive")
        return greedyNaive(a);
    if (name == "bucket")
        return greedyBucket(a);
    return greedyLazy(a);
}


int pruneRedundant(const CoverMatrix& a, std::vector<int>& chosen)
{
    // Count how many chosen columns cover each row
    std::vector<int> count(size_t(a.rows), 0);
    for (const int j : chosen) {
        for (int64_t k = a.col_start[j]; k < a.col_start[j + 1]; ++k)
            ++count[a.col_rows[k]];
    }

    // Drop columns in reverse selection order when every row stays covered
    std::vector<char> keep(chosen.size(), 1);
    int removed = 0;
    for (int t = int(chosen.size()) - 1; t >= 0; --t) {
        const int j = chosen[t];
        bool redundant = true;
        for (int64_t k = a.col_start[j]; k < a.col_start[j + 1] && redundant; ++k)
            redundant = count[a.col_rows[k]] >= 2;
        if (!redundant)
            continue;
        for (int64_t k = a.col_start[j]; k < a.col_start[j + 1]; ++k)
            --count[a.col_rows[k]];
        keep[t] = 0;
        ++removed;
    }

    // Compact the survivors, the selection order is kept
    size_t w = 0;
    for (size_t t = 0; t < chosen.size(); ++t) {
        if (keep[t])
            chosen[w++] = chosen[t];
    }
    chosen.resize(w);
    return removed;
}


bool isCover(const CoverMatrix& a, const std::vector<int>& chosen)
{
    std::vector<char> covered;
    int remaining = markUncovered(a, covered);
    for (const int j : chosen) {
        if (j < 0 || j >= a.cols)
            return false;
        remaining -= coverColumn(a, j, covered);
    }
    return remaining == 0;
}


IlpResult solveIlp(const CoverMatrix& a, const std::vector<int>& warm_start, double time_limit)
{
    const Clock::time_point t0 = Clock::now();
    IlpResult res;

    // Case A, nothing to cover
    if (a.coverableRows() == 0) {
        res.solved = true;
        res.optimal = true;
        res.ms = elapsedMs(t0);
        return res;
    }

    // Case B, build and solve the binary model
    HighsLp lp;
    if (!coverModel(a, true, lp)) {
        res.ms = elapsedMs(t0);
        return res;
    }
    Highs highs;
    highs.setOptionValue("output_flag", false);
    highs.setOptionValue("threads", config::HIGHS_THREADS);
    highs.setOptionValue("time_limit", time_limit);
    highs.setOptionValue("mip_rel_gap", 0.0);
    highs.setOptionValue("mip_abs_gap", 1.0 - 1e-6);
    highs.passModel(std::move(lp));

    // Warm start from the greedy cover so an incumbent exists from the start
    if (!warm_start.empty()) {
        HighsSolution start;
        start.col_value.assign(size_t(a.cols), 0.0);
        for (const int j : warm_start)
            start.col_value[j] = 1.0;
        start.value_valid = true;
        highs.setSolution(start);
    }
    highs.run();

    // Read the incumbent, the dual bound and the gap
    const HighsInfo& info = highs.getInfo();
    res.optimal = highs.getModelStatus() == HighsModelStatus::kOptimal;
    res.solved = info.primal_solution_status == kSolutionStatusFeasible;
    res.bound = info.mip_dual_bound;
    res.gap = info.mip_gap;
    if (res.solved) {
        const std::vector<double>& x = highs.getSolution().col_value;
        for (int j = 0; j < a.cols; ++j) {
            if (x[j] > 0.5)
                res.chosen.push_back(j);
        }
        res.objective = double(res.chosen.size());
    }
    res.ms = elapsedMs(t0);
    return res;
}


double solveLp(const CoverMatrix& a, double time_limit, bool& ok)
{
    ok = false;
    if (a.coverableRows() == 0) {
        ok = true;
        return 0.0;
    }
    HighsLp lp;
    if (!coverModel(a, false, lp))
        return 0.0;
    Highs highs;
    highs.setOptionValue("output_flag", false);
    highs.setOptionValue("threads", config::HIGHS_THREADS);
    highs.setOptionValue("time_limit", time_limit);
    highs.passModel(std::move(lp));
    highs.run();
    ok = highs.getModelStatus() == HighsModelStatus::kOptimal;
    return highs.getInfo().objective_function_value;
}

}  // namespace coverage
