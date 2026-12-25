/* =========================================================================
    joint_solver.cpp, exact covers with their tours, with and without corners

    1. enumerateMinimalCovers
       - Coverable rows renumbered densely, one bitset per candidate
       - Subset bitsets in increasing mask order, every mask reuses the
         mask without its lowest bit, O(2^N times the word count)
       - Memory of the subset table is checked before allocation

    2. bestJoint
       - Linear scan, ties keep the earlier entry

    3. solveJointTour
       - State is the set of visited viewpoints, the last one and the one
         before it, O(2^N times N^3) time for N candidates
       - A state whose two last viewpoints are equal came from the start
       - Leg and corner times are tabulated first
   ========================================================================= */
#include "coverage_path_planning/config.hpp"
#include "coverage_path_planning/joint_solver.hpp"

#include <limits>
#include <cstdint>
#include <algorithm>

namespace coverage {

namespace {

constexpr size_t SUBSET_TABLE_LIMIT = size_t(1) << 30;     // cap on the subset table in bytes


/* =========================================================================
    PairTable, best time and predecessor of every state of solveJointTour
   ========================================================================= */
struct PairTable {
    int n = 0;
    std::vector<double> time;
    std::vector<signed char> parent;

    explicit PairTable(int candidates)
        : n(candidates),
          time((size_t(1) << candidates) * size_t(candidates * candidates),
               std::numeric_limits<double>::infinity()),
          parent(time.size(), -1)
    {
    }

    size_t at(size_t mask, int before, int last) const
    {
        return (mask * size_t(n) + size_t(before)) * size_t(n) + size_t(last);
    }
};

}  // namespace


bool enumerateMinimalCovers(const CoverMatrix& a, const DistanceMatrix& d, int hk_max,
                            std::vector<CoverTour>& out, std::string& error)
{
    out.clear();
    const int n = a.cols;
    if (n > config::JOINT_MAX_CANDIDATES) {
        error = "too many candidates for the exact joint solver";
        return false;
    }
    if (int(d.rows()) != n + 1) {
        error = "the distance matrix needs the start node and every candidate";
        return false;
    }

    // Renumber the coverable rows and build one bitset per candidate
    std::vector<int> row_id(size_t(a.rows), -1);
    int rows = 0;
    for (int i = 0; i < a.rows; ++i) {
        if (a.rowSize(i) > 0)
            row_id[i] = rows++;
    }
    if (rows == 0) {
        CoverTour empty;
        empty.tour.assign(1, 0);
        out.push_back(empty);
        return true;
    }
    const int words = (rows + 63) / 64;
    const size_t full = size_t(1) << n;
    if (full * size_t(words) * sizeof(uint64_t) > SUBSET_TABLE_LIMIT) {
        error = "the subset table of the exact joint solver is too large";
        return false;
    }
    std::vector<uint64_t> col_bits(size_t(n) * words, 0);
    for (int j = 0; j < n; ++j) {
        for (int64_t k = a.col_start[j]; k < a.col_start[j + 1]; ++k) {
            const int r = row_id[a.col_rows[k]];
            col_bits[size_t(j) * words + r / 64] |= uint64_t(1) << (r % 64);
        }
    }

    // Build the covered rows of every subset from the subset without its lowest member
    std::vector<uint64_t> bits(full * size_t(words), 0);
    std::vector<char> covers(full, 0);
    const uint64_t last_mask = (rows % 64) ? (uint64_t(1) << (rows % 64)) - 1 : ~uint64_t(0);
    for (size_t mask = 1; mask < full; ++mask) {
        const int low = __builtin_ctzll(mask);
        const size_t rest = mask & (mask - 1);
        bool all = true;
        for (int w = 0; w < words; ++w) {
            const uint64_t v = bits[rest * words + w] | col_bits[size_t(low) * words + w];
            bits[mask * words + w] = v;
            all = all && v == (w + 1 == words ? last_mask : ~uint64_t(0));
        }
        covers[mask] = all ? 1 : 0;
    }

    // Keep the minimal covers and solve the tour of each one exactly
    for (size_t mask = 1; mask < full; ++mask) {
        if (!covers[mask])
            continue;
        bool minimal = true;
        for (int j = 0; j < n && minimal; ++j) {
            if ((mask >> j) & 1)
                minimal = !covers[mask ^ (size_t(1) << j)];
        }
        if (!minimal)
            continue;

        CoverTour entry;
        for (int j = 0; j < n; ++j) {
            if ((mask >> j) & 1)
                entry.chosen.push_back(j);
        }
        const int k = int(entry.chosen.size()) + 1;
        if (k > hk_max) {
            error = "a minimal cover exceeds the Held-Karp node limit";
            return false;
        }
        std::vector<int> node(size_t(k), 0);
        for (int t = 1; t < k; ++t)
            node[t] = entry.chosen[t - 1] + 1;
        DistanceMatrix sub(k, k);
        for (int p = 0; p < k; ++p) {
            for (int q = 0; q < k; ++q)
                sub(p, q) = d(node[p], node[q]);
        }
        std::vector<int> local;
        if (!heldKarp(sub, local, entry.length)) {
            error = "Held-Karp failed on a minimal cover";
            return false;
        }
        for (const int v : local)
            entry.tour.push_back(node[v]);
        out.push_back(entry);
    }
    return true;
}


int bestJoint(const std::vector<CoverTour>& covers, double lambda)
{
    int best = -1;
    double best_cost = 0.0;
    for (size_t t = 0; t < covers.size(); ++t) {
        const double cost = covers[t].length + lambda * double(covers[t].chosen.size());
        if (best < 0 || cost < best_cost) {
            best = int(t);
            best_cost = cost;
        }
    }
    return best;
}


bool solveJointTour(const CoverMatrix& a, const LegCost& cost, JointTour& best,
                    std::string& error)
{
    const int n = a.cols;
    if (n > config::JOINT_TOUR_MAX_CANDIDATES) {
        error = "too many candidates for the exact joint tour";
        return false;
    }

    // Tabulate the legs and the corners, index n is the start node
    const int start = cost.startNode();
    const size_t width = size_t(n) + 1;
    std::vector<double> move(width * width, 0.0);
    std::vector<double> corner(width * width * width, 0.0);
    auto node = [&](int v) { return v == n ? start : v; };
    for (int p = 0; p <= n; ++p) {
        for (int q = 0; q <= n; ++q) {
            move[size_t(p) * width + size_t(q)] = p == q ? 0.0 : cost.moveTime(node(p), node(q));
            for (int r = 0; r <= n; ++r)
                corner[(size_t(p) * width + size_t(q)) * width + size_t(r)] =
                    cost.cornerTime(node(p), node(q), node(r));
        }
    }

    // Test every subset for a cover, row by row
    const size_t full = size_t(1) << n;
    std::vector<size_t> seen_by(size_t(a.rows), 0);
    for (int i = 0; i < a.rows; ++i) {
        for (int64_t k = a.row_start[size_t(i)]; k < a.row_start[size_t(i) + 1]; ++k)
            seen_by[size_t(i)] |= size_t(1) << a.row_cols[size_t(k)];
    }
    seen_by.erase(std::remove(seen_by.begin(), seen_by.end(), size_t(0)), seen_by.end());
    auto covers = [&](size_t mask) {
        return std::all_of(seen_by.begin(), seen_by.end(),
                           [&](size_t views) { return (views & mask) != 0; });
    };

    // Extend every path by one viewpoint, close the tour of every cover
    PairTable table(n);
    const double start_time = cost.cornerTime(start, start, start);
    best.time = covers(0) ? start_time : std::numeric_limits<double>::infinity();
    size_t best_mask = 0;
    int best_before = -1;
    int best_last = -1;
    for (int v = 0; v < n; ++v)
        table.time[table.at(size_t(1) << v, v, v)] =
            start_time + move[size_t(n) * width + size_t(v)];
    for (size_t mask = 1; mask < full; ++mask) {
        const bool closes = covers(mask);
        for (int last = 0; last < n; ++last) {
            for (int before = 0; before < n; ++before) {
                const double time = table.time[table.at(mask, before, last)];
                if (time == std::numeric_limits<double>::infinity())
                    continue;
                const int from = before == last ? n : before;
                const double* turn = &corner[(size_t(from) * width + size_t(last)) * width];
                const double* leg = &move[size_t(last) * width];
                for (int next = 0; next < n; ++next) {
                    if ((mask >> next) & 1)
                        continue;
                    const size_t to = table.at(mask | (size_t(1) << next), last, next);
                    const double longer = time + turn[next] + leg[next];
                    if (longer < table.time[to]) {
                        table.time[to] = longer;
                        table.parent[to] = static_cast<signed char>(before);
                    }
                }
                if (closes && time + turn[n] + leg[n] < best.time) {
                    best.time = time + turn[n] + leg[n];
                    best_mask = mask;
                    best_before = before;
                    best_last = last;
                }
            }
        }
    }

    // Walk back over the predecessors, a pair of equal viewpoints ends at the start
    best.order.assign(1, start);
    while (best_mask != 0) {
        best.order.push_back(best_last);
        const int before = best_before;
        const int parent = table.parent[table.at(best_mask, best_before, best_last)];
        best_mask ^= size_t(1) << best_last;
        best_before = parent;
        best_last = before;
    }
    std::reverse(best.order.begin() + 1, best.order.end());
    return true;
}

}  // namespace coverage
