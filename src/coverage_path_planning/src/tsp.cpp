/* =========================================================================
    tsp.cpp, tour heuristics, lower bounds and the exact solvers

    1. twoOpt
       - Full scan visits every pair of non-adjacent edges, the pair that
         shares the start node through the closing edge is skipped
       - Neighbour lists keep the K nearest nodes of every node, a move is
         tried only when the new edge at the node is shorter than the old
         one, both the successor and the predecessor edge are tried so
         every improving move stays reachable from one of its endpoints
       - Every move reverses the segment between the two removed edges,
         position zero never moves so the start stays first

    2. heldKarp
       - Table over subsets of the nodes other than the start, X doubles
         per subset and end node, parents in bytes for the walk back

    3. solveDfj
       - Binary per undirected edge, degree two rows, cut rows added for
         every cycle of the current optimum until one cycle remains
   ========================================================================= */
#include "coverage_path_planning/tsp.hpp"
#include "coverage_path_planning/config.hpp"
#include "coverage_path_planning/geometry.hpp"

#include <cmath>
#include <limits>
#include <utility>
#include <Highs.h>
#include <algorithm>

namespace coverage {

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();


/* =========================================================================
    Segment reversal with position bookkeeping, used by the neighbour lists
   ========================================================================= */
void reverseSegment(std::vector<int>& tour, std::vector<int>& pos, int p, int q)
{
    int lo = p + 1;
    int hi = q;
    while (lo < hi) {
        std::swap(tour[lo], tour[hi]);
        pos[tour[lo]] = lo;
        pos[tour[hi]] = hi;
        ++lo;
        --hi;
    }
}


void twoOptFull(const DistanceMatrix& d, std::vector<int>& tour, TwoOptStats& stats)
{
    const int k = int(tour.size());
    for (int pass = 0; pass < config::TWO_OPT_MAX_PASSES; ++pass) {
        ++stats.passes;
        bool improved = false;

        // Scan every pair of non-adjacent edges, apply an improving move at once
        for (int i = 0; i <= k - 3; ++i) {
            for (int j = i + 2; j <= k - 1; ++j) {
                if (i == 0 && j == k - 1)
                    continue;
                const int a = tour[i];
                const int b = tour[i + 1];
                const int c = tour[j];
                const int e = tour[(j + 1) % k];
                const double delta = d(a, c) + d(b, e) - d(a, b) - d(c, e);
                if (delta < -config::TWO_OPT_EPS) {
                    std::reverse(tour.begin() + i + 1, tour.begin() + j + 1);
                    ++stats.moves;
                    improved = true;
                }
            }
        }
        if (!improved)
            break;
    }
}


void twoOptNeighbours(const DistanceMatrix& d, std::vector<int>& tour, int kn, TwoOptStats& stats)
{
    const int k = int(tour.size());

    // Build the nearest neighbour list of every node, ascending distance
    std::vector<int> nbr(size_t(k) * size_t(kn));
    std::vector<int> others(size_t(k) - 1);
    for (int a = 0; a < k; ++a) {
        int w = 0;
        for (int x = 0; x < k; ++x) {
            if (x != a)
                others[w++] = x;
        }
        std::partial_sort(others.begin(), others.begin() + kn, others.end(), [&](int x, int y) {
            return d(a, x) < d(a, y) || (d(a, x) == d(a, y) && x < y);
        });
        std::copy(others.begin(), others.begin() + kn, nbr.begin() + size_t(a) * kn);
    }
    std::vector<int> pos(static_cast<size_t>(k));
    for (int t = 0; t < k; ++t)
        pos[tour[t]] = t;

    for (int pass = 0; pass < config::TWO_OPT_MAX_PASSES; ++pass) {
        ++stats.passes;
        bool improved = false;

        for (int t = 0; t < k; ++t) {
            const int a = tour[t];
            bool moved = false;

            // Try the successor edge, then the predecessor edge of the node
            for (int dir = 0; dir < 2 && !moved; ++dir) {
                const int pa = pos[a];
                const int a_next = dir == 0 ? tour[(pa + 1) % k] : tour[(pa + k - 1) % k];
                const double d_old = d(a, a_next);
                for (int r = 0; r < kn; ++r) {
                    const int c = nbr[size_t(a) * kn + r];
                    if (d_old - d(a, c) <= config::TWO_OPT_EPS)
                        break;
                    const int pc = pos[c];
                    const int c_next = dir == 0 ? tour[(pc + 1) % k] : tour[(pc + k - 1) % k];
                    if (c == a_next || c_next == a)
                        continue;
                    const double delta = d(a, c) + d(a_next, c_next) - d_old - d(c, c_next);
                    if (delta >= -config::TWO_OPT_EPS)
                        continue;

                    // Convert the two removed edges into tour positions
                    const int e1 = dir == 0 ? pa : (pa + k - 1) % k;
                    const int e2 = dir == 0 ? pc : (pc + k - 1) % k;
                    reverseSegment(tour, pos, std::min(e1, e2), std::max(e1, e2));
                    ++stats.moves;
                    improved = true;
                    moved = true;
                    break;
                }
            }
        }
        if (!improved)
            break;
    }
}

}  // namespace


double tourLength(const DistanceMatrix& d, const std::vector<int>& tour)
{
    const size_t k = tour.size();
    if (k < 2)
        return 0.0;
    double total = 0.0;
    for (size_t t = 0; t + 1 < k; ++t)
        total += d(tour[t], tour[t + 1]);
    return total + d(tour[k - 1], tour[0]);
}


bool isTour(const std::vector<int>& tour, int k)
{
    if (int(tour.size()) != k || (k > 0 && tour[0] != 0))
        return false;
    std::vector<char> seen(size_t(k), 0);
    for (const int v : tour) {
        if (v < 0 || v >= k || seen[v])
            return false;
        seen[v] = 1;
    }
    return true;
}


DistanceMatrix euclideanMatrix(const std::vector<Eigen::Vector3d>& points)
{
    const int k = int(points.size());
    DistanceMatrix d(k, k);
    for (int i = 0; i < k; ++i) {
        d(i, i) = 0.0;
        for (int j = i + 1; j < k; ++j) {
            d(i, j) = (points[i] - points[j]).norm();
            d(j, i) = d(i, j);
        }
    }
    return d;
}


std::vector<int> nearestNeighbour(const DistanceMatrix& d)
{
    const int k = int(d.rows());
    std::vector<int> tour;
    tour.reserve(size_t(k));
    if (k == 0)
        return tour;
    std::vector<char> seen(size_t(k), 0);
    seen[0] = 1;
    tour.push_back(0);

    // Walk to the closest unvisited node, smallest index on ties
    for (int step = 1; step < k; ++step) {
        const int cur = tour.back();
        int best = -1;
        double best_d = INF;
        for (int v = 0; v < k; ++v) {
            if (!seen[v] && d(cur, v) < best_d) {
                best_d = d(cur, v);
                best = v;
            }
        }
        for (int v = 0; v < k && best < 0; ++v) {
            if (!seen[v])
                best = v;
        }
        seen[best] = 1;
        tour.push_back(best);
    }
    return tour;
}


void twoOpt(const DistanceMatrix& d, std::vector<int>& tour, int neighbours, TwoOptStats& stats)
{
    const int k = int(tour.size());
    if (k < 4)
        return;
    if (neighbours > 0 && neighbours < k - 1)
        twoOptNeighbours(d, tour, neighbours, stats);
    else
        twoOptFull(d, tour, stats);
}


bool isTwoOptLocalOptimum(const DistanceMatrix& d, const std::vector<int>& tour)
{
    const int k = int(tour.size());
    for (int i = 0; i <= k - 3; ++i) {
        for (int j = i + 2; j <= k - 1; ++j) {
            if (i == 0 && j == k - 1)
                continue;
            const int a = tour[i];
            const int b = tour[i + 1];
            const int c = tour[j];
            const int e = tour[(j + 1) % k];
            if (d(a, c) + d(b, e) - d(a, b) - d(c, e) < -config::TWO_OPT_EPS)
                return false;
        }
    }
    return true;
}


double mstLength(const DistanceMatrix& d, std::vector<int>* parent)
{
    const int k = int(d.rows());
    std::vector<double> key(size_t(k), INF);
    std::vector<int> par(size_t(k), -1);
    std::vector<char> in_tree(size_t(k), 0);
    double total = 0.0;
    if (k > 0)
        key[0] = 0.0;

    // Grow the tree from node zero, cheapest attachment first
    for (int it = 0; it < k; ++it) {
        int u = -1;
        for (int v = 0; v < k; ++v) {
            if (!in_tree[v] && (u < 0 || key[v] < key[u]))
                u = v;
        }
        in_tree[u] = 1;
        total += key[u];
        for (int v = 0; v < k; ++v) {
            if (!in_tree[v] && d(u, v) < key[v]) {
                key[v] = d(u, v);
                par[v] = u;
            }
        }
    }
    if (parent)
        *parent = par;
    return total;
}


std::vector<int> doubleTree(const DistanceMatrix& d)
{
    const int k = int(d.rows());
    std::vector<int> parent;
    mstLength(d, &parent);

    // Collect children in ascending order
    std::vector<std::vector<int>> children(static_cast<size_t>(k));
    for (int v = 1; v < k; ++v)
        children[parent[v]].push_back(v);

    // Walk the tree in preorder, shortcuts skip repeated nodes for free
    std::vector<int> tour;
    tour.reserve(size_t(k));
    std::vector<int> stack;
    if (k > 0)
        stack.push_back(0);
    for (int it = 0; it < k && !stack.empty(); ++it) {
        const int u = stack.back();
        stack.pop_back();
        tour.push_back(u);
        for (auto c = children[u].rbegin(); c != children[u].rend(); ++c)
            stack.push_back(*c);
    }
    return tour;
}


bool heldKarp(const DistanceMatrix& d, std::vector<int>& tour, double& length)
{
    const int k = int(d.rows());
    tour.clear();
    if (k > config::HELD_KARP_LIMIT)
        return false;

    // Case A, every order is optimal up to three nodes
    if (k <= 3) {
        for (int v = 0; v < k; ++v)
            tour.push_back(v);
        length = tourLength(d, tour);
        return true;
    }

    // Case B, table over subsets of the nodes other than the start
    const int n = k - 1;
    const size_t full = size_t(1) << n;
    std::vector<double> dp(full * size_t(n), INF);
    std::vector<int8_t> from(full * size_t(n), -1);
    for (int j = 0; j < n; ++j)
        dp[(size_t(1) << j) * n + j] = d(0, j + 1);
    for (size_t mask = 1; mask < full; ++mask) {
        for (int j = 0; j < n; ++j) {
            const double cur = dp[mask * n + j];
            if (!(mask & (size_t(1) << j)) || cur == INF)
                continue;
            for (int t = 0; t < n; ++t) {
                if (mask & (size_t(1) << t))
                    continue;
                const size_t next = mask | (size_t(1) << t);
                const double c = cur + d(j + 1, t + 1);
                if (c < dp[next * n + t]) {
                    dp[next * n + t] = c;
                    from[next * n + t] = int8_t(j);
                }
            }
        }
    }

    // Close the cycle and walk the parents back
    int last = 0;
    length = INF;
    for (int j = 0; j < n; ++j) {
        const double c = dp[(full - 1) * n + j] + d(j + 1, 0);
        if (c < length) {
            length = c;
            last = j;
        }
    }
    std::vector<int> rev;
    size_t mask = full - 1;
    for (int j = last, it = 0; j >= 0 && it < n; ++it) {
        rev.push_back(j + 1);
        const int prev = from[mask * n + j];
        mask &= ~(size_t(1) << j);
        j = prev;
    }
    tour.push_back(0);
    tour.insert(tour.end(), rev.rbegin(), rev.rend());
    return isTour(tour, k);
}


ExactTspResult solveDfj(const DistanceMatrix& d, double time_limit)
{
    const Clock::time_point t0 = Clock::now();
    ExactTspResult res;
    const int k = int(d.rows());

    // Case A, every order is optimal up to three nodes
    if (k <= 3) {
        for (int v = 0; v < k; ++v)
            res.tour.push_back(v);
        res.length = tourLength(d, res.tour);
        res.bound = res.length;
        res.optimal = true;
        res.ms = elapsedMs(t0);
        return res;
    }

    // Case B, one binary per undirected edge and a degree row per node
    const int64_t m = int64_t(k) * (k - 1) / 2;
    if (2 * m > int64_t(std::numeric_limits<HighsInt>::max()))
        return res;
    std::vector<int> eu(size_t(m), 0);
    std::vector<int> ev(size_t(m), 0);
    HighsLp lp;
    lp.num_col_ = HighsInt(m);
    lp.num_row_ = k;
    lp.col_cost_.resize(size_t(m));
    lp.col_lower_.assign(size_t(m), 0.0);
    lp.col_upper_.assign(size_t(m), 1.0);
    lp.row_lower_.assign(size_t(k), 2.0);
    lp.row_upper_.assign(size_t(k), 2.0);
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = HighsInt(m);
    lp.a_matrix_.num_row_ = k;
    lp.a_matrix_.start_.resize(size_t(m) + 1);
    lp.a_matrix_.index_.resize(size_t(2 * m));
    lp.a_matrix_.value_.assign(size_t(2 * m), 1.0);
    int64_t e = 0;
    for (int i = 0; i < k; ++i) {
        for (int j = i + 1; j < k; ++j, ++e) {
            eu[e] = i;
            ev[e] = j;
            lp.col_cost_[e] = d(i, j);
            lp.a_matrix_.start_[e] = HighsInt(2 * e);
            lp.a_matrix_.index_[2 * e] = i;
            lp.a_matrix_.index_[2 * e + 1] = j;
        }
    }
    lp.a_matrix_.start_[m] = HighsInt(2 * m);
    lp.integrality_.assign(size_t(m), HighsVarType::kInteger);
    Highs highs;
    highs.setOptionValue("output_flag", false);
    highs.setOptionValue("threads", config::HIGHS_THREADS);
    highs.setOptionValue("mip_rel_gap", 1e-6);
    highs.passModel(std::move(lp));

    std::vector<int> comp(size_t(k), -1);
    std::vector<std::vector<int>> adj(static_cast<size_t>(k));
    std::vector<HighsInt> cut_idx;
    std::vector<double> cut_val;
    for (int round = 0; round < config::DFJ_MAX_ROUNDS; ++round) {
        const double left = time_limit - elapsedMs(t0) / 1000.0;
        if (left <= 0.0)
            break;
        highs.setOptionValue("time_limit", left);
        highs.run();

        // Stop on an unfinished round, its dual bound is still a lower bound
        const HighsInfo& info = highs.getInfo();
        if (highs.getModelStatus() != HighsModelStatus::kOptimal) {
            if (info.mip_dual_bound > res.bound && std::isfinite(info.mip_dual_bound))
                res.bound = info.mip_dual_bound;
            break;
        }
        res.bound = std::max(res.bound, info.objective_function_value);

        // Split the support graph into its cycles
        const std::vector<double>& x = highs.getSolution().col_value;
        for (auto& list : adj)
            list.clear();
        for (int64_t q = 0; q < m; ++q) {
            if (x[q] > 0.5) {
                adj[eu[q]].push_back(ev[q]);
                adj[ev[q]].push_back(eu[q]);
            }
        }
        std::fill(comp.begin(), comp.end(), -1);
        int cycles = 0;
        std::vector<int> stack;
        for (int s = 0; s < k; ++s) {
            if (comp[s] >= 0)
                continue;
            comp[s] = cycles;
            stack.assign(1, s);
            while (!stack.empty()) {
                const int u = stack.back();
                stack.pop_back();
                for (const int v : adj[u]) {
                    if (comp[v] < 0) {
                        comp[v] = cycles;
                        stack.push_back(v);
                    }
                }
            }
            ++cycles;
        }

        // Case A, one cycle is an optimal tour
        if (cycles == 1) {
            res.tour.assign(1, 0);
            int prev = -1;
            int cur = 0;
            for (int step = 1; step < k; ++step) {
                const int next = adj[cur][0] != prev ? adj[cur][0] : adj[cur][1];
                res.tour.push_back(next);
                prev = cur;
                cur = next;
            }
            res.length = tourLength(d, res.tour);
            res.optimal = isTour(res.tour, k);
            break;
        }

        // Case B, cut every cycle off, two cycles share the same cut
        const int cuts = cycles == 2 ? 1 : cycles;
        for (int c = 0; c < cuts; ++c) {
            cut_idx.clear();
            for (int64_t q = 0; q < m; ++q) {
                if ((comp[eu[q]] == c) != (comp[ev[q]] == c))
                    cut_idx.push_back(HighsInt(q));
            }
            cut_val.assign(cut_idx.size(), 1.0);
            highs.addRow(2.0, kHighsInf, HighsInt(cut_idx.size()), cut_idx.data(), cut_val.data());
        }
    }
    res.ms = elapsedMs(t0);
    return res;
}

}  // namespace coverage
