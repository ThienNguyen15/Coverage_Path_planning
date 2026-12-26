/* =========================================================================
    tsp.hpp, phase 2 tour construction, improvement and reference solvers

    1. Tours and distances
       - A tour lists every node once, node 0 is the start and stays first,
         the closing edge back to node 0 is implicit
       - DistanceMatrix is dense and symmetric

    2. Heuristics
       - nearestNeighbour from node 0, smallest index on ties, O(k^2)
       - twoOpt applies every improving move at once, over every pair of
         edges or over K nearest neighbour lists, passes and moves counted
       - doubleTree is the preorder walk of the MST, at most twice optimal

    3. Bounds and exact solvers
       - mstLength is Prim in O(k^2), a lower bound on the optimal tour
       - heldKarp is the subset dynamic programme, capped in node count
       - solveDfj is the Dantzig Fulkerson Johnson model in HiGHS with
         subtour cuts added round by round, the last round value is a
         lower bound when time runs out

    4. solveLkh
       - Runs the LKH binary on a TSPLIB full matrix in a private scratch
         folder, costs scaled to integers, seeded from the run seed
   ========================================================================= */
#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include <Eigen/Dense>

namespace coverage {

/* =========================================================================
    DistanceMatrix, symmetric edge lengths in metres, node zero is the start
   ========================================================================= */
using DistanceMatrix = Eigen::MatrixXd;


/* =========================================================================
    TwoOptStats, work counters of one 2-opt call
   ========================================================================= */
struct TwoOptStats {
    uint64_t passes = 0;
    uint64_t moves = 0;
};


/* =========================================================================
    ExactTspResult, outcome of the DFJ model

    - Consumed by CoveragePlanner and by the benchmark gap columns
   ========================================================================= */
struct ExactTspResult {
    std::vector<int> tour;
    double length = 0.0;                        // best tour found, zero when none
    double bound = 0.0;                         // proven lower bound
    bool optimal = false;
    double ms = 0.0;
};


/* =========================================================================
    LkhResult, outcome of one LKH call

    - error says why ok is false, coverage_bench reports it
   ========================================================================= */
struct LkhResult {
    std::vector<int> tour;
    double length = 0.0;
    bool ok = false;
    double ms = 0.0;
    std::string error = "";
};


/* =========================================================================
    Tour construction, improvement, bounds and reference solvers
   ========================================================================= */
double tourLength(const DistanceMatrix& d, const std::vector<int>& tour);
bool isTour(const std::vector<int>& tour, int k);
DistanceMatrix euclideanMatrix(const std::vector<Eigen::Vector3d>& points);
std::vector<int> nearestNeighbour(const DistanceMatrix& d);
void twoOpt(const DistanceMatrix& d, std::vector<int>& tour, int neighbours, TwoOptStats& stats);
bool isTwoOptLocalOptimum(const DistanceMatrix& d, const std::vector<int>& tour);
double mstLength(const DistanceMatrix& d, std::vector<int>* parent);
std::vector<int> doubleTree(const DistanceMatrix& d);
bool heldKarp(const DistanceMatrix& d, std::vector<int>& tour, double& length);
ExactTspResult solveDfj(const DistanceMatrix& d, double time_limit);
LkhResult solveLkh(const DistanceMatrix& d, const std::string& binary, uint64_t seed,
                   double time_limit);

}  // namespace coverage
