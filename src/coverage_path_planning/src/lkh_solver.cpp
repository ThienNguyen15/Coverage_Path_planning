/* =========================================================================
    lkh_solver.cpp, LKH run through TSPLIB files

    1. solveLkh
       - Writes the problem as an explicit full matrix of integer costs,
         metres times the cost scale rounded to the nearest integer
       - Parameter file keeps one run and no GAIN23 moves like FC-Planner,
         the seed comes from the run seed and is never zero because LKH
         reads zero as a clock seed
       - The binary runs through posix_spawn with its output sent to the
         null device, the scratch folder is removed afterwards
       - The tour file is read back, rotated so node zero comes first and
         checked to be a permutation
   ========================================================================= */
#include "coverage_path_planning/tsp.hpp"
#include "coverage_path_planning/config.hpp"
#include "coverage_path_planning/geometry.hpp"

#include <cmath>
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <spawn.h>
#include <unistd.h>
#include <algorithm>
#include <sys/wait.h>
#include <filesystem>

extern char** environ;

namespace coverage {

namespace {

/* =========================================================================
    Child process helper, returns the exit code or minus one on failure
   ========================================================================= */
int runSilent(const std::string& binary, const std::string& argument)
{
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
    std::vector<char> arg0(binary.begin(), binary.end());
    std::vector<char> arg1(argument.begin(), argument.end());
    arg0.push_back('\0');
    arg1.push_back('\0');
    char* argv[] = {arg0.data(), arg1.data(), nullptr};

    pid_t pid = 0;
    const int rc = posix_spawn(&pid, binary.c_str(), &actions, nullptr, argv, environ);
    posix_spawn_file_actions_destroy(&actions);
    if (rc != 0)
        return -1;

    // Wait for the child, retry when a signal interrupts the wait
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR)
            return -1;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

}  // namespace


LkhResult solveLkh(const DistanceMatrix& d, const std::string& binary, uint64_t seed,
                   double time_limit)
{
    namespace fs = std::filesystem;
    const Clock::time_point t0 = Clock::now();
    LkhResult res;
    const int k = int(d.rows());

    // Case A, every order is optimal up to three nodes
    if (k <= 3) {
        for (int v = 0; v < k; ++v)
            res.tour.push_back(v);
        res.length = tourLength(d, res.tour);
        res.ok = true;
        res.ms = elapsedMs(t0);
        return res;
    }

    // Case B, create a private scratch folder
    std::error_code ec;
    std::string pattern = (fs::temp_directory_path(ec) / "coverage_lkh_XXXXXX").string();
    std::vector<char> name(pattern.begin(), pattern.end());
    name.push_back('\0');
    if (ec || !mkdtemp(name.data())) {
        res.error = "cannot create a scratch folder for LKH";
        return res;
    }
    const fs::path dir(name.data());
    const std::string problem = (dir / "problem.tsp").string();
    const std::string params = (dir / "problem.par").string();
    const std::string output = (dir / "problem.tour").string();

    // Write the full matrix of integer costs and the parameter file
    bool written = false;
    {
        std::ofstream f(problem);
        f << "NAME : coverage\nTYPE : TSP\nDIMENSION : " << k
          << "\nEDGE_WEIGHT_TYPE : EXPLICIT\nEDGE_WEIGHT_FORMAT : FULL_MATRIX\n"
          << "EDGE_WEIGHT_SECTION\n";
        for (int i = 0; i < k; ++i) {
            for (int j = 0; j < k; ++j)
                f << std::llround(d(i, j) * config::LKH_COST_SCALE) << (j + 1 < k ? ' ' : '\n');
        }
        f << "EOF\n";
        std::ofstream p(params);
        p << "PROBLEM_FILE = " << problem << "\nOUTPUT_TOUR_FILE = " << output
          << "\nRUNS = 1\nGAIN23 = NO\nSEED = " << (seed % 2147483646ULL) + 1
          << "\nTRACE_LEVEL = 0\nTIME_LIMIT = " << time_limit << "\n";
        written = bool(f) && bool(p);
    }
    if (!written) {
        fs::remove_all(dir, ec);
        res.error = "cannot write the LKH input files";
        return res;
    }

    // Run LKH and read the tour section back
    const int code = runSilent(binary, params);
    std::vector<int> tour;
    if (code == 0) {
        std::ifstream f(output);
        std::string token;
        while (f >> token && token != "TOUR_SECTION") {
        }
        int node = 0;
        while (int(tour.size()) <= k && f >> node && node != -1)
            tour.push_back(node - 1);
    }
    fs::remove_all(dir, ec);
    if (code != 0) {
        res.error = "LKH failed to run, exit code " + std::to_string(code);
        return res;
    }

    // Rotate so the start node comes first and check the permutation
    const auto zero = std::find(tour.begin(), tour.end(), 0);
    if (zero != tour.end())
        std::rotate(tour.begin(), zero, tour.end());
    if (!isTour(tour, k)) {
        res.error = "LKH returned an invalid tour";
        return res;
    }
    res.tour = tour;
    res.length = tourLength(d, tour);
    res.ok = true;
    res.ms = elapsedMs(t0);
    return res;
}

}  // namespace coverage
