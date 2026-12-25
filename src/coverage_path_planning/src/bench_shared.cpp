/* =========================================================================
    bench_shared.cpp, result files and sub-instances of the benchmark

    1. CsvTable::flush
       - Opens the file on the first row, so an experiment without rows
         leaves no empty file

    2. cutSubInstance
       - Distances from the random patch sort the region, ties go to the
         lower index, so one seed cuts the same piece on every machine
   ========================================================================= */
#include "coverage_path_planning/bench_shared.hpp"

#include <cstdio>
#include <algorithm>

namespace coverage {

namespace bench {

void CsvTable::flush()
{
    // Open the file and write the header on the first row
    if (!out_.is_open()) {
        out_.open(path_);
        header_ = keys_;
        for (size_t i = 0; i < header_.size(); ++i)
            out_ << header_[i] << (i + 1 < header_.size() ? "," : "\n");
    }

    // Write the row, report the first one that does not reach the file
    const bool same = keys_ == header_;
    if (same) {
        for (size_t i = 0; i < values_.size(); ++i)
            out_ << values_[i] << (i + 1 < values_.size() ? "," : "\n");
        out_.flush();
    }
    if (!failed_ && !(same && out_)) {
        std::fprintf(stderr, "[bench] cannot write a row of %s\n", path_.c_str());
        failed_ = true;
    }
    keys_.clear();
    values_.clear();
}


std::string numberOrEmpty(bool computed, double value)
{
    if (!computed)
        return "";
    std::ostringstream s;
    s.precision(10);
    s << value;
    return s.str();
}


std::string ratioOrEmpty(const CoverageResult& c)
{
    return numberOrEmpty(c.total > 0, c.ratio);
}


bool cutSubInstance(const CoveragePlanner& planner, const RunResult& r, int region_patches,
                    int candidates, std::mt19937_64& rng, SubInstance& sub)
{
    // Pick a coverable patch and the region of its nearest coverable patches
    const CoverMatrix& a = r.matrix;
    const std::vector<Patch>& patches = planner.model().patches();
    std::vector<int> coverable;
    for (int i = 0; i < a.rows; ++i) {
        if (a.rowSize(i) > 0)
            coverable.push_back(i);
    }
    if (coverable.empty())
        return false;
    std::uniform_int_distribution<size_t> pick_patch(0, coverable.size() - 1);
    const int p0 = coverable[pick_patch(rng)];
    const Eigen::Vector3d c0 = patches[p0].center;
    std::sort(coverable.begin(), coverable.end(), [&](int x, int y) {
        const double dx = (patches[x].center - c0).squaredNorm();
        const double dy = (patches[y].center - c0).squaredNorm();
        return dx < dy || (dx == dy && x < y);
    });
    const int region_n = std::min(int(coverable.size()), region_patches);
    std::vector<int> region(coverable.begin(), coverable.begin() + region_n);
    std::vector<int> region_id(size_t(a.rows), -1);
    for (int q = 0; q < region_n; ++q)
        region_id[region[q]] = q;

    // Draw the candidates of the sub-instance from those that see the region
    std::vector<int> pool;
    for (const int i : region) {
        for (int64_t k = a.row_start[i]; k < a.row_start[i + 1]; ++k)
            pool.push_back(a.row_cols[k]);
    }
    std::sort(pool.begin(), pool.end());
    pool.erase(std::unique(pool.begin(), pool.end()), pool.end());
    std::shuffle(pool.begin(), pool.end(), rng);
    const int n = std::min(int(pool.size()), candidates);
    std::vector<int> picked(pool.begin(), pool.begin() + n);
    std::sort(picked.begin(), picked.end());
    sub.start = int(pool.size()) > n ? r.views[pool[n]].position : planner.config().start;
    sub.views.clear();
    for (const int j : picked)
        sub.views.push_back(r.views[j]);

    // Restrict the matrix to the region rows and the picked columns
    sub.matrix = CoverMatrix();
    sub.matrix.rows = region_n;
    sub.matrix.cols = n;
    sub.matrix.col_start.assign(size_t(n) + 1, 0);
    for (int c = 0; c < n; ++c) {
        const int j = picked[c];
        for (int64_t k = a.col_start[j]; k < a.col_start[j + 1]; ++k) {
            if (region_id[a.col_rows[k]] >= 0)
                sub.matrix.col_rows.push_back(region_id[a.col_rows[k]]);
        }
        std::sort(sub.matrix.col_rows.begin() + sub.matrix.col_start[c],
                  sub.matrix.col_rows.end());
        sub.matrix.col_start[c + 1] = int64_t(sub.matrix.col_rows.size());
    }
    sub.matrix.buildRows();
    return true;
}

}  // namespace bench

}  // namespace coverage
