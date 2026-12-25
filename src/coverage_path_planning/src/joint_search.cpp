/* =========================================================================
    joint_search.cpp, simulated annealing over covers with their tours

    1. CoverCount
       - Views per row and the sum of their indices, a row seen once names
         its only view, so the weight only one view sees stays up to date
         in O(1) per matrix entry
       - A view without such weight is redundant

    2. Search
       - Tour as an array with the start in front, no move touches it
       - A move is priced on the few nodes around it, a rejected move is
         undone from a copy of the array
       - Places for a new viewpoint: the X gaps with the shortest detour are
         priced exactly, the cheapest one is taken

    3. searchJoint
       - Metropolis rule with a geometric cooling, the last share of the
         moves accepts improvements only
   ========================================================================= */
#include "coverage_path_planning/geometry.hpp"
#include "coverage_path_planning/joint_search.hpp"

#include <array>
#include <cmath>
#include <memory>
#include <random>
#include <utility>
#include <algorithm>

namespace coverage {

namespace {

constexpr double EXCHANGE_SHARE = 0.4;          // moves that change the viewpoints
constexpr double COOLING_SHARE = 0.92;          // moves before the final descent
constexpr int TEMPERATURE_BLOCK = 64;           // moves at one temperature
constexpr int NEAR_NODES = 8;                   // tour nodes drawn from around a viewpoint
constexpr int INSERT_GAPS = 8;                  // gaps priced for a new viewpoint
constexpr int MAX_RUN = 3;                      // longest run shifted at once
constexpr double COST_EPS = 1e-9;               // smallest gain in seconds that counts


/* =========================================================================
    CoverCount, how often the chosen viewpoints see every row
   ========================================================================= */
class CoverCount {
public:
    // Construction
    CoverCount(const CoverMatrix& a, std::vector<int64_t> weight)
        : a_(a), weight_(std::move(weight)), rows_(size_t(a.rows)), only_(size_t(a.cols), 0)
    {
        for (const int64_t w : weight_)
            unseen_ += w;
    }

    // Main API
    void add(int j)
    {
        int64_t only = 0;
        for (int64_t k = a_.col_start[size_t(j)]; k < a_.col_start[size_t(j) + 1]; ++k) {
            const size_t i = size_t(a_.col_rows[size_t(k)]);
            Row& row = rows_[i];
            if (row.views == 0)
                only += weight_[i];
            else if (row.views == 1)
                only_[size_t(row.sum)] -= weight_[i];
            ++row.views;
            row.sum += j;
        }
        only_[size_t(j)] = only;
        unseen_ -= only;
    }

    void remove(int j)
    {
        for (int64_t k = a_.col_start[size_t(j)]; k < a_.col_start[size_t(j) + 1]; ++k) {
            const size_t i = size_t(a_.col_rows[size_t(k)]);
            Row& row = rows_[i];
            --row.views;
            row.sum -= j;
            if (row.views == 1)
                only_[size_t(row.sum)] += weight_[i];
        }
        unseen_ += only_[size_t(j)];
        only_[size_t(j)] = 0;
    }

    int64_t unseen() const { return unseen_; }
    int64_t onlySeenBy(int j) const { return only_[size_t(j)]; }

private:
    struct Row {
        int views = 0;
        int sum = 0;                            // sum of the view indices
    };

    // State
    const CoverMatrix& a_;
    std::vector<int64_t> weight_;
    std::vector<Row> rows_;
    std::vector<int64_t> only_;                 // weight only this view sees
    int64_t unseen_ = 0;
};


/* =========================================================================
    Row weights, one per coverable row or the cells of a fine patch
   ========================================================================= */
std::vector<int64_t> coverableWeights(const CoverMatrix& a)
{
    std::vector<int64_t> weight(size_t(a.rows), 0);
    for (int i = 0; i < a.rows; ++i)
        weight[size_t(i)] = a.rowSize(i) > 0 ? 1 : 0;
    return weight;
}


/* =========================================================================
    Search, one plan and the moves that change it

    - Lives for one call of searchJoint
   ========================================================================= */
class Search {
public:
    // Construction
    Search(const CoverMatrix& cover, const DetailCover* detail, const LegCost& cost,
           const JointSearchOptions& opt, uint64_t seed);

    // Main API
    void load(const std::vector<int>& order);
    void step();
    void setTemperature(double temperature) { temperature_ = temperature; }
    double cost() const { return time_ + unseenCost(); }
    bool isCover() const { return cover_count_.unseen() == 0; }
    double unseenPercent() const;
    const std::vector<int>& tour() const { return tour_; }
    int64_t accepted() const { return accepted_; }

private:
    // Moves, true when the plan changed
    bool exchange(int added);
    bool drop(int node);
    bool turnAround(int i, int j);
    bool shift(int first, int count, int target, bool after, bool reversed);

    // Internal helpers
    double unseenCost() const { return detail_ ? cell_cost_ * double(detail_->unseen()) : 0.0; }
    int nodeAt(int i) const;
    double insertTime(const int* nodes, int count, int slot) const;
    double removeTime(int first, int count) const;
    int bestSlot(int added) const;
    int nearbyNode(int node);
    void dropRedundant(int added);
    void takeOut(int i);
    void count(int node, bool present);
    void renumber(int from);
    bool accept(double change);
    int draw(int size) { return std::uniform_int_distribution<int>(0, size - 1)(rng_); }
    double drawShare() { return std::uniform_real_distribution<double>(0.0, 1.0)(rng_); }

    // State
    const LegCost& legs_;
    const CoverMatrix& cover_;
    CoverCount cover_count_;
    std::unique_ptr<CoverCount> detail_ = nullptr;
    double cell_cost_ = 0.0;                    // seconds per unseen cell
    double cell_total_ = 0.0;
    bool change_viewpoints_ = true;
    double temperature_ = 0.0;
    double time_ = 0.0;                         // flight time of the tour
    int64_t accepted_ = 0;
    std::mt19937_64 rng_;
    std::vector<int> tour_;                     // start node first
    std::vector<int> position_;                 // place in the tour, minus one when not chosen
    std::vector<int> backup_;
    std::vector<int> dropped_;
};


Search::Search(const CoverMatrix& cover, const DetailCover* detail, const LegCost& cost,
               const JointSearchOptions& opt, uint64_t seed)
    : legs_(cost),
      cover_(cover),
      cover_count_(cover, coverableWeights(cover)),
      change_viewpoints_(opt.change_viewpoints),
      rng_(seed),
      position_(size_t(cover.cols) + 1, -1)
{
    if (!detail)
        return;
    detail_ = std::make_unique<CoverCount>(detail->matrix, detail->cells);
    cell_total_ = double(detail_->unseen());
    cell_cost_ = cell_total_ > 0.0 ? 100.0 * opt.coverage_weight / cell_total_ : 0.0;
}


void Search::load(const std::vector<int>& order)
{
    tour_ = order;
    renumber(0);
    for (const int node : tour_)
        count(node, true);
    time_ = legs_.tourTime(tour_);
}


double Search::unseenPercent() const
{
    return detail_ && cell_total_ > 0.0 ? 100.0 * double(detail_->unseen()) / cell_total_ : 0.0;
}


void Search::step()
{
    // Case A, change the viewpoints
    if (change_viewpoints_ && drawShare() < EXCHANGE_SHARE) {
        const int node = draw(cover_.cols);
        accepted_ += position_[size_t(node)] < 0 ? exchange(node) : drop(node);
        return;
    }

    // Case B, change the order around a viewpoint and one of its neighbours
    const int size = int(tour_.size());
    if (size < 3)
        return;
    const int i = 1 + draw(size - 1);
    const int target = nearbyNode(tour_[size_t(i)]);
    if (drawShare() < 0.5) {
        int first = i;
        int last = position_[size_t(target)];
        if (first > last)
            std::swap(first, last);
        const bool skip_first = drawShare() < 0.5;
        accepted_ += turnAround(skip_first ? first + 1 : first, skip_first ? last : last - 1);
    } else {
        const int run = 1 + draw(MAX_RUN);
        const bool after = drawShare() < 0.5;
        const bool reversed = drawShare() < 0.5;
        accepted_ += shift(i, run, target, after, reversed);
    }
}


bool Search::exchange(int added)
{
    if (cover_.columnSize(added) == 0)
        return false;
    const double cost_before = cost();
    const double time_before = time_;
    backup_ = tour_;

    // Add the viewpoint at its best place, then drop what it makes redundant
    const int slot = bestSlot(added);
    time_ += insertTime(&added, 1, slot);
    tour_.insert(tour_.begin() + slot, added);
    renumber(slot);
    count(added, true);
    dropRedundant(added);
    if (accept(cost() - cost_before))
        return true;

    // Undo the move
    for (const int node : dropped_)
        count(node, true);
    count(added, false);
    position_[size_t(added)] = -1;
    tour_ = backup_;
    renumber(0);
    time_ = time_before;
    return false;
}


bool Search::drop(int node)
{
    if (cover_count_.onlySeenBy(node) > 0)
        return false;
    const double lost = detail_ ? cell_cost_ * double(detail_->onlySeenBy(node)) : 0.0;
    const double saved = removeTime(position_[size_t(node)], 1);
    if (!accept(lost - saved))
        return false;
    takeOut(position_[size_t(node)]);
    time_ -= saved;
    return true;
}


bool Search::turnAround(int i, int j)
{
    if (i >= j)
        return false;

    // Read both ends before and after, everything between them keeps its time
    const std::array<int, 4> head = {nodeAt(i - 2), nodeAt(i - 1), nodeAt(i), nodeAt(i + 1)};
    const std::array<int, 4> tail = {nodeAt(j - 1), nodeAt(j), nodeAt(j + 1), nodeAt(j + 2)};
    const std::array<int, 4> new_head = {head[0], head[1], tail[1], tail[0]};
    const std::array<int, 4> new_tail = {head[3], head[2], tail[2], tail[3]};
    const double change = legs_.runTime(new_head.data(), 4) + legs_.runTime(new_tail.data(), 4) -
                          legs_.runTime(head.data(), 4) - legs_.runTime(tail.data(), 4);
    if (!accept(change))
        return false;
    std::reverse(tour_.begin() + i, tour_.begin() + j + 1);
    renumber(i);
    time_ += change;
    return true;
}


bool Search::shift(int first, int count, int target, bool after, bool reversed)
{
    const int at = position_[size_t(target)];
    if (first + count > int(tour_.size()) || (at >= first && at < first + count))
        return false;

    // Cut the run out, then price it next to the target
    std::array<int, MAX_RUN> run{};
    std::copy_n(tour_.begin() + first, count, run.begin());
    if (reversed)
        std::reverse(run.begin(), run.begin() + count);
    double change = -removeTime(first, count);
    backup_ = tour_;
    tour_.erase(tour_.begin() + first, tour_.begin() + first + count);
    const int slot = (at < first ? at : at - count) + (after ? 1 : 0);
    if (slot > 0)
        change += insertTime(run.data(), count, slot);
    if (slot == 0 || !accept(change)) {
        tour_ = backup_;
        return false;
    }
    tour_.insert(tour_.begin() + slot, run.begin(), run.begin() + count);
    renumber(std::min(first, slot));
    time_ += change;
    return true;
}


int Search::nodeAt(int i) const
{
    const int size = int(tour_.size());
    while (i < 0)
        i += size;
    while (i >= size)
        i -= size;
    return tour_[size_t(i)];
}


// Return the time a run of nodes adds in front of the tour position slot
double Search::insertTime(const int* nodes, int count, int slot) const
{
    std::array<int, MAX_RUN + 4> run{};
    run[0] = nodeAt(slot - 2);
    run[1] = nodeAt(slot - 1);
    std::copy_n(nodes, count, run.begin() + 2);
    run[size_t(count) + 2] = nodeAt(slot);
    run[size_t(count) + 3] = nodeAt(slot + 1);
    const std::array<int, 4> gap = {run[0], run[1], run[size_t(count) + 2], run[size_t(count) + 3]};
    return legs_.runTime(run.data(), count + 4) - legs_.runTime(gap.data(), 4);
}


// Return the time the tour saves without a run of nodes
double Search::removeTime(int first, int count) const
{
    std::array<int, MAX_RUN + 4> run{};
    for (int q = 0; q < count + 4; ++q)
        run[size_t(q)] = nodeAt(first - 2 + q);
    const std::array<int, 4> gap = {run[0], run[1], run[size_t(count) + 2], run[size_t(count) + 3]};
    return legs_.runTime(run.data(), count + 4) - legs_.runTime(gap.data(), 4);
}


int Search::bestSlot(int added) const
{
    // Keep the gaps with the shortest detour, sorted by insertion
    std::array<std::pair<double, int>, INSERT_GAPS> gaps;
    int found = 0;
    const int size = int(tour_.size());
    double reach = legs_.distance(tour_[0], added);
    for (int slot = 1; slot <= size; ++slot) {
        const int from = tour_[size_t(slot) - 1];
        const int to = slot < size ? tour_[size_t(slot)] : tour_[0];
        const double next = legs_.distance(to, added);
        const double detour = reach + next - legs_.distance(from, to);
        reach = next;
        if (found == INSERT_GAPS && detour >= gaps[INSERT_GAPS - 1].first)
            continue;
        int q = found < INSERT_GAPS ? found++ : INSERT_GAPS - 1;
        for (; q > 0 && gaps[size_t(q) - 1].first > detour; --q)
            gaps[size_t(q)] = gaps[size_t(q) - 1];
        gaps[size_t(q)] = {detour, slot};
    }

    // Price those gaps with the corners and the camera
    int best = gaps[0].second;
    double best_time = insertTime(&added, 1, best);
    for (int q = 1; q < found; ++q) {
        const double time = insertTime(&added, 1, gaps[size_t(q)].second);
        if (time < best_time) {
            best_time = time;
            best = gaps[size_t(q)].second;
        }
    }
    return best;
}


int Search::nearbyNode(int node)
{
    // Keep the closest viewpoints of the tour, sorted by insertion, and draw one
    std::array<std::pair<double, int>, NEAR_NODES> near;
    int found = 0;
    for (size_t i = 1; i < tour_.size(); ++i) {
        const int other = tour_[i];
        const double d = legs_.distance(node, other);
        if (other == node || (found == NEAR_NODES && d >= near[NEAR_NODES - 1].first))
            continue;
        int q = found < NEAR_NODES ? found++ : NEAR_NODES - 1;
        for (; q > 0 && near[size_t(q) - 1].first > d; --q)
            near[size_t(q)] = near[size_t(q) - 1];
        near[size_t(q)] = {d, other};
    }
    return near[size_t(draw(found))].second;
}


void Search::dropRedundant(int added)
{
    // Remove the redundant viewpoint that saves the most until none pays off
    dropped_.clear();
    const size_t cap = tour_.size();
    for (size_t round = 0; round < cap; ++round) {
        int best = -1;
        double best_gain = COST_EPS;
        for (size_t i = 1; i < tour_.size(); ++i) {
            const int node = tour_[i];
            if (node == added || cover_count_.onlySeenBy(node) > 0)
                continue;
            const double lost = detail_ ? cell_cost_ * double(detail_->onlySeenBy(node)) : 0.0;
            const double gain = removeTime(int(i), 1) - lost;
            if (gain > best_gain) {
                best_gain = gain;
                best = int(i);
            }
        }
        if (best < 0)
            return;
        time_ -= removeTime(best, 1);
        dropped_.push_back(tour_[size_t(best)]);
        takeOut(best);
    }
}


// Remove the viewpoint at one tour position from the tour and from the counts
void Search::takeOut(int i)
{
    const int node = tour_[size_t(i)];
    tour_.erase(tour_.begin() + i);
    position_[size_t(node)] = -1;
    renumber(i);
    count(node, false);
}


void Search::count(int node, bool present)
{
    if (node == legs_.startNode())
        return;
    if (present) {
        cover_count_.add(node);
        if (detail_)
            detail_->add(node);
    } else {
        cover_count_.remove(node);
        if (detail_)
            detail_->remove(node);
    }
}


void Search::renumber(int from)
{
    for (size_t i = size_t(from); i < tour_.size(); ++i)
        position_[size_t(tour_[i])] = int(i);
}


bool Search::accept(double change)
{
    if (change <= 0.0)
        return true;
    return temperature_ > 0.0 && std::exp(-change / temperature_) > drawShare();
}

}  // namespace


JointPlan searchJoint(const CoverMatrix& cover, const DetailCover* detail, const LegCost& cost,
                      const std::vector<int>& start_order, const JointSearchOptions& opt,
                      uint64_t seed)
{
    const Clock::time_point t0 = Clock::now();
    Search search(cover, detail, cost, opt, seed);
    search.load(start_order);

    // Keep the start plan as the first best plan
    JointPlan plan;
    plan.ok = search.isCover();
    plan.order = search.tour();
    plan.start_time = cost.tourTime(start_order);
    plan.start_unseen = search.unseenPercent();
    plan.unseen = plan.start_unseen;
    double best = search.cost();

    // Cool down geometrically, then only accept improvements
    const double cooling = COOLING_SHARE * double(opt.moves);
    const double ratio = opt.temperature_end / opt.temperature_start;
    for (int64_t move = 0; move < opt.moves; ++move) {
        if (move % TEMPERATURE_BLOCK == 0) {
            const double share = double(move) / cooling;
            search.setTemperature(share < 1.0 ? opt.temperature_start * std::pow(ratio, share)
                                              : 0.0);
        }
        search.step();
        if (search.cost() < best - COST_EPS) {
            best = search.cost();
            plan.order = search.tour();
            plan.unseen = search.unseenPercent();
        }
    }
    plan.time = cost.tourTime(plan.order);
    plan.moves = opt.moves;
    plan.accepted = search.accepted();
    plan.ms = elapsedMs(t0);
    return plan;
}

}  // namespace coverage
