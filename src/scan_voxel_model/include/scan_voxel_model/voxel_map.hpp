/* =========================================================================
    voxel_map.hpp, Layer 2 voxel hash map with raycasting, model building

    1. Voxel
       - Single voxel state, log-odds occupancy plus hit count, DLL pointers
       - Pre-allocated by VoxelPool, never new/delete at runtime

    2. VoxelPool
       - Pre-allocated pool of max_voxels Voxels, single malloc at startup
       - Free stack returns voxels for immediate reuse, zero heap ops

    3. VoxelHashMap
       - Hash map plus doubly-linked list history: new voxel (Bnew) and
         updated voxel (Bkeep) move to head, head = newest, tail = oldest
       - 3D DDA raycasting with hit and miss log-odds updates, every ray over
         its full length, no range cap: the model is global
       - Block index: voxel count of every 8x8x8 block, the DDA crosses a
         block holding no voxel without a hash lookup (a miss only changes
         an existing voxel), same updates, far fewer lookups on long rays
       - Every scanned voxel is kept: no LRU / size cap eviction from the
         tail, no frame age, no distance radius, no processing deadline
       - A voxel whose log-odds falls below occ_thresh is deleted (unlinked
         from DLL + hash) and its slot returned to the pool, this clears
         dynamic-object traces
       - Full pool never crashes, new voxels are refused and counted
   ========================================================================= */
#ifndef VOXEL_MAP_HPP
#define VOXEL_MAP_HPP

#include <chrono>
#include <limits>
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include "common.hpp"

/* =========================================================================
    VoxelMapConfig, Layer 2 parameters, defaults in common.hpp
   ========================================================================= */
struct VoxelMapConfig {
    double resolution = VOXEL_RES;
    size_t max_voxels = MAX_VOXELS;
    float prob_hit = PROB_HIT;
    float prob_miss = PROB_MISS;
    float clamp_min = CLAMP_MIN;
    float clamp_max = CLAMP_MAX;
    float occ_thresh = OCC_THRESH;
    bool enable_ray_clearing = ENABLE_RAY_CLEARING;
};

/* =========================================================================
    Voxel, single cell state with log-odds occupancy and DLL pointers
   ========================================================================= */
struct Voxel {
    Eigen::Vector3i index;
    float log_odds;
    float intensity;
    bool is_occupied;
    uint32_t hit_count;              // scans that hit this voxel, exported with the model
    unsigned long last_update_id;

    Voxel* prev;
    Voxel* next;

    void init(const Eigen::Vector3i& idx)
    {
        index = idx;
        log_odds = 0.0f;
        intensity = 0.0f;
        is_occupied = false;
        hit_count = 0;
        last_update_id = 0;
        prev = nullptr;
        next = nullptr;
    }
};

/* =========================================================================
    VoxelPool, pre-allocated memory pool

    - Single malloc at startup, zero heap ops at runtime
    - Free stack returns voxels for immediate reuse
   ========================================================================= */
class VoxelPool
{
public:
    explicit VoxelPool(size_t capacity) : capacity_(capacity)
    {
        storage_ = static_cast<Voxel*>(std::malloc(capacity * sizeof(Voxel)));
        free_stack_.reserve(capacity);
        for (size_t i = 0; i < capacity; i++)
            free_stack_.push_back(&storage_[i]);
    }

    ~VoxelPool()
    {
        if (storage_) std::free(storage_);
    }

    VoxelPool(const VoxelPool&) = delete;
    VoxelPool& operator=(const VoxelPool&) = delete;

    Voxel* allocate(const Eigen::Vector3i& idx)
    {
        if (free_stack_.empty()) return nullptr;
        Voxel* v = free_stack_.back();
        free_stack_.pop_back();
        v->init(idx);
        return v;
    }

    void deallocate(Voxel* v)
    {
        free_stack_.push_back(v);
    }

    size_t available() const { return free_stack_.size(); }

private:
    size_t capacity_;
    Voxel* storage_;
    std::vector<Voxel*> free_stack_;
};

/* =========================================================================
    VoxelHashMap, Layer 2 voxel model

    - Hash table plus doubly-linked list for history ordering
    - Hash table reserved for max_voxels at construction, never rehashes
    - Single-threaded, driven by the Layer 2 callback group only
   ========================================================================= */
class VoxelHashMap
{
public:
    explicit VoxelHashMap(const VoxelMapConfig& config)
        : cfg_(config),
          pool_(config.max_voxels),
          head_(nullptr), tail_(nullptr),
          current_size_(0), occupied_count_(0), frame_count_(0),
          points_processed_(0), points_dropped_pool_full_(0)
    {
        map_table_.max_load_factor(0.8f);
        map_table_.reserve(cfg_.max_voxels);
        block_count_.max_load_factor(0.8f);
        block_count_.reserve(cfg_.max_voxels / 4);
    }

    /* =====================================================================
        update, raycast each point and update voxel log-odds

        - Intermediate voxels along ray get prob_miss (free evidence)
        - Endpoint voxel gets prob_hit (occupied evidence)
        - Every point is integrated, no deadline in an offline build
       ===================================================================== */
    void update(const std::vector<PointLivox>& points,
                const Eigen::Vector3d& sensor_origin)
    {
        frame_count_++;
        Bnew_.clear();
        Bkeep_.clear();
        points_processed_ = 0;

        for (size_t i = 0; i < points.size(); i++)
        {
            const auto& pt = points[i];
            Eigen::Vector3d endpoint(pt.x, pt.y, pt.z);

            raycast(sensor_origin, endpoint, pt);

            points_processed_++;
        }
    }

    // Return only voxels that changed this frame, used for incremental publish
    void getChangedPoints(std::vector<PointLivox>& out)
    {
        out.clear();
        if (out.capacity() < Bnew_.size() + Bkeep_.size())
            out.reserve(Bnew_.size() + Bkeep_.size());

        for (const Voxel* v : Bnew_)
        {
            if (v->is_occupied)
            {
                Eigen::Vector3d pos = gridToWorld(v->index);
                PointLivox p;
                p.x = pos.x();
                p.y = pos.y();
                p.z = pos.z();
                p.intensity = v->intensity;
                out.push_back(p);
            }
        }

        for (const Voxel* v : Bkeep_)
        {
            if (v->is_occupied)
            {
                Eigen::Vector3d pos = gridToWorld(v->index);
                PointLivox p;
                p.x = pos.x();
                p.y = pos.y();
                p.z = pos.z();
                p.intensity = v->intensity;
                out.push_back(p);
            }
        }
    }

    // Return every voxel at or above min_log_odds, newest first along the
    // DLL, used for the model export
    std::vector<const Voxel*> getModelVoxels(float min_log_odds) const
    {
        std::vector<const Voxel*> out;
        out.reserve(current_size_);

        const Voxel* curr = head_;
        while (curr)
        {
            if (curr->log_odds >= min_log_odds)
                out.push_back(curr);
            curr = curr->next;
        }
        return out;
    }

    // Voxel centre in the world frame, grid origin fixed at (0, 0, 0)
    Eigen::Vector3d gridToWorld(const Eigen::Vector3i& idx) const
    {
        return idx.cast<double>() * cfg_.resolution + Eigen::Vector3d::Constant(cfg_.resolution / 2.0);
    }

    const VoxelMapConfig& config() const { return cfg_; }
    unsigned long getFrameCount() const { return frame_count_; }
    size_t size() const { return current_size_; }
    size_t occupiedCount() const { return occupied_count_; }
    size_t newCount() const { return Bnew_.size(); }
    size_t updatedCount() const { return Bkeep_.size(); }
    size_t pointsProcessed() const { return points_processed_; }
    uint64_t pointsDroppedPoolFull() const { return points_dropped_pool_full_; }

    // Return voxel resolution in metres
    double getResolution() const { return cfg_.resolution; }

private:
    // Block edge = 2^BLOCK_SHIFT voxels (8 x 8 x 8 voxels, 0.8 m at 0.1 m)
    static constexpr int BLOCK_SHIFT = 3;

    // State
    VoxelMapConfig cfg_;
    VoxelPool pool_;
    std::unordered_map<Eigen::Vector3i, Voxel*, VoxelHash> map_table_;
    std::unordered_map<Eigen::Vector3i, uint32_t, VoxelHash> block_count_;   // voxels per block
    std::vector<Voxel*> Bnew_;
    std::vector<Voxel*> Bkeep_;

    Voxel* head_;
    Voxel* tail_;
    size_t current_size_;
    size_t occupied_count_;
    unsigned long frame_count_;

    size_t points_processed_;
    uint64_t points_dropped_pool_full_;

    /* =====================================================================
        raycast, 3D DDA from sensor origin to endpoint

        - Amanatides & Woo 1987 algorithm
        - Intermediate voxels get prob_miss, free space evidence
        - Endpoint voxel gets prob_hit, occupied evidence
        - Full ray length, no range cap: every return lands in the model
        - Provides physically correct free-space carving for dynamic objects
       ===================================================================== */
    void raycast(const Eigen::Vector3d& origin,
                 const Eigen::Vector3d& endpoint,
                 const PointLivox& pt)
    {
        Eigen::Vector3i start_idx = worldToGrid(origin);
        Eigen::Vector3i end_idx   = worldToGrid(endpoint);

        // Skip degenerate ray, origin and endpoint in same voxel
        if (start_idx == end_idx)
        {
            touchVoxelHit(end_idx, pt);
            return;
        }

        Eigen::Vector3d direction = endpoint - origin;
        double ray_length = direction.norm();
        if (ray_length < 1e-6) return;

        direction /= ray_length;

        const double res = cfg_.resolution;

        // Initialize DDA traversal state
        Eigen::Vector3i step;
        Eigen::Vector3d tMax;            // distance to next voxel boundary per axis
        Eigen::Vector3d tDelta;          // distance to traverse one full voxel per axis

        for (int a = 0; a < 3; a++)
        {
            if (direction(a) > 1e-9)
            {
                step(a)   = 1;
                double boundary = (start_idx(a) + 1) * res;
                tMax(a)   = (boundary - origin(a)) / direction(a);
                tDelta(a) = res / direction(a);
            }
            else if (direction(a) < -1e-9)
            {
                step(a)   = -1;
                double boundary = start_idx(a) * res;
                tMax(a)   = (boundary - origin(a)) / direction(a);
                tDelta(a) = res / (-direction(a));
            }
            else
            {
                step(a)   = 0;
                tMax(a)   = std::numeric_limits<double>::max();
                tDelta(a) = std::numeric_limits<double>::max();
            }
        }

        // Walk DDA grid, marking intermediate voxels as free. A miss only
        // changes a voxel that exists, so inside a block holding no voxel
        // the walk just steps, the block index is looked up once per block
        Eigen::Vector3i current = start_idx;
        Eigen::Vector3i block = blockOf(start_idx);
        bool block_empty = !blockHasVoxels(block);
        int max_steps = static_cast<int>(ray_length / res) + 3;

        for (int s = 0; s < max_steps; s++)
        {
            // Advance to next voxel along smallest tMax axis
            if (tMax.x() < tMax.y())
            {
                if (tMax.x() < tMax.z())
                {
                    current.x() += step.x();
                    tMax.x()    += tDelta.x();
                }
                else
                {
                    current.z() += step.z();
                    tMax.z()    += tDelta.z();
                }
            }
            else
            {
                if (tMax.y() < tMax.z())
                {
                    current.y() += step.y();
                    tMax.y()    += tDelta.y();
                }
                else
                {
                    current.z() += step.z();
                    tMax.z()    += tDelta.z();
                }
            }

            // Reached endpoint voxel, the return marks it occupied
            if (current == end_idx)
            {
                touchVoxelHit(end_idx, pt);
                return;
            }

            // Intermediate voxel, mark as free, skipped in an empty block
            const Eigen::Vector3i b = blockOf(current);
            if (b != block)
            {
                block = b;
                block_empty = !blockHasVoxels(b);
            }
            if (!block_empty)
                touchVoxelMiss(current);
        }

        // Fallback if DDA loop ended without reaching endpoint
        touchVoxelHit(end_idx, pt);
    }

    /* =====================================================================
        touchVoxelHit, apply HIT evidence to endpoint voxel
        Allocates from pool on first observation, a full pool refuses the
        new voxel and counts the point instead of crashing
       ===================================================================== */
    void touchVoxelHit(const Eigen::Vector3i& idx, const PointLivox& pt)
    {
        auto it = map_table_.find(idx);

        if (it == map_table_.end())
        {
            Voxel* v = pool_.allocate(idx);
            if (!v)
            {
                points_dropped_pool_full_++;
                return;
            }

            map_table_[idx] = v;
            current_size_++;
            ++block_count_[blockOf(idx)];

            v->last_update_id = frame_count_;
            v->intensity = pt.intensity;
            v->hit_count = 1;
            updateOccupancy(v, cfg_.prob_hit);
            attachToHead(v);

            Bnew_.push_back(v);
        }
        else
        {
            Voxel* v = it->second;
            if (v->last_update_id != frame_count_)
            {
                v->last_update_id = frame_count_;
                v->intensity = pt.intensity;
                v->hit_count++;
                updateOccupancy(v, cfg_.prob_hit);

                detachNode(v);
                attachToHead(v);

                Bkeep_.push_back(v);
            }
        }
    }

    /* =====================================================================
        touchVoxelMiss, apply MISS evidence to intermediate voxel
        Only updates existing voxels, never creates new ones for free space,
        a voxel that drops below occ_thresh reads as free and is deleted
       ===================================================================== */
    void touchVoxelMiss(const Eigen::Vector3i& idx)
    {
        if (!cfg_.enable_ray_clearing) return;

        auto it = map_table_.find(idx);
        if (it == map_table_.end()) return;

        Voxel* v = it->second;
        if (v->last_update_id == frame_count_) return;

        v->last_update_id = frame_count_;
        updateOccupancy(v, cfg_.prob_miss);

        // Free voxel, delete it so moving objects leave no trace in the
        // model: unlink from DLL + hash, the slot goes back to the pool
        if (!v->is_occupied)
        {
            --block_count_.find(blockOf(idx))->second;
            map_table_.erase(it);
            detachNode(v);
            pool_.deallocate(v);
            current_size_--;
            return;
        }

        detachNode(v);
        attachToHead(v);

        Bkeep_.push_back(v);
    }

    /* =====================================================================
        Internal helpers, DLL operations and grid math
       ===================================================================== */
    void detachNode(Voxel* node)
    {
        if (node->prev) node->prev->next = node->next;
        else head_ = node->next;

        if (node->next) node->next->prev = node->prev;
        else tail_ = node->prev;

        node->prev = nullptr;
        node->next = nullptr;
    }

    void attachToHead(Voxel* node)
    {
        node->next = head_;
        node->prev = nullptr;
        if (head_) head_->prev = node;
        head_ = node;
        if (!tail_) tail_ = head_;
    }

    Eigen::Vector3i worldToGrid(const Eigen::Vector3d& pt) const
    {
        return (pt / cfg_.resolution).array().floor().cast<int>();
    }

    // Block of a voxel index, arithmetic shift = floor division, also for
    // negative indices
    static Eigen::Vector3i blockOf(const Eigen::Vector3i& idx)
    {
        return Eigen::Vector3i(idx.x() >> BLOCK_SHIFT, idx.y() >> BLOCK_SHIFT, idx.z() >> BLOCK_SHIFT);
    }

    bool blockHasVoxels(const Eigen::Vector3i& block) const
    {
        const auto it = block_count_.find(block);
        return it != block_count_.end() && it->second > 0;
    }

    // Returns true if voxel just transitioned to occupied
    bool updateOccupancy(Voxel* v, float val)
    {
        bool was_occupied = v->is_occupied;

        v->log_odds += val;
        if (v->log_odds > cfg_.clamp_max) v->log_odds = cfg_.clamp_max;
        if (v->log_odds < cfg_.clamp_min) v->log_odds = cfg_.clamp_min;
        v->is_occupied = (v->log_odds >= cfg_.occ_thresh);

        if (!was_occupied && v->is_occupied)
        {
            occupied_count_++;
            return true;
        }
        if (was_occupied && !v->is_occupied)
        {
            occupied_count_--;
        }
        return false;
    }
};

#endif
