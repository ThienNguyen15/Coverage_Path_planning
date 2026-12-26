/* =========================================================================
    common.hpp, shared types and constants for Layer 2 VoxelHashMap

    1. PointLivox
       - XYZ + intensity, double precision
       - Used as input format for VoxelHashMap raycasting

    2. VoxelHash
       - Hash functor for Eigen::Vector3i voxel indices
       - Used by std::unordered_map inside VoxelHashMap

    3. Macro constants
       - Defaults of the Layer 2 parameters, voxmap_node.cpp declares each
         one so a lidar yaml can override it
       - Voxel resolution, capacity, occupancy thresholds, ray clearing
       - Export threshold and idle timeout of the model build
   ========================================================================= */
#ifndef COMMON_HPP
#define COMMON_HPP

#include <cmath>
#include <vector>
#include <memory>
#include <Eigen/Dense>
#include <unordered_map>

#define VOXEL_RES 0.1
#define MAX_VOXELS 2500000           // pool and hash table are sized to exactly this at startup

// === Log-odds Occupancy ===
// A voxel that falls below OCC_THRESH reads as free and is deleted
#define PROB_HIT 0.75f
#define PROB_MISS -0.3f
#define CLAMP_MIN -0.9f
#define CLAMP_MAX 1.5f
#define OCC_THRESH 0.5f

// === Raycasting ===
// Global model: every ray is traced over its full length, every return
// voxel is a hit however far it is
#define ENABLE_RAY_CLEARING true    // false skips every miss update

// === Model Export ===
#define EXPORT_MIN_LOG_ODDS 1.0f    // voxels at or above X are written to the model files
#define IDLE_TIMEOUT_SEC 10.0       // wall-clock seconds without a scan before export + exit

/* =========================================================================
    PointLivox, raw lidar point with intensity
   ========================================================================= */
struct PointLivox {
    double x, y, z;
    float intensity;
};

/* =========================================================================
    VoxelHash, hash functor for Eigen::Vector3i voxel indices
    Used by std::unordered_map inside VoxelHashMap
   ========================================================================= */
struct VoxelHash {
    size_t operator()(const Eigen::Vector3i& k) const {
        size_t h = 0;
        h ^= std::hash<int>()(k(0)) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int>()(k(1)) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int>()(k(2)) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

#endif
