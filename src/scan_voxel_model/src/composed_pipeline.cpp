/* =========================================================================
    composed_pipeline.cpp, single-process launcher for Layer 1 + 2,
    built as the scan_voxel_model_node executable.

    Architecture:

        Layer 1 (FAST-LIO2)
           - Subscribes the dataset lidar + IMU topics
           - Publishes /model_scan: deskewed cloud in camera_init plus the
             lidar pose at scan end, and /odometry (L1 pose)

        Layer 2 VoxMapManager
           - Subscribes /model_scan, builds the VoxelHashMap via raycast
           - Exports voxel_model.ply/.pcd/.yaml + trajectory_tum.txt when the
             dataset ends (idle timeout) or on Ctrl+C

    Intra-process comms enabled for zero serialization on all hops.
   ========================================================================= */

#include <atomic>
#include <chrono>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <csignal>
#include <cstdlib>
#include <rclcpp/rclcpp.hpp>

// Factory declarations for each module
extern std::shared_ptr<rclcpp::Node> get_laser_mapping_node(
    const rclcpp::NodeOptions& options);

extern std::shared_ptr<rclcpp::Node> get_voxmap_node(
    const rclcpp::NodeOptions& options);

static std::atomic<bool> shutdown_requested{false};

// Async-signal-safe: only raise the flag, main() stops the executor. Stays
// installed for the whole run, so the second SIGINT that ros2 launch
// forwards on Ctrl+C cannot kill the process while the model is written
static void signal_handler(int sig)
{
    (void)sig;
    shutdown_requested.store(true);
}

int main(int argc, char** argv)
{
    // No rclcpp signal handlers: rclcpp::shutdown() would uninstall them and
    // restore SIG_DFL, then the forwarded second SIGINT ends the process
    // before Layer 2 has exported the model
    rclcpp::init(argc, argv, rclcpp::InitOptions(), rclcpp::SignalHandlerOptions::None);
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    // Intra-process comms on all nodes, publisher UniquePtr is handed
    // directly to subscriber with zero DDS serialization
    rclcpp::NodeOptions ipc_options;
    ipc_options.use_intra_process_comms(true);

    // === Layer 1, FAST-LIO2 ===
    std::shared_ptr<rclcpp::Node> fusion_node = get_laser_mapping_node(ipc_options);

    // === Layer 2, VoxelHashMap ===
    std::shared_ptr<rclcpp::Node> voxmap_node = get_voxmap_node(ipc_options);

    {
        // MultiThreadedExecutor with 4 worker threads
        rclcpp::executors::MultiThreadedExecutor executor(
            rclcpp::ExecutorOptions(), 4);

        executor.add_node(fusion_node);
        executor.add_node(voxmap_node);

        auto log = voxmap_node->get_logger();
        RCLCPP_INFO(log, "=== Composed Pipeline ===");
        RCLCPP_INFO(log, "  Layer 1 (FAST-LIO2):       ENABLED");
        RCLCPP_INFO(log, "  Layer 2 (VoxelHashMap):    ENABLED");
        RCLCPP_INFO(log, "Intra-process zero-copy transport ACTIVE | 4 executor threads");

        std::thread spinner([&executor]() { executor.spin(); });

        // Idle path: Layer 2 exports, then rclcpp::shutdown() makes ok() false
        // Ctrl+C / SIGTERM path: the handler raises shutdown_requested
        while (rclcpp::ok() && !shutdown_requested.load())
            std::this_thread::sleep_for(std::chrono::milliseconds(100));

        executor.cancel();
        spinner.join();
    }

    // Persist results via the node destructors (Layer 2 exports the model
    // there on the Ctrl+C path, no-op after an idle export) BEFORE shutdown,
    // then hard-exit, this skips FAST-LIO's global ikd-Tree teardown, its
    // background rebuild pthread races with the combined static destruction
    // of this gathered binary at process exit and segfaults on newer toolchains
    voxmap_node.reset();
    fusion_node.reset();

    if (rclcpp::ok())
        rclcpp::shutdown();

    std::cout.flush();
    std::_Exit(0);
}
