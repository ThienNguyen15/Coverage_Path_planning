# =========================================================================
#   CMakeLists.txt, build of the coverage planner library, the headless
#   benchmark, the RViz viewer node with its overlay and the unit tests
#
#   - coverage_core holds every algorithm, PCL stays private to the two
#     files that read clouds and build the kd-tree
#   - HiGHS comes from third_party/highs and the trajectory headers from
#     third_party/gcopter, both set up by scripts/install_deps.sh
#   - PACKAGE_SOURCE_DIR lets the YAML files name data relative to this
#     folder, the model files are large and are not installed
#
#   Usage:
#      colcon build --packages-select coverage_path_planning
# =========================================================================
cmake_minimum_required(VERSION 3.16)
project(coverage_path_planning LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra -Wpedantic)

# === Dependencies ===
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rviz_common REQUIRED)
find_package(rviz_rendering REQUIRED)
find_package(rviz_ogre_vendor REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenMP REQUIRED)
find_package(yaml-cpp REQUIRED)
# The VTK config pulled in by PCL io names MPI::MPI_C without finding MPI
find_package(MPI REQUIRED COMPONENTS C)
find_package(PCL 1.14 REQUIRED COMPONENTS common io kdtree)
find_package(highs REQUIRED CONFIG
  PATHS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/highs" NO_DEFAULT_PATH)

# === Core library ===
add_library(coverage_core STATIC
  src/config.cpp
  src/point_io.cpp
  src/nearest_search.cpp
  src/surface_model.cpp
  src/spatial_hash.cpp
  src/camera.cpp
  src/visibility.cpp
  src/sampler.cpp
  src/set_cover.cpp
  src/tsp.cpp
  src/lkh_solver.cpp
  src/safe_path.cpp
  src/flight_model.cpp
  src/flight_timeline.cpp
  src/leg_cost.cpp
  src/joint_search.cpp
  src/distance_field.cpp
  src/trajectory_cost.cpp
  src/trajectory.cpp
  src/follow_view.cpp
  src/evaluator.cpp
  src/joint_solver.cpp
  src/planner.cpp
  src/enhanced_planner.cpp
)
target_include_directories(coverage_core PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_include_directories(coverage_core SYSTEM PRIVATE ${PCL_INCLUDE_DIRS}
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/gcopter/include")
target_compile_definitions(coverage_core PUBLIC
  PACKAGE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  LKH_DEFAULT_PATH="${CMAKE_CURRENT_SOURCE_DIR}/third_party/LKH/LKH")
target_link_libraries(coverage_core
  PUBLIC Eigen3::Eigen OpenMP::OpenMP_CXX
  PRIVATE ${PCL_LIBRARIES} yaml-cpp::yaml-cpp highs::highs)

# === Executables ===
add_executable(coverage_bench
  src/coverage_bench.cpp
  src/bench_shared.cpp
  src/enhance_bench.cpp)
target_link_libraries(coverage_bench coverage_core)

add_executable(coverage_viz_node src/coverage_viz_node.cpp)
target_link_libraries(coverage_viz_node
  coverage_core
  rclcpp::rclcpp
  tf2_ros::tf2_ros
  ${std_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${visualization_msgs_TARGETS})

install(TARGETS coverage_bench coverage_viz_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch meshes rviz DESTINATION share/${PROJECT_NAME})

# === RViz overlay ===
add_library(coverage_rviz_plugins SHARED
  src/flight_hud_display.cpp
  include/coverage_path_planning/flight_hud_display.hpp)
set_target_properties(coverage_rviz_plugins PROPERTIES AUTOMOC ON)
target_include_directories(coverage_rviz_plugins PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(coverage_rviz_plugins
  pluginlib::pluginlib
  rviz_common::rviz_common
  rviz_rendering::rviz_rendering
  rviz_ogre_vendor::OgreMain
  rviz_ogre_vendor::OgreOverlay
  ${std_msgs_TARGETS}
  ${geometry_msgs_TARGETS})
install(TARGETS coverage_rviz_plugins DESTINATION lib)
pluginlib_export_plugin_description_file(rviz_common rviz_plugins.xml)

# === Unit tests ===
if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  foreach(test_name test_visibility test_flight test_set_cover test_tsp test_two_phase
                    test_follow_view test_joint_search test_trajectory
                    test_enhanced_planner)
    ament_add_gtest(${test_name} test/${test_name}.cpp TIMEOUT 300)
    target_link_libraries(${test_name} coverage_core)
  endforeach()
endif()

ament_package()
