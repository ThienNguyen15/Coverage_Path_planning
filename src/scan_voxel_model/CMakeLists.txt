cmake_minimum_required(VERSION 3.8)
cmake_policy(SET CMP0074 NEW)
# PCL's FindFLANN reads FLANN_ROOT. PCLConfig resets policies inside its own
# scope, so set the default it falls back to instead of the policy itself
set(CMAKE_POLICY_DEFAULT_CMP0144 NEW)
project(scan_voxel_model)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -Wall -g")
add_compile_options(-O3 -Wno-deprecated)
# PORTABLE ACROSS MACHINES, and ccache-safe. -march=native is resolved inside
# gcc, so ccache hashes the same command line on every host and can replay an
# AVX-512 object onto a CPU without AVX-512 (SIGILL before main). Naming the
# arch explicitly puts it in the hash. x86-64-v3 = AVX2 + FMA + BMI2
if(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86_64)|(AMD64)|(amd64)")
  add_compile_options(-march=x86-64-v3)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# ============================================================================
# Find Dependencies
# ============================================================================

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(livox_ros_driver2 REQUIRED)
find_package(PCL REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenMP REQUIRED)
find_package(rosidl_default_generators REQUIRED)

# ============================================================================
# Messages
#   Pose6D           FAST-LIO2 IMU preintegration sample (Layer 1 internal)
#   RegisteredScan   Layer 1 to Layer 2 handoff, deskewed scan + lidar pose
# ============================================================================

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Pose6D.msg"
  "msg/RegisteredScan.msg"
  DEPENDENCIES std_msgs geometry_msgs sensor_msgs
)
rosidl_get_typesupport_target(cpp_typesupport_target "${PROJECT_NAME}" "rosidl_typesupport_cpp")

# ============================================================================
# Include Directories (upstream FAST-LIO2 headers include each other by bare
# name, so every subfolder is on the path like in the original package)
# ============================================================================

set(FAST_LIO2_INC ${CMAKE_CURRENT_SOURCE_DIR}/include/scan_voxel_model/fast_lio2)
include_directories(
  include
  ${FAST_LIO2_INC}
  ${FAST_LIO2_INC}/ikd-Tree
  ${FAST_LIO2_INC}/IKFoM_toolkit
  ${FAST_LIO2_INC}/IKFoM_toolkit/mtk
  ${FAST_LIO2_INC}/IKFoM_toolkit/mtk/types
  ${FAST_LIO2_INC}/IKFoM_toolkit/mtk/src
  ${FAST_LIO2_INC}/IKFoM_toolkit/esekfom
  src/fast_lio2
  ${PCL_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
)

# ============================================================================
# OpenMP Parallelization for ikd-Tree Nearest Search
# ============================================================================

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")

include(ProcessorCount)
ProcessorCount(N)
message(STATUS "Processor count: ${N}")

if(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86)|(X86)|(amd64)|(AMD64)")
  if(N GREATER 4)
    add_definitions(-DMP_EN)
    add_definitions(-DMP_PROC_NUM=3)
    message(STATUS "OpenMP parallel nearest search: 3 threads")
  elseif(N GREATER 3)
    add_definitions(-DMP_EN)
    add_definitions(-DMP_PROC_NUM=2)
    message(STATUS "OpenMP parallel nearest search: 2 threads")
  else()
    add_definitions(-DMP_PROC_NUM=1)
    message(STATUS "OpenMP parallel nearest search: disabled")
  endif()
else()
  if(N GREATER 4)
    add_definitions(-DMP_EN)
    add_definitions(-DMP_PROC_NUM=2)
    message(STATUS "OpenMP parallel nearest search (ARM): 2 threads")
  else()
    add_definitions(-DMP_PROC_NUM=1)
    message(STATUS "OpenMP parallel nearest search: disabled (ARM)")
  endif()
endif()

add_definitions(-DBOOST_BIND_GLOBAL_PLACEHOLDERS)

# ============================================================================
# Suppress warnings from upstream third-party code (FAST-LIO2, IKFoM, ikd-Tree)
# ============================================================================
set_source_files_properties(
  ${FAST_LIO2_INC}/ikd-Tree/ikd_Tree.cpp
  src/fast_lio2/preprocess.cpp
  src/fast_lio2/lio_odometry_node.cpp
  PROPERTIES COMPILE_OPTIONS "-Wno-sign-compare;-Wno-unused-variable;-Wno-unused-parameter;-Wno-parentheses;-Wno-pedantic;-Wno-maybe-uninitialized"
)

# ============================================================================
# Layer 1: LIO odometry (FAST-LIO2), one instance per process because the
# filter state lives in file-scope globals
# ============================================================================

add_library(lio_odometry STATIC
  src/fast_lio2/lio_odometry_node.cpp
  src/fast_lio2/preprocess.cpp
  ${FAST_LIO2_INC}/ikd-Tree/ikd_Tree.cpp
)

target_link_libraries(lio_odometry
  ${PCL_LIBRARIES}
  Eigen3::Eigen
  OpenMP::OpenMP_CXX
  pthread
  "${cpp_typesupport_target}"
)

ament_target_dependencies(lio_odometry
  rclcpp
  std_msgs
  sensor_msgs
  nav_msgs
  geometry_msgs
  tf2_ros
  pcl_conversions
  livox_ros_driver2
)

# ============================================================================
# scan_voxel_model_node: Layer 1 + Layer 2 in one process (composed_pipeline,
# intra-process zero-copy), Layer 2 = VoxelHashMap node + model export
# ============================================================================

add_executable(scan_voxel_model_node
  src/composed_pipeline.cpp
  src/voxmap_node.cpp
)

target_link_libraries(scan_voxel_model_node
  lio_odometry
  ${PCL_LIBRARIES}
  Eigen3::Eigen
  "${cpp_typesupport_target}"
)

ament_target_dependencies(scan_voxel_model_node
  rclcpp
  sensor_msgs
  geometry_msgs
  std_msgs
)

# ============================================================================
# Installation
# ============================================================================

install(TARGETS scan_voxel_model_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY config/
  DESTINATION share/${PROJECT_NAME}/config
)

install(DIRECTORY launch/
  DESTINATION share/${PROJECT_NAME}/launch
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
