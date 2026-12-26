# =========================================================================
#   scan_voxel_model.launch.py, scan_voxel_model 2-layer launcher
#
#   - scan_voxel_model_node, one process: Layer 1 FAST-LIO2 + Layer 2
#     VoxelHashMap, intra-process zero-copy
#   - When the bag ends (no scan for idle_timeout_sec, wall clock) the node
#     writes <output_dir>/<dataset_name>/ and exits, which ends this launch
#
#   Usage (play the bag with --clock in a second terminal):
#      ros2 launch scan_voxel_model scan_voxel_model.launch.py config_file:=avia.yaml
#      ros2 launch scan_voxel_model scan_voxel_model.launch.py config_file:=avia.yaml \
#          dataset_name:=avia10hz rviz:=true
# =========================================================================

import os
from datetime import datetime

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler, Shutdown
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch_ros.actions import Node
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    # Package name - must match package.xml
    pkg_name = 'scan_voxel_model'
    share_dir = get_package_share_directory(pkg_name)

    # Get source directory (workspace/src/scan_voxel_model/config)
    # share_dir = .../install/scan_voxel_model/share/scan_voxel_model
    ws_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(share_dir))))
    src_config_dir = os.path.join(ws_dir, 'src', 'scan_voxel_model', 'config')

    # Declare launch arguments
    config_file_arg = DeclareLaunchArgument(
        'config_file',
        default_value='mid360.yaml',
        description='Lidar YAML config in scan_voxel_model/config/, one per lidar type'
    )

    dataset_name_arg = DeclareLaunchArgument(
        'dataset_name',
        default_value=datetime.now().strftime('dataset_%Y%m%d_%H%M%S'),
        description='Output sub-folder: <output_dir>/<dataset_name>/'
    )

    output_dir_arg = DeclareLaunchArgument(
        'output_dir',
        default_value=os.path.join(ws_dir, 'src', 'scan_voxel_model', 'models'),
        description='Root folder for the generated voxel models'
    )

    use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        description='Use /clock from ros2 bag play --clock'
    )

    rviz_arg = DeclareLaunchArgument(
        'rviz',
        default_value='false',
        description='Launch RViz2 and turn on the debug topics it displays'
    )

    sim_time = LaunchConfiguration('use_sim_time')
    rviz = LaunchConfiguration('rviz')

    # Config path - use source directory for YAML configs
    config_path = PathJoinSubstitution([
        src_config_dir, LaunchConfiguration('config_file')
    ])

    # RViz config - use source directory
    rviz_config_path = os.path.join(src_config_dir, 'scan_voxel_model.rviz')

    # === Layer 1 + Layer 2 in one process ===
    # No name= here, it would rename BOTH nodes of the process to one name
    scan_voxel_model_node = Node(
        package=pkg_name,
        executable='scan_voxel_model_node',
        output='screen',
        parameters=[
            # Same yaml for L1 and L2, Layer 2 defaults live in common.hpp
            config_path,
            {'use_sim_time': sim_time},
            {'dataset_name': LaunchConfiguration('dataset_name')},
            {'output_dir': LaunchConfiguration('output_dir')},
            # Debug topics follow the rviz arg, off unless RViz is launched,
            # this wins over the publish: block of the lidar yaml
            {'publish.path_en': rviz},
            {'publish.scan_publish_en': rviz},
            {'publish.effect_map_en': rviz},
            {'publish_local_map': rviz},
        ],
        # Ctrl+C: Layer 2 writes the model before exiting, give it time
        sigterm_timeout='60',
    )

    # === RViz2 Visualization (optional) ===
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config_path],
        output='screen',
        parameters=[{'use_sim_time': sim_time}],
        condition=IfCondition(rviz)
    )

    # The node exits after writing the model, take the whole launch down
    shutdown_on_exit = RegisterEventHandler(OnProcessExit(
        target_action=scan_voxel_model_node,
        on_exit=[Shutdown(reason='scan_voxel_model_node exited')],
    ))

    return LaunchDescription([
        # Arguments
        config_file_arg,
        dataset_name_arg,
        output_dir_arg,
        use_sim_time_arg,
        rviz_arg,

        # Nodes
        scan_voxel_model_node,
        rviz_node,
        shutdown_on_exit,
    ])
