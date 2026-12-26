# =========================================================================
#   coverage_viz.launch.py, RViz view of one plan of pipeline G
#
#   - Runs coverage_viz_node on config/<model>.yaml for one seed, the same
#     file and seed give the same plan as the benchmark
#   - Flies the enhanced plan, without stops, when enhance is true
#   - Starts RViz with rviz/coverage.rviz when rviz is true
#   - Display only, timing runs use coverage_bench without RViz
#
#   Usage:
#      ros2 launch coverage_path_planning coverage_viz.launch.py model:=christ
#      ros2 launch coverage_path_planning coverage_viz.launch.py model:=christ enhance:=true
# =========================================================================

import os

from launch_ros.actions import Node
from launch import LaunchDescription
from launch.conditions import IfCondition
from launch.actions import DeclareLaunchArgument
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution


def generate_launch_description():

    share = get_package_share_directory('coverage_path_planning')

    # === Arguments ===
    model_arg = DeclareLaunchArgument(
        'model', default_value='christ',
        description='christ, mbs, pipe, mesh1, mesh2 or mesh3')
    seed_arg = DeclareLaunchArgument(
        'seed', default_value='1', description='seed of the candidate sampling')
    cover_arg = DeclareLaunchArgument(
        'set_cover', default_value='greedy', description='greedy or ilp')
    tour_arg = DeclareLaunchArgument(
        'tour', default_value='lkh', description='lkh or nn_2opt')
    enhance_arg = DeclareLaunchArgument(
        'enhance', default_value='false',
        description='joint search of viewpoints and tour, then a flight without stops')
    rate_arg = DeclareLaunchArgument(
        'rate', default_value='1.0', description='playback rate of the flight, 1 is real time')
    rviz_arg = DeclareLaunchArgument(
        'rviz', default_value='true', description='start RViz')

    # === Main Nodes ===
    config = PathJoinSubstitution([share, 'config', [LaunchConfiguration('model'), '.yaml']])
    viz_node = Node(
        package='coverage_path_planning',
        executable='coverage_viz_node',
        name='coverage_viz_node',
        output='screen',
        parameters=[{
            'config': config,
            'seed': LaunchConfiguration('seed'),
            'set_cover': LaunchConfiguration('set_cover'),
            'tour': LaunchConfiguration('tour'),
            'enhance': ParameterValue(LaunchConfiguration('enhance'), value_type=bool),
            'rate': ParameterValue(LaunchConfiguration('rate'), value_type=float),
        }])
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', os.path.join(share, 'rviz', 'coverage.rviz')],
        condition=IfCondition(LaunchConfiguration('rviz')))

    return LaunchDescription([
        # Arguments
        model_arg,
        seed_arg,
        cover_arg,
        tour_arg,
        enhance_arg,
        rate_arg,
        rviz_arg,

        # Nodes
        viz_node,
        rviz_node,
    ])
