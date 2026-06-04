"""
ROS2 launch file for SemanticNav.

Usage:
    ros2 launch semanticnav semanticnav.launch.py \
        map_path:=data/maps/house.json \
        llm_config:=configs/llm.yaml
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    map_path_arg = DeclareLaunchArgument(
        "map_path",
        default_value="data/maps/house.json",
        description="Path to topological map JSON",
    )
    llm_config_arg = DeclareLaunchArgument(
        "llm_config",
        default_value="configs/llm.yaml",
        description="Path to LLM configuration YAML",
    )
    nav_config_arg = DeclareLaunchArgument(
        "nav_config",
        default_value="configs/navigation.yaml",
        description="Path to navigation configuration YAML",
    )
    cmd_vel_topic_arg = DeclareLaunchArgument(
        "cmd_vel_topic",
        default_value="/cmd_vel",
        description="Velocity command topic",
    )
    rgb_topic_arg = DeclareLaunchArgument(
        "rgb_topic",
        default_value="/camera/rgb/image_raw",
        description="RGB camera topic",
    )
    depth_topic_arg = DeclareLaunchArgument(
        "depth_topic",
        default_value="/camera/depth/image_raw",
        description="Depth camera topic",
    )

    semanticnav_node = Node(
        package="semanticnav",
        executable="semanticnav_node",
        name="semanticnav_node",
        output="screen",
        parameters=[
            {
                "map_path": LaunchConfiguration("map_path"),
                "llm_config": LaunchConfiguration("llm_config"),
                "nav_config": LaunchConfiguration("nav_config"),
                "cmd_vel_topic": LaunchConfiguration("cmd_vel_topic"),
                "rgb_topic": LaunchConfiguration("rgb_topic"),
                "depth_topic": LaunchConfiguration("depth_topic"),
                "linear_velocity": 0.3,
                "angular_velocity": 0.5,
            }
        ],
    )

    return LaunchDescription([
        map_path_arg,
        llm_config_arg,
        nav_config_arg,
        cmd_vel_topic_arg,
        rgb_topic_arg,
        depth_topic_arg,
        semanticnav_node,
    ])
