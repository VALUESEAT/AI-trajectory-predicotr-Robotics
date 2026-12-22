"""Check (a): URDF in RViz alone, moved by joint_state_publisher_gui sliders.

    ros2 launch pan_tilt_description display.launch.py
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

JOINT_STATES = '/pan_tilt/joint_states'


def generate_launch_description():
    pkg = FindPackageShare('pan_tilt_description')
    xacro_file = PathJoinSubstitution([pkg, 'urdf', 'pan_tilt.urdf.xacro'])
    rviz_cfg = PathJoinSubstitution([pkg, 'rviz', 'pan_tilt.rviz'])
    robot_description = ParameterValue(Command(['xacro ', xacro_file]), value_type=str)

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true',
                              description='Show joint_state_publisher_gui sliders'),
        Node(
            package='robot_state_publisher', executable='robot_state_publisher',
            parameters=[{'robot_description': robot_description}],
            remappings=[('joint_states', JOINT_STATES)],
            output='screen'),
        Node(
            package='joint_state_publisher_gui', executable='joint_state_publisher_gui',
            remappings=[('joint_states', JOINT_STATES)],
            condition=IfCondition(LaunchConfiguration('gui'))),
        Node(
            package='rviz2', executable='rviz2', arguments=['-d', rviz_cfg],
            output='log'),
    ])
