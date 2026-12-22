"""Gazebo Harmonic + ros2_control + RViz for the pan-tilt head.

    ros2 launch pan_tilt_description sim.launch.py              # GUI + RViz
    ros2 launch pan_tilt_description sim.launch.py gui:=false   # server only (lighter)
    ros2 launch pan_tilt_description sim.launch.py rviz:=false

Starts: gz sim (empty world), /clock bridge, robot_state_publisher (sim time),
robot spawn, joint_state_broadcaster + velocity_controller, RViz.
Joint states: /pan_tilt/joint_states. Commands: /velocity_controller/commands.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

JOINT_STATES = '/pan_tilt/joint_states'


def _truthy(text):
    return text.strip().lower() in ('1', 'true', 'yes', 'on')


def _gazebo(context):
    gui = _truthy(LaunchConfiguration('gui').perform(context))
    world = LaunchConfiguration('world').perform(context)
    extra = LaunchConfiguration('gz_extra_args').perform(context)
    # -r: run immediately; -s: server only (no GUI window)
    gz_args = ' '.join(a for a in ['-r', '' if gui else '-s', '-v 2', extra, world] if a)
    return [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare('ros_gz_sim'), 'launch', 'gz_sim.launch.py'])),
        launch_arguments={'gz_args': gz_args, 'on_exit_shutdown': 'true'}.items())]


def generate_launch_description():
    pkg = FindPackageShare('pan_tilt_description')
    xacro_file = PathJoinSubstitution([pkg, 'urdf', 'pan_tilt.urdf.xacro'])
    rviz_cfg = PathJoinSubstitution([pkg, 'rviz', 'pan_tilt.rviz'])
    robot_description = ParameterValue(Command(['xacro ', xacro_file]), value_type=str)

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true',
                              description='Gazebo GUI; false = server only'),
        DeclareLaunchArgument('rviz', default_value='true', description='Start RViz'),
        DeclareLaunchArgument('world', default_value='empty.sdf',
                              description='Gazebo world file'),
        DeclareLaunchArgument('gz_extra_args', default_value='',
                              description='Extra gz sim args, e.g. "--render-engine ogre"'),

        OpaqueFunction(function=_gazebo),

        Node(
            package='ros_gz_bridge', executable='parameter_bridge',
            arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'],
            output='screen'),

        Node(
            package='robot_state_publisher', executable='robot_state_publisher',
            parameters=[{'robot_description': robot_description, 'use_sim_time': True}],
            remappings=[('joint_states', JOINT_STATES)],
            output='screen'),

        Node(
            package='ros_gz_sim', executable='create',
            arguments=['-topic', 'robot_description', '-name', 'pan_tilt'],
            output='screen'),

        # Waits for gz_ros2_control's controller_manager, then activates both.
        Node(
            package='controller_manager', executable='spawner',
            arguments=['joint_state_broadcaster', 'velocity_controller',
                       '--controller-manager', '/controller_manager',
                       '--controller-manager-timeout', '120'],
            parameters=[{'use_sim_time': True}],
            output='screen'),

        Node(
            package='rviz2', executable='rviz2', arguments=['-d', rviz_cfg],
            parameters=[{'use_sim_time': True}],
            condition=IfCondition(LaunchConfiguration('rviz')),
            output='log'),
    ])
