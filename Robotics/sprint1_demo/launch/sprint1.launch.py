"""Sprint 1 demo: Gazebo world + pan-tilt head (Mahmoud) + aircraft replay (Marwa) + RViz.

  ros2 launch sprint1_demo sprint1.launch.py flight_file:=/path/to/traj_waypoint_01.csv
  ... track:=false   -> head stays still, drive it with:  ros2 run pan_tilt_teleop keyboard
  ... gui:=false     -> no Gazebo window (RViz only)
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    demo = FindPackageShare('sprint1_demo')
    world = PathJoinSubstitution([demo, 'worlds', 'sprint1_world.sdf'])
    rviz_cfg = PathJoinSubstitution([demo, 'rviz', 'sprint1.rviz'])

    robot = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare('pan_tilt_description'), 'launch', 'sim.launch.py'])),
        launch_arguments={'world': world, 'rviz': 'false',
                          'gui': LaunchConfiguration('gui')}.items())

    return LaunchDescription([
        DeclareLaunchArgument('flight_file', description='flight CSV (t,x,y,z,vx,vy,vz) to replay'),
        DeclareLaunchArgument('noise_sigma_m', default_value='10.0'),
        DeclareLaunchArgument('track', default_value='true',
                              description='true: demo tracker points the head at the aircraft'),
        DeclareLaunchArgument('gui', default_value='true', description='Gazebo window'),
        DeclareLaunchArgument('rviz', default_value='true'),

        robot,

        # services needed to move the aircraft model inside Gazebo
        Node(package='ros_gz_bridge', executable='parameter_bridge',
             arguments=['/world/sprint1/set_pose@ros_gz_interfaces/srv/SetEntityPose'],
             output='log'),

        # RViz uses frame "world"; the aircraft messages use frame "enu" (identical axes)
        Node(package='tf2_ros', executable='static_transform_publisher',
             arguments=['--frame-id', 'world', '--child-frame-id', 'enu'],
             parameters=[{'use_sim_time': True}], output='log'),

        Node(package='aircraft_sim', executable='replay_node',
             parameters=[{'flight_file': LaunchConfiguration('flight_file'),
                          'noise_sigma_m': LaunchConfiguration('noise_sigma_m')}],
             output='screen'),

        Node(package='sprint1_demo', executable='gz_aircraft_relay', output='screen'),

        Node(package='sprint1_demo', executable='demo_tracker', output='screen',
             condition=IfCondition(LaunchConfiguration('track'))),

        Node(package='rviz2', executable='rviz2', arguments=['-d', rviz_cfg],
             parameters=[{'use_sim_time': True}],
             condition=IfCondition(LaunchConfiguration('rviz')), output='log'),
    ])
