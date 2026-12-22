"""Start the whole chain. By default every piece is a stand-in, so this runs without Gazebo.

  ros2 launch pan_tilt_bringup system.launch.py flight_file:=/path/traj_turn_00.csv method:=pid_only

Real pieces replace stand-ins one at a time: set e.g. use_stub_robot:=false and launch the real
robot (Gazebo + ros2_control) yourself, or include its launch file here. Topics never change
(see Robotics/ros2_ws/TOPICS.md).
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    args = [
        DeclareLaunchArgument("flight_file", default_value="", description="flight CSV; empty = built-in demo"),
        DeclareLaunchArgument("flight", default_value="demo", description="name used in the log file"),
        DeclareLaunchArgument("method", default_value="pid_only", description="pid_only | kalman | ai"),
        DeclareLaunchArgument("noise_sigma_m", default_value="10.0"),
        DeclareLaunchArgument("out_dir", default_value="~/pointing_logs"),
        DeclareLaunchArgument("use_stub_replay", default_value="true"),
        DeclareLaunchArgument("use_stub_predictor", default_value="true"),
        DeclareLaunchArgument("use_stub_controller", default_value="true"),
        DeclareLaunchArgument("use_stub_robot", default_value="true"),
        DeclareLaunchArgument("lag_tau", default_value="0.15", description="stand-in head lag (s); lag test"),
    ]
    stubs = [
        Node(package="pan_tilt_bringup", executable="stub_replay", condition=IfCondition(LaunchConfiguration("use_stub_replay")),
             parameters=[{"flight_file": LaunchConfiguration("flight_file"),
                          "noise_sigma_m": LaunchConfiguration("noise_sigma_m")}]),
        Node(package="pan_tilt_bringup", executable="stub_predictor", condition=IfCondition(LaunchConfiguration("use_stub_predictor"))),
        Node(package="pan_tilt_bringup", executable="stub_controller", condition=IfCondition(LaunchConfiguration("use_stub_controller"))),
        Node(package="pan_tilt_bringup", executable="stub_robot", condition=IfCondition(LaunchConfiguration("use_stub_robot")),
             parameters=[{"lag_tau": LaunchConfiguration("lag_tau")}]),
    ]
    logger = Node(package="pan_tilt_bringup", executable="pointing_logger",
                  parameters=[{"method": LaunchConfiguration("method"), "flight": LaunchConfiguration("flight"),
                               "out_dir": LaunchConfiguration("out_dir")}])
    return LaunchDescription(args + stubs + [logger])
