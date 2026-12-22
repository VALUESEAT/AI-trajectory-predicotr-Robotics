"""AI and Kalman at the same time, on the same flight and the same noisy radar points (Jasim).

The Gazebo demo of ai_demo.launch.py with one predictor driving the head, plus the other predictor running alongside
on its own topic (so the head is not pulled two ways), plus the "Compare view (AI vs Kalman)" window that scores both
(each prediction against where the aircraft really was steer_lead_s later).

  ros2 launch predictors compare_demo.launch.py flight_file:=<path>/traj_turn_001.csv model_path:=<path>/ai_predictor.pt
  ... flight_file:=manual  fly the aircraft yourself with the "Aircraft control" panel
  ... drive:=kalman        the Kalman filter drives the head instead of the AI (the comparison is the same either way)
  ... gui:=false           no Gazebo window (lighter)      show_rviz:=false   no RViz (lighter)
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

SIM = {"use_sim_time": True}
PASS = ("flight_file", "model_path", "noise_sigma_m", "steer_lead_s", "kp", "feed_forward", "ff_tau_s",
        "gui", "chase", "show_rviz", "head_view", "crosshair")


def second_predictor(context):
    drive = LaunchConfiguration("drive").perform(context)
    if drive not in ("ai", "kalman"):
        raise RuntimeError(f"drive must be ai or kalman (got: {drive})")
    noise = float(LaunchConfiguration("noise_sigma_m").perform(context))
    lead = float(LaunchConfiguration("steer_lead_s").perform(context))
    if drive == "ai":      # the AI drives the head on /aircraft/predicted; the Kalman filter runs alongside
        other = Node(package="predictors", executable="kalman_predictor", name="kalman_alongside", output="screen",
                     parameters=[{"lead_s": lead, "noise_sigma_m": noise}, SIM],
                     remappings=[("/aircraft/predicted", "/aircraft/predicted_kalman"),
                                 ("/aircraft/predicted_path", "/aircraft/predicted_path_kalman")])
        topics = {"ai_topic": "/aircraft/predicted", "kalman_topic": "/aircraft/predicted_kalman", "drives": "AI"}
        paths = {"ai_path_topic": "/aircraft/predicted_path", "kalman_path_topic": "/aircraft/predicted_path_kalman"}
    else:                  # the Kalman filter drives the head; the AI runs alongside
        other = Node(package="predictors", executable="ai_predictor", name="ai_alongside", output="screen",
                     parameters=[{"model_path": LaunchConfiguration("model_path").perform(context),
                                  "steer_lead_s": lead}, SIM],
                     remappings=[("/aircraft/predicted", "/aircraft/predicted_ai"),
                                 ("/aircraft/predicted_path", "/aircraft/predicted_path_ai")])
        topics = {"ai_topic": "/aircraft/predicted_ai", "kalman_topic": "/aircraft/predicted", "drives": "Kalman"}
        paths = {"ai_path_topic": "/aircraft/predicted_path_ai", "kalman_path_topic": "/aircraft/predicted_path"}
    view = Node(package="predictors", executable="compare_view", output="screen",
                parameters=[SIM, topics, {"lead_s": lead}])
    trails = Node(package="predictors", executable="trails_view", output="screen",
                  parameters=[SIM, topics, paths, {"lead_s": lead}],
                  condition=IfCondition(LaunchConfiguration("trails")))
    return [other, view, trails]


def generate_launch_description():
    demo = PythonLaunchDescriptionSource(PathJoinSubstitution(
        [FindPackageShare("predictors"), "launch", "ai_demo.launch.py"]))
    args = {k: LaunchConfiguration(k) for k in PASS}
    return LaunchDescription([
        DeclareLaunchArgument("flight_file", description="flight CSV, or manual = fly it yourself (control panel)"),
        DeclareLaunchArgument("model_path", description="ai_predictor.pt (both modes need it)"),
        DeclareLaunchArgument("drive", default_value="ai", description="ai | kalman: which predictor drives the head"),
        DeclareLaunchArgument("noise_sigma_m", default_value="10.0"),
        DeclareLaunchArgument("trails", default_value="true", description="the Trails view window (no predictor / Kalman / AI side by side)"),
        DeclareLaunchArgument("steer_lead_s", default_value="0.1", description="lead of both predictors (s)"),
        DeclareLaunchArgument("kp", default_value="6.0", description="head gain (1/s)"),
        DeclareLaunchArgument("feed_forward", default_value="true"),
        DeclareLaunchArgument("ff_tau_s", default_value="0.3"),
        DeclareLaunchArgument("gui", default_value="true", description="Gazebo window"),
        DeclareLaunchArgument("chase", default_value="true", description="Gazebo camera behind the head"),
        DeclareLaunchArgument("show_rviz", default_value="true", description="RViz scene"),
        DeclareLaunchArgument("head_view", default_value="true", description="RViz labels and predicted path"),
        DeclareLaunchArgument("crosshair", default_value="true", description="Head view panel in RViz (crosshair)"),
        IncludeLaunchDescription(demo, launch_arguments={**args, "predictor": LaunchConfiguration("drive"),
                                                         "presentation": "false",
            # RViz also shows the path of the predictor that does not drive: Kalman orange / AI green
            "extra_path_topic": PythonExpression(["'/aircraft/predicted_path_kalman' if '", LaunchConfiguration("drive"),
                                                  "' == 'ai' else '/aircraft/predicted_path_ai'"]),
            "extra_path_kind": PythonExpression(["'Kalman' if '", LaunchConfiguration("drive"), "' == 'ai' else 'AI'"])}.items()),
        OpaqueFunction(function=second_predictor),
    ])
