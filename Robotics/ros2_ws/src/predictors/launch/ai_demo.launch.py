"""Gazebo + RViz demo with a predictor in the loop (Jasim).

Same Gazebo world, head (Mahmoud) and aircraft replay (Marwa) as the Sprint 1 demo, but the head follows
/aircraft/predicted from the AI (or the Kalman filter, or the raw measurement) instead of the true position.

  Gazebo:   third-person camera behind the head, head at the bottom, aircraft at the top (chase:=true).
            The aircraft model glides at 30 Hz (smooth_aircraft_relay) instead of jumping at 10 Hz.
  RViz:     3D scene: head, red aircraft and its trail, yellow line of sight, green predicted path, one-word labels
            and the live NOW / AHEAD numbers (scene_labels).
  Terminal: NOW and AHEAD errors once a second (also written to ~/demo_numbers.csv for the live plot).

  ros2 launch predictors ai_demo.launch.py flight_file:=<path>/traj_turn_001.csv model_path:=<path>/ai_predictor.pt
  ... flight_file:=manual   fly the aircraft yourself: "Aircraft control" panel (speed, turn, climb) instead of a file;
                            closing the panel ends the demo
  ... predictor:=kalman     Marwa's Kalman filter instead of the AI (no model file needed)
  ... predictor:=none       no predictor: the head aims at the raw noisy measurement (the baseline)
  ... presentation:=true    the presentation window (flight + head trace + predicted-against-real graphs)
  ... head_view:=false      no RViz labels / predicted path (kept under its old name; the first-person head view
                            window is gone, the Gazebo and RViz views are third person)
  Head: kp, feed_forward, ff_tau_s; steer_lead_s = how far ahead /aircraft/predicted is (0.1 s, chosen with
  Robotics/scripts/head_sim.py; the head then aims at where the aircraft is now).
  (needs the Sprint 1 demo built in ~/sprint1_ws; see Robotics/sprint1_demo/run_demo.sh)
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

# Everything runs on Gazebo's clock: with the windows open Gazebo can run slower than real time, and the
# aircraft must slow down with it, or the head would look slower than it really is.
SIM = {"use_sim_time": True}
NAMES = {"ai": "AI", "kalman": "Kalman", "none": "no predictor"}
STEER_LEAD_S = "0.1"    # default steering lead (Robotics/scripts/head_sim.py)


def nodes(context):
    get = lambda k: LaunchConfiguration(k).perform(context)
    pred = get("predictor")
    if pred not in NAMES:
        raise RuntimeError(f"predictor must be ai, kalman or none (got: {pred})")
    name = NAMES[pred]
    lead = 0.0 if pred == "none" else float(get("steer_lead_s"))   # the raw measurement is not ahead
    noise = float(get("noise_sigma_m"))
    out = []
    if get("flight_file") == "manual":
        panel = Node(package="predictors", executable="aircraft_control", output="screen",
                     parameters=[{"noise_sigma_m": noise}, SIM])
        out += [panel, RegisterEventHandler(OnProcessExit(target_action=panel, on_exit=[EmitEvent(event=Shutdown(
            reason="aircraft control panel closed"))]))]
    else:
        out.append(Node(package="aircraft_sim", executable="replay_node", output="screen",
                        parameters=[{"flight_file": get("flight_file"), "noise_sigma_m": noise}, SIM]))
    if pred == "ai":
        out.append(Node(package="predictors", executable="ai_predictor", output="screen",
                        parameters=[{"model_path": get("model_path"), "steer_lead_s": lead}, SIM]))
    elif pred == "kalman":
        out.append(Node(package="predictors", executable="kalman_predictor", output="screen",
                        parameters=[{"lead_s": lead, "noise_sigma_m": noise}, SIM]))
    else:
        out.append(Node(package="pan_tilt_bringup", executable="stub_predictor", output="screen", parameters=[SIM]))
    out += [
        Node(package="predictors", executable="predictive_tracker", output="screen",
             parameters=[{"lead_s": lead, "kp": float(get("kp")), "feed_forward": get("feed_forward").lower() == "true",
                          "ff_tau_s": float(get("ff_tau_s"))}, SIM]),
        Node(package="predictors", executable="demo_readout", output="screen",
             parameters=[{"predictor_name": name, "lead_s": lead}, SIM]),
    ]
    if get("head_view").lower() == "true":
        out.append(Node(package="predictors", executable="scene_labels", output="log",
                        parameters=[{"predictor_name": name, "lead_s": lead, "extra_path_topic": get("extra_path_topic"),
                                     "extra_path_kind": get("extra_path_kind")}, SIM]))
    if get("crosshair").lower() == "true":       # "Head view" panel inside RViz only (no window of its own; Gazebo stays third person)
        out.append(Node(package="predictors", executable="scope_view", output="log",
                        parameters=[{"predictor_name": name, "lead_s": lead, "window": False}, SIM]))
    if get("presentation").lower() == "true":
        out.append(Node(package="predictors", executable="presentation_view", output="log",
                        parameters=[{"predictor_name": name, "lead_s": lead}, SIM]))
    return out


def generate_launch_description():
    world = PathJoinSubstitution([FindPackageShare("sprint1_demo"), "worlds", "sprint1_world.sdf"])
    rviz_cfg = PathJoinSubstitution([FindPackageShare("predictors"), "rviz", "ai_demo.rviz"])
    robot = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare("pan_tilt_description"), "launch", "sim.launch.py"])),
        launch_arguments={"world": world, "rviz": "false", "gui": LaunchConfiguration("gui")}.items())
    return LaunchDescription([
        DeclareLaunchArgument("flight_file", description="flight CSV, or manual = fly it yourself (control panel)"),
        DeclareLaunchArgument("model_path", default_value="", description="ai_predictor.pt (only for predictor:=ai)"),
        DeclareLaunchArgument("predictor", default_value="ai", description="ai | kalman | none"),
        DeclareLaunchArgument("noise_sigma_m", default_value="10.0"),
        DeclareLaunchArgument("steer_lead_s", default_value=STEER_LEAD_S,
                              description="how far ahead /aircraft/predicted is (s); the head aims at now"),
        DeclareLaunchArgument("crosshair", default_value="true",
                              description="Head view panel in RViz: crosshair = where the head points"),
        DeclareLaunchArgument("kp", default_value="6.0", description="head gain (1/s)"),
        DeclareLaunchArgument("feed_forward", default_value="true", description="head feed-forward of the aim point's rate"),
        DeclareLaunchArgument("ff_tau_s", default_value="0.3", description="feed-forward filter time constant (s)"),
        DeclareLaunchArgument("gui", default_value="true", description="Gazebo window"),
        DeclareLaunchArgument("chase", default_value="true", description="Gazebo camera behind the head (needs gui)"),
        DeclareLaunchArgument("show_rviz", default_value="true", description="RViz 3D scene"),
        DeclareLaunchArgument("head_view", default_value="true",
                              description="RViz labels and predicted path (old name kept for the scripts)"),
        DeclareLaunchArgument("extra_path_topic", default_value="",
                              description="a second predicted path to draw in RViz (the predictor that does not drive); used by compare_demo"),
        DeclareLaunchArgument("extra_path_kind", default_value="Kalman", description="Kalman (orange) or AI (green)"),
        DeclareLaunchArgument("presentation", default_value="false",
                              description="the presentation window: flight, head trace, live predicted-against-real graphs"),
        robot,
        Node(package="ros_gz_bridge", executable="parameter_bridge",
             arguments=["/world/sprint1/set_pose@ros_gz_interfaces/srv/SetEntityPose"], output="log"),
        Node(package="tf2_ros", executable="static_transform_publisher",
             arguments=["--frame-id", "world", "--child-frame-id", "enu"], output="log"),
        Node(package="predictors", executable="smooth_aircraft_relay", output="log", parameters=[SIM]),
        OpaqueFunction(function=nodes),
        Node(package="predictors", executable="chase_camera", output="log",
             condition=IfCondition(LaunchConfiguration("chase"))),
        Node(package="rviz2", executable="rviz2", arguments=["-d", rviz_cfg],
             parameters=[SIM], output="log",
             condition=IfCondition(LaunchConfiguration("show_rviz"))),
    ])
