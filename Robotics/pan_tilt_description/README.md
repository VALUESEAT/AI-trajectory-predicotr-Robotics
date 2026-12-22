# pan_tilt_description

The pan-tilt head model: a URDF/xacro file, ros2_control configured for Gazebo with velocity commands, and launch files. The head sits at the ENU origin. `pan_joint` is continuous about +z, with counter-clockwise positive. `tilt_joint` runs from -5° to +90°, with positive raising the pointer. At pan=0, tilt=0 the `pointer_link` +x axis (the line of sight) points East.

- RViz only, with sliders: `ros2 launch pan_tilt_description display.launch.py`
- Gazebo + controllers + RViz: `ros2 launch pan_tilt_description sim.launch.py` (add `gui:=false` for server-only, or `rviz:=false`)
- Topics: joint states on `/pan_tilt/joint_states`. Velocity commands go to `/velocity_controller/commands` as a `Float64MultiArray` with data `[pan, tilt]` in rad/s, limited to ±1 rad/s.
- Controllers: `joint_state_broadcaster` and `velocity_controller` (`JointGroupVelocityController`). They are defined in `config/pan_tilt_controllers.yaml`.
- Needs ROS 2 Jazzy, Gazebo Harmonic, `ros_gz_sim`/`ros_gz_bridge`, `gz_ros2_control`, `ros2_controllers`, `joint_state_publisher_gui`, `xacro`, and `rviz2`.
