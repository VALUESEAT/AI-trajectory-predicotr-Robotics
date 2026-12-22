# Topic contract (do not change without telling Abdullah)

Frame: ENU metres, origin = pan-tilt head. Everyone's node uses exactly these names and types.

| Topic | Type | Published by | Content |
|---|---|---|---|
| `/aircraft/true` | `geometry_msgs/PointStamped` | replay node (Marwa) | true position, frame `enu`, metres |
| `/aircraft/measured` | `geometry_msgs/PointStamped` | replay node (Marwa) | true + Gaussian noise (default sigma 10 m) |
| `/aircraft/predicted` | `geometry_msgs/PointStamped` | predictor: Kalman (Marwa) or AI (Jasim) | where the aircraft will be `lead_s` seconds from now |
| `/pan_tilt/joint_cmd` | `std_msgs/Float64MultiArray` | controller (Mahmoud) | `data = [pan_rad, tilt_rad]` |
| `/pan_tilt/joint_states` | `sensor_msgs/JointState` | the robot (Gazebo / ros2_control) | names `pan_joint`, `tilt_joint`, positions in radians |

## Joint conventions (the robot must follow these)
- `pan_joint`: radians, **counter-clockwise about +Z, measured from East** (normal maths angle). Pointing at `(x, y)` = `atan2(y, x)`.
- `tilt_joint`: radians, **elevation above the horizon, up is positive**. Pointing at `(x, y, z)` = `atan2(z, hypot(x, y))`.
- Robot base at the origin; `base_link` x = East, y = North, z = Up.
- The logger turns these into azimuth (clockwise from North, `90 - pan`) and elevation for the metrics.

## Pieces and where they live (`ros2_ws/src/`)
| Package | Owner | Delivers |
|---|---|---|
| `pan_tilt_bringup` | Abdullah | launch file, pointing logger, stand-ins (done) |
| `pan_tilt_description` | Mahmoud | URDF/xacro, Gazebo world, ros2_control config, RViz config |
| `pan_tilt_control` | Mahmoud | controller node: `/aircraft/predicted` -> `/pan_tilt/joint_cmd` |
| `aircraft_sim` | Marwa | replay node: flight CSV -> `/aircraft/true`, `/aircraft/measured` (+ Gazebo model/marker) |
| `predictors` | Marwa (Kalman), Jasim (AI) | nodes publishing `/aircraft/predicted` |

## Swapping a stand-in for the real thing
The launch file starts one stand-in per piece. Build your package, then run the launch with the matching switch off and your node started instead:
`ros2 launch pan_tilt_bringup system.launch.py use_stub_controller:=false` (then `ros2 run pan_tilt_control controller`).
Switches: `use_stub_replay`, `use_stub_predictor`, `use_stub_controller`, `use_stub_robot`. Set `method:=pid_only|kalman|ai` so the log file is named right.

## Output for the metrics script
`~/pointing_logs/<method>_<flight>.csv`, columns `t,az_true,el_true,az_pointing,el_pointing` (degrees), one row per joint-state message (~50 per second).
