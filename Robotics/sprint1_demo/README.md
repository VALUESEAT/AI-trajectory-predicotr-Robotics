# Robotics/sprint1_demo demo (AIE401)

One command starts the whole Sprint 1 goal: **the robot model and the flight paths running in simulation.**

| Piece | Who | What you see |
|---|---|---|
| Pan-tilt robot (URDF, ros2_control, Gazebo) | Mahmoud | the head on a pad at the centre of the world, both joints moving |
| Flight paths (`Robotics/flights/trajectories/*.csv`) | Rafay | 10 demo flights: waypoint, straight, turn, climb, random |
| Aircraft replay node | Marwa | the aircraft flying the CSV, trail and measured (noisy) position |
| World, launch file, demo tracker, camera, keyboard | Abdullah | everything wired together |

The world: green terrain, a pad under the head, compass poles at 5 and 10 km (North red, East green, South blue, West yellow) and white range rings at 5, 10, 15 and 20 km. The aircraft is drawn about 20x life size, otherwise it would be a dot at 10 km.

## Run it (Ubuntu 24.04 + ROS 2 Jazzy + Gazebo Harmonic)

Not installed yet? `bash Robotics/scripts/install_ros_jazzy.sh` (needs sudo, about 15 minutes).

From the repo root:

```bash
bash "Robotics/sprint1_demo/run_demo.sh"
```

The first run builds the four packages (a few seconds), then opens **Gazebo** and **RViz**. The head turns by itself to follow the aircraft, and the yellow line in RViz is where it points (error about 0.5 degrees).

| Want to | Command |
|---|---|
| Another flight | `bash "Robotics/sprint1_demo/run_demo.sh" turn_01` (also `waypoint_02`, `straight_01`, `climb_01`, `random_01`, ...) |
| Drive the head yourself | `TRACK=false bash "Robotics/sprint1_demo/run_demo.sh"`, then in a second terminal `bash "Robotics/sprint1_demo/run_keyboard.sh"` |
| No Gazebo window | `GUI=false bash "Robotics/sprint1_demo/run_demo.sh"` |
| Gazebo camera on the aircraft | `bash "Robotics/sprint1_demo/camera.sh" aircraft` |
| Gazebo camera back on the head | `bash "Robotics/sprint1_demo/camera.sh" head` |
| High view of the whole scene | `bash "Robotics/sprint1_demo/camera.sh" sky` |

Keyboard: **A/D** pan left/right, **W/S** tilt up/down (hold the key), **space** stop, **+/-** speed, **Q** quit.
Stop everything with Ctrl+C in the terminal that runs `run_demo.sh`.

## What to say about it

1. **Two robots:** the pan-tilt head (Mahmoud) and the aircraft (Marwa), in one world.
2. **Aircraft moves in different directions:** pick several flights; the paths come from Rafay's seeded generator.
3. **Head follows:** the demo tracker is a simple proportional controller made for this demo. The real tracking controller, Kalman filter and AI predictor are Sprint 2.

## How it is wired

```
Robotics/flights/trajectories/*.csv --> aircraft_sim replay_node --> /aircraft/true, /aircraft/measured, markers
                                                              |-> gz_aircraft_relay -> moves the model in Gazebo
                                                              '-> demo_tracker -> /velocity_controller/commands -> pan_tilt head
```

`launch/sprint1.launch.py` starts all of it. `worlds/sprint1_world.sdf` is the world. `sprint1_demo/geometry.py` has the maths, tested with `python -m pytest "Robotics/sprint1_demo/test"`.

## Known limits (honest list)
- The tracker is a demo helper, not the Sprint 2 controller. Mahmoud's robot takes velocity commands, but the team contract says position commands on `/pan_tilt/joint_cmd`; the Sprint 2 controller node will convert between them.
- Needs a GPU-capable display (WSLg on Windows 11 works). If Gazebo is slow, use `GUI=false` and show RViz only.
