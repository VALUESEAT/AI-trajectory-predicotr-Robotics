# predictors: AI trajectory predictor (Jasim), Kalman predictor (Marwa)

AIE401 Introduction to Robotics, simulated pan-tilt tracker. Sprint 2: tracking controller and AI prediction.

## Why an AI predictor
The tracker only knows where the aircraft **was**. Every position it gets is already late:
- the radar sends a new position only every 0.1 s, and each one is off by about 10 m (noise);
- turning those signals into a position takes processing time;
- the head's motors need time to turn (we tested 0.3 s and 0.5 s of lag).

(The radio signal's own travel time is tiny: about 0.07 ms for 10 km and back.)

So if the head aims at the last measured position, it ends up pointing where the aircraft was, not where it
is. The AI learns how aircraft fly from simulated flight paths. From the last 2 s of measurements, it
predicts where the aircraft will be 0.3 s from now, and the head aims there. It also smooths out the noise.

## Topics
Every predictor node subscribes to `/aircraft/measured` (noisy position, 10 Hz) and publishes
`/aircraft/predicted`: where the aircraft will be `lead_s` seconds later (0.3 s).

## How the AI works
- **Input:** the last 20 noisy measurements (2 s at 10 Hz), as positions relative to the newest one
  (scaled by 100 m) plus the newest absolute position (scaled by 10 km).
- **Network:** a 2-layer GRU (recurrent network, 64 units per layer) and one linear output layer.
- **Output:** the displacement from the newest measurement to the position 0.3 s later.
- **Training:** 450 simulated flights for training, 50 for validation, 100 held-out test flights (from
  `Robotics/flights/make_flights.py`). 10 m measurement noise is added during training. MSE loss, Adam
  (lr 1e-3, batch 512), early stopping on the validation position error. Trained on a Colab T4.

## Results (full tables in [RESULTS.md](RESULTS.md), raw outputs in [test_outputs/](test_outputs/))
| Test | No predictor | AI |
|---|---|---|
| Offline, 0.3 s ahead, 100 test flights (pointing error) | 0.209° | **0.038°** |
| Live system, head with 0.3 s lag (3 flights, RMS) | 0.114–0.135° | **0.026–0.035°** |
| Live system, head with 0.5 s lag (3 flights, RMS) | 0.194–0.220° | **0.077–0.091°** |
| One-command check (turn flight, 0.3 s lag) | 0.138° | **0.041°** (PASS) |
| Gazebo demo (turn flight, 137 s, after lock-on, RMS) | | NOW 0.110°, AHEAD 0.054° |

## Files
| File | What it is |
|---|---|
| `predictors/ai_model.py` | GRU model, input features, load and save. No ROS, tested alone. |
| `predictors/ai_predictor_node.py` | ROS 2 node `ai_predictor`. Passes measurements through until 20 have arrived. |
| `training/train_ai_predictor.py` | Training and test script (`--lead-s`, `--sigma-range`, ...). |
| `training/ai_predictor_colab.ipynb` | The same training on Google Colab. |
| `predictors/demo_pointing.py` | Demo nodes: `predictive_tracker` (head follows the prediction) and `demo_readout` (NOW / AHEAD numbers). |
| `predictors/head_control.py` | The head's steering (gain + feed-forward), no ROS; shared by `predictive_tracker` and `Robotics/scripts/head_sim.py`. |
| `predictors/scene_labels.py` | `scene_labels`: the one-word RViz labels, live NOW / AHEAD numbers and the green predicted path. |
| `predictors/smooth_aircraft_relay.py` | `smooth_aircraft_relay`: moves the Gazebo aircraft at 30 Hz (glides instead of 10 Hz jumps). |
| `predictors/trails_view.py` | `trails_view`: the "Trails view" window of `run_compare.sh`: no predictor, Kalman and AI side by side (own points, forecast made 1 s ago against what happened, forecast now, error numbers). Drawing code has no ROS and is tested. The Kalman node now also publishes a forecast path (`path_horizon_s`, default 1 s); RViz draws the predictor that does not drive as a second path (Kalman orange, AI green). |
| `predictors/presentation_view.py` | `presentation_view`: the presentation window (flight and head trace on the left, predicted against real path and error graphs on the right). Drawing code has no ROS and is tested. |
| `predictors/chase_camera.py` | `chase_camera`: keeps Gazebo's camera behind the head (head at the bottom, aircraft at the top), smoothly. |
| `predictors/live_plot.py` | `live_plot`: optional live graph of NOW and AHEAD. |
| `launch/ai_demo.launch.py` | Gazebo + RViz demo with the AI in the loop. |
| `rviz/ai_demo.rviz` | RViz layout: the whole scene. |
| `test/` | Unit tests (no ROS needed). |
| `docs/screenshots/` | Screenshots of the demo (Gazebo, RViz, live error graph; 4-5 are stills of the removed first-person head view, kept for the old slides). |
| `test_outputs/` | Saved test outputs: unit tests, offline test, live system tests, Gazebo run. |
| `RESULTS.md` | All results. |

Scripts in `Robotics/scripts/`: `run_ai_demo.sh` (the demo), `check_ai_predictor.sh` (pass/fail check),
`run_matrix.sh` (30 runs: 5 flight types × 3 noise levels × with and without AI), `run_lag_test.sh`
(head lag 0.3 s and 0.5 s), `check_log.py` (scores a pointing log).

## Setup (Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic)
```bash
pip install torch numpy scipy matplotlib        # CPU torch is enough to run the model
python3 Robotics/flights/make_flights.py --batch           # simulated flights into Robotics/flights/trajectories
bash "Robotics/sprint1_demo/run_demo.sh"             # once: builds the Sprint 1 world and head into ~/sprint1_ws,
                                                 # then starts the Sprint 1 demo (close it with Ctrl+C)
cd Robotics/ros2_ws && colcon build && cd ../..
```
The trained model `ai_predictor.pt` is not in git (binary). Train it (below) or get it from the team
Drive, and put it at `~/ai_predictor.pt` (or pass `MODEL=/path/ai_predictor.pt`).

## Run the demo
The same demo runs with any of the three predictors (Sprint 3 comparison), with the same windows:
```bash
bash Robotics/scripts/run_baseline_demo.sh turn_001     # no predictor: the head aims at the raw measurement
bash Robotics/scripts/run_kalman_demo.sh   turn_001     # Marwa's Kalman filter (no model file needed)
bash Robotics/scripts/run_ai_demo.sh       turn_001     # the AI (below)
```
(`run_ai_demo.sh` with `PREDICTOR=kalman|none|ai`, or `ros2 launch predictors ai_demo.launch.py predictor:=kalman ...`.)
The readout and RViz labels show the predictor's name.

```bash
bash Robotics/scripts/run_ai_demo.sh turn_001          # or straight_001, climb_001, waypoint_001, random_001
ros2 run predictors live_plot                           # optional, in a second terminal: live NOW / AHEAD graph
```
The demo is heavy (Gazebo + RViz). On a slow PC, run fewer windows at once:
`gui:=false` (no Gazebo window), `show_rviz:=false`, `head_view:=false` (no RViz labels or predicted path),
`chase:=false`, for example `bash Robotics/scripts/run_ai_demo.sh turn_001 gui:=false`.

**Fly it yourself:** `bash Robotics/scripts/run_ai_demo.sh manual` (or `run_compare.sh manual`) opens the
"Aircraft control" panel instead of a flight file: speed, turn and climb sliders. Closing the panel ends the demo.

**The head:** speed = feed-forward (how fast the predicted aim point moves) + kp x error, at most 1.0 rad/s.
The predictors publish `/aircraft/predicted` 0.1 s ahead (`steer_lead_s`) and the head aims at where the
aircraft is now. Launch options `kp:=6.0 feed_forward:=true ff_tau_s:=0.3 steer_lead_s:=0.1`. The values come from
`python3 Robotics/scripts/head_sim.py` (offline, no ROS; result in `test_outputs/head_sim.txt`): over 80 flights
the NOW error is 0.09 deg RMS against 0.33 deg for the old head (kp 2, no feed-forward, 0.3 s lead).

**Gazebo:** third-person view from behind the head. The head (blue mast, red rod) points its rod at the
aircraft at the top of the picture.

![Gazebo, third-person view](docs/screenshots/1_gazebo_third_person.png)

**RViz:** the 3D scene (km scale) with labels: AIRCRAFT (red), AI-PREDICTION (bright green: the predicted
future path when the AI publishes `/aircraft/predicted_path`; dim green: the last 30 s of predictions),
LINE-OF-SIGHT (yellow, from the head), PAN-TILT-HEAD, and the live NOW / AHEAD numbers.

![RViz scene](docs/screenshots/2_rviz_scene.png)

**Live error graph** (`live_plot`): NOW (red) and AHEAD (green) over the whole run. After the head locks
on (~5 s) NOW stays around 0.1° and AHEAD around 0.05°.

![Live error graph](docs/screenshots/3_live_error_graph.png)

NOW = angle between where the head points and the aircraft now. AHEAD = angle between the prediction the
AI made 1 s ago for now (from its predicted path; 0.1 s for a predictor without a path) and where the aircraft
really is now. The first ~5 s are the head turning onto the aircraft.
Everything runs on Gazebo's clock: on a slow PC Gazebo runs slower than real time and the aircraft slows
down with it, so the numbers stay right (the demo just plays in slow motion). Ctrl+C stops everything.

## Check that it works
```bash
python3 -m pytest Robotics/ros2_ws/src/predictors/test -q     # unit tests, no ROS needed
bash Robotics/scripts/check_ai_predictor.sh                    # live runs with and without the AI, prints PASS/FAIL
```

## Train
```bash
python3 Robotics/ros2_ws/src/predictors/training/train_ai_predictor.py \
    --train Robotics/flights/trajectories/train --test Robotics/flights/trajectories/test --out ai_predictor.pt
```
About 10 s per epoch on a GPU. The ROS node refuses to start if `lead_s` differs from the lead the model
was trained for (0.3 s).

## Kalman predictor (Marwa)
The baseline the AI is compared with: a constant-velocity Kalman filter on x, y, z. It estimates the aircraft's
position and velocity from the noisy measurements and publishes the position `lead_s` seconds ahead.
- `predictors/aircraft_kalman.py`: the filter, plain Python with no ROS.
- `predictors/kalman_predictor_node.py`: the ROS 2 node, `/aircraft/measured` -> `/aircraft/predicted`.
- `training/evaluate_kalman.py`: chooses the process noise and prints the result below.

```bash
ros2 run predictors kalman_predictor --ros-args -p lead_s:=0.3 -p noise_sigma_m:=10.0
python3 -m pytest Robotics/ros2_ws/src/predictors/test/test_aircraft_kalman.py -q     # 5 tests, no ROS needed
python3 Robotics/flights/make_flights.py --batch                                                # flights for the evaluation
python3 Robotics/ros2_ws/src/predictors/training/evaluate_kalman.py \
    --train Robotics/flights/trajectories/train --test Robotics/flights/trajectories/test
```
Run it next to `tracking.launch.py method:=kalman`, and never together with the AI predictor: both publish the
same topic. Set `noise_sigma_m` to the noise of the replay node.

Offline result, 0.3 s ahead, 10 m noise, 100 test flights (RMS): **8.2 m / 0.033 deg**, against 48.1 m / 0.209 deg
for the raw measurement. The process noise (20 m^2/s^3) was chosen on 100 training flights.

`pan_tilt_bringup/stub_predictor.py` passes the measurement through (method `pid_only`).
