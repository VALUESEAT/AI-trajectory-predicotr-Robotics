# AI trajectory predictor for a pan-tilt aircraft tracker (GRU, ROS 2)

 This project idea was by our Dear professor AMR ABDELBARI and it was a team project with my major colleagues , the point of this project was to create a robot simulation with head tilting and fast tracking method that translates and stores the flight path into a hidden state memory in the (GRU) Gated Recurrent Unit/ a Recurrent Neural Network that works in sequence of numbers and stores the long term info in a (Update Gate) and when it receives a New Input it sores it in a (Reset Gate), the date gets collected from the Noise data in dB Noise level and surrounding echo's that is reflected from the Air craft using the FM radio signals back to the robot head instead of just tracking the plane because that is how normal sensors and cameras work so we wanted our model to be precise.
 
the a simulation work was on (ROS 2 Jazzy installed by Ubuntu WSL linx , Gazebo Harmonic for the physical 3D world,
RViz for the map the robot reads) that keeps pointing at a flying aircraft. 

The radar gives a noisy position (about 10 m off) only every 0.1 s and the head needs time to turn, so aiming at the last radar point always leaves the head behind. **I built the AI predictor**: a
GRU neural network that reads the last 3 s of noisy radar points and predicts the aircraft's path up to 5 s ahead.

The head steers with the prediction instead of the old position, and in this project we had a very Good points to defend our AI model and why its better than a baseline official open source model called klaman filter in extreme flight path monoverses( sharp turn , unexpected velocity, climd , Dive ) the simple answer to deffend our Ai model is that kalman filter results will give you a 100% accuracy due to linear imperfect sequence of numbers, since its in a smoooth normal flight path kalman filter was build for these kind of sequences + kalman usses hidden state but the Linear realtaions holds it back , or model has worked and gave honest scores on extreme paths and that represent Non Linearity soulitons , GRU is perfect whn its dealing with high complex Non linear problems , and ths is why it was perfect at predciting the flight patterns in Extreme trajectoires 

This repository holds my code, **every trained model (all the best weights)**, the training code and Colab notebooks,
and the parts of my teammates' work that the demo needs to run (credited below, used with their work unchanged apart
from build paths and contact e-mails).

## Results

Prediction error 0.3 s ahead, on test flights the model never saw (RMS distance / share of predictions within 20 m):

| test flights | old model (2 s window) | **new model** (3 s window, whole path) | Kalman filter | no prediction |
|---|---|---|---|---|
| normal, smooth (100) | 9.1 m / 100% | 8.8 m / 100% | **8.2 m / 100%** | 48.1 m / 3% |
| extreme manoeuvres (50) | 41.3 m / 13% | **17.7 m / 72%** | 47.1 m / 9% | 63.5 m / 0% |
| near, 1.5–6 km (30) | 19.4 m / 72% | **11.8 m / 94%** | 21.2 m / 68% | 50.2 m / 1% |

- On smooth flights the Kalman filter is slightly better: it assumes constant velocity, which is exactly what those
  flights do. As soon as the aircraft manoeuvres, the GRU wins clearly (2.7× smaller error than Kalman on extreme flights).
- Live in Gazebo, the head stays within about 0.01–0.06° of the aircraft. Stopping only the AI node during a run made the
  error grow from 0.1° to 13.7°, which shows the head really uses the AI.
- Beyond about 1.5 s nobody can predict a manoeuvring aircraft well, so the head steers 0.1 s ahead and the path is shown
  1 s ahead. Full tables: `models/extreme_model/horizon_table_extreme.md`.

### Test screenshots: straight vs extreme flights, and Act 3

**[docs/STRAIGHT_VS_EXTREME.md](docs/STRAIGHT_VS_EXTREME.md)** has live screenshots (Compare view, Trails view, RViz,
control panel) and the program outputs for:
- a straight, smooth flight, where Kalman wins slightly because the motion is linear and its model is exactly right;
- an extreme flight, where the AI wins clearly because turns make the motion nonlinear;
- Act 3, flown live: straight first, then hard turns.

| | straight (linear) | extreme (nonlinear) |
|---|---|---|
| live, 0.1 s ahead | Kalman 6.4 m vs AI 7.0 m (both 100%) | AI 12.5 m / 94% vs Kalman 29.2 m / 31% |
| Act 3, flown live | Kalman 5.9 m vs AI 7.3 m (both 100%) | AI 13.5 m / 88% vs Kalman 38.6 m / 38% |

#### Screenshots: RViz and Gazebo

RViz shows the whole scene: aircraft, trail, line of sight from the head, labels, the error now (NOW) and 1 s ahead
(AHEAD), and the "Head view" crosshair panel. Gazebo shows the camera behind the pan-tilt head, with the aircraft as a
small dot in the sky.

| | RViz | Gazebo |
|---|---|---|
| straight flight | ![straight rviz](docs/screenshots/straight/rviz.png) | ![straight gazebo](docs/screenshots/straight/gazebo.png) |
| extreme flight | ![extreme rviz](docs/screenshots/extreme/rviz.png) | ![extreme gazebo](docs/screenshots/extreme/gazebo.png) |
| Act 3, straight | ![act3 straight rviz](docs/screenshots/act3/straight_rviz.png) | ![act3 straight gazebo](docs/screenshots/act3/straight_gazebo.png) |
| Act 3, hard turns | ![act3 extreme rviz](docs/screenshots/act3/extreme_rviz.png) | ![act3 extreme gazebo](docs/screenshots/act3/extreme_gazebo.png) |

Under WSLg, Gazebo sometimes draws only the head's grey base (foreground) and not its moving parts; RViz shows the head
correctly. Compare view and Trails view (the scores and error curves) for every run:
[docs/STRAIGHT_VS_EXTREME.md](docs/STRAIGHT_VS_EXTREME.md).

<table>
<tr>
<td width="68%"><img src="docs/screenshots/extreme/trails.png" alt="extreme flight: no predictor, Kalman and AI side by side"></td>
<td width="32%"><img src="Robotics/ros2_ws/src/predictors/docs/screenshots/1_gazebo_third_person.png" alt="Gazebo: the pan-tilt head tracking the aircraft"></td>
</tr>
<tr>
<td>Extreme flight: no predictor, Kalman filter and AI (GRU) on the same radar points</td>
<td>Gazebo: the pan-tilt head pointing at the aircraft (top centre)</td>
</tr>
</table>

## How the AI works

- **Input:** the last 30 radar points (3 s at 10 Hz). Per point: its position relative to the newest point (÷ 100 m) and
  the newest absolute position (÷ 10 km).
- **Network:** a 2-layer GRU (128 units) reads the points one by one, keeping a memory of the motion. Its update gate
  decides how much of the old memory to keep, its reset gate how much of the past to use for the new input. One linear
  layer turns the final memory into 150 numbers: the displacement to the position 0.1, 0.2, … 5.0 s ahead (50 × x, y, z).
  170,646 parameters. **Why a GRU, what its gates do, and how it differs from the Kalman filter:
  [docs/WHY_GRU.md](docs/WHY_GRU.md).**
- **Training:** 2,000 simulated flights (normal, extreme and near), 10 m radar noise added on the fly, mean squared error
  with the short horizons (≤ 0.5 s, the ones the head steers with) weighted 3×, Adam, early stopping on 50 validation
  flights (best epoch 7 of 13). Trained on Google Colab (T4 GPU).
- **Live:** `ai_predictor_node.py` listens to `/aircraft/measured` and publishes `/aircraft/predicted` (the steering
  point) and `/aircraft/predicted_path` (the predicted path).

## Run it

Needs Ubuntu 24.04 with ROS 2 Jazzy and Gazebo Harmonic (Windows: WSL2 with Ubuntu 24.04 works).

```bash
bash Robotics/scripts/install_ros_jazzy.sh   # only if ROS 2 Jazzy is not installed yet (needs sudo)
bash setup.sh                                # checks what is installed, builds, runs the 85 tests (~30 s)
```

`setup.sh` installs nothing by itself; if a Python package is missing it prints the `pip install` line to run.

The three acts of the final presentation:

| command | what it shows |
|---|---|
| `bash demo.sh act1 none` | no predictor: the head aims at the raw radar points (normal turn flight) |
| `bash demo.sh act1 kalman` | the Kalman filter |
| `bash demo.sh act1 ai` | the AI |
| `bash demo.sh act2` | AI and Kalman side by side on a hard flight: Compare view and Trails view |
| `bash demo.sh act3` | you fly the aircraft with the "Aircraft control" panel; both predictors are scored live |

On a slow PC add `show_rviz:=false` or `gui:=false` (no Gazebo window) at the end. In Act 3, click the
"Aircraft control" window before using the keys (arrows turn / speed, W/S climb, Space level, R reset); do not press
Space while Gazebo has the focus, it pauses the simulation.

**Running safely:**
- A demo will not start while another Gazebo or ROS launch is running; it tells you what is running and changes nothing.
- Each demo runs in its own session (`setsid`). Ctrl+C (or closing the terminal) stops exactly the programs that demo
  started, including the Gazebo server, within about 10 seconds, and nothing else on the computer.
- Models are loaded with PyTorch's `weights_only=True`, so a model file cannot run code.
- Everything is simulated: nothing drives real hardware. Logs go to `logs/`; the live windows also save stills to
  `~/demo_shots/` and the pointing numbers to `~/demo_numbers.csv`.

Other commands:

```bash
python3 Robotics/scripts/score_predictors.py --table --model models/extreme_model/ai_predictor_extreme.pt \
    --old-model models/main_model/ai_predictor.pt          # the results table above, offline (no ROS)
python3 Robotics/scripts/make_extreme_flights.py           # make extreme test flights
python3 Robotics/scripts/head_sim.py                       # offline head simulation (no ROS)
```

Retrain: `Robotics/ros2_ws/src/predictors/training/ai_predictor_extreme_colab.ipynb` (Colab) or
`train_ai_predictor.py` (any PC). The training flights are generated, not stored: `python3 Robotics/flights/make_flights.py --batch`,
then `make_extreme_flights.py --train` and `make_extreme_flights.py --near --train` make `train/mixed_extreme/`.

## Trained models (`models/`)

Every file stores the best epoch of its run (lowest validation error). See `models/README.txt` for all numbers.

| file | what it is |
|---|---|
| `extreme_model/ai_predictor_extreme.pt` | **the model used in the demo**: 3 s window, whole path 0.1–5 s, normal + extreme + near flights |
| `main_model/ai_predictor.pt` | the first model (Sprint 2): 2 s window, one point 0.3 s ahead |
| `horizon_study/ai_lead{0.3,1.0,2.0}.pt` | the first model trained for 0.3, 1 and 2 s ahead |
| `improvement_experiments/*.pt` | attempts with mixed noise levels and a bigger network (none clearly better) |

## What is in here

| path | what | who |
|---|---|---|
| `Robotics/ros2_ws/src/predictors/predictors/ai_model.py` | the GRU, its inputs, loading and prediction | Jasim |
| `.../predictors/ai_predictor_node.py` | the ROS 2 node that runs the GRU live | Jasim |
| `.../predictors/training/` | training script, Colab notebooks | Jasim (Kalman evaluation: Marwa) |
| `.../predictors/predictors/demo_pointing.py`, `head_control.py` | steering the head with the prediction (gain + feed-forward) | Jasim |
| `.../predictors/predictors/aircraft_control.py` | the "Aircraft control" panel (Act 3) | Jasim |
| `.../predictors/predictors/compare_view.py`, `chase_camera.py`, `scene_labels.py`, `scope_view.py`, `smooth_aircraft_relay.py`, `live_plot.py` | demo views and camera | Jasim |
| `.../predictors/launch/` | `ai_demo.launch.py`, `compare_demo.launch.py` | Jasim |
| `.../predictors/predictors/aircraft_kalman.py`, `kalman_predictor_node.py` | the Kalman filter the AI is compared with | Marwa Mursi |
| `.../predictors/predictors/trails_view.py`, `presentation_view.py` | Trails view (Act 2), Presentation view (Act 1) | Abdullah Arif (accuracy % in the Presentation view: Jasim) |
| `Robotics/ros2_ws/src/aircraft_sim/` | replays a flight file with radar noise | Marwa Mursi |
| `Robotics/pan_tilt_description/` | the pan-tilt robot model (URDF, ros2_control, Gazebo) | Mahmoud |
| `Robotics/flights/make_flights.py`, `trajectory.py` | normal flight generator, flight file format | Rafay Qureshi |
| `Robotics/flights/trajectories/test/` | the 180 test flights (normal, extreme, near) | Rafay (normal), Jasim (extreme, near) |
| `Robotics/sprint1_demo/`, `Robotics/ros2_ws/src/pan_tilt_bringup/` | Gazebo world, stand-in nodes and test chain | Abdullah Arif |
| `Robotics/scripts/make_extreme_flights.py`, `score_predictors.py`, `head_sim.py` | extreme flights, offline scoring, head simulation | Jasim |
| `docs/` | test screenshots and outputs, straight vs extreme explanation, why a GRU | Jasim |
| `Robotics/scripts/run_*.sh`, `safe_launch.sh`, `setup.sh`, `demo.sh` | run scripts (adapted for this repository) | Jasim, Abdullah Arif |

The full team project (with Mahmoud's PID controller and the team's results and slides) lives in the team's own repository.

## Known issues

- Under WSLg the Gazebo window sometimes crashes at start; running the same command again fixes it.
- During the demo Gazebo sometimes draws only the head's base, not its moving parts (RViz shows the head correctly).
- The Reset button of the control panel makes the aircraft jump, which the Compare view counts as a large error for a few seconds.
- Everything is trained and tested on simulated flights only.
