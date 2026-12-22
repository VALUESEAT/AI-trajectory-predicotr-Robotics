# AI predictor extreme: work session of 20 Dec 2026 (Jasim)

Summary of one working day on the AI trajectory predictor and the live demo, on top of Abdullah's final Sprint 3 branch
(`abdullah/robotics-sprint3-final`, commit 7ea1f52 "presentation window"). Everything here was run live on ROS 2 Jazzy +
Gazebo Harmonic in WSL2 (Ubuntu 24.04, RTX 3050). Teammates' packages were not changed, apart from the accuracy % added to
Abdullah's `presentation_view.py` (see 2).

## 1. First full run of the final project (nothing needed installing)

- All unit tests pass: predictors 51, pan_tilt_control 31, pan_tilt_bringup 3, flights 20, scripts 3 (108 in total).
- Smoke test 0.086 deg RMS; `check_ai_predictor.sh` PASS (AI 0.036 deg vs no predictor 0.137 deg).
- Three Gazebo demos, NOW pointing error RMS: no predictor 0.259 deg, Kalman 0.116 deg, AI 0.106 deg.
- `run_final_tests.sh` (5 flight types x 3 methods, head lag 0.3 s): no predictor 0.142 deg, Kalman 0.029 deg, AI 0.030 deg.
  Table: `Robotics/results/live_final_lag0.3.md`.
- Proof that the head really uses the AI: stopping only the `ai_predictor` node during a run made NOW grow from 0.1 deg to 13.7 deg.
- Found, not fixed (Abdullah's file): in `run_gazebo_tests.sh` the awk pattern `lib/pan_tilt_control/controller` has unescaped `/`,
  so its cleanup never runs and the Gazebo test did not finish.
- Rafay's flight generator reproduces the committed flights exactly (only Windows line endings differ).
- Gazebo's window sometimes crashes at start under WSLg/NVIDIA; starting again fixes it.

## 2. Accuracy % (new number on screen)

Accuracy = share of predictions that land within 20 m of where the aircraft really is when the prediction comes due.
Added to the Presentation view (headline, sub-line and error box) and to the new Compare view. Tests in `test_presentation_view.py`.

## 3. AI and Kalman side by side

- `predictors/compare_view.py`, `launch/compare_demo.launch.py`, `scripts/run_compare.sh`: both predictors run on the same radar
  points at the same time; one of them drives the head (`ai` default, or `kalman`), the other only gets scored.
- Window "Compare view (AI vs Kalman)": live accuracy % and RMS error for raw radar, AI and Kalman, plus the error over time.
- Run: `MODEL=~/ai_predictor_extreme.pt bash Robotics/scripts/run_compare.sh <flight|manual> [ai|kalman]`

## 4. Why Kalman beat the old GRU, and the extreme flights

- On the normal test flights Kalman is slightly better (offline at 0.3 s: Kalman 8.2 m, old AI 9.1 m). Those flights are smooth
  and close to constant velocity, which is exactly the Kalman filter's own model; the old GRU only saw 2 s of history.
- `scripts/make_extreme_flights.py` makes hard flights: random turns up to 20 deg/s, climbs and dives, about 11 g at most
  (test seeds 1001+, training seeds 2001+, `--near` for flights 1.5 to 6 km from the head). With the OLD model at 0.3 s:
  AI 41.6 m, Kalman 48.6 m, no prediction 64 m. The order flips once the aircraft manoeuvres.
- `scripts/score_predictors.py` scores AI / Kalman / no prediction offline (`--table` gives the horizon table below).

## 5. New model: ai_predictor_extreme (trained on Colab)

- GRU, 2 layers, hidden 128, input window 30 measurements (3 s instead of 2 s), outputs the whole path 0.1 to 5.0 s ahead
  (50 points) instead of one point at 0.3 s. File format 2; the old format still loads.
- Trained on `train/mixed_extreme`: 2,000 flights (normal + extreme + near). Best epoch 7 of 13, picked by validation loss.
- Notebook: `ros2_ws/src/predictors/training/ai_predictor_extreme_colab.ipynb`. The weights are not in git (`*.pt` is ignored):
  `~/ai_predictor_extreme.pt`, copy in `C:\robo_&AI application_project\Robotics_AI_predictor\ai_predictor_extreme\2_trained_model\`.
- Results at 0.3 s ahead, RMS error / accuracy (full table by horizon: `ros2_ws/src/predictors/test_outputs/horizon_table_extreme.md`):

| test flights | old model | NEW model | Kalman | no prediction |
|---|---|---|---|---|
| normal (100) | 9.1 m / 100% | 8.8 m / 100% | **8.2 m / 100%** | 48.1 m / 3% |
| extreme (50) | 41.3 m / 13% | **17.7 m / 72%** | 47.1 m / 9% | 63.5 m / 0% |
| near (30) | 19.4 m / 72% | **11.8 m / 94%** | 21.2 m / 68% | 50.2 m / 1% |

- Conclusion: on normal flights Kalman stays a little better (it matches their physics); on manoeuvring and close flights the new
  AI is clearly better (extreme: 2.7 times smaller error than Kalman). Re-check today on 15 turn/extreme/near flights:
  AI 12.7 m / 90%, Kalman 29.3 m / 65%.
- How far ahead: errors grow fast with the horizon; 1.0 s is the useful limit for showing a path (extreme flights at 1 s: AI 49 m,
  Kalman 100 m). Beyond about 1.5 s no method predicts a manoeuvring aircraft well. The head steers 0.1 s ahead.
- Live, flight `extreme_001`, new model driving the head: AI 96% / 12.2 m, Kalman 23% / 28.4 m, raw radar 78% / 16.6 m;
  NOW 0.016 to 0.068 deg.
- `ai_predictor_node.py` publishes `/aircraft/predicted` (unchanged topic) and, with the new model, the path
  `/aircraft/predicted_path` (nav_msgs/Path). `python3 -m predictors.ai_model --lead --want 0.1 MODEL` tells the run scripts
  how far ahead to steer (0.3 s for the old model, 0.1 s for the new one).

## 6. Faster head (keeps up with the aircraft)

- `predictors/head_control.py`: gain kp 6 (was 2) plus feed-forward of the aim point's rate (filter 0.3 s), steering lead 0.1 s.
  Velocity limit stays 1 rad/s.
- Simulated on 80 flights (`scripts/head_sim.py`, `test_outputs/head_sim.txt`): NOW RMS 0.327 deg -> 0.092 deg
  (near flights 0.600 -> 0.195 deg, fly-bys 0.992 -> 0.103 deg).

## 7. Aircraft control panel (fly it yourself)

- `predictors/aircraft_control.py`, window "Aircraft control": speed 80 to 300 m/s, turn up to 20 deg/s, climb up to 60 m/s;
  buttons Hard left / Hard right / Climb / Dive / Level / Reset; keys arrows, W/S, Space, R. Keeps the aircraft 1.5 to 6 km from
  the head and 300 to 3000 m high. Closing the panel ends the demo. 14 tests.
- Run: `flight_file:=manual`, e.g. `MODEL=~/ai_predictor_extreme.pt bash Robotics/scripts/run_compare.sh manual`

## 8. Views

- Gazebo: third-person camera behind the head (`chase_camera.py`), now smoothed (low-pass, 6 Hz, in-process gz transport),
  at the approved height (2.2 m behind, 0.5 m above the hub); it never switches to a first-person view. The aircraft moves at
  30 Hz instead of jumping at 10 Hz (`smooth_aircraft_relay.py`), and flights come closer (1.5 to 6 km).
- RViz: the whole scene with labels, the predicted path and NOW / AHEAD (`scene_labels.py`), plus the "Head view" crosshair panel
  inside RViz (`scope_view.py`, launch argument `crosshair`, no window of its own). The RViz follow view was removed.

## 9. Known issues

- During the demo, Gazebo's window sometimes draws only the head's base, not the moving mast, hub and red rod; the robot itself is
  fine (joint states and RViz are correct, and with the robot alone Gazebo draws it). Not solved yet.
- The control panel's Reset makes the aircraft jump; the Compare view counts that jump as a large error for a few seconds.
- The run scripts' cleanup kills any process whose command line contains `gz sim` / `ros2 launch`; don't put those words in other
  commands while a demo runs.
