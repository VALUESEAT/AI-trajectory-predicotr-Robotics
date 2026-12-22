# AI predictor results (Jasim, Sprint 2)

Status: offline results, stand-in system matrix, head-lag test, pass/fail check and Gazebo demo all complete.

## 1. Offline test (test flights, 10 m noise, pointing error in degrees)
| Lead time | AI (GRU) | Straight-line fit (stand-in for Kalman) | No predictor |
|---|---|---|---|
| 0.3 s | **0.038** | 0.119 | 0.209 |
| 1.0 s | **0.060** | 0.277 | 0.658 |
| 2.0 s | **0.104** | 0.506 | 1.310 |

Position RMSE at 0.3 s: AI 9.3 m, straight-line fit 28.5 m, no predictor 48.1 m. Trained 15 epochs per horizon for the study; the shipped 0.3 s model was trained 21 epochs (early stop, best at epoch 16).

## 2. System matrix (stand-in chain, no Gazebo, stand-in controller with no lag)
Pointing error in degrees, RMS after a 10 s startup skip. "vs now" = the head's aim compared with where the aircraft is now; "vs 0.3 s" = compared with where it will be 0.3 s later (the target the AI aims at).

| Flight | Noise (m) | No predictor vs now | No predictor vs 0.3 s | AI vs now | AI vs 0.3 s |
|---|---|---|---|---|---|
| straight | 2.0 | 0.057 | 0.171 | 0.063 | **0.058** |
| straight | 10.0 | 0.065 | 0.174 | 0.068 | **0.058** |
| straight | 25.0 | 0.090 | 0.185 | 0.083 | **0.082** |
| turn | 2.0 | 0.061 | 0.184 | 0.066 | **0.063** |
| turn | 10.0 | 0.075 | 0.192 | 0.075 | **0.070** |
| turn | 25.0 | 0.113 | 0.208 | 0.112 | **0.098** |
| climb | 2.0 | 0.063 | 0.192 | 0.068 | **0.064** |
| climb | 10.0 | 0.076 | 0.200 | 0.075 | **0.067** |
| climb | 25.0 | 0.099 | 0.206 | 0.098 | **0.083** |
| waypoint | 2.0 | 0.073 | 0.224 | 0.081 | **0.073** |
| waypoint | 10.0 | 0.077 | 0.225 | 0.086 | **0.080** |
| waypoint | 25.0 | 0.102 | 0.236 | 0.098 | **0.094** |
| random | 2.0 | 0.066 | 0.200 | 0.068 | **0.071** |
| random | 10.0 | 0.072 | 0.201 | 0.075 | **0.074** |
| random | 25.0 | 0.105 | 0.218 | 0.096 | **0.102** |

Reading the table: scored against the 0.3 s target, the AI is better than no predictor in all 15 cases. Scored against "now", the no-predictor setup is the natural match and the two are within about 0.01° of each other. The live runs are short and use an instantaneous stand-in controller, so the gap is likely to grow with real controller lag.

## 3. Head lag test (the case the AI is for)
The stand-in head was given a first-order lag (time constant tau), like a real motor. Pointing error vs the
aircraft **now**, RMS in degrees after a 10 s skip, 10 m noise:

| Head lag | Flight | No predictor | AI | Better by |
|---|---|---|---|---|
| 0.3 s | straight | 0.114 | **0.026** | 4.4× |
| 0.3 s | turn | 0.126 | **0.035** | 3.6× |
| 0.3 s | random | 0.135 | **0.028** | 4.8× |
| 0.5 s | straight | 0.194 | **0.077** | 2.5× |
| 0.5 s | turn | 0.206 | **0.082** | 2.5× |
| 0.5 s | random | 0.220 | **0.091** | 2.4× |

With a lagging head, aiming at where the aircraft will be beats aiming at where it was in every case.

## 4. One-command check (`Robotics/scripts/check_ai_predictor.sh`)
Turn flight, head lag 0.3 s, 60 s each: no predictor RMS 0.138° (max 0.243°), AI RMS **0.041°**
(max 0.099°). Rule: AI better than no predictor and under 0.1° → **PASS**.

## 5. Gazebo demo (real head model, `run_ai_demo.sh`)
Turn flight, 10 m noise, Gazebo head with its velocity controller: the head locks on in about 5 s, then
NOW RMS 0.110° (max 0.189°) and AHEAD RMS 0.054° (max 0.131°) over a 137 s run (`test_outputs/gazebo_demo_run.txt`). All nodes run on Gazebo's clock: with the Gazebo and RViz windows
open this PC runs Gazebo at 10–30 % of real time, and on wall-clock time the aircraft would outrun the head
(NOW rose to ~0.9°). On sim time the result does not depend on the PC's speed.

## 6. Known issues
- The first 10 s of each run are skipped because the head is still turning onto the aircraft.
- A few runs have single spikes of about 0.7–1.3° (for example at the flight's loop point). They don't change the RMS much.
- The straight-line fit is a stand-in, not Marwa's Kalman filter.

## 7. Sprint 3
The comparison with Marwa's Kalman filter and the other Sprint 3 tests are in `Robotics/results/RESULTS_SPRINT3.md`: Kalman and the AI come out about equal, both 3.6 to 5.4 times better than no predictor with a 0.3 s head lag.
