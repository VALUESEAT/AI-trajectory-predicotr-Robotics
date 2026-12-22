# Straight flights vs extreme flights: when Kalman wins, and when the AI wins

Short version:
- **Straight, smooth flight:** the motion is *linear*. This is the exact case the Kalman filter was designed for,
  and it wins by a small margin (about 1 m).
- **Extreme flight** (hard turns, climbs, dives): the motion is *nonlinear*. The Kalman filter's straight-line model
  breaks, and the GRU is 2–3× more accurate.

All runs below use the same radar noise (10 m), and the AI model is `models/extreme_model/ai_predictor_extreme.pt`.
"Accuracy" is the share of predictions within 20 m of where the aircraft really was. RMS is the average error
(lower is better). All screenshots and numbers were taken on 22 Dec 2026, under WSL2 with Gazebo running at about
22–35% of real time. Each live run gives the AI and the Kalman filter exactly the same radar points, so the comparison
is fair.

---

## 1. Straight, smooth flight: Kalman wins (slightly)

### Live run: `bash Robotics/scripts/run_compare.sh straight_001 ai`

Output (`docs/outputs/live_straight_001.txt`), predictions 0.1 s ahead:

```
COMPARE raw radar 72% 17.7 m | AI 100% 7.0 m | Kalman 100% 6.4 m
NOW  0.017 deg | AHEAD (AI, 1 s)  0.012 deg
```

Both are 100% accurate. Kalman's average error is 0.6 m smaller. The head, steered by the AI, points within 0.01–0.05°
of the aircraft.

| Compare view | Trails view |
|---|---|
| ![straight compare](screenshots/straight/compare.png) | ![straight trails](screenshots/straight/trails.png) |

In the Trails view both forecasts (dashed lines) lie along the red real path. The orange and green error curves at the
bottom sit on top of each other, and both are far below the grey raw radar.

| RViz | Gazebo |
|---|---|
| ![straight rviz](screenshots/straight/rviz.png) | ![straight gazebo](screenshots/straight/gazebo.png) |

### Offline, all 15 straight test flights (`docs/outputs/offline_straight_vs_extreme.txt`)

| straight flights | 0.3 s ahead: RMS / accuracy | 1.0 s ahead: RMS / accuracy |
|---|---|---|
| no prediction (aim at the newest radar point) | 49.0 m / 1% | 153.7 m / 0% |
| **Kalman** | **7.0 m / 100%** | **9.7 m / 99.7%** |
| AI (GRU) | 8.6 m / 99.8% | 13.2 m / 92.1% |

### Why Kalman wins here

1. **Its model is exactly right.** The Kalman filter assumes constant velocity: next position = position +
   velocity × time. A straight flight at constant speed follows exactly that law. The equations are *linear*
   (`x_next = F · x` with a fixed matrix F), and the radar noise is Gaussian.
2. **When the model is right, the Kalman filter is the best possible estimator.** For a linear system with Gaussian
   noise, it gives the smallest average error that any method can achieve (it is the *optimal* linear estimator). A
   neural network can at best match it, never beat it on average.
3. **It uses the whole history.** Kalman keeps averaging every radar point since the flight began, with the best
   weights. On a long straight line its velocity estimate gets better and better. The GRU only sees the last 3 s
   (30 points), so it averages out less noise.
4. **The GRU has to learn what Kalman is told.** The GRU has 170,646 learned numbers. They hold a very good
   approximation of "straight line" but not a perfect one. It was also trained to expect manoeuvres (half of its 2,000
   training flights are hard manoeuvres, and most of the rest have gentle turns), so it is always slightly "ready to turn", which costs a little on
   perfectly straight flights.

The gap is small: about 1 m at 0.3 s, and both are 100% accurate. For the head this makes no visible difference.

---

## 2. Extreme flight: the AI wins (clearly)

### Live run: `bash Robotics/scripts/run_compare.sh extreme_001 ai`

The flight `extreme_001` changes what it does every 1–4 s: turns up to 20°/s, climbs and dives up to 30°, and speed
changes. Output (`docs/outputs/live_extreme_001.txt`), predictions 0.1 s ahead:

```
COMPARE raw radar 78% 17.1 m | AI 94% 12.5 m | Kalman 31% 29.2 m
NOW  0.030 deg | AHEAD (AI, 1 s)  0.083 deg
```

| Compare view | Trails view |
|---|---|
| ![extreme compare](screenshots/extreme/compare.png) | ![extreme trails](screenshots/extreme/trails.png) |

The Trails view shows the difference best:
- **Kalman (middle):** the orange points overshoot to the outside of every bend. Its dashed forecast keeps going
  straight while the aircraft curves away.
- **AI (right):** the green points stay on the red real path through the bend, and its forecast bends with it.
- **Error curves (bottom):** Kalman's orange curve climbs to 40–48 m in each manoeuvre, while the AI stays mostly under
  the 20 m line.

| RViz | Gazebo |
|---|---|
| ![extreme rviz](screenshots/extreme/rviz.png) | ![extreme gazebo](screenshots/extreme/gazebo.png) |

### Offline, 15 extreme test flights

| extreme flights | 0.3 s ahead: RMS / accuracy | 1.0 s ahead: RMS / accuracy |
|---|---|---|
| no prediction | 64.0 m / 0.1% | 205.7 m / 0% |
| Kalman | 48.0 m / 8.1% | 102.6 m / 1.1% |
| **AI (GRU)** | **17.9 m / 71.4%** | **49.6 m / 8.0%** |
| average of AI and Kalman | 29.3 m / 26.8% | 68.2 m / 2.5% |

At 0.3 s the AI is **2.7× more accurate**. Averaging the two is worse than the AI alone: Kalman's error is not random
noise that cancels out. It is a systematic error, always to the outside of the turn.

### Why the AI wins here

1. **The motion is no longer linear.** In a turn, the velocity direction rotates (it involves sin and cos of a heading
   that keeps changing), so the position follows a curve, not a line. The turn rate itself changes every few seconds.
   No fixed matrix F can describe that.
2. **Kalman treats the turn as noise.** In its model, any acceleration is random noise with an average of zero. But a
   20°/s turn at 200 m/s is a steady sideways acceleration of v·ω = 200 × 0.35 ≈ 70 m/s² (about 7 g), always pointing
   into the turn. The filter only notices it slowly, so:
   - its velocity estimate lags behind the real direction, and
   - it extrapolates along the old tangent line, outside the curve.
   Making the filter react faster (a higher `ACCEL_NOISE`) also lets more radar noise through. Its one tuning number
   can't fix both; 20 was the best on normal flights.
3. **The GRU learned what turning looks like.** It was trained on 2,000 flights: 500 normal, 500 extreme, 500 calm near
   flights and 500 manoeuvring near flights. From the bend in the last 3 s of radar points it reads how hard the aircraft is
   turning and climbing, and it continues the curve. It is a *nonlinear* function of its input (sigmoid and tanh gates,
   see `docs/WHY_GRU.md`), so it can represent "keep turning at this rate", which a linear model cannot.
4. **Limits:** nobody can predict a pilot's next decision. At 1 s ahead the AI still wins (49.6 m vs 102.6 m), but both
   are far from 20 m. That is why the head steers only 0.1 s ahead and the path is shown only 1 s ahead.

---

## 3. Act 3: flying the aircraft yourself (`bash demo.sh act3`)

Act 3 uses no flight file: the aircraft is flown live with the "Aircraft control" panel. For this test the panel's
buttons were clicked by a script: first straight and level, then **Hard left / Hard right / Climb / Dive** every ~3 s.
Output (`docs/outputs/live_act3_manual.txt`):

```
--- phase 1: straight and level
COMPARE raw radar 77% 16.7 m | AI 100% 7.3 m | Kalman 100% 5.9 m        <- Kalman ahead, as on straight flights
COMPARE raw radar 75% 17.0 m | AI 100% 8.0 m | Kalman 90% 13.5 m        <- the panel's safety starts a turn back at ~5 km
--- phase 2: hard turns (20 deg/s), climbs and dives every ~3 s
COMPARE raw radar 73% 17.6 m | AI 88% 13.5 m | Kalman 38% 38.6 m        <- AI 2.9x more accurate
```

The numbers are totals since the start of the run, so phase 2 still includes the straight part.

### Phase 1: straight and level, the moment the first turn starts

The aircraft flew straight from 3.2 km out. Near 5 km the panel's edge-of-area safety turned it back automatically
(the area is 1.5–6 km). The screenshots were taken just as that turn began. In the Trails view, Kalman's dashed forecast
still points straight on, while the AI's forecast already bends down with the aircraft.

| Compare view | Trails view |
|---|---|
| ![act3 straight compare](screenshots/act3/straight_compare.png) | ![act3 straight trails](screenshots/act3/straight_trails.png) |

| RViz | control panel |
|---|---|
| ![act3 straight rviz](screenshots/act3/straight_rviz.png) | ![act3 panel straight](screenshots/act3/straight_panel.png) |

### Phase 2: hard manoeuvres (up to 10.6 g)

Each hard turn sends Kalman's error up to 45–88 m (orange peaks). The AI stays mostly between 5 and 30 m.

| Compare view | Trails view |
|---|---|
| ![act3 extreme compare](screenshots/act3/extreme_compare.png) | ![act3 extreme trails](screenshots/act3/extreme_trails.png) |

| RViz: trail of the manoeuvres, head 0.2° off | control panel during the manoeuvres |
|---|---|
| ![act3 extreme rviz](screenshots/act3/extreme_rviz.png) | ![act3 panel extreme](screenshots/act3/extreme_panel.png) |

Gazebo during Act 3 (third-person camera behind the head; the aircraft is the small dot):

![act3 gazebo](screenshots/act3/extreme_gazebo.png)

Under WSLg, Gazebo sometimes draws only the head's grey base and not its moving parts. RViz above shows the head and
its line of sight correctly.

---

## Summary

| | straight / smooth (linear) | extreme / manoeuvring (nonlinear) |
|---|---|---|
| better predictor | Kalman, by ~1 m | AI, by 2–3× |
| why | constant-velocity model is exactly right, so Kalman is optimal | turns break the straight-line model; the GRU learned curved motion |
| live (0.1 s ahead) | Kalman 6.4 m vs AI 7.0 m, both 100% | AI 12.5 m / 94% vs Kalman 29.2 m / 31% |
| offline (0.3 s ahead) | Kalman 7.0 m vs AI 8.6 m | AI 17.9 m vs Kalman 48.0 m |

Real aircraft fly straight most of the time but manoeuvre exactly when tracking matters most. The AI loses about 1 m on
the easy part and gains 20–30 m on the hard part. Reproduce the offline numbers with:

```bash
python3 Robotics/scripts/score_predictors.py --kinds straight --per-kind 15 --lead 0.3 --model models/extreme_model/ai_predictor_extreme.pt
python3 Robotics/scripts/score_predictors.py --kinds extreme  --per-kind 15 --lead 0.3 --model models/extreme_model/ai_predictor_extreme.pt
```
