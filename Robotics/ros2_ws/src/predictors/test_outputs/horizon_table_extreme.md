# AI path prediction vs Kalman vs no prediction, by horizon

Noise 10.0 m, 2 noise seed(s) per flight, first 3 s of each flight skipped. RMS = root-mean-square distance error; angle = RMS pointing error seen from the head; acc = % of predictions within 20 m.

## normal test flights (100)

| horizon | AI RMS m | AI angle deg | AI acc % | Kalman RMS m | Kalman angle deg | Kalman acc % | none RMS m | none angle deg | none acc % |
|---|---|---|---|---|---|---|---|---|---|
| 0.3 s | 8.8 | 0.036 | 100 | 8.2 | 0.033 | 100 | 48.1 | 0.209 | 3 |
| 0.5 s | 10.3 | 0.042 | 98 | 9.4 | 0.037 | 99 | 76.8 | 0.335 | 0 |
| 1 s | 14.6 | 0.059 | 87 | 13.3 | 0.050 | 90 | 150.6 | 0.658 | 0 |
| 1.5 s | 19.7 | 0.078 | 68 | 18.1 | 0.066 | 74 | 225.1 | 0.984 | 0 |
| 2 s | 25.5 | 0.100 | 49 | 23.8 | 0.085 | 59 | 299.7 | 1.310 | 0 |
| 2.5 s | 32.1 | 0.125 | 34 | 30.5 | 0.107 | 48 | 374.4 | 1.637 | 0 |
| 3 s | 39.4 | 0.153 | 24 | 38.1 | 0.132 | 39 | 449.1 | 1.964 | 0 |
| 4 s | 56.6 | 0.216 | 12 | 56.1 | 0.190 | 26 | 598.4 | 2.618 | 0 |
| 5 s | 77.0 | 0.292 | 6 | 77.7 | 0.259 | 18 | 747.5 | 3.272 | 0 |

## extreme test flights (50)

| horizon | AI RMS m | AI angle deg | AI acc % | Kalman RMS m | Kalman angle deg | Kalman acc % | none RMS m | none angle deg | none acc % |
|---|---|---|---|---|---|---|---|---|---|
| 0.3 s | 17.7 | 0.073 | 72 | 47.1 | 0.196 | 9 | 63.5 | 0.263 | 0 |
| 0.5 s | 24.9 | 0.103 | 42 | 60.6 | 0.252 | 5 | 103.1 | 0.428 | 0 |
| 1 s | 49.0 | 0.202 | 9 | 100.5 | 0.418 | 2 | 203.6 | 0.845 | 0 |
| 1.5 s | 81.1 | 0.335 | 2 | 147.9 | 0.615 | 1 | 303.8 | 1.262 | 0 |
| 2 s | 120.1 | 0.496 | 1 | 201.6 | 0.838 | 0 | 403.1 | 1.674 | 0 |
| 2.5 s | 164.7 | 0.680 | 0 | 260.3 | 1.081 | 0 | 501.3 | 2.082 | 0 |
| 3 s | 214.0 | 0.884 | 0 | 323.4 | 1.342 | 0 | 598.3 | 2.485 | 0 |
| 4 s | 323.5 | 1.335 | 0 | 459.9 | 1.903 | 0 | 788.3 | 3.274 | 0 |
| 5 s | 444.0 | 1.830 | 0 | 607.4 | 2.505 | 0 | 973.1 | 4.042 | 0 |

## near test flights (30)

| horizon | AI RMS m | AI angle deg | AI acc % | Kalman RMS m | Kalman angle deg | Kalman acc % | none RMS m | none angle deg | none acc % |
|---|---|---|---|---|---|---|---|---|---|
| 0.3 s | 11.8 | 0.131 | 94 | 21.2 | 0.231 | 68 | 50.2 | 0.618 | 1 |
| 0.5 s | 15.2 | 0.170 | 83 | 27.0 | 0.293 | 59 | 80.5 | 1.000 | 0 |
| 1 s | 26.0 | 0.295 | 57 | 43.9 | 0.474 | 40 | 158.0 | 1.974 | 0 |
| 1.5 s | 39.5 | 0.450 | 40 | 64.0 | 0.685 | 27 | 236.0 | 2.950 | 0 |
| 2 s | 54.7 | 0.626 | 27 | 86.5 | 0.916 | 17 | 313.8 | 3.926 | 0 |
| 2.5 s | 71.3 | 0.815 | 18 | 111.2 | 1.164 | 11 | 391.5 | 4.899 | 0 |
| 3 s | 88.8 | 1.013 | 11 | 137.6 | 1.423 | 7 | 468.8 | 5.869 | 0 |
| 4 s | 125.7 | 1.428 | 5 | 195.3 | 1.967 | 3 | 622.7 | 7.801 | 0 |
| 5 s | 164.7 | 1.861 | 2 | 258.8 | 2.538 | 1 | 775.3 | 9.723 | 0 |

## Side by side at the steering lead (0.3 s)

| test flights | predictor | RMS m | angle deg | 95% within m | worst m | acc % |
|---|---|---|---|---|---|---|
| normal | OLD model (baseline, 2 s window) | 9.1 | 0.038 | 14.8 | 29 | 100 |
| normal | NEW model (ai predictor extreme, 3 s window) | 8.8 | 0.036 | 14.5 | 37 | 100 |
| normal | Kalman filter | 8.2 | 0.033 | 13.5 | 28 | 100 |
| normal | no prediction | 48.1 | 0.209 | 71.2 | 110 | 3 |
| extreme | OLD model (baseline, 2 s window) | 41.3 | 0.174 | 67.5 | 103 | 13 |
| extreme | NEW model (ai predictor extreme, 3 s window) | 17.7 | 0.073 | 28.8 | 56 | 72 |
| extreme | Kalman filter | 47.1 | 0.196 | 75.6 | 111 | 9 |
| extreme | no prediction | 63.5 | 0.263 | 85.5 | 116 | 0 |
| near | OLD model (baseline, 2 s window) | 19.4 | 0.222 | 38.8 | 72 | 72 |
| near | NEW model (ai predictor extreme, 3 s window) | 11.8 | 0.131 | 21.1 | 46 | 94 |
| near | Kalman filter | 21.2 | 0.231 | 41.8 | 96 | 68 |
| near | no prediction | 50.2 | 0.618 | 72.4 | 108 | 1 |

## Recommended display horizon

Criterion: the longest horizon where the AI's median error is within 20 m (accuracy >= 50 %) on the normal and on the near test flights, each on its own. 20 m is about one aircraft length, so the predicted point lands on the aircraft at least half of the time. The last columns say whether the AI is more accurate (RMS m) than the Kalman filter at that horizon.

| horizon | AI acc % normal | AI acc % near | meets | AI vs Kalman normal | AI vs Kalman extreme | AI vs Kalman near |
|---|---|---|---|---|---|---|
| 0.3 s | 100 | 94 | yes | Kalman better (9 vs 8 m) | AI better (18 vs 47 m) | AI better (12 vs 21 m) |
| 0.5 s | 98 | 83 | yes | Kalman better (10 vs 9 m) | AI better (25 vs 61 m) | AI better (15 vs 27 m) |
| 1 s | 87 | 57 | yes | Kalman better (15 vs 13 m) | AI better (49 vs 101 m) | AI better (26 vs 44 m) |
| 1.5 s | 68 | 40 | no | Kalman better (20 vs 18 m) | AI better (81 vs 148 m) | AI better (39 vs 64 m) |
| 2 s | 49 | 27 | no | Kalman better (25 vs 24 m) | AI better (120 vs 202 m) | AI better (55 vs 87 m) |
| 2.5 s | 34 | 18 | no | Kalman better (32 vs 30 m) | AI better (165 vs 260 m) | AI better (71 vs 111 m) |
| 3 s | 24 | 11 | no | Kalman better (39 vs 38 m) | AI better (214 vs 323 m) | AI better (89 vs 138 m) |
| 4 s | 12 | 5 | no | Kalman better (57 vs 56 m) | AI better (323 vs 460 m) | AI better (126 vs 195 m) |
| 5 s | 6 | 2 | no | AI better (77 vs 78 m) | AI better (444 vs 607 m) | AI better (165 vs 259 m) |

**Recommended path_horizon_s: 1.0**
