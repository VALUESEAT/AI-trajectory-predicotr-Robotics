# Test outputs (Sprint 2, 2026-12-13)

| File | What it is | Result |
|---|---|---|
| `unit_tests.txt` | All unit tests (AI model, demo maths, stand-in head) | 14 passed |
| `offline_training_lead0.3s.txt`, `..._lead1.0s.txt`, `..._lead2.0s.txt` | Training and test on 100 held-out flights, predicting 0.3 / 1 / 2 s ahead, 10 m noise | 0.3 s: AI 0.038° vs 0.209° with no predictor |
| `live_system_tests.txt` | Live ROS 2 runs scored with `check_log.py`: pass/fail check, head lag test, 30-run matrix | check **PASS** (AI 0.041° vs 0.138°); with head lag the AI is 2.4–4.8× better |
| `gazebo_demo_run.txt` | Terminal output of the Gazebo demo (real head model), turn flight, 137 s | after lock-on: NOW RMS 0.110°, AHEAD RMS 0.054° |
| `gazebo_demo_numbers.csv` | The same run, every sample (t, NOW, AHEAD in degrees) | |

How to reproduce: see the package [README](../README.md) (`pytest`, `check_ai_predictor.sh`, `run_lag_test.sh`,
`run_matrix.sh`, `run_ai_demo.sh`). The pass/fail rule, tables and explanations are in [RESULTS.md](../RESULTS.md).
