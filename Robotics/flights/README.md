# Flight-path generator (`make_flights.py`) — Rafay

**What it does.** Makes simulated aircraft flights as CSV files for Project B. A simple aircraft model flies
random waypoints (plus straight, turn, climb and random-manoeuvre types) with a limited turn rate, so there
are no instant sharp corners. Same seed → exactly the same flight.

**Output.** `traj_<type>_<NN>.csv`, columns `t,x,y,z,vx,vy,vz`, 0.1 s steps, ENU metres, origin = pan-tilt head.
Every flight stays 2–20 km from the head, 500–10,000 m high, 60–250 m/s, 60–300 s, turn rate ≤ 3°/s.
Abdullah's starter flights are `traj_*_00.csv`; the generator writes `_01`, `_02`, ... A `manifest.csv` lists each file's type and seed.

**How to run** (from the repo root):

| Command | Result |
|---|---|
| `python Robotics/flights/make_flights.py` | 10 demo flights (2 per type) in `Robotics/flights/trajectories/` |
| `python Robotics/flights/make_flights.py --plot` | same, plus top-view + altitude PNGs in `Robotics/flights/trajectories/plots/` |
| `python Robotics/flights/make_flights.py --batch` | 500 flights in `trajectories/train/`, 100 in `trajectories/test/` (seeds never overlap) |
| `python Robotics/flights/make_flights.py --check DIR` | checks every `traj_*.csv` in DIR against the limits |
| `python -m pytest Robotics/flights/tests -q` | runs the tests (`Robotics/flights/tests/test_make_flights.py`) |

In Python: `from make_flights import make_flight; f = make_flight("waypoint", seed=42)` returns an (N, 7) array.

**Needs.** Python 3.11, `numpy`; `matplotlib` for `--plot`; `pytest` for the tests.
Saving and loading go through `write_flight` / `read_flight` in `Robotics/flights/trajectory.py` (plain-CSV fallback if it is missing).
