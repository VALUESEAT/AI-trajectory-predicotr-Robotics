"""ROS-free tests: run with  python -m pytest Robotics/ros2_ws/src/pan_tilt_bringup/test"""
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))                 # pan_tilt_bringup package
sys.path.insert(0, str(HERE.parents[5] / "Robotics" / "flights"))      # repo Robotics/flights/
from pan_tilt_bringup import core
import trajectory as tj

FLIGHTS = HERE.parents[5] / "Robotics" / "flights" / "trajectories"


def test_core_agrees_with_shared_helpers():
    rng = random.Random(1)
    for _ in range(200):
        p = (rng.uniform(-9000, 9000), rng.uniform(-9000, 9000), rng.uniform(500, 8000))
        az, el = core.az_el_deg(p)
        az2, el2 = tj.az_el([p])
        assert abs(tj.wrap_deg(az - az2[0])) < 1e-9 and abs(el - el2[0]) < 1e-9
        pan, tilt = core.pan_tilt_for(p)
        pan2, tilt2 = tj.pan_tilt_from_enu([p])
        assert abs(pan - pan2[0]) < 1e-12 and abs(tilt - tilt2[0]) < 1e-12
        az3, el3 = core.az_el_from_pan_tilt(pan, tilt)        # pointing exactly at p reproduces its az/el
        assert tj.angle_between_deg(az3, el3, az, el) < 1e-6


def test_lag_step_converges_wraps_and_limits_rate():
    a = 0.0
    for _ in range(500):
        a = core.lag_step(a, 1.0, 0.02)
    assert abs(a - 1.0) < 1e-3
    a = core.lag_step(3.0, -3.0, 0.02)                        # shortest way round the +-pi seam is up, not down
    assert a > 3.0
    assert abs(core.lag_step(0.0, 3.0, 0.02) - 0.0) <= 2.0 * 0.02 + 1e-12


def run_chain(flight_csv, sigma, seed=0):
    """Same chain as the launch file: replay -> predictor(passthrough) -> controller -> robot -> logger."""
    flight = core.read_flight(flight_csv)
    rng = random.Random(seed)
    log = core.PointingLog(flight_csv.parent / "_tmp_log.csv")
    pan = tilt = 0.0
    cmd = (0.0, 0.0)
    for (t, x, y, z) in flight:                               # one flight row every 0.1 s
        cmd = core.pan_tilt_for(core.add_noise((x, y, z), sigma, rng))
        for k in range(5):                                    # robot runs at 50 Hz
            pan = core.lag_step(pan, cmd[0], 0.02)
            tilt = core.lag_step(tilt, cmd[1], 0.02)
            log.add(t + 0.02 * k, (x, y, z), pan, tilt)
    log.close()
    return log.f.name


def test_end_to_end_log_and_accuracy():
    for name in ["traj_straight_00.csv", "traj_turn_00.csv"]:
        path = run_chain(FLIGHTS / name, sigma=10.0)
        lines = open(path).read().strip().split("\n")
        assert lines[0] == "t,az_true,el_true,az_pointing,el_pointing"
        data = np.array([[float(v) for v in l.split(",")] for l in lines[1:]])
        assert data[0, 0] == 0.0 and np.all(np.diff(data[:, 0]) > 0)
        err = tj.angle_between_deg(data[:, 1], data[:, 2], data[:, 3], data[:, 4])
        skip = 150                                            # first 3 s: head swings from 0 to the target
        assert np.sqrt(np.mean(err[skip:] ** 2)) < 0.5, (name, np.sqrt(np.mean(err[skip:] ** 2)))
        assert err[skip:].max() < 2.0
        Path(path).unlink()
        # a head that points the wrong way (az/el convention bug) would be off by a lot
        wrong = tj.angle_between_deg(data[:, 1], data[:, 2], (90 - data[:, 3]) % 360, data[:, 4])
        assert wrong.mean() > 5
