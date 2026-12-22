import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
import trajectory as tj

SAMPLES = Path(__file__).parents[1] / "trajectories"


def test_samples_read_and_are_consistent():
    for f in ["traj_straight_00.csv", "traj_turn_00.csv"]:
        t, pos, vel = tj.read_flight(SAMPLES / f)
        assert np.allclose(np.diff(t), 0.1, atol=1e-6)
        # velocity matches the position changes
        num = np.diff(pos, axis=0) / 0.1
        assert np.abs(num - vel[:-1]).max() < 0.1 * np.linalg.norm(vel, axis=1).max()
        speed = np.linalg.norm(vel, axis=1)
        assert 60 <= speed.min() and speed.max() <= 250
        d = np.linalg.norm(pos, axis=1)
        assert 2000 <= d.min() and d.max() <= 20000, (f, d.min(), d.max())
        assert 500 <= pos[:, 2].min() and pos[:, 2].max() <= 10000


def test_az_el_known_directions():
    az, el = tj.az_el([[0, 10, 0], [10, 0, 0], [0, -10, 0], [-10, 0, 0], [0, 10, 10]])
    assert np.allclose(az, [0, 90, 180, 270, 0])
    assert np.allclose(el, [0, 0, 0, 0, 45])


def test_angle_between_wraps():
    assert np.isclose(tj.angle_between_deg(359, 0, 1, 0), 2.0)
    assert np.isclose(tj.angle_between_deg(10, 0, 10, 0), 0.0)
    assert np.isclose(tj.angle_between_deg(0, 0, 0, 90), 90.0)


def test_pan_tilt_round_trip():
    pos = np.array([[3000.0, 4000.0, 1000.0], [-2000.0, 5000.0, 800.0], [-3000.0, -1000.0, 2000.0]])
    pan, tilt = tj.pan_tilt_from_enu(pos)
    az, el = tj.az_el_from_pan_tilt(pan, tilt)
    az2, el2 = tj.az_el(pos)
    assert np.allclose(tj.angle_between_deg(az, el, az2, el2), 0, atol=1e-6)


def test_bistatic_matches_finite_difference():
    tx = np.array([-30000.0, 20000.0, 0.0])
    pos = np.array([[5000.0, 6000.0, 3000.0]])
    vel = np.array([[-90.0, 120.0, 0.0]])
    lam = tj.C / 100e6
    r0, fd = tj.bistatic(pos, vel, tx, lam)
    r1, _ = tj.bistatic(pos + vel * 0.01, vel, tx, lam)
    assert np.isclose(fd[0], -(r1[0] - r0[0]) / 0.01 / lam, rtol=1e-3)
    # target on the baseline-ish: bistatic range ~ 0 for a point between tx and rx
    r, _ = tj.bistatic([[-15000.0, 10000.0, 0.0]], [[0, 0, 0]], tx, lam)
    assert abs(r[0]) < 1.0
