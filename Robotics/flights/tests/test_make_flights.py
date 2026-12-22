"""Tests for make_flights.py.  Run from the repo root:   python -m pytest Robotics/flights/tests -q"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Robotics/flights/
import make_flights as mf  # noqa: E402

SEEDS = range(20)          # 20 seeds x 5 types = 100 flights checked on every run


@pytest.fixture(scope="module")
def flights():
    return {(k, s): mf.make_flight(k, s) for k in mf.FLIGHT_TYPES for s in SEEDS}


@pytest.mark.parametrize("kind", mf.FLIGHT_TYPES)
def test_every_flight_inside_limits(flights, kind):
    for s in SEEDS:
        problems = mf.check_flight(flights[(kind, s)])
        assert not problems, f"{kind} seed {s}: {problems}"


def test_limits_explicitly(flights):
    """Same rules as check_flight, written out so they are easy to read."""
    for f in flights.values():
        t, x, y, z, vx, vy, vz = f.T
        assert f.shape[1] == 7
        assert t[0] == 0 and np.allclose(np.diff(t), 0.1)
        assert 60 <= t[-1] <= 300
        assert np.hypot(x, y).min() >= 2_000                 # 2 km
        assert np.sqrt(x**2 + y**2 + z**2).max() <= 20_000   # 20 km
        assert 500 <= z.min() and z.max() <= 10_000
        speed = np.sqrt(vx**2 + vy**2 + vz**2)
        assert 60 <= speed.min() and speed.max() <= 250


def test_no_sharp_corners(flights):
    for (k, s), f in flights.items():
        heading = np.arctan2(f[:, 5], f[:, 4])
        rate = np.degrees(np.abs(mf.wrap(np.diff(heading)))) / mf.DT
        assert rate.max() <= 3.0 * 1.02, f"{k} seed {s} turns at {rate.max():.2f} deg/s"


def test_velocity_matches_position(flights):
    for f in flights.values():
        moved = np.diff(f[:, 1:4], axis=0) / mf.DT
        assert np.abs(moved - f[:-1, 4:7]).max() < 0.5


def test_same_seed_same_flight():
    for k in mf.FLIGHT_TYPES:
        assert np.array_equal(mf.make_flight(k, 7), mf.make_flight(k, 7))


def test_different_seed_different_flight():
    for k in mf.FLIGHT_TYPES:
        a, b = mf.make_flight(k, 1), mf.make_flight(k, 2)
        assert a.shape != b.shape or not np.allclose(a, b)


def test_flights_go_in_different_directions(flights):
    """Starting bearings and headings should cover all four quadrants."""
    fl = [flights[("waypoint", s)] for s in SEEDS] + [flights[("straight", s)] for s in SEEDS]
    bearings = [np.arctan2(f[0, 2], f[0, 1]) for f in fl]
    headings = [np.arctan2(f[0, 5], f[0, 4]) for f in fl]
    for angles in (bearings, headings):
        quadrants = set(((np.array(angles) + np.pi) // (np.pi / 2)).astype(int))
        assert len(quadrants) == 4


def test_waypoint_flights_pass_through_waypoints():
    for s in SEEDS:
        f = mf.make_flight("waypoint", s)
        wps = mf.flight_waypoint.last_waypoints[:-1]       # the ones it reached
        assert len(wps) >= 2, f"seed {s} passed only {len(wps)} waypoints"
        for p in wps:
            assert np.hypot(f[:, 1] - p[0], f[:, 2] - p[1]).min() < 1_500


def test_save_and_read_back(tmp_path):
    """Write with write_flight and read with read_flight (Robotics/flights/trajectory.py when present)."""
    f = mf.make_flight("waypoint", 3)
    path = str(tmp_path / "traj_waypoint_99.csv")
    mf.save_flight(path, f)
    with open(path) as fh:
        assert fh.readline().strip() == "t,x,y,z,vx,vy,vz"
    back = mf.load_flight(path)
    assert back.shape == f.shape
    assert np.allclose(back, f, atol=1e-3)
    assert not mf.check_flight(back)


def test_command_line_demo_set(tmp_path):
    assert mf.main(["--out", str(tmp_path)]) == 0
    files = sorted(p.name for p in tmp_path.glob("traj_*.csv"))
    assert len(files) == 10
    assert "traj_waypoint_01.csv" in files and "traj_random_02.csv" in files
    assert mf.check_dir(str(tmp_path)) == 0


def test_train_and_test_seeds_do_not_overlap(tmp_path):
    mf.main(["--out", str(tmp_path), "--batch", "--n-train", "6", "--n-test", "4"])
    seeds = {}
    for part in ("train", "test"):
        rows = np.genfromtxt(tmp_path / part / "manifest.csv", delimiter=",", names=True,
                             dtype=None, encoding=None)
        seeds[part] = {int(s) for s in np.atleast_1d(rows["seed"])}
    assert len(seeds["train"]) == 6 and len(seeds["test"]) == 4
    assert not seeds["train"] & seeds["test"]
