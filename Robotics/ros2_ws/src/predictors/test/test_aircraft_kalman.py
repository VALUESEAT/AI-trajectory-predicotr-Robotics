"""ROS-free tests: python3 -m pytest Robotics/ros2_ws/src/predictors/test/test_aircraft_kalman.py -q"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predictors.aircraft_kalman import AircraftKalman

DT = 0.1     # s between measurements
LEAD = 0.3   # s ahead


def straight_flight(n=300):
    """True positions of an aircraft flying at constant velocity."""
    t = np.arange(n)[:, None] * DT
    return np.array([5000.0, 3000.0, 2000.0]) + t * np.array([120.0, -60.0, 5.0])


def test_first_measurement_is_returned_unchanged():
    kf = AircraftKalman()
    kf.update(0.0, (1000, 2000, 3000))
    assert np.allclose(kf.look_ahead(LEAD), [1000, 2000, 3000])


def test_learns_the_velocity_without_measuring_it():
    kf = AircraftKalman()
    for i, p in enumerate(straight_flight(100)):
        kf.update(i * DT, p)
    assert np.allclose(kf.state[1], [120, -60, 5], atol=0.5)


def test_beats_using_the_raw_measurement():
    truth = straight_flight()
    noisy = truth + np.random.default_rng(0).normal(0.0, 10.0, truth.shape)
    kf = AircraftKalman()
    predicted = []
    for i, z in enumerate(noisy):
        kf.update(i * DT, z)
        predicted.append(kf.look_ahead(LEAD))
    future = truth[53:]                                  # true position 0.3 s (3 steps) later
    kalman_error = np.linalg.norm(np.array(predicted)[50:-3] - future, axis=1).mean()
    raw_error = np.linalg.norm(noisy[50:-3] - future, axis=1).mean()
    assert kalman_error < 0.5 * raw_error


def test_starts_again_when_the_flight_loops():
    kf = AircraftKalman()
    for i, p in enumerate(straight_flight(100)):
        kf.update(i * DT, p)
    kf.update(100 * DT, (-8000, 0, 1000))                # jump of several km in 0.1 s
    assert np.allclose(kf.look_ahead(LEAD), [-8000, 0, 1000])


def test_starts_again_after_a_long_gap():
    kf = AircraftKalman()
    kf.update(0.0, (0, 0, 1000))
    kf.update(0.1, (12, 0, 1000))
    kf.update(5.0, (300, 0, 1000))
    assert np.allclose(kf.look_ahead(LEAD), [300, 0, 1000])
