"""Tests of the presentation window's drawing code (no ROS, no display needed)."""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predictors.presentation_view import PresentationView  # noqa: E402


def feed(view, seconds=40, noise=10.0, predict=True):
    rng = random.Random(1)
    for i in range(int(seconds * 10)):
        t = i * 0.1
        true = (-8000.0 + 150.0 * t, 6000.0, 3000.0)                 # a straight flight at 150 m/s
        view.set_head(math.atan2(true[1], true[0]), math.atan2(true[2], math.hypot(true[0], true[1])))
        view.add_true(t, true)
        view.add_measured(t, tuple(c + rng.gauss(0, noise) for c in true))
        view.add_predicted(t, (true[0] + 150.0 * view.lead, true[1], true[2]) if predict else true)


def test_renders_nothing_before_data():
    assert PresentationView("Kalman", 0.3).render() is None


def test_perfect_predictions_show_zero_error_and_a_perfect_head():
    v = PresentationView("Kalman", 0.3)
    feed(v)
    img = v.render()
    assert img is not None and img.shape[2] == 3 and img.shape[0] > 300
    assert "0.000" in v.headline.get_text()                         # the head points exactly at the aircraft
    assert "prediction error 0.0 m" in v.subline.get_text()
    assert "raw radar" in v.e_text.get_text()


def test_no_predictor_mode_has_no_lead():
    v = PresentationView("no predictor", 0.0)
    feed(v, predict=False)
    assert v.render() is not None
    assert "raw radar" in v.subline.get_text() and "aim point" in v.e_text.get_text()


def test_aim_trace_skips_the_first_swing():
    v = PresentationView("AI", 0.3)
    v.set_head(0.0, 0.0)                                              # head pointing East, aircraft far to the North: not locked on
    v.add_true(0.0, (0.0, 9000.0, 3000.0))
    assert math.isnan(v.aim[-1][0])
    v.set_head(math.pi / 2, math.atan2(3000.0, 9000.0))               # now exactly on it
    v.add_true(0.1, (0.0, 9000.0, 3000.0))
    assert not math.isnan(v.aim[-1][1])


def test_accuracy_percent():
    from predictors.presentation_view import accuracy_percent
    assert accuracy_percent([1.0, 5.0, 19.9, 25.0], tol_m=20.0) == 75.0
    assert math.isnan(accuracy_percent([]))


def test_accuracy_shown_perfect_for_perfect_predictions_and_lower_for_raw_radar():
    v = PresentationView("Kalman", 0.3)
    feed(v)
    v.render()
    assert v.accuracy == 100.0 and "accuracy 100%" in v.headline.get_text()
    assert 50.0 < v.raw_accuracy < 90.0          # 10 m noise per axis: about 74% of raw points within 20 m
    assert "within 20 m" in v.e_text.get_text()
