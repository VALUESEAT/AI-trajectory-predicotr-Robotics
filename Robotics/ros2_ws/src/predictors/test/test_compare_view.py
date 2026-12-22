"""Tests of the AI-vs-Kalman compare window (no ROS, no display needed)."""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predictors.compare_view import CompareView  # noqa: E402


def feed(view, seconds=40, ai_noise=0.0, kalman_noise=5.0):
    rng = random.Random(3)
    for i in range(int(seconds * 10)):
        t = i * 0.1
        true = lambda s: (-8000.0 + 150.0 * s, 6000.0, 3000.0)       # a straight flight at 150 m/s
        view.add_true(t, true(t))
        view.add("raw radar", t, tuple(c + rng.gauss(0, 10.0) for c in true(t)))
        ahead = true(t + view.lead)
        view.add("AI", t, tuple(c + rng.gauss(0, ai_noise) for c in ahead) if ai_noise else ahead)
        view.add("Kalman", t, tuple(c + rng.gauss(0, kalman_noise) for c in ahead))


def test_nothing_before_data():
    assert CompareView().render() is None


def test_each_prediction_is_scored_once_against_the_position_lead_seconds_later():
    v = CompareView(lead_s=0.3)
    feed(v)
    v.render()
    v.render()                                                   # rendering twice must not score twice
    s = v.summary()
    assert s["AI"][0] < 1e-6 and s["AI"][1] == 100.0             # perfect predictions: 0 m, 100 %
    assert s["AI"][2] == s["Kalman"][2] > 300                    # same number of predictions scored
    assert 0.0 < s["Kalman"][0] < s["raw radar"][0]              # 5 m noise beats 10 m noise
    assert 50.0 < s["raw radar"][1] < 90.0
    assert "AI 100%" in v.headline.get_text() and "AI closer" in v.headline.get_text()


def test_equal_predictors_are_called_about_equal():
    v = CompareView(lead_s=0.3)
    feed(v, ai_noise=0.0, kalman_noise=0.0)
    v.render()
    assert "about equal" in v.headline.get_text()
    assert math.isfinite(v.summary()["Kalman"][0])
