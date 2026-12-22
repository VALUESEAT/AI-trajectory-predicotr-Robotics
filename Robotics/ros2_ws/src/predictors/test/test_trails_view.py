"""Tests of the Trails view drawing code (no ROS, no display needed)."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predictors.aircraft_kalman import AircraftKalman  # noqa: E402
from predictors.trails_view import TrailsView  # noqa: E402


def feed(view, seconds=30, noise=10.0, ai_offset=0.0):
    """A turning flight; 'Kalman' is the real filter; 'AI' is the same forecast shifted by ai_offset metres."""
    import math
    rng, kf = random.Random(2), AircraftKalman(noise)
    for i in range(int(seconds * 10)):
        t = i * 0.1
        a = 0.03 * t
        true = (-6000.0 + 150.0 * math.sin(a) / 0.03, 4000.0 - 150.0 * math.cos(a) / 0.03, 2500.0)
        m = tuple(c + rng.gauss(0, noise) for c in true)
        kf.update(t, m)
        view.add_true(t, true)
        view.add_point("raw radar", t, m)
        k = tuple(kf.look_ahead(view.lead))
        view.add_point("Kalman", t, k)
        view.add_point("AI", t, (k[0] + ai_offset, k[1], k[2]))
        view.add_path("Kalman", t, [(0.1 * j, tuple(kf.look_ahead(0.1 * j))) for j in range(1, 11)])
        view.add_path("AI", t, [(0.1 * j, tuple(kf.look_ahead(0.1 * j))) for j in range(1, 11)])


def test_nothing_before_data():
    assert TrailsView().render() is None


def test_renders_three_panels_and_scores():
    v = TrailsView(lead_s=0.1)
    feed(v)
    img = v.render()
    assert img is not None and img.shape[2] == 3
    s = v.score.summary()
    assert s["Kalman"][0] < s["raw radar"][0]                   # the filter beats the raw points
    assert "Kalman" in v.headline.get_text() and "AI" in v.headline.get_text()
    for name in ("raw radar", "Kalman", "AI"):
        assert v.ax[name].get_title(loc="left")


def test_worse_predictor_scores_worse():
    v = TrailsView(lead_s=0.1)
    feed(v, ai_offset=60.0)                                     # the "AI" is 60 m off
    v.render()
    s = v.score.summary()
    assert s["AI"][0] > s["Kalman"][0] + 40 and s["AI"][1] < s["Kalman"][1]


def test_works_without_forecast_paths():
    v = TrailsView()
    feed(v)
    v.paths["AI"].clear()                                       # old single-lead AI model: no path
    assert v.render() is not None
