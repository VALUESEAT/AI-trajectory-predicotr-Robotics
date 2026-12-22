"""ROS-free tests of the demo maths: python -m pytest Robotics/ros2_ws/src/predictors/test -q"""
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
from predictors import chase_camera as cc  # noqa: E402
from predictors import demo_pointing as dp  # noqa: E402
from predictors import head_control as hc  # noqa: E402
from predictors import scene_labels as sl  # noqa: E402
from predictors import smooth_aircraft_relay as sr  # noqa: E402


def _offsets(aircraft):
    """Vertical and sideways angle of the aircraft and of the head from the view centre, seen from the camera."""
    cam, q = cc.chase_pose(aircraft)
    rot = R.from_quat(q)

    def up_angle(p):
        v = rot.inv().apply(np.subtract(p, cam))       # camera frame: x forward, z up
        return math.degrees(math.atan2(v[2], v[0])), math.degrees(math.atan2(v[1], v[0]))
    return cam, up_angle(aircraft), up_angle(cc.HEAD_POS)


def test_chase_camera_frames_head_bottom_aircraft_top():
    for rng in (1500.0, 3000.0, 9000.0, 20000.0):
        for az in np.linspace(-3, 3, 7):
            for el_deg in (3, 15, 30, 45, 55, 60, 75):
                el = math.radians(el_deg)
                a = (rng * math.cos(el) * math.cos(az), rng * math.cos(el) * math.sin(az), rng * math.sin(el))
                cam, (a_up, a_side), (h_up, h_side) = _offsets(a)
                assert -cc.HALF_VFOV_DEG < h_up < 0 and abs(h_side) < 1e-6      # head: lower half, centred
                assert abs(a_side) < 1e-6                                       # aircraft straight ahead
                assert a_up > h_up                                              # aircraft above the head
                if el_deg <= 45:                                                # approved framing: plane in view up to 45 deg
                    assert a_up < cc.HALF_VFOV_DEG                              # aircraft in frame too
                assert cam[2] > 0.1                                             # camera above the ground


def test_chase_camera_is_behind_the_head():
    cam, _, _ = _offsets((5000.0, 0.0, 300.0))
    assert cam[0] < -2.0 and cam[2] > cc.HEAD_POS[2]   # aircraft to the East: camera West of and above the head


def test_chase_direction_is_smoothed_but_snaps_on_jumps():
    d = cc.SmoothDirection(tau_s=0.6)
    d.update((3000.0, 0.0, 1000.0), 0.2)
    u0 = d.u
    d.update((3000.0, 300.0, 1000.0), 0.2)                   # ~5.4 deg sideways: moves only part of the way
    step = math.degrees(math.acos(min(1.0, sum(a * b for a, b in zip(u0, d.u)))))
    assert 0.5 < step < 3.0
    d.update((-3000.0, 0.0, 1000.0), 0.2)                    # reset to the other side: straight there
    assert d.u[0] < -0.9


def test_head_feed_forward_tracks_a_steady_turn_without_lag():
    """A target sweeping at 0.3 rad/s: kp alone trails by rate/kp, feed-forward removes that."""
    def run(ff):
        c = hc.HeadController(kp=6.0, feed_forward=ff)
        pan, t = 0.0, 0.0
        for i in range(400):                          # 20 s at 20 Hz control, goals at 10 Hz
            t = i * 0.05
            if i % 2 == 0:
                c.set_goal(t, 0.3 * t, 0.2)
            pan += c.command(t, pan, 0.2)[0] * 0.05
        return abs(hc.wrap(0.3 * (t + 0.05) - pan))
    assert run(False) > 0.04                         # ~0.3 / 6 rad behind
    assert run(True) < 0.005


def test_head_rate_unwraps_across_pi():
    c = hc.HeadController()
    c.set_goal(0.0, math.pi - 0.01, 0.1)
    c.set_goal(0.1, -math.pi + 0.01, 0.1)             # crossed +-pi going CCW: +0.2 rad/s, not -62
    assert 0.0 < c.rate[0] < 0.2 + 1e-9
    assert abs(c.command(0.1, math.pi - 0.01, 0.1)[0]) <= 1.0


def test_head_commands_are_clamped():
    c = hc.HeadController(kp=50.0)
    c.set_goal(0.0, 2.0, 1.0)
    pv, tv = c.command(0.0, 0.0, 0.0)
    assert pv == 1.0 and tv == 1.0


def test_head_glides_prediction_back_to_now():
    c = hc.HeadController(goal_lead_s=0.3)              # predictions are 0.3 s ahead; aim at now
    c.set_goal(0.0, 0.0, 0.0)
    c.set_goal(0.1, 0.1, 0.0)                           # 1 rad/s, filtered
    pan, _ = c.aim(0.1)
    assert pan < 0.1                                    # aims behind the 0.3 s-ahead prediction


def test_look_angles_point_at_aircraft():
    pan, tilt = dp.look_angles(1000.0, 1000.0, 1000.0)
    assert abs(pan - math.pi / 4) < 1e-9
    assert abs(tilt - math.atan2(1000.0, math.hypot(1000.0, 1000.0))) < 1e-9


def test_angle_between_identical_directions_is_zero():
    u = dp.unit(3.0, 4.0, 5.0)
    assert dp.angle_deg(u, u) < 1e-6


def test_ahead_score_uses_path_when_published():
    s = dp.AheadScore(lead_s=0.1, ahead_s=1.0)
    s.add_prediction(0.0, (1000.0, 0.0, 0.0))
    assert s.score(0.1, (1000.0, 0.0, 0.0)) < 1e-6      # point prediction 0.1 s ahead
    pts = [(0.1 * (i + 1), (1000.0 + 10.0 * (i + 1), 0.0, 0.0)) for i in range(30)]
    s.add_path(1.0, pts)
    assert s.horizon == 1.0 and s.from_path
    assert s.score(1.5, (1000.0, 0.0, 0.0)) is None     # nothing said about t = 1.5
    assert s.score(2.0, (1100.0, 0.0, 0.0)) < 1e-6      # the path point at 1.0 s


def test_point_at_interpolates():
    pts = [(0.1, (0.0, 0.0, 0.0)), (0.2, (10.0, 0.0, 0.0))]
    assert abs(dp.point_at(pts, 0.15)[0] - 5.0) < 1e-9 and dp.point_at(pts, 9.0)[0] == 10.0


def test_prediction_words():
    assert sl.prediction_word("AI") == "AI-PREDICTION"
    assert sl.prediction_word("Kalman") == "KALMAN-PREDICTION"
    assert sl.prediction_word("no predictor") == "AIM-POINT"
    assert " " not in sl.prediction_word("no predictor")


def test_smooth_relay_glides_and_snaps():
    g = sr.Glide()
    g.add(0.0, (0.0, 0.0, 1000.0))
    g.add(0.1, (20.0, 0.0, 1000.0))                    # 200 m/s East
    assert abs(g.at(0.15)[0] - 30.0) < 1e-9            # carried on between samples
    assert abs(g.at(5.0)[0] - (20.0 + 200.0 * 0.3)) < 1e-9   # but not further than 0.3 s
    q = g.orientation()
    assert abs(q[3] - 1.0) < 1e-9                      # nose East: identity
    g.add(0.2, (3000.0, -1800.0, 1200.0))              # Reset: jump of km
    assert g.at(0.25) == (3000.0, -1800.0, 1200.0)     # snapped, no slide
