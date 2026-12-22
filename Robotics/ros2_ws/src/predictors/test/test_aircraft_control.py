"""ROS-free tests: python3 -m pytest Robotics/ros2_ws/src/predictors/test/test_aircraft_control.py -q"""
import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predictors.aircraft_control import (MAX_ACC, MAX_GAMMA, MAX_GAMMA_RATE, MAX_TURN, MAX_TURN_ACC, V_MAX,
                                         V_MIN, ClockStepper, FlightModel, gentle_pattern, measure)

DT = 0.1


def fly(model, seconds, dt=DT, each=None):
    """Fly and return the states seen every dt: (t, x, y, z, v, psi, gamma, omega)."""
    out = []
    for _ in range(int(round(seconds / dt))):
        if each:
            each(model)
        model.step(dt)
        out.append((model.t, *model.pos, model.v, model.psi, model.gamma, model.omega))
    return np.array(out)


def test_starts_straight_and_level_at_the_start_state():
    m = FlightModel()
    assert m.pos == [3000.0, -1800.0, 1200.0] and m.v == 160.0
    assert 3400 < m.range() < 3600
    s = fly(m, 5.0)
    assert np.allclose(s[:, 3], 1200.0) and np.allclose(s[:, 4], 160.0)
    assert np.allclose(s[-1, 1:3], [3000.0, -1800.0 + 160.0 * 5.0])     # heading 90 deg = north


def test_positive_turn_is_left_counter_clockwise():
    m = FlightModel()
    m.command(turn_deg_s=10)
    fly(m, 3.0)
    assert m.psi > math.radians(90) and m.pos[0] < 3000.0               # heading north, turned toward west
    m2 = FlightModel()
    m2.command(turn_deg_s=-10)
    fly(m2, 3.0)
    assert m2.psi < math.radians(90) and m2.pos[0] > 3000.0


def test_rate_limits():
    m = FlightModel(x=0.0, y=-3500.0, heading_deg=0.0)                 # well inside the area, flying east
    m.command(speed=300, turn_deg_s=20, climb_m_s=60)
    s = fly(m, 3.0, dt=0.01)
    d = np.diff(s, axis=0) / 0.01
    assert d[:, 4].max() <= MAX_ACC + 1e-6                               # speed
    assert d[:, 7].max() <= MAX_TURN_ACC + 1e-6                          # turn rate
    assert np.abs(d[:, 6]).max() <= MAX_GAMMA_RATE + 1e-6               # flight-path angle
    assert abs(s[0, 7]) < MAX_TURN / 10                                  # no instant jump
    assert s[:, 7].max() <= MAX_TURN + 1e-9 and np.abs(s[:, 6]).max() <= MAX_GAMMA + 1e-9


def test_reversal_takes_about_1_3_s():
    m = FlightModel(x=0.0, y=-3500.0, heading_deg=0.0)
    m.command(turn_deg_s=20)
    fly(m, 2.0)
    m.command(turn_deg_s=-20)
    fly(m, 1.0)
    assert m.omega > -MAX_TURN * 0.99
    fly(m, 0.4)
    assert math.isclose(m.omega, -MAX_TURN, abs_tol=1e-6)


def test_speed_is_limited():
    m = FlightModel()
    m.command(speed=1000)
    assert m.cmd_speed == V_MAX
    m.command(speed=0)
    assert m.cmd_speed == V_MIN
    fly(m, 10.0)
    assert math.isclose(m.v, V_MIN)
    m.command(turn_deg_s=99, climb_m_s=-999)
    assert m.cmd_turn == 20 and m.cmd_climb == -60


def test_sub_steps_do_not_depend_on_the_timer_step():
    a, b = FlightModel(), FlightModel()
    for m in (a, b):
        m.command(speed=250, turn_deg_s=12, climb_m_s=30)
    fly(a, 6.0, dt=0.1)
    fly(b, 6.0, dt=0.01)
    assert np.allclose(a.pos, b.pos, atol=1e-6)


def check_inside(m, cmd, seconds=240.0):
    states = []

    def each(model):
        model.command(**cmd)
        states.append(model.safety)
    s = fly(m, seconds, each=each)
    r = np.hypot(s[:, 1], s[:, 2])
    assert r.min() > m.min_range and r.max() < m.max_range, (r.min(), r.max())
    assert s[:, 3].min() > m.min_alt and s[:, 3].max() < m.max_alt, (s[:, 3].min(), s[:, 3].max())
    return states


def test_stays_inside_flying_straight_out_fast_and_climbing():
    states = check_inside(FlightModel(x=3500.0, y=0.0, heading_deg=0.0), dict(speed=300, turn_deg_s=0, climb_m_s=60))
    assert any("too far" in s for s in states) and any("too high" in s for s in states)


def test_stays_inside_flying_at_the_head_and_diving():
    states = check_inside(FlightModel(x=3500.0, y=0.0, heading_deg=180.0), dict(speed=300, turn_deg_s=0, climb_m_s=-60))
    assert any("too close" in s for s in states) and any("too low" in s for s in states)


def test_stays_inside_under_random_commands():
    rng = random.Random(3)
    for _ in range(5):
        m = FlightModel()
        for _ in range(30):
            check_inside(m, dict(speed=rng.uniform(80, 300), turn_deg_s=rng.uniform(-20, 20),
                                 climb_m_s=rng.uniform(-60, 60)), seconds=rng.uniform(1, 8))


def test_no_override_in_the_middle_of_the_area():
    m = FlightModel(x=0.0, y=-3500.0, heading_deg=0.0, z=1500.0)
    m.command(turn_deg_s=3)
    fly(m, 5.0)
    assert m.safety == ""


def test_reset_restores_the_start():
    m = FlightModel()
    m.command(speed=250, turn_deg_s=-15, climb_m_s=20)
    fly(m, 10.0)
    m.reset()
    assert m.pos == [3000.0, -1800.0, 1200.0] and m.omega == 0.0 and m.cmd_turn == 0.0 and m.t == 0.0


def test_clock_gives_0_1_s_steps_and_handles_start_and_jumps():
    c = ClockStepper()
    assert c.update(0.0) == ("wait", 0.0)                # sim clock not started
    assert c.update(5.0)[0] == "start"
    ts, model = [5.0], FlightModel()
    for k in range(1, 51):
        what, dt = c.update(5.0 + k * 0.1)
        assert what == "step" and math.isclose(dt, 0.1, abs_tol=1e-9)
        model.step(dt)
        ts.append(5.0 + k * 0.1)
    assert np.allclose(np.diff(ts), 0.1) and math.isclose(model.t, 5.0, abs_tol=1e-9)
    assert c.update(10.0)[0] == "wait"                   # no time passed
    assert c.update(2.0)[0] == "reset"                   # clock went back (world reset)
    assert c.update(2.1)[0] == "step"
    assert c.update(60.0)[0] == "jump"                   # long gap: not flown through
    assert c.update(60.1)[0] == "step"


def test_measured_noise_statistics():
    rng = random.Random(42)
    p = (3000.0, -1800.0, 1200.0)
    e = np.array([measure(p, 10.0, rng) for _ in range(20000)]) - p
    assert np.all(np.abs(e.mean(axis=0)) < 0.3)
    assert np.allclose(e.std(axis=0), 10.0, rtol=0.03)
    assert abs(np.corrcoef(e.T)[0, 1]) < 0.03
    again = random.Random(42)
    assert measure(p, 10.0, again) == measure(p, 10.0, random.Random(42))


def test_gentle_pattern_is_inside_the_limits_and_stays_in_the_area():
    for t in np.arange(0, 120, 0.5):
        sp, tu, cl = gentle_pattern(t)
        assert 80 <= sp <= 300 and abs(tu) <= 20 and abs(cl) <= 60
    m = FlightModel()
    s = fly(m, 300.0, each=lambda mm: mm.command(*gentle_pattern(mm.t)))
    r = np.hypot(s[:, 1], s[:, 2])
    assert r.min() > 1500 and r.max() < 6000 and s[:, 3].min() > 300 and s[:, 3].max() < 3000
