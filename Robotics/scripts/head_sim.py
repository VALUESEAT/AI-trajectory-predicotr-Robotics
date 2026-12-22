#!/usr/bin/env python3
"""Offline head simulation (Jasim): how well does the Gazebo head keep pointing at the aircraft? No ROS, no Gazebo.

A velocity-controlled pan-tilt head (joint speed limit 1.0 rad/s) is integrated at 100 Hz. Radar points come at
10 Hz with 10 m noise; Marwa's Kalman filter (predictors/aircraft_kalman.py) predicts lead_s ahead; the steering
code is the same as the predictive_tracker node (predictors/head_control.py), run at 20 Hz. The old controller aims at the
prediction itself; the new one glides the prediction to (now + aim) along the measured rate. The joints answer a
speed command with a small lag (JOINT_TAU_S) and the predictions reach the head DELAY_S after their measurement.

NOW error = angle between where the head points and where the aircraft really is, every 0.01 s, after a 5 s lock-on.

  python3 Robotics/scripts/head_sim.py                 # old vs new controller, all flight types (table)
  python3 Robotics/scripts/head_sim.py --sweep         # also: try gains, filter times and steering leads
  python3 Robotics/scripts/head_sim.py --per-type 3    # fewer flights per type (faster)
Flights: Robotics/flights/trajectories/test/traj_<type>_NNN.csv; types without files are skipped. "flyby" is
built in: straight passes 1.5-3 km from the head at 250 m/s (the fastest the head ever has to turn).
"""
import argparse
import glob
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws/src/predictors"))
from predictors.aircraft_kalman import AircraftKalman  # noqa: E402
from predictors.head_control import HeadController, look_angles, wrap, TILT_MIN, TILT_MAX  # noqa: E402

HEAD = np.array([0.0, 0.0, 0.35])
DT = 0.01            # plant step
CTRL_EVERY = 5       # controller at 20 Hz
JOINT_TAU_S = 0.03   # joint speed answers the command with this time constant
DELAY_S = 0.02       # measurement -> prediction -> tracker
NOISE_M = 10.0
WARMUP_S = 5.0
FLIGHTS = ROOT / "flights/trajectories/test"
TYPES = ("turn", "straight", "climb", "waypoint", "random", "extreme", "near")


def flyby(seed):
    rng = np.random.default_rng(seed)
    d, h, v = rng.uniform(1500, 3000), rng.uniform(300, 1500), 250.0
    az = rng.uniform(-math.pi, math.pi)
    t = np.arange(0, 40, 0.1)
    s = (t - 20) * v
    u = np.array([math.cos(az), math.sin(az)])
    n = np.array([-u[1], u[0]])
    xy = n[None, :] * d + s[:, None] * u[None, :]
    return t, np.column_stack([xy, np.full_like(t, h)])


def load(path):
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    return d[:, 0], d[:, 1:4]


def flight_set(per_type):
    out = []
    for ty in TYPES:
        files = sorted(glob.glob(str(FLIGHTS / f"traj_{ty}_*.csv")))[:per_type]
        out += [(ty, Path(f).stem, *load(f)) for f in files]
    out += [("flyby", f"flyby_{i}", *flyby(i)) for i in range(per_type)]
    return out


def kalman_states(t, p, seed):
    """Filter state (position, velocity) after each 10 Hz noisy measurement."""
    rng = np.random.default_rng(seed)
    kf = AircraftKalman(NOISE_M)
    states = []
    for tk, pk in zip(t, p):
        kf.update(tk, pk + rng.normal(0, NOISE_M, 3))
        states.append((kf.state[0].copy(), kf.state[1].copy()))
    return states


def simulate(t, p, states, lead, kp, ff, tau, max_s=None, aim=0.0):
    """NOW errors (degrees) of one run."""
    ctl = HeadController(kp=kp, feed_forward=ff, ff_tau_s=tau, goal_lead_s=lead, aim_ahead_s=aim)
    end = t[-1] if max_s is None else min(t[-1], t[0] + max_s)
    times = np.arange(t[0], end, DT)
    truth = np.column_stack([np.interp(times, t, p[:, i]) for i in range(3)]) - HEAD
    pan, tilt = look_angles(*(p[0] - HEAD))          # start pointing roughly at it (lock-on is skipped anyway)
    vp = vt = cp = ct = 0.0
    k = 0
    errs = []
    a = DT / (JOINT_TAU_S + DT)
    for i, tn in enumerate(times):
        while k < len(t) and t[k] + DELAY_S <= tn + 1e-9:
            pos, vel = states[k]
            ctl.set_goal(t[k], *look_angles(*(pos + vel * lead - HEAD)))
            k += 1
        if i % CTRL_EVERY == 0:
            c = ctl.command(tn, pan, tilt)
            if c is not None:
                cp, ct = c
        vp += a * (cp - vp)
        vt += a * (ct - vt)
        pan = wrap(pan + vp * DT)
        tilt = min(max(tilt + vt * DT, TILT_MIN), TILT_MAX)
        if tn - t[0] >= WARMUP_S:
            x, y, z = truth[i]
            u = np.array([x, y, z]) / math.sqrt(x * x + y * y + z * z)
            h = (math.cos(tilt) * math.cos(pan), math.cos(tilt) * math.sin(pan), math.sin(tilt))
            errs.append(math.degrees(math.acos(max(-1.0, min(1.0, u @ h)))))
    return np.array(errs)


def score(flights, cache, lead, kp, ff, tau, max_s=None, aim=0.0):
    """{type: (rms, p95, max)} and overall rms."""
    by = {}
    for ty, name, t, p in flights:
        by.setdefault(ty, []).append(simulate(t, p, cache[name], lead, kp, ff, tau, max_s, aim))
    res = {ty: (math.sqrt(np.mean(np.concatenate(e) ** 2)), np.percentile(np.concatenate(e), 95), np.concatenate(e).max())
           for ty, e in by.items()}
    allv = np.concatenate([np.concatenate(e) for e in by.values()])
    return res, math.sqrt(np.mean(allv ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-type", type=int, default=5)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--kp", type=float, default=6.0)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--lead", type=float, default=0.1, help="steering lead of the predictor (s)")
    ap.add_argument("--aim", type=float, default=0.0, help="the new head aims this far ahead of now (s)")
    a = ap.parse_args()
    flights = flight_set(a.per_type)
    cache = {name: kalman_states(t, p, i) for i, (_, name, t, p) in enumerate(flights)}
    print(f"{len(flights)} flights: " + ", ".join(sorted({f[0] for f in flights})))

    if a.sweep:
        sub = max(1, a.per_type // 2)
        tune = [f for f in flights if int(f[1].split("_")[-1]) <= sub]
        print(f"\nSweep on {len(tune)} flights (first 90 s each): overall NOW RMS (deg)")
        for kp in (2, 4, 6, 8, 10):
            for tau in (0.2, 0.3, 0.5, 1.0):
                _, o = score(tune, cache, a.lead, kp, True, tau, 90)
                print(f"  kp {kp:4.1f} ff tau {tau:3.1f} s lead {a.lead:.2f} s: {o:.4f}")
        print("Steering lead (new controller, kp %.1f tau %.1f): the head aims at now + aim, gliding the"
              " prediction back from its lead" % (a.kp, a.tau))
        for lead in (0.0, 0.1, 0.2, 0.3):
            for aim in (0.0, 0.03, 0.1):
                _, o = score(tune, cache, lead, a.kp, True, a.tau, 90, aim)
                print(f"  prediction lead {lead:.2f} s, aim {aim:.2f} s ahead: {o:.4f}")
        print("Steering lead (old controller, kp 2, no feed-forward):")
        for lead in (0.3, 0.5, 0.7):
            _, o = score(tune, cache, lead, 2.0, False, a.tau, 90)
            print(f"  lead {lead:.2f} s: {o:.4f}")

    old, o_all = score(flights, cache, 0.3, 2.0, False, a.tau)
    new, n_all = score(flights, cache, a.lead, a.kp, True, a.tau, None, a.aim)
    print(f"\nNOW error, degrees (RMS / 95th percentile / max), after {WARMUP_S:g} s lock-on")
    print(f"old: kp 2, no feed-forward, lead 0.3 s | new: kp {a.kp:g}, feed-forward tau {a.tau:g} s, lead {a.lead:g} s, aim {a.aim:g} s ahead")
    print(f"| flights | old RMS | old p95 | old max | new RMS | new p95 | new max |")
    print(f"|---|---|---|---|---|---|---|")
    for ty in old:
        n = sum(1 for f in flights if f[0] == ty)
        print(f"| {ty} ({n}) | {old[ty][0]:.3f} | {old[ty][1]:.3f} | {old[ty][2]:.3f} | "
              f"{new[ty][0]:.3f} | {new[ty][1]:.3f} | {new[ty][2]:.3f} |")
    print(f"| all | {o_all:.3f} | | | {n_all:.3f} | | |")


if __name__ == "__main__":
    main()
