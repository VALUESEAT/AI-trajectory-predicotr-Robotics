#!/usr/bin/env python3
"""
make_flights.py - seeded flight-path generator (Project B, Sprint 1)
Owner: Rafay Qureshi

Creates simulated aircraft flights as CSV files for the pan-tilt tracker.

Format (see Robotics/flights/README.md):
    columns  t,x,y,z,vx,vy,vz
    steps    0.1 s
    frame    ENU metres (x = East, y = North, z = Up), origin = the pan-tilt head
    names    traj_<type>_<NN>.csv

How a flight is made:
    A simple aircraft model is flown by a "pilot" that gives commands
    (turn rate, speed, altitude). The model limits how fast the plane can
    turn, roll into a turn, speed up and climb, so there are no instant
    sharp corners. For the main type, "waypoint", the pilot picks random
    waypoints and steers smoothly from one to the next.

    Every random number comes from numpy's generator seeded with `seed`,
    so the same seed always gives exactly the same flight.

Usage:
    python Robotics/flights/make_flights.py                  # 10 demo flights -> Robotics/flights/trajectories/
    python Robotics/flights/make_flights.py --plot           # same, plus a PNG plot per flight
    python Robotics/flights/make_flights.py --batch          # 500 train + 100 test flights (Sprint 2)
    python Robotics/flights/make_flights.py --check DIR      # check every traj_*.csv in DIR
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "trajectories")

COLUMNS = ["t", "x", "y", "z", "vx", "vy", "vz"]
DT = 0.1  # s

# ---- limits from the task ------------------------------------------------
RANGE_MIN = 2_000.0     # m, closest the aircraft may come to the head
RANGE_MAX = 20_000.0    # m, farthest the aircraft may be from the head
ALT_MIN = 500.0         # m
ALT_MAX = 10_000.0      # m
SPEED_MIN = 60.0        # m/s (3D speed)
SPEED_MAX = 250.0       # m/s
DUR_MIN = 60.0          # s
DUR_MAX = 300.0         # s

# ---- aircraft model limits (keep turns smooth) ---------------------------
MAX_TURN_RATE = np.radians(3.0)    # rad/s; 3 deg/s is a "standard rate" turn
MAX_TURN_ACCEL = np.radians(1.5)   # rad/s^2; how fast the plane rolls into a turn
MAX_ACCEL = 3.0                    # m/s^2, horizontal speed change
MAX_VZ = 12.0                      # m/s, climb / descent rate
MAX_VZ_ACCEL = 1.5                 # m/s^2

# Safer inner box used when *planning* flights, so the real path stays inside the limits.
PLAN_RANGE = (5_000.0, 16_000.0)
PLAN_ALT = (1_200.0, 8_800.0)
PLAN_SPEED = (80.0, 235.0)

FLIGHT_TYPES = ["straight", "turn", "climb", "waypoint", "random"]
MAX_ATTEMPTS = 500


# =========================================================================
# Small helpers
# =========================================================================
def wrap(a):
    """Wrap an angle to [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def seg_dist_to_origin(p, q):
    """Shortest horizontal distance from the origin to the segment p-q."""
    p, q = np.asarray(p[:2], float), np.asarray(q[:2], float)
    d = q - p
    L2 = float(d @ d)
    s = 0.0 if L2 == 0 else np.clip(-(p @ d) / L2, 0.0, 1.0)
    return float(np.hypot(*(p + s * d)))


# =========================================================================
# Aircraft model
# =========================================================================
class Aircraft:
    """Point-mass aircraft with limited turn rate, roll-in, acceleration and climb."""

    def __init__(self, pos, heading, speed, max_turn_rate=MAX_TURN_RATE, turn_rate=0.0):
        self.pos = np.array(pos, float)
        self.psi = float(heading)          # heading, rad, counter-clockwise from East
        self.r = float(turn_rate)          # current turn rate, rad/s
        self.s = float(speed)              # horizontal speed, m/s
        self.vz = 0.0
        self.max_r = float(max_turn_rate)

    def velocity(self):
        return np.array([self.s * np.cos(self.psi), self.s * np.sin(self.psi), self.vz])

    def step(self, r_cmd, s_cmd, z_cmd):
        """Move one time step toward the commanded turn rate, speed and altitude."""
        r_cmd = np.clip(r_cmd, -self.max_r, self.max_r)
        self.r += np.clip(r_cmd - self.r, -MAX_TURN_ACCEL * DT, MAX_TURN_ACCEL * DT)
        self.s += np.clip(s_cmd - self.s, -MAX_ACCEL * DT, MAX_ACCEL * DT)
        vz_cmd = np.clip((z_cmd - self.pos[2]) / 25.0, -MAX_VZ, MAX_VZ)
        self.vz += np.clip(vz_cmd - self.vz, -MAX_VZ_ACCEL * DT, MAX_VZ_ACCEL * DT)
        v = self.velocity()                 # velocity recorded with this row
        self.pos = self.pos + v * DT        # so (x[i+1]-x[i])/dt == vx[i]
        self.psi = wrap(self.psi + self.r * DT)
        return v


def heading_to_rate(psi_now, psi_want, gain=0.5):
    """Turn-rate command that steers smoothly toward a wanted heading."""
    return gain * wrap(psi_want - psi_now)


def fly(ac, pilot, duration):
    """Run the aircraft for `duration` seconds. Returns an (N, 7) array."""
    n = int(round(duration / DT)) + 1
    out = np.empty((n, 7))
    for i in range(n):
        t = i * DT
        r_cmd, s_cmd, z_cmd = pilot(t, ac)
        p = ac.pos.copy()
        v = ac.step(r_cmd, s_cmd, z_cmd)
        out[i] = [round(t, 1), *p, *v]
    return out


# =========================================================================
# Flight types. Each takes a numpy Generator and returns an (N, 7) array.
# =========================================================================
def _random_start(rng):
    bearing = rng.uniform(-np.pi, np.pi)
    rng_m = rng.uniform(*PLAN_RANGE)
    z = rng.uniform(*PLAN_ALT)
    return np.array([rng_m * np.cos(bearing), rng_m * np.sin(bearing), z])


def _line_through_area(rng, speed):
    """Start point + heading for a straight line that crosses the area without
    passing close to the head, and how long it stays inside."""
    psi = rng.uniform(-np.pi, np.pi)                     # direction of flight
    d_perp = rng.uniform(3_500.0, 12_000.0) * rng.choice([-1, 1])
    n = np.array([-np.sin(psi), np.cos(psi)])            # unit normal to the track
    half = np.sqrt(18_500.0 ** 2 - d_perp ** 2)          # half chord inside 18.5 km
    along = rng.uniform(-half, half * 0.2)               # where on the line we start
    start_xy = d_perp * n + along * np.array([np.cos(psi), np.sin(psi)])
    max_dur = (half - along) / speed
    return start_xy, psi, max_dur


def flight_straight(rng):
    """Straight and level, constant velocity."""
    speed = rng.uniform(*PLAN_SPEED)
    xy, psi, max_dur = _line_through_area(rng, speed)
    z = rng.uniform(*PLAN_ALT)
    dur = min(rng.uniform(90.0, DUR_MAX), max_dur)
    ac = Aircraft([*xy, z], psi, speed)
    return fly(ac, lambda t, a: (0.0, speed, z), dur)


def flight_climb(rng):
    """Straight line while climbing or descending to a new altitude."""
    speed = rng.uniform(*PLAN_SPEED)
    xy, psi, max_dur = _line_through_area(rng, speed)
    z0 = rng.uniform(*PLAN_ALT)
    dz = rng.uniform(1_500.0, 5_000.0) * rng.choice([-1, 1])
    z1 = float(np.clip(z0 + dz, 900.0, 9_600.0))
    start_climb = rng.uniform(5.0, 25.0)
    dur = min(rng.uniform(90.0, DUR_MAX), max_dur)
    ac = Aircraft([*xy, z0], psi, speed)
    return fly(ac, lambda t, a: (0.0, speed, z0 if t < start_climb else z1), dur)


def flight_turn(rng, max_turn_rate):
    """Short straight lead-in, then a constant-rate turn (circular arc) at constant speed."""
    rate = rng.uniform(1.2, np.degrees(max_turn_rate)) * rng.choice([-1, 1])
    rate = np.radians(rate)
    speed = rng.uniform(80.0, min(PLAN_SPEED[1], abs(rate) * 7_500.0))  # radius <= 7.5 km
    start = _random_start(rng)
    psi = rng.uniform(-np.pi, np.pi)
    lead_in = rng.uniform(5.0, 30.0)
    dur = rng.uniform(90.0, DUR_MAX)
    ac = Aircraft(start, psi, speed, max_turn_rate)
    return fly(ac, lambda t, a: (0.0 if t < lead_in else rate, speed, start[2]), dur)


def flight_waypoint(rng, max_turn_rate):
    """Main Sprint 1 type: fly smoothly through random waypoints."""
    start = _random_start(rng)

    def next_waypoint(frm, heading, turn_radius):
        for _ in range(200):
            off = rng.uniform(-1.4, 1.4)                  # within +-80 deg of current heading
            # Reachable without circling: distance > 2 * turn radius * sin(angle off the nose)
            d_min = max(4_000.0, 2.2 * turn_radius * abs(np.sin(off)) + 800.0)
            if d_min > 11_000.0:
                continue
            d = rng.uniform(d_min, 11_000.0)
            b = heading + off
            p = np.array([frm[0] + d * np.cos(b), frm[1] + d * np.sin(b),
                          rng.uniform(*PLAN_ALT)])
            if (PLAN_RANGE[0] <= np.hypot(p[0], p[1]) <= PLAN_RANGE[1]
                    and seg_dist_to_origin(frm, p) >= 3_500.0):
                return p
        return None

    psi0 = rng.uniform(-np.pi, np.pi)
    speeds = [rng.uniform(*PLAN_SPEED)]
    wps = []
    w = next_waypoint(start, psi0, speeds[0] / max_turn_rate)
    if w is None:
        raise ValueError("no waypoint")
    wps.append(w)
    state = {"k": 0}

    def pilot(t, a):
        tgt = wps[state["k"]]
        rel = tgt[:2] - a.pos[:2]
        dist = float(np.hypot(*rel))
        want = np.arctan2(rel[1], rel[0])
        behind = abs(wrap(want - a.psi)) > np.pi / 2
        if dist < 700.0 or (behind and dist < 1_500.0):   # reached (or just passed close by)
            new_speed = float(np.clip(speeds[-1] + rng.uniform(-60, 60), *PLAN_SPEED))
            nxt = next_waypoint(tgt, a.psi, max(a.s, new_speed) / a.max_r)
            if nxt is None:
                raise ValueError("no waypoint")
            wps.append(nxt)
            speeds.append(new_speed)
            state["k"] += 1
            tgt = wps[state["k"]]
            rel = tgt[:2] - a.pos[:2]
            want = np.arctan2(rel[1], rel[0])
        return heading_to_rate(a.psi, want), speeds[state["k"]], tgt[2]

    ac = Aircraft(start, psi0, speeds[0], max_turn_rate)
    out = fly(ac, pilot, rng.uniform(90.0, DUR_MAX))
    if state["k"] < 2:                                  # must pass at least 2 waypoints
        raise ValueError("too few waypoints reached")
    # Waypoints reached plus the one it was heading to at the end (handy for plotting).
    flight_waypoint.last_waypoints = np.array(wps[:state["k"] + 1])
    return out


def flight_random(rng, max_turn_rate):
    """Random manoeuvring: turn rate, speed and altitude targets change at random times."""
    start = _random_start(rng)
    cmd = {"r": 0.0, "s": rng.uniform(*PLAN_SPEED), "z": start[2],
           "t_r": 0.0, "t_s": 0.0, "t_z": 0.0}

    def pilot(t, a):
        if t >= cmd["t_r"]:
            cmd["r"] = rng.uniform(-1, 1) * a.max_r
            cmd["t_r"] = t + rng.uniform(4.0, 15.0)
        if t >= cmd["t_s"]:
            cmd["s"] = rng.uniform(*PLAN_SPEED)
            cmd["t_s"] = t + rng.uniform(10.0, 30.0)
        if t >= cmd["t_z"]:
            cmd["z"] = rng.uniform(*PLAN_ALT)
            cmd["t_z"] = t + rng.uniform(20.0, 60.0)
        r = cmd["r"]
        rng_now = float(np.hypot(*a.pos[:2]))
        outward = np.cos(a.psi - np.arctan2(a.pos[1], a.pos[0]))  # >0 means flying away
        if rng_now > 15_000.0 and outward > -0.3:                 # too far: turn back in
            r = heading_to_rate(a.psi, np.arctan2(-a.pos[1], -a.pos[0]), 1.0)
        elif rng_now < 5_000.0 and outward < 0.3:                 # too close: turn away
            r = heading_to_rate(a.psi, np.arctan2(a.pos[1], a.pos[0]), 1.0)
        return r, cmd["s"], cmd["z"]

    psi0 = rng.uniform(-np.pi, np.pi)
    ac = Aircraft(start, psi0, cmd["s"], max_turn_rate)
    return fly(ac, pilot, rng.uniform(90.0, DUR_MAX))


# =========================================================================
# Public API
# =========================================================================
def make_flight(kind: str = "waypoint", seed: int = 0) -> np.ndarray:
    """Return one flight as an (N, 7) array [t,x,y,z,vx,vy,vz].

    Same (kind, seed) -> exactly the same flight. If a candidate breaks a limit,
    the next attempt uses the sub-seed (seed, attempt), which is still deterministic.
    """
    if kind not in FLIGHT_TYPES:
        raise ValueError(f"unknown flight type {kind!r}; use one of {FLIGHT_TYPES}")
    for attempt in range(MAX_ATTEMPTS):
        rng = np.random.default_rng([int(seed), FLIGHT_TYPES.index(kind), attempt])
        max_turn = np.radians(rng.uniform(2.0, np.degrees(MAX_TURN_RATE)))
        try:
            if kind == "straight":
                f = flight_straight(rng)
            elif kind == "climb":
                f = flight_climb(rng)
            elif kind == "turn":
                f = flight_turn(rng, max_turn)
            elif kind == "waypoint":
                f = flight_waypoint(rng, max_turn)
            else:
                f = flight_random(rng, max_turn)
        except ValueError:
            continue
        if not check_flight(f):
            return f
    raise RuntimeError(f"could not make a valid {kind} flight for seed {seed}")


def check_flight(f) -> list[str]:
    """Check one flight against every rule. Returns a list of problems (empty = OK)."""
    f = np.asarray(f, float)
    problems = []
    if f.ndim != 2 or f.shape[1] != 7:
        return [f"expected 7 columns {COLUMNS}, got shape {f.shape}"]
    t, x, y, z, vx, vy, vz = f.T
    if not np.all(np.isfinite(f)):
        problems.append("contains NaN or inf")
    if abs(t[0]) > 1e-6:
        problems.append(f"t must start at 0, starts at {t[0]}")
    if not np.allclose(np.diff(t), DT, atol=1e-3):
        problems.append("time step is not 0.1 s everywhere")
    if not (DUR_MIN - 1e-6 <= t[-1] <= DUR_MAX + 1e-6):
        problems.append(f"duration {t[-1]:.1f} s outside {DUR_MIN:.0f}-{DUR_MAX:.0f} s")
    horiz = np.hypot(x, y)
    slant = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    # Strictest reading of "2 to 20 km from the origin": ground range >= 2 km AND 3D range <= 20 km.
    if horiz.min() < RANGE_MIN:
        problems.append(f"comes within {horiz.min():.0f} m of the head (min {RANGE_MIN:.0f})")
    if slant.max() > RANGE_MAX:
        problems.append(f"goes {slant.max():.0f} m from the head (max {RANGE_MAX:.0f})")
    if z.min() < ALT_MIN or z.max() > ALT_MAX:
        problems.append(f"altitude {z.min():.0f}-{z.max():.0f} m outside {ALT_MIN:.0f}-{ALT_MAX:.0f}")
    sp = np.sqrt(vx ** 2 + vy ** 2 + vz ** 2)
    if sp.min() < SPEED_MIN or sp.max() > SPEED_MAX:
        problems.append(f"speed {sp.min():.1f}-{sp.max():.1f} m/s outside {SPEED_MIN:.0f}-{SPEED_MAX:.0f}")
    turn = np.abs(wrap(np.diff(np.arctan2(vy, vx)))) / DT
    if turn.max() > MAX_TURN_RATE * 1.02:
        problems.append(f"turns at {np.degrees(turn.max()):.2f} deg/s (max {np.degrees(MAX_TURN_RATE):.1f})")
    vel = np.column_stack([vx, vy, vz])[:-1]
    moved = np.diff(np.column_stack([x, y, z]), axis=0) / DT
    if np.abs(moved - vel).max() > 0.5:
        problems.append(f"velocity does not match movement (max diff {np.abs(moved - vel).max():.2f} m/s)")
    return problems


# =========================================================================
# Saving / loading. Uses the team's Robotics/flights/trajectory.py when it is there.
# =========================================================================
def _to_array(obj) -> np.ndarray:
    """Turn whatever read_flight returns (DataFrame, dict, array) into an (N, 7) array."""
    if hasattr(obj, "columns"):                          # pandas DataFrame
        return obj[COLUMNS].to_numpy(dtype=float)
    if isinstance(obj, dict):
        return np.column_stack([np.asarray(obj[c], float) for c in COLUMNS])
    if isinstance(obj, (tuple, list)):
        # Team trajectory.py: read_flight returns (t, pos, vel) with t (N,), pos (N,3), vel (N,3)
        return np.column_stack([np.asarray(part, float).reshape(len(obj[0]), -1) for part in obj])
    arr = np.asarray(obj)
    if arr.dtype.names:                                  # structured array
        return np.column_stack([arr[c].astype(float) for c in COLUMNS])
    return arr.astype(float)


def _team_io():
    try:
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        import trajectory  # Robotics/flights/trajectory.py (team code)
        return trajectory
    except ImportError:
        return None


def _write_csv(path, f):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for row in f:
            w.writerow([f"{row[0]:.1f}"] + [f"{v:.3f}" for v in row[1:]])


def _read_csv(path) -> np.ndarray:
    with open(path) as fh:
        header = fh.readline().strip().split(",")
    if header != COLUMNS:
        raise ValueError(f"{path}: header {header} != {COLUMNS}")
    return np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)


def save_flight(path: str, f: np.ndarray) -> None:
    """Write a flight with the team's write_flight(); fall back to plain CSV if it's missing."""
    f = np.round(np.asarray(f, float), 3)   # same 3 decimals as the starter files
    tj = _team_io()
    if tj is not None and hasattr(tj, "write_flight"):
        try:
            import pandas as pd
            data = pd.DataFrame(f, columns=COLUMNS)
        except ImportError:
            data = {c: f[:, i] for i, c in enumerate(COLUMNS)}
        # write_flight's argument order is not in the brief, so try the two usual ones.
        # Team trajectory.py: write_flight(path, t, pos, vel). Older guesses kept as fallbacks.
        for call in (lambda: tj.write_flight(path, f[:, 0], f[:, 1:4], f[:, 4:7]),
                     lambda: tj.write_flight(path, data), lambda: tj.write_flight(data, path),
                     lambda: tj.write_flight(path, f), lambda: tj.write_flight(f, path)):
            try:
                call()
                if os.path.exists(path):
                    return
            except (TypeError, AttributeError, ValueError):
                continue
        print("warning: Robotics/flights/trajectory.py write_flight() did not accept the data; "
              "writing plain CSV instead", file=sys.stderr)
    _write_csv(path, f)


def load_flight(path: str) -> np.ndarray:
    """Read a flight with the team's read_flight(); fall back to plain CSV if it's missing."""
    tj = _team_io()
    if tj is not None and hasattr(tj, "read_flight"):
        return _to_array(tj.read_flight(path))
    return _read_csv(path)


# =========================================================================
# Plotting
# =========================================================================
def plot_flight(f, title="", png=None, waypoints=None):
    """Top view (East vs North) + altitude vs time. Saves to `png` if given."""
    import matplotlib
    if png:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = np.asarray(f)
    t, x, y, z = f[:, 0], f[:, 1] / 1000, f[:, 2] / 1000, f[:, 3]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
    for r, ls in ((RANGE_MIN, ":"), (RANGE_MAX, "--")):
        a1.add_patch(plt.Circle((0, 0), r / 1000, fill=False, ls=ls, color="0.6", lw=1))
    a1.plot(x, y, color="#1f77b4", lw=1.8)
    a1.plot(x[0], y[0], "o", color="#2ca02c", label="start")
    a1.plot(x[-1], y[-1], "s", color="#d62728", label="end")
    if waypoints is not None and len(waypoints):
        w = np.asarray(waypoints)
        a1.plot(w[:, 0] / 1000, w[:, 1] / 1000, "x", color="#ff7f0e", ms=8, mew=2, label="waypoints")
    a1.plot(0, 0, "^", color="k", ms=9, label="pan-tilt head")
    a1.set_xlim(-21, 21); a1.set_ylim(-21, 21); a1.set_aspect("equal")
    a1.set_xlabel("East x (km)"); a1.set_ylabel("North y (km)"); a1.set_title("Top view")
    a1.grid(alpha=0.3); a1.legend(loc="upper right", fontsize=8)
    a2.plot(t, z, color="#1f77b4", lw=1.8)
    a2.axhspan(ALT_MIN, ALT_MAX, color="#2ca02c", alpha=0.06)
    a2.set_ylim(0, ALT_MAX + 500); a2.set_xlabel("time t (s)"); a2.set_ylabel("altitude z (m)")
    sp = np.sqrt((f[:, 4:7] ** 2).sum(axis=1))
    a2.set_title(f"Altitude  (speed {sp.min():.0f}-{sp.max():.0f} m/s, {t[-1]:.0f} s)")
    a2.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    if png:
        fig.savefig(png, dpi=110)
        plt.close(fig)
    else:
        plt.show()


# =========================================================================
# Command line
# =========================================================================
def write_set(out_dir, specs, digits=2, plot=False):
    """specs: list of (kind, seed). Writes traj_<kind>_<NN>.csv files and a manifest.csv."""
    os.makedirs(out_dir, exist_ok=True)
    counters, rows = {}, []
    for kind, seed in specs:
        counters[kind] = counters.get(kind, 0) + 1
        name = f"traj_{kind}_{counters[kind]:0{digits}d}.csv"
        f = make_flight(kind, seed)
        path = os.path.join(out_dir, name)
        save_flight(path, f)
        sp = np.sqrt((f[:, 4:7] ** 2).sum(axis=1))
        rows.append([name, kind, seed, f"{f[-1, 0]:.1f}", f"{sp.mean():.1f}",
                     f"{np.hypot(f[:, 1], f[:, 2]).min():.0f}", f"{f[:, 3].min():.0f}", f"{f[:, 3].max():.0f}"])
        if plot:
            wps = getattr(flight_waypoint, "last_waypoints", None) if kind == "waypoint" else None
            os.makedirs(os.path.join(out_dir, "plots"), exist_ok=True)
            plot_flight(f, f"{name}  (type {kind}, seed {seed})",
                        os.path.join(out_dir, "plots", name.replace(".csv", ".png")), wps)
    with open(os.path.join(out_dir, "manifest.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "type", "seed", "duration_s", "mean_speed_mps",
                    "closest_range_m", "min_alt_m", "max_alt_m"])
        w.writerows(rows)
    print(f"wrote {len(rows)} flights to {out_dir}")


def check_dir(d) -> int:
    files = sorted(glob.glob(os.path.join(d, "traj_*.csv")))
    bad = 0
    for p in files:
        try:
            probs = check_flight(load_flight(p))
        except Exception as e:  # unreadable file
            probs = [str(e)]
        if probs:
            bad += 1
            print(f"FAIL {os.path.basename(p)}: " + "; ".join(probs))
    print(f"{len(files) - bad}/{len(files)} flights OK in {d}")
    return 1 if (bad or not files) else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Seeded flight-path generator (Project B).")
    ap.add_argument("--out", default=DEFAULT_OUT, help="output folder (default Robotics/flights/trajectories)")
    ap.add_argument("--plot", action="store_true", help="also save a PNG plot for each flight")
    ap.add_argument("--batch", action="store_true", help="make 500 train + 100 test flights")
    ap.add_argument("--n-train", type=int, default=500)
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--check", metavar="DIR", help="only check the traj_*.csv files in DIR")
    a = ap.parse_args(argv)

    if a.check:
        return check_dir(a.check)

    if a.batch:
        # Random type each flight; train and test seeds never overlap.
        share = {"straight": 0.15, "turn": 0.15, "climb": 0.15, "waypoint": 0.35, "random": 0.20}

        def specs(n, seed_base):
            # Exact share of each type (e.g. 500 -> 75/75/75/175/100), in a seeded random order.
            counts = {k: int(round(n * p)) for k, p in share.items()}
            counts["waypoint"] += n - sum(counts.values())
            kinds = [k for k, c in counts.items() for _ in range(c)]
            np.random.default_rng(seed_base).shuffle(kinds)
            return [(k, seed_base + i) for i, k in enumerate(kinds)]
        write_set(os.path.join(a.out, "train"), specs(a.n_train, 100_000), digits=3, plot=a.plot)
        write_set(os.path.join(a.out, "test"), specs(a.n_test, 900_000), digits=3, plot=a.plot)
        return 0

    # Demo set: 2 of each type (waypoint first, it is the main Sprint 1 type).
    demo = [("waypoint", 1), ("waypoint", 2), ("straight", 3), ("straight", 4), ("turn", 5),
            ("turn", 6), ("climb", 7), ("climb", 8), ("random", 9), ("random", 10)]
    write_set(a.out, demo, digits=2, plot=a.plot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
