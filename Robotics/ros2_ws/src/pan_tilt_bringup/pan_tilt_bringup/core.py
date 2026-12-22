"""All the maths of this package, with no ROS in it, so it can be tested anywhere.

Frames/units: ENU metres. pan = radians counter-clockwise about +Z from East; tilt = radians
above the horizon. az/el for logs = degrees, az clockwise from North.
Must agree with Robotics/flights/trajectory.py (tests/test_core.py checks that).
"""
import csv
import math
import random


def read_flight(path):
    """Flight CSV (t,x,y,z,vx,vy,vz) -> list of (t, x, y, z)."""
    with open(path) as f:
        return [(float(r["t"]), float(r["x"]), float(r["y"]), float(r["z"])) for r in csv.DictReader(f)]


def demo_flight(seconds=60.0, dt=0.1):
    """A built-in circular flight, used when no flight file is given."""
    out = []
    for i in range(int(seconds / dt) + 1):
        a = 0.02 * i * dt
        out.append((i * dt, 6000 * math.cos(a), 8000 + 6000 * math.sin(a), 4000.0))
    return out


def add_noise(p, sigma, rng=random):
    return tuple(c + rng.gauss(0.0, sigma) for c in p)


def pan_tilt_for(p):
    x, y, z = p
    return math.atan2(y, x), math.atan2(z, math.hypot(x, y))


def wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def lag_step(angle, cmd, dt, tau=0.15, max_rate=2.0):
    """First-order lag toward cmd with a rate limit (rad/s). Pan takes the short way round."""
    step = wrap_pi(cmd - angle) * (1 - math.exp(-dt / tau))
    limit = max_rate * dt
    return angle + max(-limit, min(limit, step))


def az_el_deg(p):
    x, y, z = p
    return math.degrees(math.atan2(x, y)) % 360.0, math.degrees(math.atan2(z, math.hypot(x, y)))


def az_el_from_pan_tilt(pan, tilt):
    return (90.0 - math.degrees(pan)) % 360.0, math.degrees(tilt)


class PointingLog:
    """CSV writer for Mohammad's metrics script: t,az_true,el_true,az_pointing,el_pointing (degrees)."""

    HEADER = "t,az_true,el_true,az_pointing,el_pointing"

    def __init__(self, path):
        self.f = open(path, "w", buffering=1)   # line-buffered: rows reach disk even if the run is killed
        self.f.write(self.HEADER + "\n")
        self.t0 = None
        self.rows = 0

    def add(self, t, true_xyz, pan, tilt):
        if self.t0 is None:
            self.t0 = t
        az_t, el_t = az_el_deg(true_xyz)
        az_p, el_p = az_el_from_pan_tilt(pan, tilt)
        self.f.write(f"{t - self.t0:.3f},{az_t:.4f},{el_t:.4f},{az_p:.4f},{el_p:.4f}\n")
        self.rows += 1

    def close(self):
        self.f.close()
