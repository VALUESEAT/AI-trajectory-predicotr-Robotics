"""Flight files and geometry helpers for the robotics project (flight format and angle conventions).

Only numpy is needed. Frame: ENU metres, origin = receiver site = pan-tilt head.
"""
import csv
from pathlib import Path

import numpy as np

C = 299_792_458.0  # speed of light, m/s
COLUMNS = ["t", "x", "y", "z", "vx", "vy", "vz"]


# ---- flight files -------------------------------------------------------

def write_flight(path, t, pos, vel):
    """Write a flight CSV. t: (N,), pos: (N,3) metres, vel: (N,3) m/s."""
    t, pos, vel = np.asarray(t), np.asarray(pos), np.asarray(vel)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i in range(len(t)):
            w.writerow([f"{t[i]:.1f}", *(f"{v:.3f}" for v in pos[i]), *(f"{v:.3f}" for v in vel[i])])


def read_flight(path):
    """Read a flight CSV. Returns t (N,), pos (N,3), vel (N,3)."""
    data = np.genfromtxt(path, delimiter=",", names=True)
    if list(data.dtype.names) != COLUMNS:
        raise ValueError(f"{path}: columns must be {COLUMNS}, got {list(data.dtype.names)}")
    pos = np.stack([data["x"], data["y"], data["z"]], axis=1)
    vel = np.stack([data["vx"], data["vy"], data["vz"]], axis=1)
    return data["t"], pos, vel


# ---- angles (robotics) --------------------------------------------------

def az_el(pos):
    """Azimuth (deg, clockwise from North) and elevation (deg above horizon) of ENU positions."""
    pos = np.atleast_2d(pos)
    az = np.degrees(np.arctan2(pos[:, 0], pos[:, 1])) % 360.0
    el = np.degrees(np.arctan2(pos[:, 2], np.hypot(pos[:, 0], pos[:, 1])))
    return az, el


def wrap_deg(a):
    """Wrap an angle difference into [-180, 180)."""
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def angle_between_deg(az1, el1, az2, el2):
    """Great-circle angle (deg) between two az/el directions. Safe across the 359/1 wrap."""
    def unit(az, el):
        az, el = np.radians(az), np.radians(el)
        return np.stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)], axis=-1)
    u, v = unit(az1, el1), unit(az2, el2)
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), np.sum(u * v, axis=-1)))


# Pan-tilt joint convention (ROS side):
#   pan_joint  = radians, counter-clockwise about +Z measured from East (the usual maths angle)
#   tilt_joint = radians, elevation above the horizon, up is positive
def pan_tilt_from_enu(pos):
    """Joint angles (pan_rad, tilt_rad) that point at ENU position(s)."""
    pos = np.atleast_2d(pos)
    return np.arctan2(pos[:, 1], pos[:, 0]), np.arctan2(pos[:, 2], np.hypot(pos[:, 0], pos[:, 1]))


def az_el_from_pan_tilt(pan_rad, tilt_rad):
    """Convert joint angles to (az_deg clockwise from North, el_deg)."""
    return (90.0 - np.degrees(pan_rad)) % 360.0, np.degrees(tilt_rad)


# ---- bistatic radar geometry (radar) ------------------------------------

def bistatic(pos, vel, tx, wavelength):
    """Bistatic range (m) and Doppler (Hz) of targets seen by a receiver at the origin.

    range   = |T-X| + |X-R| - |T-R|      (extra path vs the direct signal)
    doppler = -(d range / dt) / wavelength   (positive = target approaching)
    """
    pos, vel, tx = np.atleast_2d(pos), np.atleast_2d(vel), np.asarray(tx, dtype=float)
    to_x = pos - tx
    d_t = np.linalg.norm(to_x, axis=1)
    d_r = np.linalg.norm(pos, axis=1)
    rng = d_t + d_r - np.linalg.norm(tx)
    rate = np.sum(to_x * vel, axis=1) / d_t + np.sum(pos * vel, axis=1) / d_r
    return rng, -rate / wavelength
