import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sprint1_demo.geometry import (heading_quaternion, look_angles, velocity_command,  # noqa: E402
                                   wrap)


def test_look_east_level():
    assert look_angles(1000, 0, 0) == (0.0, 0.0)


def test_look_north_and_up():
    pan, tilt = look_angles(0, 1000, 1000)
    assert abs(pan - math.pi / 2) < 1e-9 and abs(tilt - math.atan2(1000, 1000)) < 1e-9


def test_tilt_is_clamped():
    assert look_angles(1, 0, -100)[1] == math.radians(-5.0)


def test_wrap():
    assert abs(wrap(3 * math.pi / 2) + math.pi / 2) < 1e-9


def test_pan_takes_short_way_round():
    pv, _ = velocity_command(math.radians(170), 0, math.radians(-170), 0)
    assert pv > 0            # +20 degrees counter-clockwise, not -340


def test_velocity_is_limited():
    pv, tv = velocity_command(0, 0, 3.0, 1.5)
    assert abs(pv) <= 1.0 and abs(tv) <= 1.0


def _rotate_x_axis(q):
    x, y, z, w = q
    return (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))


def test_heading_quaternion_points_along_velocity():
    for v in [(100, 0, 0), (0, 100, 0), (-60, 80, 30), (50, -50, -20)]:
        n = math.sqrt(sum(c * c for c in v))
        got = _rotate_x_axis(heading_quaternion(*v))
        assert all(abs(g - c / n) < 1e-9 for g, c in zip(got, v)), v
