"""Pure maths for the demo (no ROS), so it can be unit-tested anywhere.

Frame: ENU metres, origin = pan-tilt head. Conventions as in Robotics/ros2_ws/TOPICS.md:
pan = counter-clockwise about +Z from East, tilt = elevation above the horizon.
"""
import math

TILT_MIN = math.radians(-5.0)
TILT_MAX = math.radians(90.0)


def wrap(a):
    """Wrap an angle to (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def look_angles(x, y, z):
    """(pan, tilt) in radians that point the head at (x, y, z)."""
    pan = math.atan2(y, x)
    tilt = math.atan2(z, math.hypot(x, y))
    return pan, min(max(tilt, TILT_MIN), TILT_MAX)


def clamp(v, lim):
    return max(-lim, min(lim, v))


def velocity_command(pan, tilt, pan_goal, tilt_goal, kp=2.0, vmax=1.0):
    """Proportional controller: joint velocities (rad/s) that drive the head towards the goal."""
    return (clamp(kp * wrap(pan_goal - pan), vmax),
            clamp(kp * (tilt_goal - tilt), vmax))


def heading_quaternion(vx, vy, vz):
    """Quaternion (x, y, z, w) of a body whose +x axis points along the velocity (no roll)."""
    yaw = math.atan2(vy, vx)
    pitch = -math.atan2(vz, math.hypot(vx, vy))      # +pitch tips the nose DOWN in ENU
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    return (-sy * sp, cy * sp, sy * cp, cy * cp)
