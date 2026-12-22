"""Head steering maths for the Gazebo demo (Jasim). No ROS in this file, so the offline head simulation
(Robotics/scripts/head_sim.py) and the tests use exactly the same code as the predictive_tracker node.

The head is a velocity-controlled pan-tilt (joint speed limit 1.0 rad/s). Every 0.05 s it gets
  speed = feed-forward + kp * (aim - where it points)
  feed-forward: how fast the predicted aim point is moving across the sky (rad/s), measured from consecutive
                predictions over their time stamps, smoothed with a low-pass filter (ff_tau_s)
  aim:          the latest prediction (goal_lead_s ahead of its stamp) moved along that rate to now + aim_ahead_s
                (default: now), so the aim point glides between the 10 Hz radar updates instead of jumping
Without feed-forward the head always trails a moving target by speed / kp (kp = 2: about 0.5 s); with it the
proportional part only has to correct small errors.
"""
import math

TILT_MIN, TILT_MAX = math.radians(-5.0), math.radians(90.0)

# Defaults chosen with Robotics/scripts/head_sim.py (see the table in the predictors README).
KP = 6.0                  # 1/s: proportional gain (was 2.0)
VMAX = 1.0                # rad/s: joint speed limit of the head (URDF)
FF_TAU_S = 0.3            # s: low-pass time constant of the feed-forward rate
FF_MAX_RATE = 2.0         # rad/s: ignore faster jumps of the aim point (a new flight, a jump through the zenith)
MAX_GAP_S = 1.0           # s: predictions further apart than this restart the rate estimate
MAX_HOLD_S = 0.5          # s: never glide the aim point further than this past its prediction


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def clamp(v, lim):
    return max(-lim, min(lim, v))


def look_angles(x, y, z):
    pan = math.atan2(y, x)
    tilt = min(max(math.atan2(z, math.hypot(x, y)), TILT_MIN), TILT_MAX)
    return pan, tilt


class HeadController:
    def __init__(self, kp=KP, vmax=VMAX, feed_forward=True, ff_tau_s=FF_TAU_S, glide=True, goal_lead_s=0.0, aim_ahead_s=0.0):
        """goal_lead_s: how far ahead of its stamp each prediction is. aim_ahead_s: how far ahead of now to aim.
        With feed-forward the aim point glides to now + aim_ahead_s (back in time too, if the prediction is further
        ahead than that). Without feed-forward the head aims at the prediction itself."""
        self.kp, self.vmax = float(kp), float(vmax)
        self.shift = float(aim_ahead_s) - float(goal_lead_s)
        self.ff, self.tau, self.glide = bool(feed_forward), float(ff_tau_s), bool(glide)
        self.goal = None          # (pan, tilt) of the latest prediction
        self.t_goal = None        # its stamp (time of the measurement it came from)
        self.rate = (0.0, 0.0)    # filtered rate of the aim point (rad/s)

    def set_goal(self, t, pan, tilt):
        """A new prediction (as look angles), stamped t seconds."""
        if self.goal is not None and self.ff:
            dt = t - self.t_goal
            if dt <= 0.0:
                return self._store(t, pan, tilt) if dt < 0.0 else None
            if dt > MAX_GAP_S:
                self.rate = (0.0, 0.0)
            else:
                raw = (wrap(pan - self.goal[0]) / dt, (tilt - self.goal[1]) / dt)
                if max(abs(raw[0]), abs(raw[1])) > FF_MAX_RATE:
                    self.rate = (0.0, 0.0)
                else:
                    a = dt / (self.tau + dt) if self.tau > 0 else 1.0
                    self.rate = (self.rate[0] + a * (raw[0] - self.rate[0]), self.rate[1] + a * (raw[1] - self.rate[1]))
        self._store(t, pan, tilt)

    def _store(self, t, pan, tilt):
        self.goal, self.t_goal = (pan, tilt), t

    def aim(self, t_now):
        """Where the head should point at time t_now (same clock as the stamps)."""
        if self.goal is None:
            return None
        pan, tilt = self.goal
        if self.ff and self.glide:
            age = min(max(t_now - self.t_goal + self.shift, -MAX_HOLD_S), MAX_HOLD_S)
            pan, tilt = pan + self.rate[0] * age, tilt + self.rate[1] * age
        return wrap(pan), min(max(tilt, TILT_MIN), TILT_MAX)

    def command(self, t_now, pan, tilt):
        """Joint speeds (pan, tilt) in rad/s for a head pointing at (pan, tilt) now; None before the first goal."""
        a = self.aim(t_now)
        if a is None:
            return None
        ffp, fft = self.rate if self.ff else (0.0, 0.0)
        if a[1] >= TILT_MAX - 1e-6 or a[1] <= TILT_MIN + 1e-6:
            fft = 0.0
        return (clamp(ffp + self.kp * wrap(a[0] - pan), self.vmax),
                clamp(fft + self.kp * (a[1] - tilt), self.vmax))
