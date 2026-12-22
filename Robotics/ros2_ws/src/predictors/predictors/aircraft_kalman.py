"""Constant-velocity Kalman filter for the aircraft position (Marwa). No ROS in this file."""
import numpy as np

MAX_SPEED = 250.0  # m/s, fastest aircraft in the team briefing
ACCEL_NOISE = 20.0  # m^2/s^3, how much the aircraft may manoeuvre; best of 1-200 on 100 training flights
MAX_GAP_S = 1.0     # longer silence than this: start again
MAX_JUMP_M = 500.0  # measurement this far from where we expect it: a new flight, start again


class AircraftKalman:
    """Tracks x, y, z together. All three axes use the same noise, so they share one P."""

    def __init__(self, noise_sigma_m=10.0, accel_noise=ACCEL_NOISE):
        self.R = noise_sigma_m ** 2   # how noisy a measurement is (variance)
        self.accel_noise = accel_noise
        self.state = None             # row 0 = position, row 1 = velocity; columns = x, y, z
        self.P = None                 # how unsure we are about the state (2x2)
        self.t = None                 # time of the last measurement (s)

    def start(self, position):
        """First measurement: we know the position roughly, but not the velocity."""
        self.state = np.array([position, [0.0, 0.0, 0.0]], dtype=float)
        self.P = np.diag([self.R, MAX_SPEED ** 2])

    def predict(self, dt):
        """Move the state dt seconds forward, before looking at the new measurement."""
        F = np.array([[1.0, dt],
                      [0.0, 1.0]])
        Q = self.accel_noise * np.array([[dt ** 3 / 3, dt ** 2 / 2],
                                         [dt ** 2 / 2, dt]])
        self.state = F @ self.state
        self.P = F @ self.P @ F.T + Q

    def correct(self, position):
        """Pull the state toward the new measurement."""
        error = np.asarray(position, dtype=float) - self.state[0]   # measured - expected
        S = self.P[0, 0] + self.R                                   # total uncertainty of that error
        K = self.P[:, 0] / S                                        # Kalman gain: [position, velocity]
        self.state = self.state + np.outer(K, error)
        self.P = self.P - np.outer(K, self.P[0])

    def update(self, t, position):
        """Call this for every measurement: position (x, y, z) at time t (seconds)."""
        position = np.asarray(position, dtype=float)
        if self.t is None or not 0.0 <= t - self.t <= MAX_GAP_S:
            self.start(position)
        else:
            self.predict(t - self.t)
            if np.linalg.norm(position - self.state[0]) > MAX_JUMP_M:
                self.start(position)
            else:
                self.correct(position)
        self.t = t

    def look_ahead(self, lead_time_s):
        """Where the aircraft will be lead_time_s seconds after the last measurement."""
        return self.state[0] + self.state[1] * lead_time_s
