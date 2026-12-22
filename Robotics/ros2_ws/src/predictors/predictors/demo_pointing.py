"""Demo pieces for the Gazebo run (Jasim). Two nodes:

predictive_tracker: points the Gazebo head at /aircraft/predicted (AI, Kalman or the raw measurement) with
  velocity commands: proportional gain kp plus feed-forward of how fast the aim point moves (head_control.py).
  The prediction is lead_s ahead of its stamp; the head aims aim_ahead_s ahead of now (0 = where the aircraft
  is now), gliding along the measured rate between the 10 Hz updates.
demo_readout: prints live, once a second:
  NOW   = angle between where the head points and where the aircraft is now
  AHEAD = angle between the prediction made ahead_s ago for now and where the aircraft is now (the predictor's own
          accuracy): from the predicted path (/aircraft/predicted_path) when the predictor publishes one,
          otherwise from /aircraft/predicted (lead_s ahead).
"""
import bisect
import collections
import math
import os

from predictors.head_control import FF_TAU_S, KP, VMAX, HeadController, look_angles, wrap  # noqa: F401

STEER_LEAD_S = 0.1   # default lead of /aircraft/predicted in the demo (chosen with Robotics/scripts/head_sim.py)
AHEAD_S = 1.0        # default horizon of the AHEAD number when a predicted path is published


def unit(x, y, z):
    n = math.sqrt(x * x + y * y + z * z)
    return x / n, y / n, z / n


def angle_deg(u, v):
    d = max(-1.0, min(1.0, sum(a * b for a, b in zip(u, v))))
    return math.degrees(math.acos(d))


def head_direction(pan, tilt):
    return (math.cos(tilt) * math.cos(pan), math.cos(tilt) * math.sin(pan), math.sin(tilt))


def stamp_s(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def path_points(msg, dt=0.1):
    """[(horizon_s, (x, y, z))] of a nav_msgs/Path whose header stamp is the measurement time. The horizon of each
    pose is its own stamp minus the header stamp; if the poses carry no later stamps, they are taken as dt apart
    starting dt ahead."""
    t0 = stamp_s(msg.header)
    stamped = len(msg.poses) > 1 and stamp_s(msg.poses[-1].header) - t0 > 1e-6
    out = []
    for i, ps in enumerate(msg.poses):
        h = stamp_s(ps.header) - t0 if stamped else (i + 1) * dt
        p = ps.pose.position
        out.append((h, (p.x, p.y, p.z)))
    return out


def point_at(points, h):
    """Position at horizon h along [(horizon_s, xyz)] (linear between points, clamped to the ends)."""
    hs = [q[0] for q in points]
    if h <= hs[0]:
        return points[0][1]
    if h >= hs[-1]:
        return points[-1][1]
    i = bisect.bisect_left(hs, h)
    (h0, a), (h1, b) = points[i - 1], points[i]
    w = (h - h0) / (h1 - h0)
    return tuple(a[k] + w * (b[k] - a[k]) for k in range(3))


class AheadScore:
    """Remembers what the predictor said about each moment and scores it when that moment comes (no ROS)."""

    def __init__(self, lead_s=STEER_LEAD_S, ahead_s=AHEAD_S, tol_s=0.06):
        self.lead, self.ahead, self.tol = float(lead_s), float(ahead_s), tol_s
        self.from_path = False
        self.horizon = self.lead                      # horizon of the number shown now
        self.said = collections.deque(maxlen=300)     # (time it is about, xyz)

    def add_prediction(self, t, xyz):
        if not self.from_path:
            self.said.append((t + self.lead, tuple(xyz)))

    def add_path(self, t, points):
        if not points:
            return
        if not self.from_path:
            self.from_path = True
            self.said.clear()
        self.horizon = min(self.ahead, points[-1][0])
        self.said.append((t + self.horizon, point_at(points, self.horizon)))

    def score(self, t, true_xyz):
        """Angle (deg, seen from the head) between what was predicted for time t and the true position there;
        None if nothing was predicted for t."""
        while self.said and self.said[0][0] < t - self.tol:
            self.said.popleft()
        best = min(self.said, key=lambda s: abs(s[0] - t), default=None)
        if best is None or abs(best[0] - t) > self.tol:
            return None
        return angle_deg(unit(*best[1]), unit(*true_xyz))


def main_tracker():
    import rclpy
    from geometry_msgs.msg import Point, PointStamped
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray
    from visualization_msgs.msg import Marker

    class PredictiveTracker(Node):
        def __init__(self):
            super().__init__("predictive_tracker")
            g = lambda k, v: self.declare_parameter(k, v).value
            self.ctl = HeadController(kp=float(g("kp", KP)), vmax=float(g("vmax", VMAX)),
                                      feed_forward=bool(g("feed_forward", True)), ff_tau_s=float(g("ff_tau_s", FF_TAU_S)),
                                      goal_lead_s=float(g("lead_s", STEER_LEAD_S)), aim_ahead_s=float(g("aim_ahead_s", 0.0)))
            self.pan = self.tilt = 0.0
            self.have_state = False
            self.pub = self.create_publisher(Float64MultiArray, "/velocity_controller/commands", 10)
            self.beam = self.create_publisher(Marker, "/pointer/beam", 10)
            self.create_subscription(JointState, "/pan_tilt/joint_states", self.on_state, 10)
            self.create_subscription(PointStamped, "/aircraft/predicted", self.on_pred, 10)
            self.create_timer(0.05, self.step)
            self.create_timer(0.2, self.draw_beam)
            c = self.ctl
            self.get_logger().info(f"head: kp {c.kp:g}, feed-forward {'on' if c.ff else 'off'} (filter {c.tau:g} s), "
                                   f"prediction lead {self.get_parameter('lead_s').value:g} s, max {c.vmax:g} rad/s")

        def now(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def draw_beam(self):
            """Yellow line of sight from the head pointer (same as the Sprint 1 demo), for RViz."""
            m = Marker()
            m.header.frame_id = "pointer_link"   # stamp 0 = use the latest transform (RViz runs on sim time)
            m.ns, m.id = "beam", 0
            m.type, m.action = Marker.LINE_LIST, Marker.ADD
            m.pose.orientation.w = 1.0
            m.scale.x = 12.0
            m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.9, 0.1, 0.8
            m.points = [Point(x=0.0, y=0.0, z=0.0), Point(x=25000.0, y=0.0, z=0.0)]
            self.beam.publish(m)

        def on_state(self, msg):
            if "pan_joint" in msg.name and "tilt_joint" in msg.name:
                self.pan = msg.position[msg.name.index("pan_joint")]
                self.tilt = msg.position[msg.name.index("tilt_joint")]
                self.have_state = True

        def on_pred(self, msg):
            t, now = stamp_s(msg.header), self.now()
            if t <= 0.0 or abs(now - t) > 2.0:       # no usable stamp: take it as just measured
                t = now
            self.ctl.set_goal(t, *look_angles(msg.point.x, msg.point.y, msg.point.z))

        def step(self):
            if not self.have_state:
                return
            cmd = self.ctl.command(self.now(), self.pan, self.tilt)
            if cmd is not None:
                self.pub.publish(Float64MultiArray(data=list(cmd)))

    rclpy.init()
    node = PredictiveTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


def main_readout():
    import rclpy
    from geometry_msgs.msg import PointStamped
    from nav_msgs.msg import Path
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    class DemoReadout(Node):
        def __init__(self):
            super().__init__("demo_readout")
            g = lambda k, v: self.declare_parameter(k, v).value
            self.csv_file = open(g("csv_path", os.path.expanduser("~/demo_numbers.csv")), "w", buffering=1)
            self.pname = str(g("predictor_name", "AI"))   # AI | Kalman | no predictor: only changes the words printed
            self.ahead = AheadScore(float(g("lead_s", STEER_LEAD_S)), float(g("ahead_s", AHEAD_S)))
            self.csv_file.write("t,now_deg,ahead_deg\n")
            self.t_start = None
            self.pointing = None
            self.last_print = 0.0
            self.create_subscription(JointState, "/pan_tilt/joint_states", self.on_state, 10)
            self.create_subscription(PointStamped, "/aircraft/predicted", lambda m: self.ahead.add_prediction(
                stamp_s(m.header), (m.point.x, m.point.y, m.point.z)), 10)
            self.create_subscription(Path, "/aircraft/predicted_path", lambda m: self.ahead.add_path(
                stamp_s(m.header), path_points(m)), 10)
            self.create_subscription(PointStamped, "/aircraft/true", self.on_true, 10)
            self.get_logger().info(f"NOW = head vs aircraft now | AHEAD = {self.pname} prediction for now, made "
                                   f"{self.ahead.ahead:g} s earlier (or {self.ahead.lead:g} s without a predicted path)")

        def on_state(self, msg):
            if "pan_joint" in msg.name and "tilt_joint" in msg.name:
                self.pointing = head_direction(msg.position[msg.name.index("pan_joint")],
                                               msg.position[msg.name.index("tilt_joint")])

        def on_true(self, msg):
            if self.pointing is None:
                return
            p = (msg.point.x, msg.point.y, msg.point.z)
            now = angle_deg(self.pointing, unit(*p))
            ahead = self.ahead.score(stamp_s(msg.header), p)
            t = self.get_clock().now().nanoseconds * 1e-9
            if self.t_start is None:
                self.t_start = t
            self.csv_file.write(f"{t - self.t_start:.3f},{now:.4f},{'' if ahead is None else f'{ahead:.4f}'}\n")
            if t - self.last_print >= 1.0:
                self.last_print = t
                ahead_s = f"{ahead:6.3f} deg" if ahead is not None else "  (warming up)"
                print(f"NOW {now:6.3f} deg | AHEAD ({self.pname}, {self.ahead.horizon:g} s) {ahead_s}", flush=True)

    rclpy.init()
    node = DemoReadout()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
