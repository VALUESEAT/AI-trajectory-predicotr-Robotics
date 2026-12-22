"""Smooth aircraft relay (Jasim): moves the Gazebo aircraft model along /aircraft/true at ~30 Hz.

The Sprint 1 relay (sprint1_demo gz_aircraft_relay) moves the model once per 10 Hz position, so the aircraft jumps in
steps. This one keeps the last two positions and carries the model on along their velocity between them
(extrapolation, at most max_extrap_s), so it glides and stays where the aircraft really is now (no added lag: the
head aims at "now" too). The nose points along the velocity. A jump of more than snap_m (a new flight, the Reset
button of the control panel) moves the model straight there.

Same Gazebo service and model as the Sprint 1 relay: /world/<world>/set_pose (ros_gz_interfaces/SetEntityPose,
bridged by the launch file), model "aircraft". Run only one of the two relays.
"""
import math

from predictors.demo_pointing import stamp_s


def heading_quaternion(vx, vy, vz):
    """Quaternion (x, y, z, w) of a body whose +x axis points along the velocity, no roll (as sprint1_demo.geometry)."""
    yaw = math.atan2(vy, vx)
    pitch = -math.atan2(vz, math.hypot(vx, vy))      # +pitch tips the nose DOWN in ENU
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    return (-sy * sp, cy * sp, sy * cp, cy * cp)


class Glide:
    """Position at any time from 10 Hz samples: the last sample carried on along the last velocity (no ROS)."""

    def __init__(self, max_extrap_s=0.3, snap_m=500.0, vel_tau_s=0.2):
        self.max_extrap, self.snap, self.tau = max_extrap_s, snap_m, vel_tau_s
        self.t = self.p = None
        self.v = (0.0, 0.0, 0.0)

    def add(self, t, p):
        p = tuple(float(c) for c in p)
        if self.p is not None:
            dt = t - self.t
            if dt <= 0.0 or dt > 2.0 or math.dist(p, self.p) > self.snap:
                self.v = (0.0, 0.0, 0.0)        # restart: snap to the new position
            else:
                raw = tuple((a - b) / dt for a, b in zip(p, self.p))
                a = dt / (self.tau + dt) if self.v != (0.0, 0.0, 0.0) else 1.0
                self.v = tuple(v + a * (r - v) for v, r in zip(self.v, raw))
        self.t, self.p = t, p

    def at(self, t):
        if self.p is None:
            return None
        age = min(max(t - self.t, 0.0), self.max_extrap)
        return tuple(p + v * age for p, v in zip(self.p, self.v))

    def orientation(self):
        return heading_quaternion(*self.v) if any(abs(c) > 1e-6 for c in self.v) else None


def main():
    import rclpy
    from geometry_msgs.msg import PointStamped
    from rclpy.node import Node
    from ros_gz_interfaces.srv import SetEntityPose

    class SmoothAircraftRelay(Node):
        def __init__(self):
            super().__init__("smooth_aircraft_relay")
            g = lambda k, v: self.declare_parameter(k, v).value
            self.model = str(g("model", "aircraft"))
            world = str(g("world", "sprint1"))
            self.glide = Glide(float(g("max_extrap_s", 0.3)), float(g("snap_m", 500.0)))
            self.cli = self.create_client(SetEntityPose, f"/world/{world}/set_pose")
            self.q = (0.0, 0.0, 0.0, 1.0)
            self.busy = False
            self.create_subscription(PointStamped, "/aircraft/true", self.on_point, 10)
            self.create_timer(1.0 / float(g("rate_hz", 30.0)), self.move)

        def on_point(self, msg):
            t = stamp_s(msg.header)
            if t <= 0.0:
                t = self.get_clock().now().nanoseconds * 1e-9
            self.glide.add(t, (msg.point.x, msg.point.y, msg.point.z))

        def move(self):
            p = self.glide.at(self.get_clock().now().nanoseconds * 1e-9)
            if p is None or self.busy or not self.cli.service_is_ready():
                return
            self.q = self.glide.orientation() or self.q
            req = SetEntityPose.Request()
            req.entity.name = self.model
            req.entity.type = 2          # MODEL
            req.pose.position.x, req.pose.position.y, req.pose.position.z = p
            (req.pose.orientation.x, req.pose.orientation.y,
             req.pose.orientation.z, req.pose.orientation.w) = self.q
            self.busy = True
            self.cli.call_async(req).add_done_callback(lambda _: setattr(self, "busy", False))

    rclpy.init()
    node = SmoothAircraftRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
