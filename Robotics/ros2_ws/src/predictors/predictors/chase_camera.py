"""Third-person camera for the Gazebo demo (Jasim): Gazebo's GUI camera sits behind the pan-tilt head, over
its shoulder, so the whole head (bottom of the picture) and the aircraft it points at (top) are both in view
while it tracks. Uses only Gazebo's GUI services (/gui/follow, /gui/move_to/pose), so no robot or world files are
changed. Needs the Gazebo window (gui:=true).

Smooth: the camera follows a low-pass filtered direction to the aircraft (time constant smooth_s, real time), is
sent at a steady rate_hz only when it has moved, and uses one Gazebo transport connection inside this process
(the gz Python bindings) instead of starting a `gz service` program per move (that fallback is kept for
machines without the bindings). Gazebo itself glides the camera between the poses it is sent.
"""
import math
import subprocess
import threading

HEAD_POS = (0.0, 0.0, 0.35)  # tilt hub of the head: base 0.10 + mast 0.20 + hub 0.05 m (pan_tilt.urdf.xacro)
HALF_VFOV_DEG = 36.0         # Gazebo GUI camera, measured from a screenshot of the demo window
MARGIN_DEG = 6.0             # keep the head this far inside the bottom edge
SNAP_DEG = 20.0              # the aircraft's direction jumped this much: move the camera straight there


def quat_from_yaw_pitch(yaw, pitch):
    """Quaternion (x, y, z, w) of Rz(yaw) * Ry(-pitch): camera +X looks at azimuth yaw, elevation pitch."""
    sz, cz = math.sin(yaw / 2), math.cos(yaw / 2)
    sy, cy = math.sin(-pitch / 2), math.cos(-pitch / 2)
    return (-sz * sy, cz * sy, sz * cy, cz * cy)


def chase_pose(aircraft, head=HEAD_POS, back=2.2, up=0.5):
    """Third-person camera behind the head.

    The camera sits back m behind the head (on the side away from the aircraft, horizontally) and always up m above
    its hub (the approved Sprint 2 framing: it never drops to or below the head), facing the aircraft's direction.
    It tilts up halfway between the head and the aircraft, so the head is in the lower part of the picture and the
    aircraft in the upper part, but never so far that the head leaves the frame (for a very high aircraft the head
    stays in view and its rod shows the direction).
    """
    hx, hy, hz = head
    dx, dy = aircraft[0] - hx, aircraft[1] - hy
    h = math.hypot(dx, dy) or 1.0
    ux, uy = dx / h, dy / h
    cam = (hx - back * ux, hy - back * uy, hz + up)
    yaw = math.atan2(uy, ux)
    head_el = math.atan2(hz - cam[2], back)
    air_el = math.atan2(aircraft[2] - cam[2], math.hypot(aircraft[0] - cam[0], aircraft[1] - cam[1]))
    pitch = min((head_el + air_el) / 2, head_el + math.radians(HALF_VFOV_DEG - MARGIN_DEG))
    return cam, quat_from_yaw_pitch(yaw, pitch)


class SmoothDirection:
    """Low-pass filtered unit direction from the head to the aircraft (no ROS). The camera follows this."""

    def __init__(self, tau_s=0.6):
        self.tau = tau_s
        self.u = None

    def update(self, target, dt):
        x, y, z = (target[i] - HEAD_POS[i] for i in range(3))
        n = math.sqrt(x * x + y * y + z * z) or 1.0
        v = (x / n, y / n, z / n)
        if self.u is None or sum(p * q for p, q in zip(self.u, v)) < math.cos(math.radians(SNAP_DEG)):
            self.u = v                       # first position, or a jump (new flight, Reset): no slow swing
            return self.u
        if dt <= 0.0:
            return self.u
        a = dt / (self.tau + dt)
        u = tuple(p + a * (q - p) for p, q in zip(self.u, v))
        n = math.sqrt(sum(c * c for c in u)) or 1.0
        self.u = tuple(c / n for c in u)
        return self.u

    def point(self, dist=10000.0):
        return tuple(HEAD_POS[i] + self.u[i] * dist for i in range(3))


class GuiCamera:
    """Sends poses to Gazebo's GUI camera: in-process gz transport if available, else the `gz service` program."""

    def __init__(self):
        try:
            from gz.msgs10.boolean_pb2 import Boolean
            from gz.msgs10.gui_camera_pb2 import GUICamera
            from gz.msgs10.stringmsg_pb2 import StringMsg
            from gz.transport13 import Node as GzNode
            self.types = (Boolean, GUICamera, StringMsg)
            self.node = GzNode()
        except ImportError:
            self.node = None
        self.busy = None

    def ready(self):
        return self.busy is None or not (self.busy.is_alive() if isinstance(self.busy, threading.Thread)
                                         else self.busy.poll() is None)

    def _cli(self, service, reqtype, req):
        return subprocess.Popen(["gz", "service", "-s", service, "--reqtype", reqtype, "--reptype", "gz.msgs.Boolean",
                                 "--timeout", "1000", "--req", req], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def stop_follow(self):
        if self.node is not None:
            Boolean, _, StringMsg = self.types
            self.node.request("/gui/follow", StringMsg(data=""), StringMsg, Boolean, 1000)
        else:
            self._cli("/gui/follow", "gz.msgs.StringMsg", 'data: ""').wait()

    def move(self, cam, q):
        if self.node is not None:
            Boolean, GUICamera, _ = self.types
            msg = GUICamera()
            p, o = msg.pose.position, msg.pose.orientation
            p.x, p.y, p.z = cam
            o.x, o.y, o.z, o.w = q
            self.busy = threading.Thread(target=self.node.request,
                                         args=("/gui/move_to/pose", msg, GUICamera, Boolean, 1000), daemon=True)
            self.busy.start()
        else:
            (x, y, z), (qx, qy, qz, qw) = cam, q
            self.busy = self._cli("/gui/move_to/pose", "gz.msgs.GUICamera",
                                  f"pose: {{position: {{x: {x:.3f}, y: {y:.3f}, z: {z:.3f}}}, "
                                  f"orientation: {{x: {qx:.5f}, y: {qy:.5f}, z: {qz:.5f}, w: {qw:.5f}}}}}")


def main():
    import time

    import rclpy
    from geometry_msgs.msg import PointStamped
    from rclpy.clock import Clock, ClockType
    from rclpy.node import Node

    class ChaseCamera(Node):
        def __init__(self):
            super().__init__("chase_camera")
            g = lambda k, v: self.declare_parameter(k, v).value
            self.back = float(g("back_m", 2.2))
            self.min_move_deg = float(g("min_move_deg", 0.05))
            self.dir = SmoothDirection(float(g("smooth_s", 0.6)))
            self.gui = GuiCamera()
            self.aircraft = None
            self.follow_cleared = False
            self.sent = None
            self.last = time.monotonic()
            self.create_subscription(PointStamped, "/aircraft/true", self.on_aircraft, 10)
            # wall-clock timer: the GUI camera moves in real time, whatever speed the simulation runs at
            self.create_timer(1.0 / float(g("rate_hz", 6.0)), self.move_camera,
                              clock=Clock(clock_type=ClockType.STEADY_TIME))
            self.get_logger().info("chase camera: " + ("gz transport" if self.gui.node else "gz service program"))

        def on_aircraft(self, msg):
            self.aircraft = (msg.point.x, msg.point.y, msg.point.z)

        def move_camera(self):
            now = time.monotonic()
            dt, self.last = now - self.last, now
            if self.aircraft is None:
                return
            u = self.dir.update(self.aircraft, dt)
            if not self.gui.ready():
                return
            if not self.follow_cleared:
                self.gui.stop_follow()
                self.follow_cleared = True
            if self.sent is not None and math.degrees(math.acos(min(1.0, sum(a * b for a, b in zip(u, self.sent))))) \
                    < self.min_move_deg:
                return
            self.sent = u
            self.gui.move(*chase_pose(self.dir.point(), back=self.back))

    rclpy.init()
    node = ChaseCamera()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
