"""First-person "scope" view from the pan-tilt head (Jasim): a large window of its own ("Head view (AI)"),
and the same picture in RViz (panel "Head view"). Launch argument crosshair:=true|false. The RViz labels and the path
are drawn by scene_labels.py (this node can still draw them with -p scene:=true).

Centre crosshair = where the head points. Red dot = the aircraft now; red line = its last few seconds.
Green line = the predictor's recent predictions (each lead_s ahead); green ring = the latest prediction.
Axes are degrees left/right and up/down from the line of sight. Published on /demo/scope_view
(sensor_msgs/Image), labels on /demo/labels. A still is saved to ~/demo_shots/scope_latest.png every ~5 s.
"""
import collections
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from geometry_msgs.msg import PointStamped, TransformStamped  # noqa: E402
from tf2_ros import TransformBroadcaster  # noqa: E402
from rclpy.node import Node  # noqa: E402
from sensor_msgs.msg import Image, JointState  # noqa: E402

try:
    import cv2  # noqa: E402
except ImportError:          # no OpenCV: RViz still shows the view
    cv2 = None
from geometry_msgs.msg import Point  # noqa: E402
from visualization_msgs.msg import Marker  # noqa: E402

HALF_FOV_DEG = 1.0


def line_of_sight(pan, tilt):
    return np.array([math.cos(tilt) * math.cos(pan), math.cos(tilt) * math.sin(pan), math.sin(tilt)])


def scope_offsets(los, point):
    """(right, up) angles in degrees of point (ENU, seen from the origin) relative to line of sight los."""
    v = np.asarray(point, dtype=float)
    v = v / np.linalg.norm(v)
    right = np.cross(los, [0.0, 0.0, 1.0])
    n = np.linalg.norm(right)
    right = right / n if n > 1e-9 else np.array([0.0, -1.0, 0.0])
    up = np.cross(right, los)
    fwd = float(v @ los)
    return math.degrees(math.atan2(float(v @ right), fwd)), math.degrees(math.atan2(float(v @ up), fwd))


class ScopeView(Node):
    def __init__(self):
        super().__init__("scope_view")
        self.declare_parameter("rate_hz", 3.0)
        self.declare_parameter("window", True)
        self.declare_parameter("label_scale", 1.0)      # 1 = whole-scene RViz view, smaller for the follow view
        self.k = float(self.get_parameter("label_scale").value)
        self.declare_parameter("predictor_name", "AI")  # AI | Kalman | no predictor: only changes the words on screen
        self.declare_parameter("lead_s", 0.3)           # how far ahead /aircraft/predicted is (only changes the words)
        self.declare_parameter("scene", False)          # also draw the RViz labels and path (scene_labels does that now)
        self.lead = float(self.get_parameter("lead_s").value)
        self.scene = bool(self.get_parameter("scene").value)
        self.pname = str(self.get_parameter("predictor_name").value)
        self.pred_word = ("AIM-POINT" if self.pname.lower().startswith("no ") else self.pname.upper().replace(" ", "-") + "-PREDICTION")
        self.window = bool(self.get_parameter("window").value) and cv2 is not None
        self.los = None
        self.true_hist = collections.deque(maxlen=50)    # 5 s of the true position (10 Hz)
        self.pred_hist = collections.deque(maxlen=50)    # 5 s of AI predictions
        self.path_hist = collections.deque(maxlen=300)   # 30 s of AI predictions, for the RViz path line
        self.pub = self.create_publisher(Image, "/demo/scope_view", 2)
        self.path_pub = self.create_publisher(Marker, "/demo/predicted_path", 5)
        self.label_pub = self.create_publisher(Marker, "/demo/labels", 10)
        self.create_subscription(JointState, "/pan_tilt/joint_states", self.on_state, 10)
        self.create_subscription(PointStamped, "/aircraft/true", lambda m: self.true_hist.append(
            (m.point.x, m.point.y, m.point.z)), 10)
        self.create_subscription(PointStamped, "/aircraft/predicted", self.on_pred, 10)
        self.tf = TransformBroadcaster(self)            # frame "aircraft_view" for RViz's follow view
        self.out = os.path.expanduser("~/demo_shots/scope_latest.png")
        os.makedirs(os.path.dirname(self.out), exist_ok=True)
        self.frames = 0
        self.setup_figure()
        self.create_timer(1.0 / float(self.get_parameter("rate_hz").value), self.render)

    def setup_figure(self):
        """Draw the static parts once; each frame only moves the lines (cheap, leaves CPU for Gazebo)."""
        self.fig, ax = plt.subplots(figsize=(10, 7.5), dpi=90)
        ax.set_facecolor("#0b1a2b")
        ax.axhline(0, color="white", lw=0.8, alpha=0.7)
        ax.axvline(0, color="white", lw=0.8, alpha=0.7)
        ax.add_patch(plt.Circle((0, 0), 0.1, fill=False, color="white", lw=1.5))
        self.true_line, = ax.plot([], [], color="red", lw=2.5, alpha=0.8, label="aircraft path, last 5 s (true)")
        self.true_dot, = ax.plot([], [], "o", color="red", ms=14, label="aircraft now")
        self.pred_line, = ax.plot([], [], color="lime", lw=2.5, alpha=0.9, label=f"{self.pname} predicted path (each point {self.lead:g} s ahead)")
        self.pred_dot, = ax.plot([], [], "o", mfc="none", mec="lime", ms=20, mew=3, label=f"{self.pname} latest prediction")
        ax.set_xlim(-HALF_FOV_DEG, HALF_FOV_DEG)
        ax.set_ylim(-HALF_FOV_DEG * 0.75, HALF_FOV_DEG * 0.75)
        ax.set_xlabel("left / right of where the head points (degrees)", fontsize=14)
        ax.set_ylabel("down / up (degrees)", fontsize=14)
        ax.tick_params(labelsize=12)
        self.fig.suptitle(f"HEAD VIEW ({self.pname}): what the pan-tilt head sees", fontsize=18, weight="bold")
        self.title = ax.set_title("", fontsize=16, color="darkred", weight="bold", pad=10)
        ax.text(0.0, 0.115, "head aims here", color="white", fontsize=12, ha="center", va="bottom")
        ax.text(0.99, 0.98, "crosshair = where the head points\n"
                "red = the aircraft (real position)\n"
                f"green = where the {self.pname} says it will be in {self.lead:g} s\n"
                "the head steers to the green ring, so the\n"
                "red dot stays near the centre", transform=ax.transAxes, fontsize=12, color="white",
                ha="right", va="top", multialignment="left", bbox=dict(facecolor="#1d3150", edgecolor="white", alpha=0.85))
        ax.legend(loc="lower left", fontsize=12, facecolor="#0b1a2b", labelcolor="white")
        self.fig.tight_layout(rect=(0, 0, 1, 0.94))

    def on_pred(self, m):
        p = (m.point.x, m.point.y, m.point.z)
        self.pred_hist.append(p)
        self.path_hist.append(p)

    def on_state(self, msg):
        if "pan_joint" in msg.name and "tilt_joint" in msg.name:
            self.los = line_of_sight(msg.position[msg.name.index("pan_joint")],
                                     msg.position[msg.name.index("tilt_joint")])

    def render(self):
        if self.los is None or not self.true_hist:
            return
        t = np.array([scope_offsets(self.los, p) for p in self.true_hist])
        self.true_line.set_data(t[:, 0], t[:, 1])
        self.true_dot.set_data([t[-1, 0]], [t[-1, 1]])
        if self.pred_hist:
            p = np.array([scope_offsets(self.los, q) for q in self.pred_hist])
            self.pred_line.set_data(p[:, 0], p[:, 1])
            self.pred_dot.set_data([p[-1, 0]], [p[-1, 1]])
        err = math.hypot(t[-1, 0], t[-1, 1])
        self.title.set_text(f"NOW: head is {err:.3f} deg off the aircraft")
        self.fig.canvas.draw()
        img = np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3].copy()
        msg = Image()
        msg.header.frame_id = "pointer_link"
        msg.height, msg.width = img.shape[0], img.shape[1]
        msg.encoding = "rgb8"
        msg.step = img.shape[1] * 3
        msg.data = img.tobytes()
        self.pub.publish(msg)
        if self.window:
            cv2.imshow(f"Head view ({self.pname})", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            cv2.waitKey(1)
        self.frames += 1
        if self.frames % 15 == 1:                  # save a still every ~5 s for the slides
            self.fig.savefig(self.out)
        if self.scene:                             # off by default: the scene_labels node draws these now
            self.publish_path()
            self.publish_labels(err)

    def label(self, mid, text, xyz, rgb, height):
        m = Marker()
        m.header.frame_id = "enu"
        m.ns, m.id = "labels", mid
        m.type, m.action = Marker.TEXT_VIEW_FACING, Marker.ADD
        m.pose.position = Point(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]))
        m.pose.orientation.w = 1.0
        m.scale.z = float(height) * self.k
        m.color.r, m.color.g, m.color.b, m.color.a = float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0
        m.text = text                          # one word only: RViz text markers mangle spaces
        self.label_pub.publish(m)

    def publish_labels(self, now_err):
        """Words in the RViz 3D scene, sized for the km-scale view. One word each (RViz mangles spaces)."""
        x, y, z = self.true_hist[-1]
        k = self.k
        self.label(0, "AIRCRAFT", (x, y, z + 1500 * k), (1.0, 0.3, 0.3), 900)
        if self.pred_hist:
            px, py, pz = self.pred_hist[-1]
            self.label(1, self.pred_word, (px, py, pz - 1500 * k), (0.3, 1.0, 0.3), 800)
        self.label(2, "PAN-TILT-HEAD", (0, 0, -900), (1.0, 1.0, 1.0), 900)
        self.label(3, "LINE-OF-SIGHT", (0.35 * x, 0.35 * y, 0.35 * z), (1.0, 0.9, 0.2), 700)
        self.label(4, f"NOW={now_err:.3f}deg", (0, 0, -2600), (1.0, 0.45, 0.45), 900)
        if len(self.pred_hist) >= 4:                    # prediction made 0.3 s ago vs aircraft now
            p, q = np.array(self.pred_hist[-4]), np.array(self.true_hist[-1])
            c = float(p @ q / (np.linalg.norm(p) * np.linalg.norm(q)))
            self.label(5, f"AHEAD={math.degrees(math.acos(min(1.0, max(-1.0, c)))):.3f}deg", (0, 0, -4200),
                       (0.4, 1.0, 0.4), 900)


    def publish_path(self):
        """Green line of the AI's predicted positions in the 3D RViz view."""
        if self.true_hist:                               # RViz follow view centres on this frame
            t = TransformStamped()
            t.header.stamp = self.get_clock().now().to_msg()
            t.header.frame_id, t.child_frame_id = "enu", "aircraft_view"
            x, y, z = self.true_hist[-1]
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = x, y, z
            t.transform.rotation.w = 1.0
            self.tf.sendTransform(t)
        if len(self.path_hist) < 2:
            return
        m = Marker()
        m.header.frame_id = "enu"            # stamp 0 = use the latest transform (RViz runs on sim time)
        m.ns, m.id = "ai_path", 0
        m.type, m.action = Marker.LINE_STRIP, Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x = 60.0
        m.color.r, m.color.g, m.color.b, m.color.a = 0.1, 1.0, 0.2, 1.0
        m.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in self.path_hist]
        self.path_pub.publish(m)


def main():
    rclpy.init()
    node = ScopeView()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
