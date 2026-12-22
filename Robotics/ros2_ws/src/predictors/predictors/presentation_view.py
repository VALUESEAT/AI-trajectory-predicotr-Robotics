"""Presentation window: the aircraft flying, the head tracing it, and live graphs of the predictions.

One window (16:9), meant to sit next to the Gazebo window during the final presentation:
  LEFT   top view of the flight: the aircraft and its trail, the line of sight of the head, and the head's own
         "aim trace" (where the head has been pointing, drawn at the aircraft's distance). When the head tracks
         well the yellow aim trace lies on the red flight path.
  RIGHT  top    "path match": the last 4 s of the real path (red), the noisy measurements (grey) and every
                prediction (coloured dots, each joined by a thin line to where the aircraft really was at that
                moment). Sideways distances are magnified, so a few metres of error are visible.
         bottom error in metres over the last 30 s: raw measurement (grey) against the prediction (colour).
  TOP    one line with the head error now, the prediction error and the raw measurement error.

The drawing (class PresentationView) has no ROS in it, so it can be tested anywhere. The node at the bottom feeds it:
  ros2 run predictors presentation_view --ros-args -p predictor_name:=Kalman -p lead_s:=0.3
Reads /aircraft/true, /aircraft/measured, /aircraft/predicted and /pan_tilt/joint_states. Window name "Presentation view";
the picture is also published on /demo/presentation_view and saved to ~/demo_shots/presentation_latest.png.
"""
import collections
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLOURS = {"AI": "#0e9f6e", "Kalman": "#e8871a"}
GREY = "#8a8f98"
RED = "#d62828"
YELLOW = "#f2b700"
PATH_WINDOW_S = 4.0       # seconds shown in the path-match graph
ERROR_WINDOW_S = 30.0     # seconds shown in the error graph
HIT_M = 20.0              # a prediction counts as accurate when it lands within this many metres of the real position


def accuracy_percent(errors_m, tol_m=HIT_M):
    """Share of predictions (in percent) that landed within tol_m metres of where the aircraft really was."""
    e = np.asarray(errors_m, dtype=float)
    return float("nan") if e.size == 0 else 100.0 * float(np.mean(e <= tol_m))


def _interp(times, values, t):
    """Linear interpolation of an (N, 3) array at time t."""
    return np.array([np.interp(t, times, values[:, k]) for k in range(3)])


class PresentationView:
    def __init__(self, predictor_name="AI", lead_s=0.3, figsize=(16, 9), dpi=70, hit_m=HIT_M):
        self.name = predictor_name
        self.lead = float(lead_s)
        self.hit_m = float(hit_m)
        self.colour = COLOURS.get(predictor_name, GREY)
        self.what = f"{predictor_name} prediction" if self.lead > 0 else "aim point (raw radar)"   # no predictor: it aims at the measurement
        self.true = collections.deque(maxlen=4000)          # (t, xyz)
        self.meas = collections.deque(maxlen=800)
        self.pred = collections.deque(maxlen=800)
        self.aim = collections.deque(maxlen=4000)            # (east, north) metres where the head pointed, at the aircraft's distance
        self.pan = self.tilt = None
        self.fig = plt.figure(figsize=figsize, dpi=dpi, facecolor="#f4f6f9")
        gs = self.fig.add_gridspec(2, 2, width_ratios=[1.2, 1.0], height_ratios=[1.15, 1.0],
                                   left=0.045, right=0.985, bottom=0.07, top=0.87, wspace=0.17, hspace=0.36)
        self.ax_scene = self.fig.add_subplot(gs[:, 0])
        self.ax_path = self.fig.add_subplot(gs[0, 1])
        self.ax_err = self.fig.add_subplot(gs[1, 1])
        self.headline = self.fig.text(0.5, 0.955, "", ha="center", va="center", fontsize=20, weight="bold", color="#101c2c")
        self.subline = self.fig.text(0.5, 0.905, "", ha="center", va="center", fontsize=13, color="#566275")
        self._setup_scene()
        self._setup_path()
        self._setup_error()
        self.frames = 0

    # ---------------- data in ----------------
    def add_true(self, t, p):
        self.true.append((t, tuple(p)))
        nan = (float("nan"), float("nan"))
        if self.pan is None:
            self.aim.append(nan)
            return
        # draw the aim trace only once the head has locked on (within 2 degrees), not during its first swing onto the aircraft
        los = (math.cos(self.tilt) * math.cos(self.pan), math.cos(self.tilt) * math.sin(self.pan), math.sin(self.tilt))
        n = math.sqrt(sum(c * c for c in p))
        off = math.degrees(math.acos(max(-1.0, min(1.0, sum(a * b for a, b in zip(los, p)) / n)))) if n > 0 else 99.0
        r = math.hypot(p[0], p[1])
        self.aim.append((r * math.cos(self.pan), r * math.sin(self.pan)) if off < 2.0 else nan)

    def add_measured(self, t, p):
        self.meas.append((t, tuple(p)))

    def add_predicted(self, t, p):
        """t = time stamp of the measurement the prediction was made from; it is a position at t + lead."""
        self.pred.append((t, tuple(p)))

    def set_head(self, pan, tilt):
        self.pan, self.tilt = pan, tilt

    # ---------------- set-up of the three graphs ----------------
    def _setup_scene(self):
        ax = self.ax_scene
        ax.set_facecolor("white")
        ax.set_title("Top view: the aircraft flies, the head follows", loc="left", fontsize=15, weight="bold")
        ax.set_xlabel("East (km)")
        ax.set_ylabel("North (km)")
        ax.grid(alpha=0.25)
        for r in (5, 10, 15, 20):
            ax.add_patch(plt.Circle((0, 0), r, fill=False, ec="#cfd5de", lw=1, ls="--"))
            ax.text(r * 0.7071, r * 0.7071, f"{r} km", color="#9aa4b2", fontsize=9, ha="left", va="bottom", clip_on=True)
        self.aim_line, = ax.plot([], [], color=YELLOW, lw=6, alpha=0.55, solid_capstyle="round", label="where the head pointed")
        self.trail_line, = ax.plot([], [], color=RED, lw=2, label="real flight path")
        self.los_line, = ax.plot([], [], color=YELLOW, lw=2.5, label="line of sight of the head")
        self.meas_dots, = ax.plot([], [], ".", color=GREY, ms=5, alpha=0.7, label="noisy radar points")
        self.air_dot, = ax.plot([], [], "o", color=RED, ms=13, zorder=5, label="aircraft now")
        self.pred_ring, = ax.plot([], [], "o", mfc="none", mec=self.colour, mew=3, ms=24, zorder=6, label=f"{self.what}" + (f", {self.lead:g} s ahead" if self.lead > 0 else ""))
        ax.plot([0], [0], "s", color="#101c2c", ms=13, zorder=7)
        ax.text(0, 0, "  pan-tilt head", va="top", ha="left", fontsize=11, weight="bold", color="#101c2c")
        self.stat_text = ax.text(0.015, 0.02, "", transform=ax.transAxes, fontsize=12, va="bottom", ha="left",
                                 bbox=dict(facecolor="white", edgecolor="#cfd5de", alpha=0.9))
        ax.legend(loc="best", fontsize=9, framealpha=0.9)
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.set_aspect("equal", adjustable="box")

    def _setup_path(self):
        ax = self.ax_path
        ax.set_facecolor("white")
        ax.set_title("Path match: real path and predictions (last 4 s)", loc="left", fontsize=13, weight="bold")
        ax.set_xlabel("along the flight direction (m), 0 = aircraft now")
        ax.set_ylabel("sideways (m, magnified)")
        ax.grid(alpha=0.25)
        ax.axhline(0, color="#e8c4c4", lw=0.8)
        self.p_true, = ax.plot([], [], color=RED, lw=3, label="real path")
        self.p_meas, = ax.plot([], [], "x", color=GREY, ms=7, mew=1.6, label="noisy radar points")
        self.p_link = matplotlib.collections.LineCollection([], colors=self.colour, linewidths=1.0, alpha=0.7)
        ax.add_collection(self.p_link)
        self.p_pred, = ax.plot([], [], "o", color=self.colour, ms=7, label=f"{self.what}s (line = error to the real position)")
        self.p_future, = ax.plot([], [], "o", mfc="white", mec=self.colour, mew=2.5, ms=10, label="latest predictions (still ahead)")
        self.p_now, = ax.plot([], [], "o", color=RED, ms=10, zorder=5)
        ax.legend(loc="upper left", fontsize=9, framealpha=0.95)

    def _setup_error(self):
        ax = self.ax_err
        ax.set_facecolor("white")
        ax.set_title("Error in metres, last 30 s", loc="left", fontsize=13, weight="bold")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("distance to the real position (m)")
        ax.grid(alpha=0.25)
        self.e_meas, = ax.plot([], [], color=GREY, lw=1.6, label="raw radar measurement")
        self.e_pred, = ax.plot([], [], color=self.colour, lw=2.4, label=self.what)
        self.e_text = ax.text(0.99, 0.96, "", transform=ax.transAxes, ha="right", va="top", fontsize=11.5, weight="bold", linespacing=1.4,
                                  bbox=dict(facecolor="white", edgecolor="#cfd5de", alpha=0.92), zorder=10)
        ax.legend(loc="upper left", fontsize=9, framealpha=0.95)

    # ---------------- drawing ----------------
    def render(self):
        """Redraw everything; returns the picture as an (H, W, 3) uint8 array. Does nothing until the first true point."""
        if len(self.true) < 3:
            return None
        T = np.array([t for t, _ in self.true])
        P = np.array([p for _, p in self.true], dtype=float)
        now, here = T[-1], P[-1]
        km = P / 1000.0
        # ---- scene
        self.trail_line.set_data(km[:, 0], km[:, 1])
        aim = np.array(self.aim, dtype=float) / 1000.0
        self.aim_line.set_data(aim[:, 0], aim[:, 1])
        self.air_dot.set_data([km[-1, 0]], [km[-1, 1]])
        if self.pan is not None:
            r = math.hypot(here[0], here[1]) / 1000.0
            self.los_line.set_data([0, r * math.cos(self.pan)], [0, r * math.sin(self.pan)])
        mm = np.array([p for t, p in self.meas if t > now - 6.0], dtype=float) / 1000.0
        self.meas_dots.set_data(mm[:, 0] if len(mm) else [], mm[:, 1] if len(mm) else [])
        if self.pred:
            lp = np.array(self.pred[-1][1]) / 1000.0
            self.pred_ring.set_data([lp[0]], [lp[1]])
        # square view that grows with the flight: bounding box of the path and the head (the origin)
        lo_x, hi_x = min(km[:, 0].min(), 0.0), max(km[:, 0].max(), 0.0)
        lo_y, hi_y = min(km[:, 1].min(), 0.0), max(km[:, 1].max(), 0.0)
        span = max(hi_x - lo_x, hi_y - lo_y, 6.0) * 1.18
        mx, my = (lo_x + hi_x) / 2, (lo_y + hi_y) / 2
        self.ax_scene.set_xlim(mx - span / 2, mx + span / 2)
        self.ax_scene.set_ylim(my - span / 2, my + span / 2)
        recent = (T > now - 1.0)
        speed = float(np.linalg.norm(P[-1] - P[recent][0]) / max(now - T[recent][0], 1e-6)) if recent.sum() > 1 else 0.0
        dist = float(np.linalg.norm(here))
        self.stat_text.set_text(f"altitude {here[2] / 1000:.1f} km    speed {speed:.0f} m/s    distance {dist / 1000:.1f} km")

        # ---- error numbers: prediction made at t is compared with the real position at t + lead
        def err_series(items, shift, since):
            ts, es = [], []
            for t, p in items:
                if t < since or t + shift > now:
                    continue
                ts.append(t)
                es.append(float(np.linalg.norm(np.array(p) - _interp(T, P, t + shift))))
            return np.array(ts), np.array(es)

        since = now - ERROR_WINDOW_S
        tm, em = err_series(self.meas, 0.0, since)
        tp, ep = err_series(self.pred, self.lead, since)
        t0 = max(T[0], now - ERROR_WINDOW_S)
        self.e_meas.set_data(tm - t0, em)
        self.e_pred.set_data(tp - t0, ep)
        top = max(30.0, float(max(em.max() if len(em) else 0, ep.max() if len(ep) else 0)) * 1.15)
        self.ax_err.set_xlim(0, ERROR_WINDOW_S)
        self.ax_err.set_ylim(0, top)
        rm = math.sqrt(float(np.mean(em ** 2))) if len(em) else float("nan")
        rp = math.sqrt(float(np.mean(ep ** 2))) if len(ep) else float("nan")
        am, ap = accuracy_percent(em, self.hit_m), accuracy_percent(ep, self.hit_m)
        self.accuracy, self.raw_accuracy = ap, am
        who = self.name if self.lead > 0 else "aim point"
        self.e_text.set_text(f"average error (RMS)\nraw radar {rm:.1f} m\n{who} {rp:.1f} m\n"
                             f"accuracy (within {self.hit_m:g} m)\nraw radar {am:.0f}%\n{who} {ap:.0f}%")
        self.e_text.set_color(self.colour)

        # ---- path match in a frame that moves with the aircraft: along the flight direction and sideways
        win = T > now - PATH_WINDOW_S
        if win.sum() >= 3:
            d = P[-1, :2] - P[win][0, :2]
            n = np.linalg.norm(d)
            u = d / n if n > 1e-6 else np.array([1.0, 0.0])
            side = np.array([-u[1], u[0]])
            frame = lambda q: (np.array(q[:2]) - here[:2]) @ np.stack([u, side], axis=1)
            tr = np.array([frame(q) for q in P[win]])
            self.p_true.set_data(tr[:, 0], tr[:, 1])
            self.p_now.set_data([0], [0])
            ms = [(t, frame(p)) for t, p in self.meas if t > now - PATH_WINDOW_S]
            self.p_meas.set_data([m[1][0] for m in ms], [m[1][1] for m in ms])
            segs, past, future = [], [], []
            for t, p in self.pred:
                target = t + self.lead
                if target < now - PATH_WINDOW_S:
                    continue
                q = frame(p)
                if target <= now:
                    segs.append([tuple(q), tuple(frame(_interp(T, P, target)))])
                    past.append(q)
                else:
                    future.append(q)
            self.p_link.set_segments(segs)
            self.p_pred.set_data([q[0] for q in past], [q[1] for q in past])
            self.p_future.set_data([q[0] for q in future], [q[1] for q in future])
            allx = np.concatenate([tr[:, 0], [m[1][0] for m in ms] or [0], [q[0] for q in past + future] or [0]])
            ally = np.concatenate([tr[:, 1], [m[1][1] for m in ms] or [0], [q[1] for q in past + future] or [0]])
            self.ax_path.set_xlim(allx.min() - 0.03 * (np.ptp(allx) + 1), allx.max() + 0.06 * (np.ptp(allx) + 1))
            half_side = max(25.0, float(np.abs(ally).max()) * 1.2)
            self.ax_path.set_ylim(-half_side, half_side)

        # ---- head line
        if self.pan is not None:
            los = np.array([math.cos(self.tilt) * math.cos(self.pan), math.cos(self.tilt) * math.sin(self.pan), math.sin(self.tilt)])
            truth = here / np.linalg.norm(here)
            head_err = math.degrees(math.acos(max(-1.0, min(1.0, float(los @ truth)))))
            self.headline.set_text(f"{self.name}:  prediction accuracy {ap:.0f}%   |   head is {head_err:.3f}° off the aircraft")
        else:
            self.headline.set_text(f"{self.name}: waiting for the head")
        self.subline.set_text(f"accuracy = predictions within {self.hit_m:g} m of the real flight path, last {ERROR_WINDOW_S:.0f} s "
                              f"(raw radar {am:.0f}%)   |   prediction error {rp:.1f} m  (raw radar {rm:.1f} m)   |   time {now - T[0]:.0f} s")
        self.fig.canvas.draw()
        self.frames += 1
        return np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3].copy()


# ======================= ROS 2 node =======================
def main():
    import rclpy
    from geometry_msgs.msg import PointStamped
    from rclpy.node import Node
    from sensor_msgs.msg import Image, JointState

    try:
        import cv2
    except ImportError:
        cv2 = None

    class PresentationNode(Node):
        def __init__(self):
            super().__init__("presentation_view")
            self.declare_parameter("predictor_name", "AI")
            self.declare_parameter("lead_s", 0.3)
            self.declare_parameter("rate_hz", 3.0)
            self.declare_parameter("window", True)
            self.declare_parameter("hit_m", HIT_M)          # accuracy tolerance in metres
            name = str(self.get_parameter("predictor_name").value)
            self.view = PresentationView(name, float(self.get_parameter("lead_s").value),
                                         hit_m=float(self.get_parameter("hit_m").value))
            self.window = bool(self.get_parameter("window").value) and cv2 is not None
            if bool(self.get_parameter("window").value) and cv2 is None:
                self.get_logger().warn("OpenCV is missing, so there is no window: pip install opencv-python. "
                                       "The picture is still saved to ~/demo_shots/presentation_latest.png")
            if self.window:
                cv2.namedWindow("Presentation view", cv2.WINDOW_NORMAL)     # resizable: drag it larger for the projector
            self.pub = self.create_publisher(Image, "/demo/presentation_view", 2)
            self.out = os.path.expanduser("~/demo_shots/presentation_latest.png")
            os.makedirs(os.path.dirname(self.out), exist_ok=True)
            stamp = lambda m: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            xyz = lambda m: (m.point.x, m.point.y, m.point.z)
            self.create_subscription(PointStamped, "/aircraft/true", lambda m: self.view.add_true(stamp(m), xyz(m)), 10)
            self.create_subscription(PointStamped, "/aircraft/measured", lambda m: self.view.add_measured(stamp(m), xyz(m)), 10)
            self.create_subscription(PointStamped, "/aircraft/predicted", lambda m: self.view.add_predicted(stamp(m), xyz(m)), 10)
            self.create_subscription(JointState, "/pan_tilt/joint_states", self.on_state, 10)
            self.create_timer(1.0 / float(self.get_parameter("rate_hz").value), self.draw)
            self.get_logger().info(f"presentation view: predictor {name}, lead {self.view.lead} s")

        def on_state(self, msg):
            if "pan_joint" in msg.name and "tilt_joint" in msg.name:
                self.view.set_head(msg.position[msg.name.index("pan_joint")], msg.position[msg.name.index("tilt_joint")])

        def draw(self):
            img = self.view.render()
            if img is None:
                return
            m = Image()
            m.header.frame_id = "enu"
            m.height, m.width, m.encoding, m.step = img.shape[0], img.shape[1], "rgb8", img.shape[1] * 3
            m.data = img.tobytes()
            self.pub.publish(m)
            if self.window:
                cv2.imshow("Presentation view", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                cv2.waitKey(1)
            if self.view.frames % 12 == 1:
                self.view.fig.savefig(self.out)

    rclpy.init()
    node = PresentationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
