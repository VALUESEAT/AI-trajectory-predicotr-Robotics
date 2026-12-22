"""Trails view: no predictor, Kalman filter and AI side by side on the SAME flight and the SAME noisy radar points.

One window (16:9). Every panel is drawn in a frame that moves with the aircraft: left-right is the flight direction
(0 = the aircraft now), up-down is how far a point lies off the real path (magnified, so a few metres show).
  TOP, three panels   the last 4 s of the real path (red); the method's own points (each joined by a thin line to where
                      the aircraft really was); the forecast it made 1 s ago (dashed) against what really happened (red);
                      the forecast it makes now for the next second (thick line). No predictor = the raw radar points.
                      Under each title: average error and accuracy (share of predictions within 20 m).
  BOTTOM              error in metres over the last 30 s for all three.

The drawing (class TrailsView) has no ROS in it, so it can be tested anywhere. The node at the bottom feeds it:
  ros2 run predictors trails_view --ros-args -p ai_topic:=/aircraft/predicted -p kalman_topic:=/aircraft/predicted_kalman \
      -p ai_path_topic:=/aircraft/predicted_path -p kalman_path_topic:=/aircraft/predicted_path_kalman
Window "Trails view"; also published on /demo/trails_view and saved to ~/demo_shots/trails_latest.png.
"""
import collections
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from predictors.compare_view import COLOUR, CompareView  # noqa: E402
from predictors.presentation_view import HIT_M, RED, _interp  # noqa: E402

PATH_WINDOW_S = 4.0       # seconds of real path shown in each panel
FORECAST_AGE_S = 1.0      # the "made 1 s ago" forecast
ERROR_WINDOW_S = 30.0
PANELS = (("raw radar", "No predictor", "the head aims at the raw radar points"),
          ("Kalman", "Kalman filter", "extends the recent straight line"),
          ("AI", "AI (GRU)", "learned from thousands of flights"))


class TrailsView:
    def __init__(self, lead_s=0.1, hit_m=HIT_M, drives="AI", figsize=(16, 9), dpi=70):
        self.lead = float(lead_s)
        self.hit_m = float(hit_m)
        self.drives = drives
        self.score = CompareView(lead_s, hit_m, drives, figsize=(2, 2), dpi=30)   # reused only for the scoring
        plt.close(self.score.fig)
        self.true = collections.deque(maxlen=4000)
        self.points = {s: collections.deque(maxlen=600) for s in ("raw radar", "Kalman", "AI")}
        self.paths = {s: collections.deque(maxlen=60) for s in ("Kalman", "AI")}     # (t0, [(h, xyz)])
        self.frames = 0
        self.fig = plt.figure(figsize=figsize, dpi=dpi, facecolor="#f4f6f9")
        gs = self.fig.add_gridspec(2, 3, height_ratios=[1.5, 1.0], left=0.05, right=0.985, bottom=0.075, top=0.80,
                                   wspace=0.14, hspace=0.34)
        self.ax = {s: self.fig.add_subplot(gs[0, i]) for i, (s, _, _) in enumerate(PANELS)}
        self.ax_err = self.fig.add_subplot(gs[1, :])
        self.headline = self.fig.text(0.5, 0.955, "", ha="center", va="center", fontsize=21, weight="bold", color="#101c2c")
        self.subline = self.fig.text(0.5, 0.905, "", ha="center", va="center", fontsize=13, color="#566275")
        self.err_lines = {}
        from matplotlib.lines import Line2D
        grey = "#444444"
        self.fig.legend(handles=[Line2D([], [], color=RED, lw=3, label="real path (last 4 s)"),
                                 Line2D([], [], color=grey, marker="o", lw=0, ms=6, label="the method's points, thin line = error"),
                                 Line2D([], [], color=grey, lw=2.2, ls="--", label="forecast made 1 s ago"),
                                 Line2D([], [], color=grey, lw=4.5, alpha=0.8, label="forecast now (next second)")],
                        loc="center", bbox_to_anchor=(0.5, 0.845), ncol=4, fontsize=11, frameon=False)
        self._setup_error()

    # ---------------- data in ----------------
    def add_true(self, t, p):
        self.true.append((t, tuple(p)))
        self.score.add_true(t, p)

    def add_point(self, series, t, p):
        """series 'raw radar' / 'Kalman' / 'AI'; t = stamp of the measurement it came from; p = the point (at t + lead)."""
        self.points[series].append((t, tuple(p)))
        self.score.add(series, t, p)

    def add_path(self, series, t0, path):
        """The forecast made at t0: [(horizon_s, xyz)]."""
        if path:
            self.paths[series].append((t0, list(path)))

    # ---------------- drawing ----------------
    def _setup_error(self):
        ax = self.ax_err
        ax.set_facecolor("white")
        ax.set_title("Error of each method, metres (last 30 s)", loc="left", fontsize=13, weight="bold")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("distance to the real position (m)")
        ax.grid(alpha=0.25)
        ax.axhline(self.hit_m, color="#101c2c", lw=1.2, ls="--")
        ax.text(0.005, self.hit_m, f" {self.hit_m:g} m = accurate", transform=ax.get_yaxis_transform(), va="bottom",
                ha="left", fontsize=10, color="#101c2c")
        for s, name, _ in PANELS:
            self.err_lines[s], = ax.plot([], [], color=COLOUR[s], lw=1.4 if s == "raw radar" else 2.4, label=name)
        ax.legend(loc="upper right", fontsize=11, ncol=3, framealpha=0.95)

    def render(self):
        """Redraw everything; returns an (H, W, 3) uint8 array, or None until there is data."""
        if len(self.true) < 3:
            return None
        self.score.score()
        T = np.array([t for t, _ in self.true])
        P = np.array([p for _, p in self.true], dtype=float)
        now, here = T[-1], P[-1]
        win = T > now - PATH_WINDOW_S
        if win.sum() < 3:
            return None
        d = P[-1] - P[win][0]
        n = float(np.linalg.norm(d))
        u = d / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])
        side = np.cross([0.0, 0.0, 1.0], u)
        side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else np.array([0.0, 1.0, 0.0])

        def frame(q):
            w = np.asarray(q, dtype=float) - here
            along = float(w @ u)
            perp = w - along * u
            off = float(np.linalg.norm(perp)) * (1.0 if float(perp @ side) >= 0 else -1.0)
            return along, off

        summ = self.score.summary()
        fcast_t = now - FORECAST_AGE_S
        truth = [frame(p) for p in P[win]]
        lim_off = 30.0
        for s, name, blurb in PANELS:
            ax = self.ax[s]
            ax.clear()
            ax.set_facecolor("white")
            ax.grid(alpha=0.25)
            ax.axhline(0, color="#e8c4c4", lw=0.8)
            col = COLOUR[s]
            rms, acc, _ = summ[s]
            ax.set_title(name, loc="left", fontsize=15, weight="bold", color=col if s != "raw radar" else "#566275")
            ax.text(0.99, 1.02, f"error {rms:.1f} m   accurate {acc:.0f}%" if rms == rms else "waiting", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=12, weight="bold", color="#101c2c")
            ax.plot([a for a, _ in truth], [o for _, o in truth], color=RED, lw=3, label="real path", zorder=3)
            ax.plot([0], [0], "o", color=RED, ms=9, zorder=5)
            shift = 0.0 if s == "raw radar" else self.lead
            segs_x, segs_y, px, py = [], [], [], []
            for t, p in self.points[s]:
                if t + shift < now - PATH_WINDOW_S or t + shift > now:
                    continue
                q = frame(p)
                r = frame(_interp(T, P, t + shift))
                ax.plot([q[0], r[0]], [q[1], r[1]], color=col, lw=0.9, alpha=0.6, zorder=2)
                px.append(q[0]); py.append(q[1])
                lim_off = max(lim_off, abs(q[1]) * 1.15)
            ax.plot(px, py, "x" if s == "raw radar" else "o", color=col, ms=7 if s == "raw radar" else 6, mew=1.6,
                    alpha=0.9, zorder=4, label="radar points" if s == "raw radar" else "its points")
            if s in self.paths and self.paths[s]:
                old = [(t0, pa) for t0, pa in self.paths[s] if t0 <= fcast_t]
                if old:                                               # the forecast made ~1 s ago, against what happened
                    t0, pa = old[-1]
                    pts = [frame(q) for h, q in pa if t0 + h <= now + 0.05]
                    if len(pts) >= 2:
                        ax.plot([a for a, _ in pts], [o for _, o in pts], color=col, lw=2.2, ls="--", zorder=4,
                                label="forecast made 1 s ago")
                        lim_off = max(lim_off, max(abs(o) for _, o in pts) * 1.15)
                t0, pa = self.paths[s][-1]
                ahead = [(0.0, 0.0)] + [frame(p) for _, p in pa]
                ax.plot([a for a, _ in ahead], [o for _, o in ahead], color=col, lw=4.5, alpha=0.85, zorder=4,
                        label="forecast now (next second)")
            ax.set_xlabel("along the flight direction (m), 0 = aircraft now")
            ax.set_ylabel("off the real path (m, magnified)")
        xmin = min(self.ax[s].get_xlim()[0] for s, _, _ in PANELS)
        xmax = max(self.ax[s].get_xlim()[1] for s, _, _ in PANELS)
        lim_off = min(lim_off, 400.0)
        for s, _, _ in PANELS:
            self.ax[s].set_xlim(xmin, xmax)
            self.ax[s].set_ylim(-lim_off, lim_off)
        # error over time
        t0 = max(self.score.T[0], now - ERROR_WINDOW_S)
        top = 2 * self.hit_m
        for s, _, _ in PANELS:
            pts = [(t, e) for t, e in self.score.errors[s] if t >= t0]
            self.err_lines[s].set_data([t - self.score.T[0] for t, _ in pts], [e for _, e in pts])
            if pts:
                top = max(top, max(e for _, e in pts) * 1.1)
        self.ax_err.set_xlim(t0 - self.score.T[0], max(now - self.score.T[0], t0 - self.score.T[0] + 5))
        self.ax_err.set_ylim(0, top)
        r, k, a = (summ[s] for s in ("raw radar", "Kalman", "AI"))
        self.headline.set_text(f"No predictor {r[0]:.1f} m   |   Kalman {k[0]:.1f} m   |   AI {a[0]:.1f} m   (average error)"
                               if r[0] == r[0] else "waiting for data")
        self.subline.set_text(f"accurate (within {self.hit_m:g} m):  none {r[1]:.0f}%   Kalman {k[1]:.0f}%   AI {a[1]:.0f}%"
                              f"      the {self.drives} drives the head      time {now - T[0]:.0f} s")
        self.fig.canvas.draw()
        self.frames += 1
        return np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3].copy()


# ======================= ROS 2 node =======================
def main():
    import rclpy
    from geometry_msgs.msg import PointStamped
    from nav_msgs.msg import Path
    from rclpy.node import Node
    from sensor_msgs.msg import Image

    try:
        import cv2
    except ImportError:
        cv2 = None

    from predictors.demo_pointing import path_points, stamp_s

    class TrailsNode(Node):
        def __init__(self):
            super().__init__("trails_view")
            g = lambda k, v: self.declare_parameter(k, v).value
            self.view = TrailsView(float(g("lead_s", 0.1)), float(g("hit_m", HIT_M)), str(g("drives", "AI")))
            ai_topic, kal_topic = str(g("ai_topic", "/aircraft/predicted")), str(g("kalman_topic", "/aircraft/predicted_kalman"))
            ai_path, kal_path = str(g("ai_path_topic", "/aircraft/predicted_path")), str(g("kalman_path_topic", "/aircraft/predicted_path_kalman"))
            self.window = bool(g("window", True)) and cv2 is not None
            if bool(self.get_parameter("window").value) and cv2 is None:
                self.get_logger().warn("OpenCV is missing, so there is no window: pip install opencv-python")
            if self.window:
                cv2.namedWindow("Trails view", cv2.WINDOW_NORMAL)
            self.pub = self.create_publisher(Image, "/demo/trails_view", 2)
            self.out = os.path.expanduser("~/demo_shots/trails_latest.png")
            os.makedirs(os.path.dirname(self.out), exist_ok=True)
            xyz = lambda m: (m.point.x, m.point.y, m.point.z)
            self.create_subscription(PointStamped, "/aircraft/true", lambda m: self.view.add_true(stamp_s(m.header), xyz(m)), 10)
            self.create_subscription(PointStamped, "/aircraft/measured", lambda m: self.view.add_point("raw radar", stamp_s(m.header), xyz(m)), 10)
            self.create_subscription(PointStamped, ai_topic, lambda m: self.view.add_point("AI", stamp_s(m.header), xyz(m)), 10)
            self.create_subscription(PointStamped, kal_topic, lambda m: self.view.add_point("Kalman", stamp_s(m.header), xyz(m)), 10)
            self.create_subscription(Path, ai_path, lambda m: self.view.add_path("AI", stamp_s(m.header), path_points(m)), 10)
            self.create_subscription(Path, kal_path, lambda m: self.view.add_path("Kalman", stamp_s(m.header), path_points(m)), 10)
            self.create_timer(1.0 / float(g("rate_hz", 2.0)), self.draw)
            self.get_logger().info(f"trails view: AI {ai_topic}, Kalman {kal_topic}")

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
                cv2.imshow("Trails view", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                cv2.waitKey(1)
            if self.view.frames % 10 == 1:
                self.view.fig.savefig(self.out)

    rclpy.init()
    node = TrailsNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
