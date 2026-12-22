"""Compare window: the AI and the Kalman filter predicting the SAME flight from the SAME noisy radar points, live.

Both predictors run at once. One of them drives the head (it publishes /aircraft/predicted); the other runs alongside
on its own topic, so the head is not pulled two ways. Every prediction is scored against where the aircraft really was
lead_s seconds later:
  LEFT          error in metres over the last 30 s: raw radar (grey), AI (green), Kalman (orange)
  RIGHT top     accuracy: share of predictions within hit_m metres of the real flight path (whole run after warm-up)
  RIGHT bottom  average error (RMS, metres, whole run after warm-up)
  TOP           one line with the scores

The drawing (class CompareView) has no ROS in it, so it can be tested anywhere. The node at the bottom feeds it:
  ros2 run predictors compare_view --ros-args -p ai_topic:=/aircraft/predicted -p kalman_topic:=/aircraft/predicted_kalman
The picture is shown in the window "Compare view (AI vs Kalman)", published on /demo/compare_view and saved to
~/demo_shots/compare_latest.png.
"""
import bisect
import collections
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from predictors.presentation_view import COLOURS, GREY, HIT_M, accuracy_percent  # noqa: E402

ERROR_WINDOW_S = 30.0     # seconds shown in the error-over-time graph
WARMUP_S = 3.0            # the AI needs 2 s of measurements before its first prediction; the scores skip this start
SERIES = ("raw radar", "AI", "Kalman")
COLOUR = {"raw radar": GREY, "AI": COLOURS["AI"], "Kalman": COLOURS["Kalman"]}


class CompareView:
    def __init__(self, lead_s=0.3, hit_m=HIT_M, drives="AI", figsize=(16, 9), dpi=70):
        self.lead = float(lead_s)
        self.hit_m = float(hit_m)
        self.drives = drives
        self.T, self.P = [], []                                   # true path: times and positions
        self.pending = {s: collections.deque() for s in SERIES}   # (t, xyz) waiting for the real position at t + shift
        self.errors = {s: [] for s in SERIES}                     # (t, metres), scored once
        self.shift = {"raw radar": 0.0, "AI": self.lead, "Kalman": self.lead}
        self.frames = 0
        self.fig = plt.figure(figsize=figsize, dpi=dpi, facecolor="#f4f6f9")
        gs = self.fig.add_gridspec(2, 2, width_ratios=[1.45, 1.0], left=0.05, right=0.985, bottom=0.08, top=0.85,
                                   wspace=0.2, hspace=0.42)
        self.ax_err = self.fig.add_subplot(gs[:, 0])
        self.ax_acc = self.fig.add_subplot(gs[0, 1])
        self.ax_rms = self.fig.add_subplot(gs[1, 1])
        self.headline = self.fig.text(0.5, 0.95, "", ha="center", va="center", fontsize=21, weight="bold", color="#101c2c")
        self.subline = self.fig.text(0.5, 0.898, "", ha="center", va="center", fontsize=13, color="#566275")
        self._setup()

    # ---------------- data in ----------------
    def add_true(self, t, p):
        if self.T and t <= self.T[-1]:
            return
        self.T.append(t)
        self.P.append(tuple(p))

    def add(self, series, t, p):
        """series: 'raw radar', 'AI' or 'Kalman'; t = stamp of the measurement it came from."""
        self.pending[series].append((t, tuple(p)))

    def _true_at(self, t):
        i = bisect.bisect_left(self.T, t)
        if i == 0:
            return np.array(self.P[0])
        if i >= len(self.T):
            return np.array(self.P[-1])
        t0, t1 = self.T[i - 1], self.T[i]
        w = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
        return (1 - w) * np.array(self.P[i - 1]) + w * np.array(self.P[i])

    def score(self):
        """Score every prediction whose target time has passed; each one is scored once."""
        if not self.T:
            return
        now = self.T[-1]
        for s in SERIES:
            q = self.pending[s]
            while q and q[0][0] + self.shift[s] <= now:
                t, p = q.popleft()
                if t + self.shift[s] < self.T[0]:
                    continue
                self.errors[s].append((t, float(np.linalg.norm(np.array(p) - self._true_at(t + self.shift[s])))))

    def summary(self):
        """{series: (rms_m, accuracy_percent, n)} over the whole run after the warm-up."""
        out = {}
        start = (self.T[0] if self.T else 0.0) + WARMUP_S
        for s in SERIES:
            e = np.array([e for t, e in self.errors[s] if t >= start])
            rms = math.sqrt(float(np.mean(e ** 2))) if len(e) else float("nan")
            out[s] = (rms, accuracy_percent(e, self.hit_m), len(e))
        return out

    # ---------------- drawing ----------------
    def _setup(self):
        ax = self.ax_err
        ax.set_facecolor("white")
        ax.set_title("Error of each prediction, metres (last 30 s): same flight, same radar points", loc="left",
                     fontsize=14, weight="bold")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("distance to the real position (m)")
        ax.grid(alpha=0.25)
        ax.axhline(self.hit_m, color="#101c2c", lw=1.2, ls="--")
        ax.text(0.005, self.hit_m, f" {self.hit_m:g} m = accurate", transform=ax.get_yaxis_transform(),
                va="bottom", ha="left", fontsize=10, color="#101c2c")
        self.lines = {s: ax.plot([], [], color=COLOUR[s], lw=1.4 if s == "raw radar" else 2.4,
                                 label=s if s == "raw radar" else f"{s} prediction, {self.lead:g} s ahead")[0]
                      for s in SERIES}
        ax.legend(loc="upper right", fontsize=11, framealpha=0.95)
        for a, title in ((self.ax_acc, f"Accuracy: predictions within {self.hit_m:g} m of the real path"),
                         (self.ax_rms, "Average error (RMS), metres: lower is better")):
            a.set_facecolor("white")
            a.set_title(title, loc="left", fontsize=13, weight="bold")
            a.grid(alpha=0.25, axis="x")
        self.acc_bars = self.ax_acc.barh(list(SERIES)[::-1], [0, 0, 0], color=[COLOUR[s] for s in SERIES][::-1])
        self.rms_bars = self.ax_rms.barh(list(SERIES)[::-1], [0, 0, 0], color=[COLOUR[s] for s in SERIES][::-1])
        self.ax_acc.set_xlim(0, 115)
        self.ax_acc.set_xlabel("percent")
        self.ax_rms.set_xlabel("metres")
        self.acc_text = [self.ax_acc.text(0, 0, "", va="center", fontsize=13, weight="bold") for _ in SERIES]
        self.rms_text = [self.ax_rms.text(0, 0, "", va="center", fontsize=13, weight="bold") for _ in SERIES]
        for a in (self.ax_acc, self.ax_rms):
            a.tick_params(axis="y", labelsize=13)

    def render(self):
        """Redraw everything; returns the picture as an (H, W, 3) uint8 array. Nothing until there is data."""
        if len(self.T) < 3:
            return None
        self.score()
        now, t0 = self.T[-1], self.T[0]
        x0 = max(t0, now - ERROR_WINDOW_S)
        top = 2 * self.hit_m
        for s in SERIES:
            pts = [(t, e) for t, e in self.errors[s] if t >= x0]
            self.lines[s].set_data([t - t0 for t, _ in pts], [e for _, e in pts])
            if pts:
                top = max(top, max(e for _, e in pts) * 1.1)
        self.ax_err.set_xlim(x0 - t0, x0 - t0 + ERROR_WINDOW_S)
        self.ax_err.set_ylim(0, min(top, 120.0))

        stats = self.summary()
        rms_max = max([r for r, _, _ in stats.values() if np.isfinite(r)] + [1.0])
        for i, s in enumerate(list(SERIES)[::-1]):
            rms, acc, n = stats[s]
            acc_v = acc if np.isfinite(acc) else 0.0
            rms_v = rms if np.isfinite(rms) else 0.0
            self.acc_bars[i].set_width(acc_v)
            self.rms_bars[i].set_width(rms_v)
            self.acc_text[i].set_position((acc_v + 1.5, i))
            self.acc_text[i].set_text(f"{acc:.0f}%" if np.isfinite(acc) else "-")
            self.rms_text[i].set_position((rms_v + rms_max * 0.02, i))
            self.rms_text[i].set_text(f"{rms:.1f} m" if np.isfinite(rms) else "-")
        self.ax_rms.set_xlim(0, rms_max * 1.3)

        (ra, aa, an), (rk, ka, kn) = stats["AI"], stats["Kalman"]
        if an and kn:
            if abs(aa - ka) < 0.5 and abs(ra - rk) < 0.3:
                verdict = "about equal"
            else:
                verdict = ("AI closer" if ra < rk else "Kalman closer")
            self.headline.set_text(f"AI {aa:.0f}%  vs  Kalman {ka:.0f}%   (raw radar {stats['raw radar'][1]:.0f}%)   |   {verdict}")
        else:
            self.headline.set_text("AI vs Kalman: warming up")
        self.subline.set_text(f"accuracy = predictions within {self.hit_m:g} m of where the aircraft really was {self.lead:g} s later"
                              f"   |   {an} AI and {kn} Kalman predictions scored   |   {self.drives} drives the head"
                              f"   |   time {now - t0:.0f} s")
        self.fig.canvas.draw()
        self.frames += 1
        return np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3].copy()


# ======================= ROS 2 node =======================
def main():
    import rclpy
    from geometry_msgs.msg import PointStamped
    from rclpy.node import Node
    from sensor_msgs.msg import Image

    try:
        import cv2
    except ImportError:
        cv2 = None

    class CompareNode(Node):
        def __init__(self):
            super().__init__("compare_view")
            self.declare_parameter("ai_topic", "/aircraft/predicted")
            self.declare_parameter("kalman_topic", "/aircraft/predicted_kalman")
            self.declare_parameter("drives", "AI")
            self.declare_parameter("lead_s", 0.3)
            self.declare_parameter("hit_m", HIT_M)
            self.declare_parameter("rate_hz", 2.0)
            self.declare_parameter("window", True)
            g = lambda k: self.get_parameter(k).value
            self.view = CompareView(float(g("lead_s")), float(g("hit_m")), str(g("drives")))
            self.window = bool(g("window")) and cv2 is not None
            self.title = "Compare view (AI vs Kalman)"
            if self.window:
                cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)          # resizable: drag it larger for the projector
            self.pub = self.create_publisher(Image, "/demo/compare_view", 2)
            self.out = os.path.expanduser("~/demo_shots/compare_latest.png")
            os.makedirs(os.path.dirname(self.out), exist_ok=True)
            stamp = lambda m: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            xyz = lambda m: (m.point.x, m.point.y, m.point.z)
            self.create_subscription(PointStamped, "/aircraft/true", lambda m: self.view.add_true(stamp(m), xyz(m)), 10)
            for series, topic in (("raw radar", "/aircraft/measured"), ("AI", str(g("ai_topic"))),
                                  ("Kalman", str(g("kalman_topic")))):
                self.create_subscription(PointStamped, topic,
                                         lambda m, s=series: self.view.add(s, stamp(m), xyz(m)), 10)
            self.create_timer(1.0 / float(g("rate_hz")), self.draw)
            self.get_logger().info(f"compare view: AI on {g('ai_topic')}, Kalman on {g('kalman_topic')}, "
                                   f"{g('drives')} drives the head")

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
                cv2.imshow(self.title, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                cv2.waitKey(1)
            if self.view.frames % 10 == 1:
                self.view.fig.savefig(self.out)
                s = self.view.summary()
                self.get_logger().info("COMPARE " + " | ".join(
                    f"{k} {v[1]:.0f}% {v[0]:.1f} m" for k, v in s.items()))

    rclpy.init()
    node = CompareNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
