"""Fly the aircraft yourself (Jasim): a control panel that replaces the flight-file replay node.

It publishes exactly what Marwa's replay node publishes, so the predictors, the head and RViz work unchanged:
  /aircraft/true, /aircraft/measured   geometry_msgs/PointStamped, frame "enu", ENU metres, origin = head, 10 Hz
                                       (measured = true + Gaussian noise, sigma noise_sigma_m)
  /aircraft/marker, /aircraft/trail    visualization_msgs/Marker (orange sphere, blue 30 s trail)
  /aircraft/control                    std_msgs/Float64MultiArray [speed m/s, turn deg/s, climb m/s] = the command

Run (after colcon build; do not run the replay node at the same time):
  ros2 run predictors aircraft_control                                  # panel window, wall time
  ros2 run predictors aircraft_control --ros-args -p use_sim_time:=true # with Gazebo (flies in Gazebo's slow motion)
  ros2 run predictors aircraft_control --ros-args -p gui:=false         # no window: flies a gentle built-in pattern

Controls on the "Aircraft control" window:
  Speed slider     target speed, 80 to 300 m/s (the aircraft speeds up / slows down at up to 25 m/s^2)
  Turn slider      turn rate, -20 to +20 deg/s; left end = turn left, right end = turn right
                   (rolled in at up to 30 deg/s^2, so a full reversal takes about 1.3 s)
  Climb slider     vertical speed, -60 (dive) to +60 m/s (climb); flight-path angle at most 30 deg,
                   changed at up to 12 deg/s
  Level            turn 0, climb 0 (keeps the speed)
  Hard left / Hard right / Climb / Dive   presets; Reset = back to the start position and state
  Keys: Left/Right arrows turn (2 deg/s per press), Up/Down speed (10 m/s), W/S climb (10 m/s), Space level, R reset
Safety: near the edges of the test area (1.5 to 6 km from the head, 300 to 3000 m high, all parameters) the
aircraft overrides your command and turns back / levels off by itself; the panel shows SAFETY when it does.

Parameters: gui (true), noise_sigma_m (10.0), seed (-1 = random noise), start_x_m / start_y_m / start_z_m
(3000, -1800, 1200: 3.5 km away, 1200 m high), start_speed_m_s (160), start_heading_deg (90 = north, ENU angle,
counter-clockwise from East: across the line of sight), min_range_m (1500), max_range_m (6000),
min_alt_m (300), max_alt_m (3000), pattern ("gentle" or "hold": what to fly when gui is false).

The simulation runs from a 10 Hz timer on the node clock and integrates with that clock's own time step (in
0.01 s sub-steps), so the samples are exactly 0.1 s apart in /clock time even when Gazebo runs slower than real
time. It waits while the sim clock is still at 0 and restarts the flight if the clock jumps back (world reset).
"""
import collections
import math
import random
import threading
import time

G = 9.81
MAX_TURN, MAX_TURN_ACC = math.radians(20.0), math.radians(30.0)     # rad/s, rad/s^2
MAX_GAMMA, MAX_GAMMA_RATE = math.radians(30.0), math.radians(12.0)   # rad, rad/s
V_MIN, V_MAX, MAX_ACC = 80.0, 300.0, 25.0                           # m/s, m/s, m/s^2
MAX_CLIMB = 60.0                                                     # m/s (slider range)
SUB_DT = 0.01                                                        # s, integration step
RELEASE = math.radians(20.0)   # a turn-back ends once the aircraft points this far past the tangent


def clip(x, lo, hi):
    return max(lo, min(hi, x))


def toward(x, goal, step):
    """Move x toward goal by at most step."""
    return x + clip(goal - x, -step, step)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def measure(p, sigma, rng):
    """A noisy measurement of point p: Gaussian noise (sigma metres) on each of x, y, z."""
    return tuple(v + rng.gauss(0.0, sigma) for v in p)


def gentle_pattern(t):
    """Command (speed m/s, turn deg/s, climb m/s) of the built-in pattern flown when there is no window."""
    return (170.0 + 40.0 * math.sin(2 * math.pi * t / 50.0),
            6.0 * math.sin(2 * math.pi * t / 40.0),
            15.0 * math.sin(2 * math.pi * t / 60.0))


class FlightModel:
    """Point-mass aircraft: position, speed, heading, flight-path angle, turn rate. No ROS, no Tk.

    Heading psi is the ENU angle (counter-clockwise from East); a positive turn rate turns left (seen from above).
    """

    def __init__(self, x=3000.0, y=-1800.0, z=1200.0, speed=160.0, heading_deg=90.0,
                 min_range=1500.0, max_range=6000.0, min_alt=300.0, max_alt=3000.0):
        self.start = (float(x), float(y), float(z), clip(float(speed), V_MIN, V_MAX), float(heading_deg))
        self.min_range, self.max_range = float(min_range), float(max_range)
        self.min_alt, self.max_alt = float(min_alt), float(max_alt)
        self.reset()

    def reset(self):
        """Back to the start state, flying straight and level at the start speed."""
        x, y, z, v, h = self.start
        self.pos = [x, y, z]
        self.v, self.psi, self.gamma, self.omega = v, wrap(math.radians(h)), 0.0, 0.0
        self.cmd_speed, self.cmd_turn, self.cmd_climb = v, 0.0, 0.0
        self.t = 0.0
        self.safety = ""
        self._turn_back = 0      # +1 / -1 while the safety turn is active, else 0

    def command(self, speed=None, turn_deg_s=None, climb_m_s=None):
        """Set the pilot's command (any of the three); values are clipped to the allowed ranges."""
        if speed is not None:
            self.cmd_speed = clip(float(speed), V_MIN, V_MAX)
        if turn_deg_s is not None:
            self.cmd_turn = clip(float(turn_deg_s), -math.degrees(MAX_TURN), math.degrees(MAX_TURN))
        if climb_m_s is not None:
            self.cmd_climb = clip(float(climb_m_s), -MAX_CLIMB, MAX_CLIMB)

    def velocity(self):
        cg = math.cos(self.gamma)
        return (self.v * cg * math.cos(self.psi), self.v * cg * math.sin(self.psi), self.v * math.sin(self.gamma))

    def range(self):
        return math.hypot(self.pos[0], self.pos[1])

    def turn_g(self):
        """Sideways acceleration of the turn, in g."""
        return abs(self.v * math.cos(self.gamma) * self.omega) / G

    def load_factor(self):
        """g felt by the pilot in the turn (1 g when flying straight)."""
        return math.sqrt(1.0 + self.turn_g() ** 2)

    def step(self, dt):
        """Fly dt seconds (in sub-steps of at most 0.01 s)."""
        if dt <= 0:
            return
        n = max(1, math.ceil(dt / SUB_DT - 1e-9))
        for _ in range(n):
            self._substep(dt / n)

    def _substep(self, h):
        w_goal = math.radians(self.cmd_turn)
        g_goal = math.asin(clip(self.cmd_climb / max(self.v, 1.0), -math.sin(MAX_GAMMA), math.sin(MAX_GAMMA)))
        w_goal, g_goal = self._keep_inside(w_goal, g_goal)
        self.omega = toward(self.omega, w_goal, MAX_TURN_ACC * h)
        self.gamma = toward(self.gamma, clip(g_goal, -MAX_GAMMA, MAX_GAMMA), MAX_GAMMA_RATE * h)
        self.v = toward(self.v, self.cmd_speed, MAX_ACC * h)
        vx, vy, vz = self.velocity()
        self.pos[0] += vx * h
        self.pos[1] += vy * h
        self.pos[2] += vz * h
        self.psi = wrap(self.psi + self.omega * h)
        self.t += h

    def _keep_inside(self, w_goal, g_goal):
        """Override the command near the edges of the area: turn back, level off. Sets self.safety."""
        x, y, z = self.pos
        r, bearing = math.hypot(x, y), math.atan2(y, x)
        rel = wrap(self.psi - bearing)            # 0 = flying straight away from the head, pi = straight at it
        vh = self.v * math.cos(self.gamma)
        # distance needed to turn round: turn radius + roll reversal + a little extra
        margin = vh / MAX_TURN + vh * (2 * MAX_TURN / MAX_TURN_ACC) + 150.0
        notes = []

        if self._turn_back == 0:
            tie = 1 if self.omega >= 0 else -1
            if r > self.max_range - margin and math.cos(rel) > 0:                       # going out
                self._turn_back, self._side = (1 if rel > 0 else -1 if rel < 0 else tie), "far"
            elif (r < self.min_range + margin and math.cos(rel) < 0
                  and r * abs(math.sin(rel)) < self.min_range + 300.0):                  # coming too close
                self._turn_back, self._side = (-1 if rel > 0 else 1 if rel < 0 else tie), "near"
        if self._turn_back:
            done = (math.cos(rel) < -math.sin(RELEASE)) if self._side == "far" else (math.cos(rel) > math.sin(RELEASE))
            if done:
                self._turn_back = 0
            else:
                w_goal = self._turn_back * MAX_TURN
                notes.append("too far: turning back" if self._side == "far" else "too close: turning away")

        # height needed to level off from the current climb / dive, plus a little extra
        level = self.v / MAX_GAMMA_RATE * (1.0 - math.cos(self.gamma)) + 0.3 * abs(self.v * math.sin(self.gamma)) + 60.0
        if z > self.max_alt - 30.0:
            g_goal, note = min(g_goal, -math.radians(3.0)), "too high: descending"
        elif self.gamma > 0 and z + level > self.max_alt or g_goal > 0 and z > self.max_alt - 150.0:
            g_goal, note = min(g_goal, 0.0), "too high: levelling off"
        elif z < self.min_alt + 30.0:
            g_goal, note = max(g_goal, math.radians(3.0)), "too low: climbing"
        elif self.gamma < 0 and z - level < self.min_alt or g_goal < 0 and z < self.min_alt + 150.0:
            g_goal, note = max(g_goal, 0.0), "too low: levelling off"
        else:
            note = ""
        if note:
            notes.append(note)
        self.safety = ", ".join(notes)
        return w_goal, g_goal


class ClockStepper:
    """Turns node-clock readings (seconds) into time steps for the model.

    update(t) returns (what, dt): "wait" (clock not started, or no time passed), "start" (first reading),
    "step" (fly dt), "reset" (clock went back: restart the flight) or "jump" (gap longer than max_gap: skip it).
    """

    def __init__(self, max_gap=1.0):
        self.max_gap = max_gap
        self.last = None

    def update(self, t):
        if t <= 0.0:
            return "wait", 0.0
        if self.last is None:
            self.last = t
            return "start", 0.0
        dt = t - self.last
        if dt < -1e-6:
            self.last = t
            return "reset", 0.0
        if dt < 1e-6:
            return "wait", 0.0
        self.last = t
        if dt > self.max_gap:
            return "jump", 0.0
        return "step", dt


# ---------------------------------------------------------------- ROS node

def _ros_node_class():
    """The node class (built lazily so the model above can be tested without ROS)."""
    from rclpy.node import Node
    from geometry_msgs.msg import Point, PointStamped
    from std_msgs.msg import Float64MultiArray
    from visualization_msgs.msg import Marker

    class AircraftControl(Node):
        def __init__(self):
            super().__init__("aircraft_control")
            p = {"gui": True, "noise_sigma_m": 10.0, "seed": -1, "pattern": "gentle",
                 "start_x_m": 3000.0, "start_y_m": -1800.0, "start_z_m": 1200.0,
                 "start_speed_m_s": 160.0, "start_heading_deg": 90.0,
                 "min_range_m": 1500.0, "max_range_m": 6000.0, "min_alt_m": 300.0, "max_alt_m": 3000.0}
            for k, v in p.items():
                self.declare_parameter(k, v)
            val = lambda k: self.get_parameter(k).value
            self.gui = bool(val("gui"))
            self.sigma = float(val("noise_sigma_m"))
            self.pattern = str(val("pattern"))
            seed = int(val("seed"))
            self.rng = random.Random(None if seed < 0 else seed)
            self.model = FlightModel(val("start_x_m"), val("start_y_m"), val("start_z_m"),
                                     val("start_speed_m_s"), val("start_heading_deg"),
                                     val("min_range_m"), val("max_range_m"), val("min_alt_m"), val("max_alt_m"))
            self.lock = threading.Lock()
            self.clock = ClockStepper()
            self.trail = []
            self.rates = collections.deque(maxlen=30)   # (wall s, clock s) to show the sim speed
            self.started = False

            self.pub_true = self.create_publisher(PointStamped, "/aircraft/true", 10)
            self.pub_meas = self.create_publisher(PointStamped, "/aircraft/measured", 10)
            self.pub_marker = self.create_publisher(Marker, "/aircraft/marker", 10)
            self.pub_trail = self.create_publisher(Marker, "/aircraft/trail", 10)
            self.pub_cmd = self.create_publisher(Float64MultiArray, "/aircraft/control", 10)
            self._msgs = (Point, PointStamped, Float64MultiArray, Marker)
            self.create_timer(0.1, self.tick)
            self.get_logger().info(
                f"aircraft control: gui={self.gui}, noise {self.sigma} m, "
                f"area {self.model.min_range:.0f}-{self.model.max_range:.0f} m from the head, "
                f"{self.model.min_alt:.0f}-{self.model.max_alt:.0f} m high")

        # --- called from the panel (Tk thread)
        def command(self, **kw):
            with self.lock:
                self.model.command(**kw)

        def reset(self):
            with self.lock:
                self.model.reset()
                self.trail = []

        def snapshot(self):
            """Values for the panel readout."""
            with self.lock:
                m = self.model
                s = dict(speed=m.v, heading=(90.0 - math.degrees(m.psi)) % 360.0, alt=m.pos[2],
                         range=m.range(), turn_g=m.turn_g(), load=m.load_factor(),
                         vs=m.v * math.sin(m.gamma), turn=math.degrees(m.omega), safety=m.safety,
                         cmd=(m.cmd_speed, m.cmd_turn, m.cmd_climb), started=self.started)
                if len(self.rates) >= 2 and self.rates[-1][0] > self.rates[0][0]:
                    s["rate"] = (self.rates[-1][1] - self.rates[0][1]) / (self.rates[-1][0] - self.rates[0][0])
                return s

        # --- 10 Hz on the node clock
        def tick(self):
            now = self.get_clock().now()
            what, dt = self.clock.update(now.nanoseconds * 1e-9)
            if what == "wait":
                return
            with self.lock:
                if what == "reset":
                    self.get_logger().info("clock went back: restarting the flight")
                    self.model.reset()
                    self.trail = []
                    self.rates.clear()
                elif what == "jump":
                    self.get_logger().warn("clock jumped forward: not flying through the gap")
                if not self.gui and self.pattern == "gentle":
                    sp, tu, cl = gentle_pattern(self.model.t)
                    self.model.command(speed=sp, turn_deg_s=tu, climb_m_s=cl)
                self.model.step(dt)
                x, y, z = self.model.pos
                cmd = (self.model.cmd_speed, self.model.cmd_turn, self.model.cmd_climb)
                self.rates.append((time.monotonic(), now.nanoseconds * 1e-9))
                self.started = True
            Point, PointStamped, Float64MultiArray, Marker = self._msgs
            stamp = now.to_msg()
            self.pub_true.publish(self.make(stamp, x, y, z))
            self.pub_meas.publish(self.make(stamp, *measure((x, y, z), self.sigma, self.rng)))
            self.pub_cmd.publish(Float64MultiArray(data=[float(c) for c in cmd]))
            self.trail.append(Point(x=x, y=y, z=z))
            if len(self.trail) > 300:
                self.trail.pop(0)
            self.draw(stamp, x, y, z)

        def make(self, stamp, x, y, z):
            m = self._msgs[1]()
            m.header.stamp = stamp
            m.header.frame_id = "enu"
            m.point.x, m.point.y, m.point.z = float(x), float(y), float(z)
            return m

        def draw(self, stamp, x, y, z):
            """Same sphere and trail as the replay node (same namespaces and ids)."""
            Marker = self._msgs[3]
            m = Marker()
            m.header.frame_id = "enu"
            m.header.stamp = stamp
            m.ns, m.id = "aircraft", 0
            m.type, m.action = Marker.SPHERE, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(x), float(y), float(z)
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 300.0
            m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.3, 0.1, 1.0
            self.pub_marker.publish(m)
            if len(self.trail) >= 2:
                t = Marker()
                t.header = m.header
                t.ns, t.id = "trail", 0
                t.type, t.action = Marker.LINE_STRIP, Marker.ADD
                t.pose.orientation.w = 1.0
                t.scale.x = 40.0
                t.color.r, t.color.g, t.color.b, t.color.a = 0.2, 0.6, 1.0, 1.0
                t.points = list(self.trail)
                self.pub_trail.publish(t)

    return AircraftControl


# ---------------------------------------------------------------- panel

class ControlPanel:
    """The Tk window. Runs in the main thread; talks to the node only through command(), reset(), snapshot()."""

    FONT = ("DejaVu Sans", 16)
    BIG = ("DejaVu Sans", 18, "bold")

    def __init__(self, root, node, is_running):
        import tkinter as tk
        self.tk, self.root, self.node, self.is_running = tk, root, node, is_running
        root.title("Aircraft control")
        root.configure(padx=14, pady=10)
        c = node.snapshot()["cmd"]
        self.speed = tk.DoubleVar(value=c[0])
        self.turn = tk.DoubleVar(value=0.0)
        self.climb = tk.DoubleVar(value=0.0)

        def slider(label, var, frm, to, res, row, hint):
            tk.Label(root, text=label, font=self.BIG).grid(row=row, column=0, sticky="w")
            s = tk.Scale(root, variable=var, from_=frm, to=to, resolution=res, orient="horizontal",
                         length=520, width=26, font=self.FONT, takefocus=0, command=lambda _v: self.send())
            s.grid(row=row, column=1, sticky="we")
            s.bind("<ButtonRelease-1>", lambda _e: root.focus_set())
            tk.Label(root, text=hint, font=("DejaVu Sans", 12)).grid(row=row + 1, column=1, sticky="we")

        slider("Speed (m/s)", self.speed, V_MIN, V_MAX, 5, 0, "slow  <-   Up / Down keys   ->  fast")
        slider("Turn (deg/s)", self.turn, 20, -20, 1, 2, "<< left    Left / Right keys    right >>")
        slider("Climb (m/s)", self.climb, -60, 60, 5, 4, "dive  <-   S / W keys   ->  climb")

        bar = tk.Frame(root, pady=8)
        bar.grid(row=6, column=0, columnspan=2)
        buttons = [("Hard left", lambda: self.preset(turn=20)), ("Hard right", lambda: self.preset(turn=-20)),
                   ("Climb", lambda: self.preset(climb=40)), ("Dive", lambda: self.preset(climb=-40)),
                   ("Level (space)", self.level), ("Reset (R)", self.reset)]
        for i, (txt, fn) in enumerate(buttons):
            tk.Button(bar, text=txt, font=self.FONT, command=fn, takefocus=0, padx=8).grid(row=0, column=i, padx=4)

        self.readout = tk.Label(root, font=("DejaVu Sans Mono", 16), justify="left", anchor="w")
        self.readout.grid(row=7, column=0, columnspan=2, sticky="we", pady=(6, 0))
        self.status = tk.Label(root, font=self.BIG, anchor="w")
        self.status.grid(row=8, column=0, columnspan=2, sticky="we")
        root.columnconfigure(1, weight=1)

        keys = {"<Left>": lambda: self.nudge(self.turn, 2, -20, 20), "<Right>": lambda: self.nudge(self.turn, -2, -20, 20),
                "<Up>": lambda: self.nudge(self.speed, 10, V_MIN, V_MAX),
                "<Down>": lambda: self.nudge(self.speed, -10, V_MIN, V_MAX),
                "<w>": lambda: self.nudge(self.climb, 10, -60, 60), "<s>": lambda: self.nudge(self.climb, -10, -60, 60),
                "<W>": lambda: self.nudge(self.climb, 10, -60, 60), "<S>": lambda: self.nudge(self.climb, -10, -60, 60),
                "<space>": self.level, "<r>": self.reset, "<R>": self.reset}
        for k, fn in keys.items():
            root.bind(k, lambda _e, fn=fn: fn())
        root.protocol("WM_DELETE_WINDOW", root.destroy)
        root.focus_set()
        self.refresh()

    def send(self):
        self.node.command(speed=self.speed.get(), turn_deg_s=self.turn.get(), climb_m_s=self.climb.get())

    def nudge(self, var, step, lo, hi):
        var.set(clip(var.get() + step, lo, hi))
        self.send()

    def preset(self, turn=None, climb=None):
        if turn is not None:
            self.turn.set(turn)
        if climb is not None:
            self.climb.set(climb)
        self.send()

    def level(self):
        self.preset(turn=0, climb=0)

    def reset(self):
        self.node.reset()
        c = self.node.snapshot()["cmd"]
        self.speed.set(c[0])
        self.turn.set(0)
        self.climb.set(0)
        self.send()

    def refresh(self):
        """Update the readout 5 times a second; close the window when ROS shuts down (Ctrl+C)."""
        if not self.is_running():
            self.root.destroy()
            return
        s = self.node.snapshot()
        if not s["started"]:
            self.readout.config(text="waiting for the clock (/clock from Gazebo?) ...")
        else:
            side = "left" if s["turn"] > 0.05 else "right" if s["turn"] < -0.05 else "straight"
            rate = f"   sim speed x{s['rate']:.2f}" if "rate" in s else ""
            self.readout.config(text=(
                f"speed    {s['speed']:5.0f} m/s       heading  {s['heading']:5.0f} deg (compass)\n"
                f"altitude {s['alt']:5.0f} m         climb    {s['vs']:+5.0f} m/s\n"
                f"distance {s['range'] / 1000:5.2f} km        turn     {abs(s['turn']):4.1f} deg/s {side}\n"
                f"turn g   {s['turn_g']:5.1f} g (pilot feels {s['load']:.1f} g){rate}"))
        if s["safety"]:
            self.status.config(text="SAFETY: " + s["safety"], fg="white", bg="#c0392b")
        else:
            self.status.config(text="you have control", fg="#1e7e34", bg=self.root.cget("bg"))
        self.root.after(200, self.refresh)


def main(args=None):
    import rclpy
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor

    rclpy.init(args=args)
    node = _ros_node_class()()
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    root = None
    if node.gui:
        try:
            import tkinter as tk
            root = tk.Tk()
        except Exception as e:   # no display: fly without the window
            node.get_logger().warn(f"no window ({e}); flying the built-in pattern instead")
            node.gui = False
    try:
        if root is None:
            executor.spin()
        else:
            def spin():
                try:
                    executor.spin()
                except (ExternalShutdownException, KeyboardInterrupt):
                    pass
                except RuntimeError:          # raised by rclpy when it is shut down mid-message
                    if rclpy.ok():
                        raise
            th = threading.Thread(target=spin, daemon=True)
            th.start()
            ControlPanel(root, node, rclpy.ok)
            try:
                root.mainloop()
            except KeyboardInterrupt:
                pass
    except (ExternalShutdownException, KeyboardInterrupt):
        pass
    except RuntimeError:
        if rclpy.ok():
            raise
    finally:
        executor.shutdown(timeout_sec=1.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
