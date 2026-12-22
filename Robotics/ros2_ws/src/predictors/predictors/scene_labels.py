"""Words and the predicted path in the RViz 3D scene (Jasim).

/demo/labels (visualization_msgs/Marker text, one word each: RViz text markers mangle spaces):
  AIRCRAFT, AI-PREDICTION (KALMAN-PREDICTION, or AIM-POINT without a predictor), PAN-TILT-HEAD, LINE-OF-SIGHT,
  NOW=0.123deg (head vs aircraft now) and AHEAD(1s)=0.045deg (the prediction made 1 s ago for now vs the aircraft now).
/demo/predicted_path (Marker line strips):
  bright green  the predicted future path, from /aircraft/predicted_path when the predictor publishes one
  dim green     the last 30 s of /aircraft/predicted (the points the head was steered to)

  ros2 run predictors scene_labels --ros-args -p predictor_name:=AI -p lead_s:=0.1
"""
import collections
import math

from predictors.demo_pointing import (AHEAD_S, STEER_LEAD_S, AheadScore, angle_deg, head_direction,
                                      path_points, stamp_s, unit)


def prediction_word(name):
    """Label of the predicted point: AI -> AI-PREDICTION, Kalman -> KALMAN-PREDICTION, no predictor -> AIM-POINT."""
    if name.lower().startswith("no ") or name.lower() == "none":
        return "AIM-POINT"
    return name.upper().replace(" ", "-") + "-PREDICTION"


def bright(name):
    """Colour of a predicted path: Kalman orange, AI green (the same colours as the plots)."""
    return (1.0, 0.55, 0.05, 1.0) if name.lower().startswith("kalman") else (0.2, 1.0, 0.2, 1.0)


def dim(name):
    r, g, b, _ = bright(name)
    return (r * 0.6, g * 0.6, b * 0.6, 0.55)


def label_size(dist_m):
    """Text height and offset (m) for something dist_m from the head: readable from the whole-scene view, not
    swamping an aircraft 1.5 km away."""
    return min(900.0, max(250.0, 0.08 * dist_m)), min(1500.0, max(350.0, 0.12 * dist_m))


def main():
    import rclpy
    from geometry_msgs.msg import Point, PointStamped
    from nav_msgs.msg import Path
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from visualization_msgs.msg import Marker

    class SceneLabels(Node):
        def __init__(self):
            super().__init__("scene_labels")
            g = lambda k, v: self.declare_parameter(k, v).value
            self.pname = str(g("predictor_name", "AI"))
            self.extra_topic = str(g("extra_path_topic", ""))      # a second path (the predictor that does not drive), orange or green
            self.extra_kind = str(g("extra_path_kind", "Kalman"))
            self.extra = []
            self.word = prediction_word(self.pname)
            self.ahead = AheadScore(float(g("lead_s", STEER_LEAD_S)), float(g("ahead_s", AHEAD_S)))
            self.true = None
            self.pointing = None
            self.now_err = self.ahead_err = None
            self.future = []                                  # latest predicted path, [(h, xyz)]
            self.hist = collections.deque(maxlen=300)         # 30 s of /aircraft/predicted
            self.label_pub = self.create_publisher(Marker, "/demo/labels", 10)
            self.path_pub = self.create_publisher(Marker, "/demo/predicted_path", 5)
            self.create_subscription(JointState, "/pan_tilt/joint_states", self.on_state, 10)
            self.create_subscription(PointStamped, "/aircraft/true", self.on_true, 10)
            self.create_subscription(PointStamped, "/aircraft/predicted", self.on_pred, 10)
            self.create_subscription(Path, "/aircraft/predicted_path", self.on_path, 10)
            if self.extra_topic:
                self.create_subscription(Path, self.extra_topic, lambda m: setattr(self, "extra", path_points(m)), 10)
            self.create_timer(1.0 / float(g("rate_hz", 3.0)), self.publish)

        def on_state(self, msg):
            if "pan_joint" in msg.name and "tilt_joint" in msg.name:
                self.pointing = head_direction(msg.position[msg.name.index("pan_joint")],
                                               msg.position[msg.name.index("tilt_joint")])

        def on_true(self, msg):
            p = (msg.point.x, msg.point.y, msg.point.z)
            if self.true is not None and math.dist(p, self.true) > 500.0:   # a jump (new flight, reset): start again
                self.hist.clear()
                self.future = []
            self.true = p
            if self.pointing is not None:
                self.now_err = angle_deg(self.pointing, unit(*p))
            a = self.ahead.score(stamp_s(msg.header), p)
            if a is not None:
                self.ahead_err = a

        def on_pred(self, msg):
            p = (msg.point.x, msg.point.y, msg.point.z)
            self.hist.append(p)
            self.ahead.add_prediction(stamp_s(msg.header), p)

        def on_path(self, msg):
            pts = path_points(msg)
            self.future = pts
            self.ahead.add_path(stamp_s(msg.header), pts)

        def line(self, mid, pts, width, rgba):
            m = Marker()
            m.header.frame_id = "enu"            # stamp 0 = use the latest transform (RViz runs on sim time)
            m.ns, m.id = "ai_path", mid
            m.type, m.action = Marker.LINE_STRIP, Marker.ADD
            m.pose.orientation.w = 1.0
            m.scale.x = float(width)
            m.color.r, m.color.g, m.color.b, m.color.a = rgba
            m.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in pts]
            self.path_pub.publish(m)

        def label(self, mid, text, xyz, rgb, height):
            m = Marker()
            m.header.frame_id = "enu"
            m.ns, m.id = "labels", mid
            m.type, m.action = Marker.TEXT_VIEW_FACING, Marker.ADD
            m.pose.position = Point(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]))
            m.pose.orientation.w = 1.0
            m.scale.z = float(height)
            m.color.r, m.color.g, m.color.b, m.color.a = float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0
            m.text = text                          # one word only
            self.label_pub.publish(m)

        def publish(self):
            if self.true is None:
                return
            x, y, z = self.true
            size, off = label_size(math.sqrt(x * x + y * y + z * z))
            width = max(15.0, size / 15.0)
            # paths: history first (dim), then the future (bright, on top)
            if len(self.hist) >= 2:
                self.line(0, self.hist, width * 0.6, dim(self.pname))
            if len(self.future) >= 2:
                self.line(1, [self.true] + [p for _, p in self.future], width * 1.5, bright(self.pname))
            if self.extra_topic and len(self.extra) >= 2:
                self.line(2, [self.true] + [p for _, p in self.extra], width * 1.2, bright(self.extra_kind))
            self.label(0, "AIRCRAFT", (x, y, z + off), (1.0, 0.3, 0.3), size)
            pred = self.future[-1][1] if self.future else (self.hist[-1] if self.hist else None)
            if pred is not None:
                self.label(1, self.word, (pred[0], pred[1], pred[2] - off), bright(self.pname)[:3], size * 0.9)
            self.label(2, "PAN-TILT-HEAD", (0, 0, -900), (1.0, 1.0, 1.0), 900)
            self.label(3, "LINE-OF-SIGHT", (0.35 * x, 0.35 * y, 0.35 * z), (1.0, 0.9, 0.2), 700)
            if self.now_err is not None:
                self.label(4, f"NOW={self.now_err:.3f}deg", (0, 0, -2600), (1.0, 0.45, 0.45), 900)
            if self.ahead_err is not None:
                self.label(5, f"AHEAD({self.ahead.horizon:g}s)={self.ahead_err:.3f}deg", (0, 0, -4200),
                           (0.4, 1.0, 0.4), 900)

    rclpy.init()
    node = SceneLabels()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
