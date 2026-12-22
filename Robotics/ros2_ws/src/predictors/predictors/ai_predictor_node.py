"""AI predictor node (Jasim): /aircraft/measured -> /aircraft/predicted (+ /aircraft/predicted_path), using the GRU.

  ros2 run predictors ai_predictor --ros-args -p model_path:=$HOME/ai_predictor_extreme.pt

Parameters:
  model_path      the .pt file (old single-lead v1 model or the new multi-horizon v2 model)
  steer_lead_s    the position published on /aircraft/predicted is this far ahead (s, default 0.3; the head steers
                  with it). v2: any lead 0 .. 5 s. A v1 model only has its own lead (0.3 s); another value is
                  logged as a warning and the model's own lead is used.
  path_horizon_s  v2 model: the future path 0.1 s .. this far ahead is published on /aircraft/predicted_path
                  (nav_msgs/Path, frame "enu", one pose per 0.1 s,
                  each pose stamped with the time it predicts). v1 model: no path is published.
  lead_s          old name of steer_lead_s, still accepted (used when it is set and steer_lead_s is not).
Both outputs carry the header of the measurement they were made from (same stamp, frame "enu").
Until `window` measurements have arrived, the measurement is passed through unchanged and no path is published.
"""
import collections

import numpy as np
import rclpy
import torch
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import Path
from rclpy.node import Node

from predictors.ai_model import LEAD_S, load_model, model_horizons_s, predict_path

PATH_HORIZON_S = 1.0      # default display horizon (see RESULTS.md, "AI predictor extreme")


class AIPredictor(Node):
    def __init__(self):
        super().__init__("ai_predictor")
        self.declare_parameter("model_path", "")
        self.declare_parameter("steer_lead_s", LEAD_S)
        self.declare_parameter("lead_s", -1.0)                      # old name; -1 = not set
        self.declare_parameter("path_horizon_s", PATH_HORIZON_S)
        path = self.get_parameter("model_path").value
        if not path:
            raise ValueError("parameter model_path is required (the .pt file from the training)")
        self.model, meta = load_model(path)
        hs = model_horizons_s(self.model)
        lead = float(self.get_parameter("steer_lead_s").value)
        old_lead = float(self.get_parameter("lead_s").value)
        if old_lead > 0 and abs(lead - LEAD_S) < 1e-9:
            lead = old_lead
        if len(hs) == 1 and abs(lead - hs[0]) > 1e-6:
            self.get_logger().warn(f"steer_lead_s={lead} s, but this old (v1) model only predicts {hs[0]:g} s ahead: "
                                   f"publishing {hs[0]:g} s ahead")
            lead = float(hs[0])
        if not 0.0 <= lead <= hs[-1] + 1e-6:
            raise ValueError(f"steer_lead_s={lead} but this model predicts at most {hs[-1]:.1f} s ahead")
        self.lead = lead
        self.hs = hs
        horizon = float(self.get_parameter("path_horizon_s").value)
        self.n_path = int(np.sum(hs <= horizon + 1e-6)) if len(hs) > 1 else 0
        self.hist = collections.deque(maxlen=self.model.window)
        self.pub = self.create_publisher(PointStamped, "/aircraft/predicted", 10)
        self.pub_path = self.create_publisher(Path, "/aircraft/predicted_path", 10) if self.n_path else None
        self.create_subscription(PointStamped, "/aircraft/measured", self.on_measured, 10)
        path_txt = f", path to {hs[self.n_path - 1]:.1f} s on /aircraft/predicted_path" if self.n_path else ""
        self.get_logger().info(f"AI predictor: {path} (format v{meta['format']}, window {self.model.window}, "
                               f"steering lead {lead} s{path_txt})")

    def on_measured(self, msg):
        p = msg.point
        self.hist.append((p.x, p.y, p.z))
        if len(self.hist) < self.model.window:
            x, y, z = p.x, p.y, p.z
            future = None
        else:
            future = predict_path(self.model, np.array(self.hist))
            if len(self.hs) == 1:
                x, y, z = future[0]
            else:
                # between the 0.1 s points: linear; below 0.1 s: between the newest measurement (0 s) and 0.1 s
                hs0 = np.concatenate([[0.0], self.hs])
                pts = np.vstack([[p.x, p.y, p.z], future])
                x, y, z = (np.interp(self.lead, hs0, pts[:, k]) for k in range(3))
        out = PointStamped()
        out.header = msg.header
        out.point.x, out.point.y, out.point.z = float(x), float(y), float(z)
        self.pub.publish(out)
        if self.pub_path is not None and future is not None:
            path = Path()
            path.header = msg.header
            t0 = msg.header.stamp.sec * 10 ** 9 + msg.header.stamp.nanosec
            for h, q in zip(self.hs[:self.n_path], future[:self.n_path]):
                pose = PoseStamped()                      # each pose is stamped with the time it predicts
                pose.header.frame_id = msg.header.frame_id
                t = t0 + int(round(h * 1e9))
                pose.header.stamp.sec, pose.header.stamp.nanosec = t // 10 ** 9, t % 10 ** 9
                pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = (float(v) for v in q)
                pose.pose.orientation.w = 1.0
                path.poses.append(pose)
            self.pub_path.publish(path)


def main():
    torch.set_num_threads(1)  # tiny model; avoid fighting Gazebo for CPU
    rclpy.init()
    node = AIPredictor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
