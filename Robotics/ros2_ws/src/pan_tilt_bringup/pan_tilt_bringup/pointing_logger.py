"""Writes the pointing log (CSV) used to measure accuracy.

Listens to the true aircraft position and the actual joint angles, and writes one row per
joint-state message. One file per run: <out_dir>/<method>_<flight>.csv
"""
import os

import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState

from pan_tilt_bringup.core import PointingLog


class PointingLogger(Node):
    def __init__(self):
        super().__init__("pointing_logger")
        self.declare_parameter("method", "pid_only")      # pid_only | kalman | ai
        self.declare_parameter("flight", "demo")           # name used in the file name
        self.declare_parameter("out_dir", os.path.expanduser("~/pointing_logs"))
        method = self.get_parameter("method").value
        flight = self.get_parameter("flight").value
        out_dir = os.path.expanduser(self.get_parameter("out_dir").value)
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"{method}_{flight}.csv")
        self.log = PointingLog(path)
        self.true = None
        self.create_subscription(PointStamped, "/aircraft/true", self.on_true, 10)
        self.create_subscription(JointState, "/pan_tilt/joint_states", self.on_joints, 50)
        self.get_logger().info(f"logging to {path}")

    def on_true(self, msg):
        self.true = (msg.point.x, msg.point.y, msg.point.z)

    def on_joints(self, msg):
        if self.true is None or "pan_joint" not in msg.name:
            return
        pos = dict(zip(msg.name, msg.position))
        t = self.get_clock().now().nanoseconds * 1e-9
        self.log.add(t, self.true, pos["pan_joint"], pos["tilt_joint"])

    def destroy_node(self):
        self.log.close()
        self.get_logger().info(f"wrote {self.log.rows} rows")
        super().destroy_node()


def main():
    rclpy.init()
    node = PointingLogger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
