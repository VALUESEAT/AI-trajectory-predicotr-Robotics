"""Kalman predictor node (Marwa): /aircraft/measured -> /aircraft/predicted, lead_s seconds ahead.

  ros2 run predictors kalman_predictor --ros-args -p lead_s:=0.3 -p noise_sigma_m:=10.0

The filter itself is in aircraft_kalman.py; this file only connects it to ROS.
"""
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import Path
from rclpy.node import Node

from predictors.aircraft_kalman import AircraftKalman


class KalmanPredictor(Node):
    def __init__(self):
        super().__init__("kalman_predictor")
        self.declare_parameter("lead_s", 0.3)
        self.declare_parameter("noise_sigma_m", 10.0)
        self.declare_parameter("path_horizon_s", 1.0)      # the forecast path 0.1 .. this far ahead; 0 = no path
        self.lead = self.get_parameter("lead_s").value
        sigma = self.get_parameter("noise_sigma_m").value
        self.kf = AircraftKalman(sigma)
        self.horizon = float(self.get_parameter("path_horizon_s").value)
        self.pub = self.create_publisher(PointStamped, "/aircraft/predicted", 10)
        self.pub_path = self.create_publisher(Path, "/aircraft/predicted_path", 10) if self.horizon > 0 else None
        self.create_subscription(PointStamped, "/aircraft/measured", self.on_measured, 10)
        self.get_logger().info(f"Kalman predictor: {self.lead} s ahead, noise {sigma} m")

    def on_measured(self, msg):
        """Runs for every measurement: update the filter, publish the predicted position."""
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.kf.update(t, (msg.point.x, msg.point.y, msg.point.z))
        x, y, z = self.kf.look_ahead(self.lead)

        out = PointStamped()
        out.header = msg.header   # same time and frame (enu) as the measurement
        out.point.x, out.point.y, out.point.z = float(x), float(y), float(z)
        self.pub.publish(out)
        if self.pub_path is not None and self.kf.t is not None:
            path = Path()
            path.header = msg.header
            t0 = t
            for k in range(1, int(round(self.horizon / 0.1)) + 1):      # straight line at the filter's speed, one pose per 0.1 s
                px, py, pz = self.kf.look_ahead(0.1 * k)
                pose = PoseStamped()
                ts = t0 + 0.1 * k                                          # each pose is stamped with the time it predicts
                pose.header.frame_id = msg.header.frame_id
                pose.header.stamp = Time(sec=int(ts), nanosec=int(round((ts - int(ts)) * 1e9)) % 1000000000)
                pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = float(px), float(py), float(pz)
                pose.pose.orientation.w = 1.0
                path.poses.append(pose)
            self.pub_path.publish(path)


def main():
    rclpy.init()
    node = KalmanPredictor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
