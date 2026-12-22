"""STAND-IN for Marwa's replay node: plays a flight file as /aircraft/true and a noisy /aircraft/measured."""
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node

from pan_tilt_bringup.core import add_noise, demo_flight, read_flight


class StubReplay(Node):
    def __init__(self):
        super().__init__("stub_replay")
        self.declare_parameter("flight_file", "")
        self.declare_parameter("noise_sigma_m", 10.0)
        path = self.get_parameter("flight_file").value
        self.flight = read_flight(path) if path else demo_flight()
        self.sigma = self.get_parameter("noise_sigma_m").value
        self.i = 0
        self.pub_true = self.create_publisher(PointStamped, "/aircraft/true", 10)
        self.pub_meas = self.create_publisher(PointStamped, "/aircraft/measured", 10)
        self.create_timer(0.1, self.tick)
        self.get_logger().info(f"replaying {path or 'built-in demo flight'} ({len(self.flight)} rows)")

    def make(self, p):
        m = PointStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "enu"
        m.point.x, m.point.y, m.point.z = p
        return m

    def tick(self):
        if self.i >= len(self.flight):
            self.get_logger().info("flight finished", once=True)
            return
        _, x, y, z = self.flight[self.i]
        self.i += 1
        self.pub_true.publish(self.make((x, y, z)))
        self.pub_meas.publish(self.make(add_noise((x, y, z), self.sigma)))


def main():
    rclpy.init()
    rclpy.spin(StubReplay())
    rclpy.try_shutdown()
