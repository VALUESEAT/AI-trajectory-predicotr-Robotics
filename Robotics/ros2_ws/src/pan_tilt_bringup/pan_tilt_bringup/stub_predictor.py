"""STAND-IN predictor (the 'pid_only' method): /aircraft/measured -> /aircraft/predicted unchanged.

Marwa's Kalman node and Jasim's AI node publish the same topic with a position `lead_s` ahead.
"""
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node


class StubPredictor(Node):
    def __init__(self):
        super().__init__("stub_predictor")
        self.pub = self.create_publisher(PointStamped, "/aircraft/predicted", 10)
        self.create_subscription(PointStamped, "/aircraft/measured", self.pub.publish, 10)


def main():
    rclpy.init()
    rclpy.spin(StubPredictor())
    rclpy.try_shutdown()
