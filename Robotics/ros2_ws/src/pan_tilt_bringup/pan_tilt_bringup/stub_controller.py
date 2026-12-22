"""STAND-IN for Mahmoud's controller: /aircraft/predicted -> /pan_tilt/joint_cmd = [pan_rad, tilt_rad]."""
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from pan_tilt_bringup.core import pan_tilt_for


class StubController(Node):
    def __init__(self):
        super().__init__("stub_controller")
        self.pub = self.create_publisher(Float64MultiArray, "/pan_tilt/joint_cmd", 10)
        self.create_subscription(PointStamped, "/aircraft/predicted", self.on_target, 10)

    def on_target(self, msg):
        pan, tilt = pan_tilt_for((msg.point.x, msg.point.y, msg.point.z))
        self.pub.publish(Float64MultiArray(data=[pan, tilt]))


def main():
    rclpy.init()
    rclpy.spin(StubController())
    rclpy.try_shutdown()
