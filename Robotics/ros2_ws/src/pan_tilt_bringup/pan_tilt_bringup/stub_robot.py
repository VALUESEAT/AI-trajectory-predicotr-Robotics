"""STAND-IN for the Gazebo pan-tilt head: follows /pan_tilt/joint_cmd with a lag, publishes joint states.

Lets the logger, metrics script and launch file be tested before the real robot exists.
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from pan_tilt_bringup.core import lag_step


class StubRobot(Node):
    def __init__(self):
        super().__init__("stub_robot")
        self.pan, self.tilt = 0.0, 0.0
        self.cmd = (0.0, 0.0)
        self.dt = 0.02
        self.declare_parameter("lag_tau", 0.15)   # s: how slowly the head follows a command (lag test)
        self.tau = float(self.get_parameter("lag_tau").value)
        self.pub = self.create_publisher(JointState, "/pan_tilt/joint_states", 10)
        self.create_subscription(Float64MultiArray, "/pan_tilt/joint_cmd", self.on_cmd, 10)
        self.create_timer(self.dt, self.tick)

    def on_cmd(self, msg):
        self.cmd = (msg.data[0], msg.data[1])

    def tick(self):
        self.pan = lag_step(self.pan, self.cmd[0], self.dt, tau=self.tau)
        self.tilt = lag_step(self.tilt, self.cmd[1], self.dt, tau=self.tau)
        m = JointState()
        m.header.stamp = self.get_clock().now().to_msg()
        m.name = ["pan_joint", "tilt_joint"]
        m.position = [self.pan, self.tilt]
        self.pub.publish(m)


def main():
    rclpy.init()
    rclpy.spin(StubRobot())
    rclpy.try_shutdown()
