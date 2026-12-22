"""Demo helper: turns the pan-tilt head towards /aircraft/true so the Sprint 1 demo shows it following.

This is NOT the Sprint 2 controller. It is a plain proportional controller written only for the demo.
It also publishes a yellow line of sight (/pointer/beam) so RViz shows where the head is pointing.
"""
import rclpy
from geometry_msgs.msg import Point, PointStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from visualization_msgs.msg import Marker

from sprint1_demo.geometry import look_angles, velocity_command


class DemoTracker(Node):
    def __init__(self):
        super().__init__('demo_tracker')
        self.declare_parameter('command_topic', '/velocity_controller/commands')
        self.declare_parameter('kp', 2.0)
        self.kp = self.get_parameter('kp').value
        self.pan = self.tilt = 0.0
        self.have_state = False
        self.goal = None
        self.pub = self.create_publisher(Float64MultiArray, self.get_parameter('command_topic').value, 10)
        self.beam = self.create_publisher(Marker, '/pointer/beam', 10)
        self.create_subscription(JointState, '/pan_tilt/joint_states', self.on_state, 10)
        self.create_subscription(PointStamped, '/aircraft/true', self.on_target, 10)
        self.create_timer(0.05, self.step)
        self.create_timer(1.0, self.draw_beam)

    def on_state(self, msg):
        if 'pan_joint' in msg.name and 'tilt_joint' in msg.name:
            self.pan = msg.position[msg.name.index('pan_joint')]
            self.tilt = msg.position[msg.name.index('tilt_joint')]
            self.have_state = True

    def on_target(self, msg):
        self.goal = look_angles(msg.point.x, msg.point.y, msg.point.z)

    def step(self):
        if self.goal is None or not self.have_state:
            return
        pv, tv = velocity_command(self.pan, self.tilt, *self.goal, kp=self.kp)
        self.pub.publish(Float64MultiArray(data=[pv, tv]))

    def draw_beam(self):
        m = Marker()
        m.header.frame_id = 'pointer_link'
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id = 'beam', 0
        m.type, m.action = Marker.LINE_LIST, Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x = 12.0
        m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.9, 0.1, 0.8
        m.points = [Point(x=0.0, y=0.0, z=0.0), Point(x=25000.0, y=0.0, z=0.0)]
        self.beam.publish(m)


def main():
    rclpy.init()
    node = DemoTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
