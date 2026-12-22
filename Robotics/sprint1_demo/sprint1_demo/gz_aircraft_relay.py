"""Moves the aircraft model inside Gazebo to follow /aircraft/true.

Marwa's replay node publishes the flight as ROS messages; this node copies each position into the
Gazebo world (through the bridged /world/<world>/set_pose service) so the aircraft is visible there too.
"""
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from ros_gz_interfaces.srv import SetEntityPose

from sprint1_demo.geometry import heading_quaternion


class GzAircraftRelay(Node):
    def __init__(self):
        super().__init__('gz_aircraft_relay')
        self.declare_parameter('world', 'sprint1')
        self.declare_parameter('model', 'aircraft')
        self.model = self.get_parameter('model').value
        world = self.get_parameter('world').value
        self.cli = self.create_client(SetEntityPose, f'/world/{world}/set_pose')
        self.create_subscription(PointStamped, '/aircraft/true', self.on_point, 10)
        self.prev = None
        self.busy = False

    def on_point(self, msg):
        p = msg.point
        cur = (p.x, p.y, p.z)
        prev, self.prev = self.prev, cur
        if prev is None or self.busy or not self.cli.service_is_ready():
            return
        req = SetEntityPose.Request()
        req.entity.name = self.model
        req.entity.type = 2          # MODEL
        req.pose.position.x, req.pose.position.y, req.pose.position.z = cur
        q = heading_quaternion(cur[0] - prev[0], cur[1] - prev[1], cur[2] - prev[2]) \
            if cur != prev else (0.0, 0.0, 0.0, 1.0)
        (req.pose.orientation.x, req.pose.orientation.y,
         req.pose.orientation.z, req.pose.orientation.w) = q
        self.busy = True
        self.cli.call_async(req).add_done_callback(lambda _: setattr(self, 'busy', False))


def main():
    rclpy.init()
    node = GzAircraftRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
