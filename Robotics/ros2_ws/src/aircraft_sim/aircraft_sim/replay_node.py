"""Aircraft replay node: plays a flight CSV as a moving aircraft."""
import csv
import random

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point, PointStamped
from visualization_msgs.msg import Marker


def read_flight(path):
    """Read a flight CSV and return a list of (t, x, y, z)."""
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append((float(r["t"]), float(r["x"]),
                         float(r["y"]), float(r["z"])))
    return rows


def add_noise(p, sigma):
    """Add Gaussian noise (sigma metres) to each of x, y, z."""
    return tuple(v + random.gauss(0.0, sigma) for v in p)



class AircraftReplay(Node):
    def __init__(self):
        super().__init__("aircraft_replay")
        self.declare_parameter("flight_file", "")
        self.declare_parameter("noise_sigma_m", 10.0)
        self.declare_parameter("loop", True)

        path = self.get_parameter("flight_file").value
        self.sigma = self.get_parameter("noise_sigma_m").value
        self.loop = self.get_parameter("loop").value
        if not path:
            raise ValueError("parameter flight_file is required")
        self.flight = read_flight(path)

        self.pub_true = self.create_publisher(PointStamped, "/aircraft/true", 10)
        self.pub_meas = self.create_publisher(PointStamped, "/aircraft/measured", 10)
        self.pub_marker = self.create_publisher(Marker, "/aircraft/marker", 10)
        self.pub_trail = self.create_publisher(Marker, "/aircraft/trail", 10)

        self.i = 0
        self.trail = []
        self.create_timer(0.1, self.tick)
        self.get_logger().info(
            f"replaying {path} ({len(self.flight)} rows, noise {self.sigma} m)")






    def make(self, x, y, z):
        """Build a PointStamped message in the enu frame."""
        m = PointStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "enu"
        m.point.x, m.point.y, m.point.z = float(x), float(y), float(z)
        return m

    def tick(self):
        """Runs 10 times per second: publish the next row of the flight."""
        if self.i >= len(self.flight):
            if self.loop:
                self.i = 0
                self.trail = []
            else:
                return
        _, x, y, z = self.flight[self.i]
        self.i += 1

        self.pub_true.publish(self.make(x, y, z))
        nx, ny, nz = add_noise((x, y, z), self.sigma)
        self.pub_meas.publish(self.make(nx, ny, nz))

        self.trail.append(Point(x=x, y=y, z=z))
        if len(self.trail) > 300:
            self.trail.pop(0)
        self.draw(x, y, z)

    def draw(self, x, y, z):
        """Show the aircraft as a sphere and its path as a line in RViz."""
        m = Marker()
        m.header.frame_id = "enu"
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id = "aircraft", 0
        m.type, m.action = Marker.SPHERE, Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = x, y, z
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 300.0
        m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.3, 0.1, 1.0
        self.pub_marker.publish(m)

        if len(self.trail) >= 2:
            t = Marker()
            t.header = m.header
            t.ns, t.id = "trail", 0
            t.type, t.action = Marker.LINE_STRIP, Marker.ADD
            t.pose.orientation.w = 1.0
            t.scale.x = 40.0
            t.color.r, t.color.g, t.color.b, t.color.a = 0.2, 0.6, 1.0, 1.0
            t.points = self.trail
            self.pub_trail.publish(t)


def main():
    rclpy.init()
    node = AircraftReplay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()

