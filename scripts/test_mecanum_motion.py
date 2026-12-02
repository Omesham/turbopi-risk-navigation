"""Test TurboPi translation and rotation using Gazebo odometry."""

import argparse
import logging
import math
import time

import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from rclpy.node import Node

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger("mecanum_test")

ROOT_HALF = 1 / math.sqrt(2)

# Robot-relative translation vectors and rotation commands.
MOTIONS = {
    "forward": (1, 0, 0),
    "backward": (-1, 0, 0),
    "left": (0, 1, 0),
    "right": (0, -1, 0),
    "forward_left": (ROOT_HALF, ROOT_HALF, 0),
    "forward_right": (ROOT_HALF, -ROOT_HALF, 0),
    "backward_left": (-ROOT_HALF, ROOT_HALF, 0),
    "backward_right": (-ROOT_HALF, -ROOT_HALF, 0),
    "rotate_left": (0, 0, 1),
    "rotate_right": (0, 0, -1),
    "forward_rotate": (1, 0, 1),
    "sideways_rotate": (0, 1, 1),
}


class MecanumTest(Node):
    """Publish motion commands and measure the resulting robot movement."""

    def __init__(self):
        """Initialize velocity output and odometry subscriptions."""
        super().__init__("mecanum_motion_test")
        self.pose = None
        self.sim_time = None
        self.publisher = self.create_publisher(TwistStamped, "/cmd_vel", 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(Clock, "/clock", self.on_clock, 10)

    def on_odom(self, msg):
        """Read position and heading from odometry."""
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        heading = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (p.x, p.y, heading)

    def on_clock(self, msg):
        """Track elapsed simulation time."""
        self.sim_time = msg.clock.sec + msg.clock.nanosec / 1e9

    def command(self, vx=0.0, vy=0.0, wz=0.0):
        """Send forward, sideways, and rotational velocities."""
        msg = TwistStamped()
        msg.twist.linear.x = vx
        msg.twist.linear.y = vy
        msg.twist.angular.z = wz
        self.publisher.publish(msg)

    def stop(self):
        """Publish zero velocity to stop all robot motion."""
        for _ in range(5):
            self.command()
            rclpy.spin_once(self, timeout_sec=0.05)


def main():
    """Execute one movement and report the measured displacement."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--motion", required=True, choices=MOTIONS)
    parser.add_argument("--duration", type=float, default=0.8)
    args = parser.parse_args()

    if not 0 < args.duration <= 3:
        parser.error("Duration must be greater than zero and at most 3 seconds.")

    node = None

    try:
        rclpy.init()
        node = MecanumTest()

        # Wait until Gazebo provides position and simulation time.
        deadline = time.monotonic() + 15
        while node.pose is None or node.sim_time is None:
            if time.monotonic() > deadline:
                raise TimeoutError("Odometry or simulation clock unavailable.")
            rclpy.spin_once(node, timeout_sec=0.1)

        start_pose = node.pose
        start_time = node.sim_time
        dx, dy, rotation = MOTIONS[args.motion]

        LOGGER.info("Testing %s for %.2f simulated seconds", args.motion, args.duration)
        LOGGER.info("Initial position: (%.3f, %.3f)", *start_pose[:2])

        # Execute the command while measuring elapsed Gazebo time.
        deadline = time.monotonic() + 30
        while node.sim_time - start_time < args.duration:
            if time.monotonic() > deadline:
                raise TimeoutError("Simulation motion test timed out.")
            node.command(0.10 * dx, 0.10 * dy, 0.35 * rotation)
            rclpy.spin_once(node, timeout_sec=0.02)

        node.stop()
        rclpy.spin_once(node, timeout_sec=0.2)

        end_pose = node.pose
        displacement = math.dist(start_pose[:2], end_pose[:2]) * 100
        heading_change = math.degrees(math.atan2(math.sin(end_pose[2] - start_pose[2]), math.cos(end_pose[2] - start_pose[2])))

        LOGGER.info("Final position: (%.3f, %.3f)", *end_pose[:2])
        LOGGER.info("Measured displacement: %.2f cm", displacement)
        LOGGER.info("Measured rotation: %.2f degrees", heading_change)

    except (KeyboardInterrupt, RuntimeError, TimeoutError, OSError):
        LOGGER.exception("Motion experiment interrupted or failed.")

    finally:
        if node is not None:
            try:
                node.stop()
            except Exception:
                LOGGER.exception("Unable to publish final stop command.")
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
