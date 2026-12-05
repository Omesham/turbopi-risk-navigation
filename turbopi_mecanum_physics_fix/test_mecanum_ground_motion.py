"""Verify physical sideways motion with Gazebo ground truth, not wheel odometry."""

import logging
import math
import re
import subprocess
import time

import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.node import Node

LOGGER = logging.getLogger("mecanum_ground_motion")
TOPIC = "/cmd_vel"
COMMAND_Y_MPS = 0.15
COMMAND_SECONDS = 2.0
MIN_PHYSICAL_Y_METERS = 0.03


def gazebopose():
    """Return the model's world-frame X and Y from the Gazebo state service."""
    result = subprocess.run(["gz", "model", "-m", "turbopi", "--pose"], capture_output=True, text=True, check=True, timeout=15)
    match = re.search(r"Pose\s*\[\s*XYZ.*?\n\s*\[\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\]", result.stdout, re.S)
    if not match:
        raise RuntimeError("Gazebo model pose could not be parsed: " + result.stdout[-500:])
    return float(match.group(1)), float(match.group(2))


class TestPublisher(Node):
    """Publish one short, reversible-to-stop lateral motion command."""

    def __init__(self):
        super().__init__("mecanum_ground_truth_test")
        self.publisher = self.create_publisher(TwistStamped, TOPIC, 10)

    def send(self, y_speed=0.0):
        """Send a planar velocity command using the live ROS clock."""
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.twist.linear.y = y_speed
        self.publisher.publish(msg)


def main():
    """Measure the physical Y displacement during a short sideways command."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    rclpy.init()
    node = TestPublisher()
    try:
        before = gazebopose()
        LOGGER.info("Gazebo model position BEFORE: X=%.3f, Y=%.3f m", *before)
        deadline = time.monotonic() + 5
        while node.count_subscribers(TOPIC) == 0:
            if time.monotonic() >= deadline:
                raise TimeoutError("No ROS subscribers to /cmd_vel. Check the running ROS–Gazebo bridge.")
            rclpy.spin_once(node, timeout_sec=0.1)
        start = time.monotonic()
        while time.monotonic() - start < COMMAND_SECONDS:
            node.send(COMMAND_Y_MPS)
            rclpy.spin_once(node, timeout_sec=0.05)
        node.send(0.0)
        for _ in range(8):
            rclpy.spin_once(node, timeout_sec=0.05)
            node.send(0.0)
        after = gazebopose()
        LOGGER.info("Gazebo model position AFTER:  X=%.3f, Y=%.3f m", *after)
        dy = after[1] - before[1]
        dx = after[0] - before[0]
        LOGGER.info("TRUE WORLD DISPLACEMENT: dX=%+.1f cm, dY=%+.1f cm", dx * 100, dy * 100)
        if not math.isfinite(dy) or dy < MIN_PHYSICAL_Y_METERS:
            raise RuntimeError("PHYSICAL STRAFING FAILED: Gazebo model Y did not advance by 3 cm; do not run navigation.")
        LOGGER.info("PASS: Real Gazebo body moved sideways. Validate/recalibrate motion statistics next.")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, TimeoutError):
        LOGGER.exception("Mecanum ground-truth check failed")
        raise
    except KeyboardInterrupt:
        LOGGER.warning("Test interrupted")
    finally:
        try:
            for _ in range(10):
                node.send(0.0)
                rclpy.spin_once(node, timeout_sec=0.04)
        except Exception:
            LOGGER.exception("Failed to publish stop commands")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
