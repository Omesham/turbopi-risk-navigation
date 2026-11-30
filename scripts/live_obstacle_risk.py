import json
import logging
import math
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

PROJECT = Path.home() / "turbopi-risk-navigation"
MODEL_PATH = PROJECT / "models/directional_uncertainty.json"

OBSTACLE_CENTER_X = 1.5
OBSTACLE_LENGTH = 0.3
ROBOT_LENGTH = 0.187
REFERENCE_COMMAND_CM = 17.5
MAX_RISK = 0.05


class LiveRiskChecker(Node):
    def __init__(self):
        super().__init__("live_obstacle_risk")
        self.position = None
        self.orientation = None
        self.create_subscription(
            Odometry, "/odom", self.on_odom, qos_profile_sensor_data
        )

    def on_odom(self, msg):
        self.position = msg.pose.pose.position
        self.orientation = msg.pose.pose.orientation


def crossing_probability(mean, std, clearance):
    if std <= 0:
        raise ValueError("Standard deviation must be positive.")
    return 0.5 * math.erfc(
        (clearance - mean) / (std * math.sqrt(2))
    )


def main():
    with MODEL_PATH.open(encoding="utf-8") as file:
        forward = json.load(file)["forward"]

    rclpy.init()
    node = LiveRiskChecker()

    try:
        print("Reading TurboPi position from Gazebo...")
        deadline = time.monotonic() + 10

        while node.position is None:
            if time.monotonic() > deadline:
                raise TimeoutError("No odometry received from Gazebo.")
            rclpy.spin_once(node, timeout_sec=0.1)

        # This experiment assumes the robot faces positive X.
        heading = 2 * math.atan2(node.orientation.z, node.orientation.w)
        if abs(heading) > math.radians(5):
            raise ValueError("Robot heading is not aligned with positive X.")

        robot_x_cm = node.position.x * 100
        obstacle_edge_cm = (OBSTACLE_CENTER_X - OBSTACLE_LENGTH / 2) * 100
        robot_front_cm = robot_x_cm + ROBOT_LENGTH * 50
        clearance = obstacle_edge_cm - robot_front_cm

        print(f"\nRobot position: {robot_x_cm:.2f} cm")
        print(f"Obstacle clearance: {clearance:.2f} cm")
        print("\n===== MOVEMENT RISK =====")

        for command_cm in (30, 60, 90):
            scale = command_cm / REFERENCE_COMMAND_CM
            mean = float(forward["mean_cm"]) * scale
            std = float(forward["std_cm"]) * scale
            risk = crossing_probability(mean, std, clearance)
            decision = "ACCEPTABLE" if risk <= MAX_RISK else "TOO RISKY"

            print(
                f"{command_cm} cm command | "
                f"Predicted: {mean:.2f} cm | "
                f"Risk: {risk:.2%} | {decision}"
            )

        print("=========================")
        print("Preliminary model estimates; robot not commanded to move.")

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, TimeoutError):
        logging.exception("Live collision-risk assessment failed")
        raise
