"""Evaluate obstacle collision risk before commanding forward robot movement."""

import json
import logging
import math
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock

PROJECT = Path.home() / "turbopi-risk-navigation"
MODEL_PATH = PROJECT / "models/directional_uncertainty.json"

SPEED = 0.2
COMMAND_CM = 30.0
REFERENCE_CM = 17.5
MAX_RISK = 0.05

OBSTACLE_NEAR_X = 1.35
ROBOT_HALF_LENGTH = 0.187 / 2
MIN_CLEARANCE_M = 0.15

LOGGER = logging.getLogger("risk_navigation")


class RiskController(Node):
    """Monitor Gazebo odometry and send velocity commands to TurboPi."""

    def __init__(self):
        """Initialize subscribers, movement publisher, and robot state."""
        super().__init__("risk_controlled_move")

        self.x = None
        self.heading = None
        self.sim_time = None

        self.publisher = self.create_publisher(
            TwistStamped, "/cmd_vel", 10
        )

        self.create_subscription(
            Odometry, "/odom", self.on_odom, qos_profile_sensor_data
        )

        self.create_subscription(
            Clock, "/clock", self.on_clock, qos_profile_sensor_data
        )

    def on_odom(self, msg):
        """Update the robot's position and heading from odometry."""
        self.x = msg.pose.pose.position.x

        q = msg.pose.pose.orientation

        # Convert the orientation quaternion into a heading angle.
        self.heading = math.atan2(
            2 * (q.w * q.z + q.x * q.y),
            1 - 2 * (q.y ** 2 + q.z ** 2)
        )

    def on_clock(self, msg):
        """Store the current Gazebo simulation time in seconds."""
        self.sim_time = msg.clock.sec + msg.clock.nanosec / 1e9

    def command(self, speed=0.0):
        """Publish a forward velocity command or zero velocity to stop."""
        msg = TwistStamped()
        msg.twist.linear.x = speed
        self.publisher.publish(msg)

    def clearance(self):
        """Calculate the distance from the robot's front to the obstacle."""
        if self.x is None:
            raise ValueError("Robot position is unavailable.")

        return OBSTACLE_NEAR_X - (self.x + ROBOT_HALF_LENGTH)

    def stop(self):
        """Send repeated zero-velocity commands to stop the robot."""
        for _ in range(5):
            self.command(0.0)
            rclpy.spin_once(self, timeout_sec=0.05)

        LOGGER.info("Stop commands sent.")


def load_forward_model():
    """Load and validate the physical robot's forward movement statistics."""
    with MODEL_PATH.open(encoding="utf-8") as file:
        model = json.load(file)

    forward = model["forward"]

    mean = float(forward["mean_cm"])
    std = float(forward["std_cm"])

    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
        raise ValueError("Invalid forward movement statistics.")

    LOGGER.info("Physical movement model loaded successfully.")

    return mean, std


def calculate_risk(mean, std, clearance_cm):
    """Estimate the probability of crossing the obstacle boundary."""
    if std <= 0:
        raise ValueError("Standard deviation must be positive.")

    z = (clearance_cm - mean) / (std * math.sqrt(2))

    return 0.5 * math.erfc(z)


def wait_for_robot(node):
    """Wait for odometry and simulation time before starting the experiment."""
    deadline = time.monotonic() + 15

    while node.x is None or node.heading is None or node.sim_time is None:
        if time.monotonic() > deadline:
            raise TimeoutError("Gazebo odometry or clock unavailable.")

        rclpy.spin_once(node, timeout_sec=0.1)

    LOGGER.info("Robot position: %.3f m", node.x)
    LOGGER.info("Simulation clock: %.3f s", node.sim_time)


def execute_movement(node):
    """Evaluate collision risk and execute one guarded forward movement."""
    mean_cm, std_cm = load_forward_model()

    wait_for_robot(node)

    # The obstacle geometry assumes that forward points along positive X.
    if abs(node.heading) > math.radians(5):
        raise ValueError("Robot must face positive X for this experiment.")

    clearance_m = node.clearance()
    clearance_cm = clearance_m * 100

    # Scale the physical measurements to the requested movement distance.
    # This proportional scaling is a preliminary research assumption.
    scale = COMMAND_CM / REFERENCE_CM
    predicted_mean = mean_cm * scale
    predicted_std = std_cm * scale

    risk = calculate_risk(
        predicted_mean,
        predicted_std,
        clearance_cm
    )

    LOGGER.info("Obstacle clearance: %.2f cm", clearance_cm)
    LOGGER.info("Commanded movement: %.2f cm", COMMAND_CM)
    LOGGER.info("Predicted movement: %.2f cm", predicted_mean)
    LOGGER.info("Estimated collision risk: %.2f%%", risk * 100)

    # Require both low estimated risk and enough geometric stopping room.
    # The geometric check does not assume the simulation follows the
    # physical robot's preliminary movement model.
    if risk > MAX_RISK:
        LOGGER.warning("Movement rejected: estimated risk exceeds 5%%.")
        return

    if clearance_m - COMMAND_CM / 100 < MIN_CLEARANCE_M:
        LOGGER.warning("Movement rejected: insufficient stopping clearance.")
        return

    LOGGER.info("Movement accepted. Starting forward motion.")

    start_x = node.x
    start_time = node.sim_time
    duration = COMMAND_CM / (SPEED * 100)
    deadline = time.monotonic() + 30

    while node.sim_time - start_time < duration:
        if time.monotonic() > deadline:
            raise TimeoutError("Movement exceeded its real-time timeout.")

        # Stop issuing forward commands if the robot approaches the box.
        if node.clearance() <= MIN_CLEARANCE_M:
            LOGGER.warning("Minimum clearance reached. Stopping.")
            break

        node.command(SPEED)
        rclpy.spin_once(node, timeout_sec=0.05)

    LOGGER.info(
        "Odometry displacement: %.2f cm",
        (node.x - start_x) * 100
    )

    LOGGER.info(
        "Remaining obstacle clearance: %.2f cm",
        node.clearance() * 100
    )


def main():
    """Initialize ROS, run the experiment, and clean up safely."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

    node = None
    rclpy.init()

    try:
        node = RiskController()
        execute_movement(node)

    except (OSError, ValueError, KeyError, TypeError, TimeoutError):
        LOGGER.exception("Risk-controlled movement failed.")
        raise

    except KeyboardInterrupt:
        LOGGER.warning("Experiment interrupted by user.")

    finally:
        # Send stop commands even when the experiment fails.
        if node is not None:
            try:
                node.stop()
            except Exception:
                LOGGER.exception("Unable to publish final stop commands.")
            finally:
                node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
