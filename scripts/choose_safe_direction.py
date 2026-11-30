"""Recommend a movement using obstacle geometry and directional uncertainty."""

import json
import logging
import math
import time
from pathlib import Path

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger("direction_selector")

PROJECT = Path.home() / "turbopi-risk-navigation"
MODEL_PATH = PROJECT / "models/directional_uncertainty.json"

OBSTACLE_X = 1.5
OBSTACLE_Y = 0.0
OBSTACLE_LENGTH = 0.3
OBSTACLE_WIDTH = 0.6

ROBOT_LENGTH = 0.187
ROBOT_WIDTH = 0.162
SAFETY_MARGIN = 0.15
OVERSHOOT_BUFFER = 0.05

STEP_DISTANCE = 0.20
REFERENCE_COMMAND_CM = 17.5
MAX_RISK = 0.05

DIRECTIONS = {
    "forward": (1.0, 0.0),
    "sideways_left": (0.0, 1.0),
    "diagonal_forward_left": (1 / math.sqrt(2), 1 / math.sqrt(2)),
}


class DirectionSelector(Node):
    """Read the robot's position and orientation from Gazebo."""

    def __init__(self):
        """Initialize the robot state and odometry subscriber."""
        super().__init__("direction_selector")
        self.position = None
        self.heading = None
        self.create_subscription(
            Odometry, "/odom", self.on_odom, qos_profile_sensor_data
        )

    def on_odom(self, msg):
        """Update the robot's position and heading."""
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation

        self.position = (p.x, p.y)
        self.heading = math.atan2(
            2 * (q.w * q.z + q.x * q.y),
            1 - 2 * (q.y ** 2 + q.z ** 2)
        )


def obstacle_bounds():
    """Return obstacle boundaries expanded by robot size and safety margins."""
    extra_x = ROBOT_LENGTH / 2 + SAFETY_MARGIN + OVERSHOOT_BUFFER
    extra_y = ROBOT_WIDTH / 2 + SAFETY_MARGIN + OVERSHOOT_BUFFER

    return (
        OBSTACLE_X - OBSTACLE_LENGTH / 2 - extra_x,
        OBSTACLE_X + OBSTACLE_LENGTH / 2 + extra_x,
        OBSTACLE_Y - OBSTACLE_WIDTH / 2 - extra_y,
        OBSTACLE_Y + OBSTACLE_WIDTH / 2 + extra_y,
    )


def distance_to_obstacle(start, direction, bounds):
    """Find travel distance along a direction before entering the safety zone."""
    xmin, xmax, ymin, ymax = bounds
    x, y = start
    ux, uy = direction

    entry = -math.inf
    exit_distance = math.inf

    # Intersect the proposed movement line with the obstacle boundaries.
    for position, velocity, lower, upper in (
        (x, ux, xmin, xmax),
        (y, uy, ymin, ymax),
    ):
        if abs(velocity) < 1e-12:
            if not lower <= position <= upper:
                return math.inf
            continue

        t1 = (lower - position) / velocity
        t2 = (upper - position) / velocity

        entry = max(entry, min(t1, t2))
        exit_distance = min(exit_distance, max(t1, t2))

    if exit_distance < 0 or entry > exit_distance:
        return math.inf

    return max(0.0, entry)


def calculate_risk(mean_cm, std_cm, threshold_cm):
    """Estimate probability of traveling into the obstacle safety zone."""
    if std_cm <= 0:
        raise ValueError("Standard deviation must be positive.")

    if math.isinf(threshold_cm):
        return 0.0

    z = (threshold_cm - mean_cm) / (std_cm * math.sqrt(2))
    return 0.5 * math.erfc(z)


def load_model():
    """Load and validate physical movement statistics for each direction."""
    with MODEL_PATH.open(encoding="utf-8") as file:
        model = json.load(file)

    for name in DIRECTIONS:
        params = model[name]
        mean = float(params["mean_cm"])
        std = float(params["std_cm"])

        if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
            raise ValueError(f"Invalid movement statistics for {name}.")

    return model


def main():
    """Compare movement directions and recommend an acceptable candidate."""
    model = load_model()
    rclpy.init()
    node = None

    try:
        node = DirectionSelector()
        deadline = time.monotonic() + 15

        while node.position is None:
            if time.monotonic() > deadline:
                raise TimeoutError("Gazebo odometry unavailable.")
            rclpy.spin_once(node, timeout_sec=0.1)

        if node.heading is None or abs(node.heading) > math.radians(5):
            raise ValueError("Robot must face positive X for this experiment.")

        LOGGER.info("Current position: %s", node.position)

        bounds = obstacle_bounds()
        acceptable = {}

        for name, direction in DIRECTIONS.items():
            distance = distance_to_obstacle(node.position, direction, bounds)

            # Treat the full commanded path as the geometric safety check.
            geometry_clear = distance > STEP_DISTANCE

            # Scale physical trial statistics to the proposed 20 cm command.
            scale = STEP_DISTANCE * 100 / REFERENCE_COMMAND_CM
            mean = float(model[name]["mean_cm"]) * scale
            std = float(model[name]["std_cm"]) * scale

            risk = calculate_risk(mean, std, distance * 100)
            accepted = geometry_clear and risk <= MAX_RISK

            LOGGER.info(
                "%s | geometry: %s | estimated risk: %.2f%% | %s",
                name,
                "CLEAR" if geometry_clear else "BLOCKED",
                risk * 100,
                "ACCEPTABLE" if accepted else "REJECTED",
            )

            if accepted:
                acceptable[name] = risk

        # Prefer forward progress while excluding rejected movements.
        priority = ("forward", "diagonal_forward_left", "sideways_left")
        recommendation = next((d for d in priority if d in acceptable), None)

        if recommendation:
            LOGGER.info("RECOMMENDED DIRECTION: %s", recommendation)
        else:
            LOGGER.warning("No acceptable movement. Robot should remain stopped.")

        LOGGER.info("Recommendation only; no movement command sent.")

    except (TimeoutError, ValueError, RuntimeError, KeyError, OSError, TypeError):
        LOGGER.exception("Direction-selection experiment failed.")
        raise

    except KeyboardInterrupt:
        LOGGER.warning("Experiment interrupted.")

    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
