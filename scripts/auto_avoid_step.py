"""Select, execute, and reassess one risk-aware navigation movement."""

import logging
import math
import time

import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

import choose_safe_direction as selector

LOGGER = logging.getLogger("auto_navigation")
SPEED = 0.2
MAX_REAL_SECONDS = 30


class AutoNavigator(Node):
    """Track the simulated robot and publish movement commands."""

    def __init__(self):
        """Initialize odometry, clock, and velocity communication."""
        super().__init__("auto_avoid_step")
        self.position = None
        self.heading = None
        self.sim_time = None

        self.publisher = self.create_publisher(TwistStamped, "/cmd_vel", 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Clock, "/clock", self.on_clock, qos_profile_sensor_data)

    def on_odom(self, msg):
        """Update the robot's reported position and heading."""
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation

        self.position = (p.x, p.y)
        self.heading = math.atan2(
            2 * (q.w * q.z + q.x * q.y),
            1 - 2 * (q.y ** 2 + q.z ** 2)
        )

    def on_clock(self, msg):
        """Convert Gazebo simulation time to seconds."""
        self.sim_time = msg.clock.sec + msg.clock.nanosec / 1e9

    def send_velocity(self, vx=0.0, vy=0.0):
        """Publish forward and sideways velocity commands."""
        msg = TwistStamped()
        msg.twist.linear.x = vx
        msg.twist.linear.y = vy
        self.publisher.publish(msg)

    def stop(self):
        """Send repeated zero-velocity commands."""
        for _ in range(5):
            self.send_velocity()
            rclpy.spin_once(self, timeout_sec=0.05)


def wait_for_state(node):
    """Wait until Gazebo provides position, heading, and simulation time."""
    deadline = time.monotonic() + 15

    while node.position is None or node.heading is None or node.sim_time is None:
        if time.monotonic() > deadline:
            raise TimeoutError("Gazebo position or simulation clock unavailable.")
        rclpy.spin_once(node, timeout_sec=0.1)


def select_direction(node, model):
    """Choose the first direction satisfying geometry and risk limits."""
    bounds = selector.obstacle_bounds()
    acceptable = []

    for name, vector in selector.DIRECTIONS.items():
        distance = selector.distance_to_obstacle(node.position, vector, bounds)
        scale = selector.STEP_DISTANCE * 100 / selector.REFERENCE_COMMAND_CM
        mean = float(model[name]["mean_cm"]) * scale
        std = float(model[name]["std_cm"]) * scale
        risk = selector.calculate_risk(mean, std, distance * 100)

        clear = distance > selector.STEP_DISTANCE
        accepted = clear and risk <= selector.MAX_RISK

        LOGGER.info(
            "%s | risk %.2f%% | %s",
            name, risk * 100, "ACCEPTABLE" if accepted else "REJECTED"
        )

        if accepted:
            acceptable.append(name)

    # Prioritize progress toward positive X when the candidate is acceptable.
    for name in ("forward", "diagonal_forward_left", "sideways_left"):
        if name in acceptable:
            return name

    return None


def move_one_step(node, direction):
    """Execute one bounded movement using Gazebo simulation time."""
    ux, uy = selector.DIRECTIONS[direction]
    duration = selector.STEP_DISTANCE / SPEED
    start_time = node.sim_time
    start_position = node.position
    deadline = time.monotonic() + MAX_REAL_SECONDS

    LOGGER.info("MOVING: %s", direction)

    while node.sim_time - start_time < duration:
        if time.monotonic() > deadline:
            raise TimeoutError("Movement exceeded the real-time limit.")

        # Stop if the robot enters the known obstacle's expanded safety zone.
        remaining = selector.distance_to_obstacle(
            node.position, (ux, uy), selector.obstacle_bounds()
        )

        if remaining <= 0:
            LOGGER.warning("Obstacle safety boundary reached. Stopping.")
            break

        node.send_velocity(SPEED * ux, SPEED * uy)
        rclpy.spin_once(node, timeout_sec=0.05)

    node.stop()
    rclpy.spin_once(node, timeout_sec=0.2)

    dx = node.position[0] - start_position[0]
    dy = node.position[1] - start_position[1]

    LOGGER.info("Actual displacement: %.2f cm", math.hypot(dx, dy) * 100)
    LOGGER.info("New position: X=%.3f, Y=%.3f", *node.position)


def main():
    """Perform one risk-aware movement and reassess the available directions."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

    node = None

    try:
        model = selector.load_model()
        rclpy.init()
        node = AutoNavigator()
        wait_for_state(node)

        if abs(node.heading) > math.radians(5):
            raise ValueError("Robot must face positive X for this experiment.")

        LOGGER.info("Starting position: %s", node.position)
        direction = select_direction(node, model)

        if direction is None:
            LOGGER.warning("No acceptable direction. Robot will remain stopped.")
            return

        LOGGER.info("SELECTED DIRECTION: %s", direction)
        move_one_step(node, direction)

        LOGGER.info("Reassessing directions after movement...")
        next_direction = select_direction(node, model)
        LOGGER.info("NEXT RECOMMENDATION: %s", next_direction or "STOP")

    except (OSError, ValueError, KeyError, TypeError, TimeoutError, RuntimeError):
        LOGGER.exception("Automatic navigation failed.")
        raise

    except KeyboardInterrupt:
        LOGGER.warning("Navigation interrupted.")

    finally:
        if node is not None:
            try:
                node.stop()
            except Exception:
                LOGGER.exception("Failed to publish stop commands.")
            finally:
                node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
