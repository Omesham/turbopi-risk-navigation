"""Navigate a simulated TurboPi around a known obstacle toward a goal."""

import heapq
import logging
import math
import time

import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

import choose_safe_direction as risk_model

LOGGER = logging.getLogger("goal_navigation")

GOAL = (2.2, 0.0)
GRID_STEP = 0.2
SPEED = 0.2
GOAL_TOLERANCE = 0.12
MAX_STEPS = 35
MAX_REAL_SECONDS_PER_STEP = 30

# Use the actual obstacle and robot geometry from the existing project.
# The expanded boundaries include a 15 cm clearance and a 5 cm buffer.
BOUNDS = risk_model.obstacle_bounds()

# These movements keep the robot facing the same direction.
MOVEMENTS = {
    "forward": (1, 0),
    "backward": (-1, 0),
    "left": (0, 1),
    "right": (0, -1),
}


class Navigator(Node):
    """Read Gazebo state and command the robot's mecanum wheels."""

    def __init__(self):
        """Initialize subscriptions, velocity publisher, and state."""
        super().__init__("goal_navigator")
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
        """Read elapsed simulation time."""
        self.sim_time = msg.clock.sec + msg.clock.nanosec / 1e9

    def command(self, vx=0.0, vy=0.0):
        """Send a forward, sideways, or stop command."""
        msg = TwistStamped()
        msg.twist.linear.x = vx
        msg.twist.linear.y = vy
        self.publisher.publish(msg)

    def stop(self):
        """Publish several zero-velocity commands."""
        for _ in range(5):
            self.command()
            rclpy.spin_once(self, timeout_sec=0.05)


def wait_for_state(node):
    """Wait for initial odometry and simulation clock messages."""
    deadline = time.monotonic() + 15

    while node.position is None or node.heading is None or node.sim_time is None:
        if time.monotonic() > deadline:
            raise TimeoutError("Gazebo is not providing the required robot state.")
        rclpy.spin_once(node, timeout_sec=0.1)


def path_clear(start, end):
    """Check the entire movement segment against the expanded obstacle."""
    xmin, xmax, ymin, ymax = BOUNDS

    # Sample the segment every 1 cm or less.
    length = math.dist(start, end)
    samples = max(1, math.ceil(length / 0.01))

    for i in range(samples + 1):
        fraction = i / samples
        x = start[0] + (end[0] - start[0]) * fraction
        y = start[1] + (end[1] - start[1]) * fraction

        if xmin <= x <= xmax and ymin <= y <= ymax:
            return False

    return True


def plan_route(start):
    """Find a collision-free grid route using A* search."""
    goal_index = (
        round((GOAL[0] - start[0]) / GRID_STEP),
        round((GOAL[1] - start[1]) / GRID_STEP),
    )

    def position(index):
        """Convert a grid cell into Gazebo coordinates."""
        return (
            start[0] + index[0] * GRID_STEP,
            start[1] + index[1] * GRID_STEP,
        )

    def heuristic(index):
        """Estimate remaining grid steps to the goal."""
        return abs(index[0] - goal_index[0]) + abs(index[1] - goal_index[1])

    queue = [(heuristic((0, 0)), 0, (0, 0))]
    costs = {(0, 0): 0}
    previous = {}
    visited = set()

    while queue:
        _, cost, current = heapq.heappop(queue)

        if current in visited:
            continue

        visited.add(current)

        if math.dist(position(current), GOAL) <= GOAL_TOLERANCE:
            route = []

            while current != (0, 0):
                parent, direction = previous[current]
                route.append(direction)
                current = parent

            return list(reversed(route))

        for direction, (dx, dy) in MOVEMENTS.items():
            neighbor = (current[0] + dx, current[1] + dy)

            # Limit the search area to prevent unbounded exploration.
            if not -12 <= neighbor[0] <= 16 or not -12 <= neighbor[1] <= 12:
                continue

            if not path_clear(position(current), position(neighbor)):
                continue

            new_cost = cost + 1

            if new_cost < costs.get(neighbor, math.inf):
                costs[neighbor] = new_cost
                previous[neighbor] = (current, direction)
                heapq.heappush(
                    queue,
                    (new_cost + heuristic(neighbor), new_cost, neighbor)
                )

    return []


def move_step(node, direction):
    """Execute one grid step while checking the obstacle boundary."""
    dx, dy = MOVEMENTS[direction]
    start = node.position
    duration = GRID_STEP / SPEED
    start_time = node.sim_time
    deadline = time.monotonic() + MAX_REAL_SECONDS_PER_STEP

    LOGGER.info("Moving %s", direction)

    try:
        while node.sim_time - start_time < duration:
            if time.monotonic() > deadline:
                raise TimeoutError("Movement timed out.")

            # Check a short distance ahead before publishing each command.
            next_position = (
                node.position[0] + dx * 0.025,
                node.position[1] + dy * 0.025,
            )

            if not path_clear(node.position, next_position):
                raise RuntimeError("Obstacle clearance boundary reached.")

            node.command(SPEED * dx, SPEED * dy)
            rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        node.stop()

    LOGGER.info(
        "Moved %.1f cm | Position: (%.3f, %.3f)",
        math.dist(start, node.position) * 100,
        *node.position,
    )


def main():
    """Plan, execute, and repeatedly replan a route to the destination."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    node = None

    try:
        rclpy.init()
        node = Navigator()
        wait_for_state(node)

        if abs(node.heading) > math.radians(5):
            raise ValueError("Robot must face positive X.")

        LOGGER.info("Starting position: %s", node.position)
        LOGGER.info("Destination: %s", GOAL)

        for step in range(1, MAX_STEPS + 1):
            distance = math.dist(node.position, GOAL)

            if distance <= GOAL_TOLERANCE:
                LOGGER.info("GOAL REACHED! Distance to goal: %.2f cm", distance * 100)
                return

            # Replan from the latest odometry after every movement.
            route = plan_route(node.position)

            if not route:
                LOGGER.warning("No acceptable route found. Stopping.")
                return

            LOGGER.info("Step %d | Remaining distance: %.1f cm", step, distance * 100)
            LOGGER.info("Selected direction: %s", route[0])

            # The robot executes only the next planned movement.
            move_step(node, route[0])

        LOGGER.warning("Maximum movement steps reached. Stopping.")

    except (TimeoutError, RuntimeError, ValueError, OSError, TypeError):
        LOGGER.exception("Navigation failed.")
        raise

    except KeyboardInterrupt:
        LOGGER.warning("Navigation interrupted.")

    finally:
        if node is not None:
            try:
                node.stop()
            except Exception:
                LOGGER.exception("Failed to send final stop commands.")
            finally:
                node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
