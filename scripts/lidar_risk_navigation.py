"""Navigate toward a goal using live LiDAR and directional uncertainty."""

import heapq
import logging
import math
import time

import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from choose_safe_direction import load_model, calculate_risk

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
LOGGER = logging.getLogger("lidar_navigation")

GOAL = (2.2, 0.0)
STEP = 0.2
SPEED = 0.2
GOAL_TOLERANCE = 0.12
OBSTACLE_BUFFER = 0.35
MAX_RISK = 0.05
MAX_STEPS = 45
REFERENCE_CM = 17.5

# Each movement is expressed relative to the robot's front.
DIRECTIONS = {
    "forward": (1.0, 0.0, "forward"),
    "left": (0.0, 1.0, "sideways_left"),
    "right": (0.0, -1.0, "sideways_left"),
    "diagonal_left": (0.70710678, 0.70710678, "diagonal_forward_left"),
    "diagonal_right": (0.70710678, -0.70710678, "diagonal_forward_left"),
}


class LidarNavigator(Node):
    """Receive simulated sensor data and command mecanum-wheel movement."""

    def __init__(self):
        """Initialize subscriptions, publisher, and navigation state."""
        super().__init__("lidar_risk_navigator")
        self.position = None
        self.heading = None
        self.sim_time = None
        self.scan = None
        self.scan_received = None
        self.obstacle_memory = {}

        self.publisher = self.create_publisher(TwistStamped, "/cmd_vel", 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Clock, "/clock", self.on_clock, qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)

    def on_odom(self, msg):
        """Store the robot's current position and orientation."""
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.position = (p.x, p.y)
        self.heading = math.atan2(
            2 * (q.w * q.z + q.x * q.y),
            1 - 2 * (q.y * q.y + q.z * q.z)
        )

    def on_clock(self, msg):
        """Store Gazebo simulation time in seconds."""
        self.sim_time = msg.clock.sec + msg.clock.nanosec / 1e9

    def on_scan(self, msg):
        """Store the latest LiDAR scan and its reception time."""
        self.scan = msg
        self.scan_received = time.monotonic()

    def command(self, vx=0.0, vy=0.0):
        """Publish a robot-relative velocity command."""
        msg = TwistStamped()
        msg.twist.linear.x = vx
        msg.twist.linear.y = vy
        self.publisher.publish(msg)

    def stop(self):
        """Send repeated zero-velocity commands."""
        for _ in range(5):
            self.command()
            rclpy.spin_once(self, timeout_sec=0.05)

    def obstacles(self):
        """Convert LiDAR measurements into obstacle points in world coordinates."""
        if self.scan is None or self.scan_received is None:
            raise RuntimeError("LiDAR data unavailable.")

        if time.monotonic() - self.scan_received > 5:
            raise TimeoutError("LiDAR readings are stale.")

        x, y = self.position
        points = []

        for i, distance in enumerate(self.scan.ranges):
            if not math.isfinite(distance):
                continue

            if not self.scan.range_min <= distance <= self.scan.range_max:
                continue

            angle = self.heading + self.scan.angle_min + i * self.scan.angle_increment

            # Transform each laser measurement into a world position.
            points.append((
                x + distance * math.cos(angle),
                y + distance * math.sin(angle)
            ))

        # Remember detected obstacle locations across successive scans.
        for px, py in points:
            cell = (round(px / 0.05), round(py / 0.05))
            self.obstacle_memory[cell] = (px, py)

        LOGGER.info("Remembered obstacle cells: %d", len(self.obstacle_memory))
        return list(self.obstacle_memory.values())


def first_obstacle_distance(start, direction, points):
    """Find where a movement ray first enters an obstacle's safety buffer."""
    sx, sy = start
    dx, dy = direction
    nearest = math.inf

    for px, py in points:
        rx, ry = px - sx, py - sy
        along = rx * dx + ry * dy
        perpendicular_sq = rx * rx + ry * ry - along * along

        if perpendicular_sq > OBSTACLE_BUFFER ** 2:
            continue

        entry = along - math.sqrt(max(0.0, OBSTACLE_BUFFER ** 2 - perpendicular_sq))

        if along + OBSTACLE_BUFFER >= 0:
            nearest = min(nearest, max(0.0, entry))

    return nearest


def evaluate_movement(start, name, model, points):
    """Check geometric clearance and estimate directional collision risk."""
    dx, dy, model_name = DIRECTIONS[name]
    distance = first_obstacle_distance(start, (dx, dy), points)

    scale = STEP * 100 / REFERENCE_CM
    mean = float(model[model_name]["mean_cm"]) * scale
    std = float(model[model_name]["std_cm"]) * scale

    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
        raise ValueError(f"Invalid uncertainty statistics for {model_name}.")

    # Unmeasured rightward directions use an inflated leftward uncertainty proxy.
    if name in ("right", "diagonal_right"):
        std *= 2

    risk = calculate_risk(mean, std, distance * 100)
    safe = distance > STEP and risk <= MAX_RISK

    return safe, risk, std


def plan_route(start, heading, model, points):
    """Find a route with A* using LiDAR geometry and directional risk costs."""
    def heuristic(position):
        """Estimate remaining travel steps to the goal."""
        return math.dist(position, GOAL) / STEP

    def position_of(index):
        """Convert a grid index to world coordinates."""
        return (start[0] + index[0] * STEP, start[1] + index[1] * STEP)

    queue = [(heuristic(start), 0.0, (0, 0))]
    costs = {(0, 0): 0.0}
    parents = {}
    visited = set()

    while queue:
        _, cost, current = heapq.heappop(queue)

        if current in visited:
            continue

        visited.add(current)
        current_pos = position_of(current)

        if math.dist(current_pos, GOAL) <= GOAL_TOLERANCE:
            route = []

            while current != (0, 0):
                previous, name = parents[current]
                route.append(name)
                current = previous

            return list(reversed(route))

        # Use grid-aligned movements so planned and executed distances agree.
        for name in ("forward", "left", "right"):
            dx, dy, _ = DIRECTIONS[name]
            # Convert robot-relative directions into world coordinates.
            wx = dx * math.cos(heading) - dy * math.sin(heading)
            wy = dx * math.sin(heading) + dy * math.cos(heading)

            offset = (round(wx), round(wy))
            if offset == (0, 0):
                continue

            neighbor = (current[0] + offset[0], current[1] + offset[1])

            # Keep the search inside a bounded experimental region.
            candidate = position_of(neighbor)
            if not -0.6 <= candidate[0] <= 3.5 or not -1.8 <= candidate[1] <= 1.8:
                continue

            # Evaluate the proposed movement against the current laser map.
            unit = math.hypot(*offset)
            movement = (offset[0] / unit, offset[1] / unit)
            distance = first_obstacle_distance(current_pos, movement, points)

            if distance <= STEP * unit:
                continue

            safe, risk, std = evaluate_movement(current_pos, name, model, points)

            if not safe:
                continue

            # Combine travel distance, estimated risk, and movement variability.
            new_cost = cost + unit + 20 * risk + 0.05 * std

            if new_cost < costs.get(neighbor, math.inf):
                costs[neighbor] = new_cost
                parents[neighbor] = (current, name)
                heapq.heappush(
                    queue,
                    (new_cost + heuristic(candidate), new_cost, neighbor)
                )

    return []


def execute_step(node, name):
    """Move one short step while monitoring live obstacle clearance."""
    dx, dy, _ = DIRECTIONS[name]
    start_time = node.sim_time
    start_position = node.position
    deadline = time.monotonic() + 30

    try:
        while node.sim_time - start_time < STEP / SPEED:
            if time.monotonic() > deadline:
                raise TimeoutError("Movement exceeded its timeout.")

            points = node.obstacles()
            distance = first_obstacle_distance(node.position, (dx, dy), points)

            # Stop when the next few centimeters would enter the safety buffer.
            if distance <= 0.10:
                # Stop this movement and let the planner choose another route.
                LOGGER.warning("Obstacle nearby. Stopping to replan.")
                break

            node.command(SPEED * dx, SPEED * dy)
            rclpy.spin_once(node, timeout_sec=0.05)

    finally:
        node.stop()

    LOGGER.info(
        "Moved %.1f cm | Position: (%.3f, %.3f)",
        math.dist(start_position, node.position) * 100,
        *node.position
    )


def main():
    """Navigate using repeated LiDAR observations and risk-aware replanning."""
    node = None

    try:
        model = load_model()
        rclpy.init()
        node = LidarNavigator()

        deadline = time.monotonic() + 15
        while node.position is None or node.sim_time is None or node.scan is None:
            if time.monotonic() > deadline:
                raise TimeoutError("Waiting for odometry, LiDAR, or Gazebo clock.")
            rclpy.spin_once(node, timeout_sec=0.1)

        LOGGER.info("Starting position: %s", node.position)
        LOGGER.info("Goal: %s", GOAL)
        LOGGER.warning("Rightward uncertainty uses an unvalidated proxy.")

        for step in range(1, MAX_STEPS + 1):
            remaining = math.dist(node.position, GOAL)

            if remaining <= GOAL_TOLERANCE:
                LOGGER.info("GOAL REACHED | Remaining distance: %.2f cm", remaining * 100)
                return

            points = node.obstacles()

            if not points:
                LOGGER.warning("No finite LiDAR detections; stopping for inspection.")
                return

            route = plan_route(node.position, node.heading, model, points)

            if not route:
                LOGGER.warning("No acceptable route found. Robot remains stopped.")
                return

            direction = route[0]
            safe, risk, std = evaluate_movement(node.position, direction, model, points)

            if not safe:
                LOGGER.warning("Selected movement failed the safety check.")
                return

            LOGGER.info(
                "Step %d | %s | Estimated risk %.3f%% | SD %.2f cm",
                step, direction, risk * 100, std
            )

            execute_step(node, direction)

        LOGGER.warning("Maximum navigation steps reached without reaching goal.")

    except KeyboardInterrupt:
        LOGGER.warning("Navigation interrupted.")

    except (OSError, ValueError, KeyError, TypeError, RuntimeError, TimeoutError):
        LOGGER.exception("LiDAR risk-navigation experiment failed.")
        raise

    finally:
        if node is not None:
            try:
                node.stop()
            except Exception:
                LOGGER.exception("Could not send final stop commands.")
            finally:
                node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
