"""Run repeatable TurboPi motion experiments and save measurements to CSV."""

import argparse
import csv
import logging
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger("motion_trials")

ROOT_HALF = 1 / math.sqrt(2)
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

HEADERS = [
    "timestamp", "motion", "trial", "duration_s",
    "actual_outbound_duration_s", "actual_return_duration_s",
    "command_vx", "command_vy", "command_wz",
    "start_x", "start_y", "start_heading_rad",
    "end_x", "end_y", "end_heading_rad",
    "expected_dx_m", "expected_dy_m", "expected_rotation_deg",
    "actual_dx_m", "actual_dy_m", "actual_rotation_deg",
    "x_error_cm", "y_error_cm", "rotation_error_deg",
    "displacement_cm", "return_error_cm",
]


def wrap_angle(angle):
    """Normalize an angle to the interval from -pi to pi."""
    return math.atan2(math.sin(angle), math.cos(angle))


def predict_motion(vx, vy, wz, duration):
    """Predict body-relative displacement for a constant mecanum velocity."""
    theta = wz * duration
    if abs(wz) < 1e-9:
        return vx * duration, vy * duration, theta

    dx = (vx * math.sin(theta) + vy * (math.cos(theta) - 1)) / wz
    dy = (vx * (1 - math.cos(theta)) + vy * math.sin(theta)) / wz
    return dx, dy, theta


class MotionTrialNode(Node):
    """Collect odometry and LiDAR while commanding simulated mecanum motion."""

    def __init__(self):
        """Initialize ROS communication and experiment state."""
        super().__init__("turbopi_motion_trials")
        self.pose = None
        self.sim_time = None
        self.scan = None
        self.publisher = self.create_publisher(TwistStamped, "/cmd_vel", 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Clock, "/clock", self.on_clock, qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)

    def on_odom(self, msg):
        """Store the robot's latest position and heading."""
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (p.x, p.y, yaw)

    def on_clock(self, msg):
        """Track elapsed simulation time."""
        self.sim_time = msg.clock.sec + msg.clock.nanosec / 1e9

    def on_scan(self, msg):
        """Store the latest obstacle measurements."""
        self.scan = msg

    def command(self, vx=0.0, vy=0.0, wz=0.0):
        """Publish forward, sideways, and rotational velocities."""
        msg = TwistStamped()
        msg.twist.linear.x = vx
        msg.twist.linear.y = vy
        msg.twist.angular.z = wz
        self.publisher.publish(msg)

    def wait_for_data(self):
        """Wait for ROS subscriptions and the Gazebo simulation clock."""
        deadline = time.monotonic() + 15
        while self.pose is None or self.sim_time is None or self.scan is None:
            if time.monotonic() >= deadline:
                raise TimeoutError("Waiting for odometry, clock, or LiDAR.")
            rclpy.spin_once(self, timeout_sec=0.05)

    def check_clearance(self, vx, vy):
        """Check the direction of travel against the current LiDAR scan."""
        if abs(vx) + abs(vy) < 1e-9:
            return

        if self.scan is None:
            raise RuntimeError("LiDAR scan unavailable.")

        direction = math.atan2(vy, vx)

        for index, distance in enumerate(self.scan.ranges):
            if not math.isfinite(distance):
                continue

            angle = self.scan.angle_min + index * self.scan.angle_increment
            difference = wrap_angle(angle - direction)

            # Reserve clearance around the intended translation direction.
            if abs(difference) <= math.radians(30) and distance < 0.45:
                raise RuntimeError(f"Obstacle detected {distance:.2f} m away.")

    def move(self, vx, vy, wz, duration):
        """Apply a velocity for the requested simulation duration."""
        start = self.sim_time
        deadline = time.monotonic() + 30

        try:
            while self.sim_time - start < duration:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Gazebo movement timed out.")

                self.check_clearance(vx, vy)
                self.command(vx, vy, wz)
                rclpy.spin_once(self, timeout_sec=0.02)
        finally:
            self.command(0.0, 0.0, 0.0)

        # Return the elapsed simulation time for this movement.
        return self.sim_time - start

    def settle(self, duration=0.2):
        """Allow odometry to stabilize while commanding zero velocity."""
        start = self.sim_time
        deadline = time.monotonic() + 15

        while self.sim_time - start < duration:
            if time.monotonic() >= deadline:
                raise TimeoutError("Gazebo settling timed out.")
            self.command()
            rclpy.spin_once(self, timeout_sec=0.02)


def run_trial(node, name, trial, duration):
    """Execute one motion, record its error, and reverse the command."""
    ux, uy, ur = MOTIONS[name]
    vx, vy, wz = 0.10 * ux, 0.10 * uy, 0.35 * ur

    node.settle()
    start = node.pose
    outbound_duration = node.move(vx, vy, wz, duration)
    node.settle()
    end = node.pose

    # Convert world-coordinate displacement into the starting robot orientation.
    world_dx, world_dy = end[0] - start[0], end[1] - start[1]
    actual_dx = math.cos(start[2]) * world_dx + math.sin(start[2]) * world_dy
    actual_dy = -math.sin(start[2]) * world_dx + math.cos(start[2]) * world_dy
    actual_rotation = math.degrees(wrap_angle(end[2] - start[2]))

    expected_dx, expected_dy, expected_angle = predict_motion(vx, vy, wz, duration)
    expected_rotation = math.degrees(expected_angle)

    LOGGER.info(
        "Trial %d | %s | displacement %.2f cm | rotation %.2f deg",
        trial, name, math.hypot(world_dx, world_dy) * 100, actual_rotation
    )

    # Return toward the start using the opposite velocity command.
    return_duration = node.move(-vx, -vy, -wz, duration)
    node.settle()
    return_error = math.dist(start[:2], node.pose[:2]) * 100

    if return_error > 5 or abs(math.degrees(wrap_angle(node.pose[2] - start[2]))) > 8:
        raise RuntimeError(f"Return-to-start error exceeded limit: {return_error:.2f} cm.")

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "motion": name,
        "trial": trial,
        "duration_s": duration,
        "actual_outbound_duration_s": outbound_duration,
        "actual_return_duration_s": return_duration,
        "command_vx": vx, "command_vy": vy, "command_wz": wz,
        "start_x": start[0], "start_y": start[1], "start_heading_rad": start[2],
        "end_x": end[0], "end_y": end[1], "end_heading_rad": end[2],
        "expected_dx_m": expected_dx, "expected_dy_m": expected_dy,
        "expected_rotation_deg": expected_rotation,
        "actual_dx_m": actual_dx, "actual_dy_m": actual_dy,
        "actual_rotation_deg": actual_rotation,
        "x_error_cm": (actual_dx - expected_dx) * 100,
        "y_error_cm": (actual_dy - expected_dy) * 100,
        "rotation_error_deg": actual_rotation - expected_rotation,
        "displacement_cm": math.hypot(world_dx, world_dy) * 100,
        "return_error_cm": return_error,
    }


def main():
    """Collect repeatable motion trials in an append-only CSV dataset."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--motion", choices=MOTIONS, required=True)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--duration", type=float, default=0.8)
    args = parser.parse_args()

    if not 1 <= args.trials <= 100:
        parser.error("Trials must be between 1 and 100.")
    if not 0 < args.duration <= 2:
        parser.error("Duration must be greater than zero and at most 2 seconds.")

    output = Path(__file__).resolve().parents[1] / "data" / "mecanum_motion_trials_timed.csv"
    node = None

    try:
        rclpy.init()
        node = MotionTrialNode()
        node.wait_for_data()
        output.parent.mkdir(parents=True, exist_ok=True)

        LOGGER.info("Starting %d trials for %s", args.trials, args.motion)

        for trial in range(1, args.trials + 1):
            record = run_trial(node, args.motion, trial, args.duration)
            new_file = not output.exists() or output.stat().st_size == 0

            # Append each successful trial immediately to preserve results.
            with output.open("a", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=HEADERS)
                if new_file:
                    writer.writeheader()
                writer.writerow(record)

            LOGGER.info("Saved trial %d/%d | Return error %.2f cm", trial, args.trials, record["return_error_cm"])

        LOGGER.info("Experiment completed. CSV: %s", output)

    except (KeyboardInterrupt, OSError, RuntimeError, TimeoutError, ValueError):
        LOGGER.exception("Motion experiment stopped.")
        raise
    finally:
        if node is not None:
            try:
                node.command()
                node.settle(0.1)
            except Exception:
                LOGGER.exception("Final stop command failed.")
            finally:
                node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
