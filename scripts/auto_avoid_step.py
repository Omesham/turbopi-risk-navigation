"""Continuous sensor-based TurboPi navigation with committed obstacle bypass.

LiDAR/depth observations and the calibrated mecanum X/Y covariance determine
whether each proposed 0.8-second motion is safe. A persistent bypass phase
prevents the robot from alternating sideways directions in front of a wall.
"""

import logging
import math
import threading
import time

import rclpy
from rclpy.executors import SingleThreadedExecutor

from avoidance_policy import AvoidancePolicy
from sensor_risk_core import (MAX_RISK, MAX_STEP_WALL_SECONDS, STEP_DURATION,
                              SensorNavigator, load_model, motion_assessment)

LOGGER = logging.getLogger("auto_navigation")
GOAL = (2.10, 0.0)  # Destination, not an obstacle location.
GOAL_TOLERANCE = 0.17
MAX_STEPS = 40
MIN_MOVEMENT = 0.015
CONTROL_SLEEP_SECONDS = 0.04
SENSOR_WAIT_SECONDS = 25.0


def stop_robot(node):
    """Send zero-velocity commands without competing with the ROS executor."""
    for _ in range(5):
        node.send_velocity()
        time.sleep(0.04)


def wait_for_sensors(node):
    """Wait for fresh odometry, clock, LiDAR, and depth-camera information."""
    deadline = time.monotonic() + SENSOR_WAIT_SECONDS
    while time.monotonic() < deadline:
        try:
            node.check_state()
            return
        except TimeoutError:
            time.sleep(0.05)
    node.check_state()


def choose_next(node, model, policy, goal):
    """Choose a motion using fresh fused sensors and persistent bypass state."""
    node.check_state()
    snapshot = node.obstacles()
    scores = {}
    def assess(name):
        """Cache the current fused-sensor result for a candidate movement."""
        if name not in scores:
            scores[name] = motion_assessment(snapshot, name, model, STEP_DURATION)
        return scores[name]

    direction = policy.choose(node.position, goal, node.heading, assess)
    if direction is None:
        forward_risk, forward_observed = assess("forward")
        LOGGER.warning("PLANNER STOP: phase=%s | forward risk=%.1f%% | observed=%s | lidar_hits=%d | depth_points=%d | surfaces=%d",
                       policy.phase, forward_risk * 100, forward_observed,
                       len(node.scan_points), len(node.depth_points), len(snapshot.surfaces))
    if direction is not None:
        risk, observed = assess(direction)
        LOGGER.info("PLANNER: %s | phase=%s | direction=%s | risk=%.1f%% | observed=%s",
                    policy.side or "none", policy.phase, direction, risk * 100, observed)
    node.check_state()
    return direction


def move_one_step(node, direction, model):
    """Move one calibrated step, continuously checking sensor risk and freshness."""
    node.check_state()
    started_at = node.sim_time
    initial_position = node.position
    deadline = time.monotonic() + MAX_STEP_WALL_SECONDS
    interrupted = False
    try:
        while True:
            node.check_state()
            if time.monotonic() >= deadline:
                raise TimeoutError("Movement exceeded its wall-time limit")
            elapsed = node.sim_time - started_at
            if elapsed < -0.001:
                raise RuntimeError("Gazebo simulation time moved backwards")
            if elapsed >= STEP_DURATION:
                break
            remaining = max(0.001, STEP_DURATION - elapsed)
            risk, observed = motion_assessment(node.obstacles(), direction, model, remaining)
            if not observed or risk > MAX_RISK:
                interrupted = True
                LOGGER.warning("BRAKING %s | risk %.1f%% | observed=%s", direction, risk * 100, observed)
                break
            node.send_velocity(direction)
            time.sleep(CONTROL_SLEEP_SECONDS)
    finally:
        stop_robot(node)

    node.check_state()
    distance = math.dist(initial_position, node.position)
    LOGGER.info("Moved %.1f cm | position X=%.3f Y=%.3f", distance * 100, *node.position)
    return distance, interrupted


def main():
    """Navigate using live sensors; stop on stale data or no safe movement."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    node = None
    executor = None
    thread = None
    try:
        model = load_model()
        policy = AvoidancePolicy()
        rclpy.init()
        node = SensorNavigator()
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        thread = threading.Thread(target=executor.spin, name="turbopi-ros-callbacks", daemon=True)
        thread.start()

        LOGGER.info("Waiting for live LiDAR, depth camera, odometry and clock...")
        wait_for_sensors(node)
        LOGGER.info("START %s | GOAL %s", node.position, GOAL)

        for step in range(1, MAX_STEPS + 1):
            node.check_state()
            if math.dist(node.position, GOAL) <= GOAL_TOLERANCE:
                LOGGER.info("GOAL REACHED within %.2f m at %s", GOAL_TOLERANCE, node.position)
                return

            direction = choose_next(node, model, policy, GOAL)
            if direction is None:
                LOGGER.warning("No safe, observed navigation action. Stopping in phase %s.", policy.phase)
                return

            # Protect against observations changing during direction selection.
            node.check_state()
            risk, observed = motion_assessment(node.obstacles(), direction, model, STEP_DURATION)
            node.check_state()
            if not observed or risk > MAX_RISK:
                LOGGER.warning("Selected movement is no longer safe; reassessing")
                continue

            LOGGER.info("STEP %d/%d | %s | phase=%s", step, MAX_STEPS, direction, policy.phase)
            distance, interrupted = move_one_step(node, direction, model)
            if distance < MIN_MOVEMENT:
                LOGGER.warning("Movement below %.1f cm; stopping", MIN_MOVEMENT * 100)
                return
            if not interrupted:
                policy.record_movement(direction)
            else:
                # Keep the committed side but replan from live sensor feedback.
                LOGGER.info("Motion interrupted by safety check; replanning")

        LOGGER.warning("Reached %d-step limit before goal; stopped", MAX_STEPS)
    except KeyboardInterrupt:
        LOGGER.warning("Interrupted; stopping robot")
    except (OSError, ValueError, KeyError, TypeError, TimeoutError, RuntimeError):
        LOGGER.exception("Navigation stopped by error or safety guard")
    finally:
        if node is not None:
            try:
                stop_robot(node)
            except Exception:
                LOGGER.exception("Failed to send final stop command")
        if executor is not None:
            executor.shutdown(timeout_sec=3.0)
        if thread is not None:
            thread.join(timeout=3.0)
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
