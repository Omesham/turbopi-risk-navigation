"""Report live obstacle surfaces, sensor coverage, and risk without moving."""

import logging
import math
import time

import rclpy
from sensor_risk_core import DIRECTIONS, MAX_RISK, STEP_DURATION, SensorNavigator, choose_direction, load_model, motion_assessment

LOGGER = logging.getLogger("live_obstacle_risk")
GOAL = (2.10, 0.0)


def main():
    """Inspect an up-to-date fused snapshot and report safe movement options."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    model = load_model()
    rclpy.init()
    node = SensorNavigator()
    try:
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            try:
                node.check_state()
                break
            except TimeoutError:
                continue
        node.check_state()
        occupied = node.obstacles()
        unknown = sum(not (math.isinf(v) and v > 0 or math.isfinite(v) and occupied.lidar.range_min <= v <= occupied.lidar.range_max) for v in occupied.lidar.ranges)
        LOGGER.info("LiDAR hits=%d | unknown rays=%d | depth points=%d | fused surfaces=%d", len(node.scan_points), unknown, len(node.depth_points), len(occupied.surfaces))
        if occupied.surfaces:
            closest = min(math.hypot(*p) for p in node.scan_points + node.depth_points)
            LOGGER.info("Nearest measured obstacle point: %.2f m from base", closest)
        recommendation = choose_direction(node, model, GOAL)
        LOGGER.info("RECOMMENDATION: %s | limit %.0f%% | robot not commanded", recommendation or "STOP", MAX_RISK * 100)
    except (OSError, ValueError, KeyError, TypeError, TimeoutError, RuntimeError):
        LOGGER.exception("Live risk report failed")
        raise
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
