"""Inspect live LiDAR/depth-fused collision risk without moving TurboPi."""

import logging
import time

import rclpy
from sensor_risk_core import SensorNavigator, choose_direction, load_model

LOGGER = logging.getLogger("direction_selector")
GOAL = (2.10, 0.0)


def main():
    """Show current sensor-based risk and recommend a motion without moving."""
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
        LOGGER.info("LiDAR points=%d, depth points=%d", len(node.scan_points), len(node.depth_points))
        recommendation = choose_direction(node, model, GOAL)
        LOGGER.info("RECOMMENDATION: %s | no motion commanded", recommendation or "STOP")
    except (OSError, ValueError, KeyError, TypeError, TimeoutError, RuntimeError):
        LOGGER.exception("Sensor-based direction assessment failed")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
