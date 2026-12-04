"""Offline regression tests: no ROS installation or simulator required."""

import math
import unittest

from obstacle_geometry import (LidarView, LocalMap, Surface, build_lidar_surfaces,
                               path_is_observed, sampled_collision_risk,
                               segment_segment_distance)


MODEL = {"mean_error": {"x_error_cm": 0, "y_error_cm": 0},
         "covariance": [[0.0, 0.0], [0.0, 0.0]]}


def scan(ranges, origin=(-0.055, 0.0)):
    """Create a complete 360-degree 1-degree resolution synthetic scan."""
    return LidarView(origin, 0.0, -math.pi, math.pi / 180, 0.3, 12.0, tuple(ranges))


class GeometryTests(unittest.TestCase):
    def test_segment_crosses_trajectory_even_when_endpoints_are_far(self):
        self.assertEqual(segment_segment_distance((0, 0), (0.16, 0), (0.10, -1), (0.10, 1)), 0)
        wall = LocalMap((Surface((0.30, -0.70), (0.30, 0.70)),))
        risk = sampled_collision_risk(wall, (1, 0), MODEL, 0.8)
        self.assertEqual(risk, 1.0)

    def test_far_obstacle_is_safe_near_is_rejected(self):
        self.assertEqual(sampled_collision_risk([(0.5, 0)], (1, 0), MODEL, 0.8), 0)
        self.assertEqual(sampled_collision_risk([(0.3, 0)], (1, 0), MODEL, 0.8), 1)

    def test_neighboring_lidar_returns_form_a_wall(self):
        readings = [math.inf] * 360
        readings[179:183] = [0.6] * 4
        surfaces, points = build_lidar_surfaces(scan(readings))
        self.assertEqual(len(points), 4)
        self.assertTrue(any(s.start != s.end for s in surfaces))

    def test_missing_ray_never_bridges_a_wall(self):
        readings = [math.inf] * 360
        readings[180] = 0.6
        readings[181] = math.nan
        readings[182] = 0.6
        surfaces, _ = build_lidar_surfaces(scan(readings))
        self.assertTrue(all(s.start == s.end for s in surfaces))

    def test_missing_forward_ray_rejects_swept_path(self):
        readings = [math.inf] * 360
        readings[180] = math.nan
        self.assertFalse(path_is_observed(scan(readings), (1, 0), 0.16, 0.254))

    def test_clear_all_direction_scan_allows_forward_step(self):
        self.assertTrue(path_is_observed(scan([math.inf] * 360), (1, 0), 0.16, 0.254))

    def test_wall_occludes_forward_step(self):
        readings = [math.inf] * 360
        for i in range(176, 185):
            readings[i] = 0.35
        self.assertFalse(path_is_observed(scan(readings), (1, 0), 0.16, 0.254))

    def test_no_lidar_cannot_certify_coverage(self):
        self.assertFalse(path_is_observed(None, (1, 0), 0.16, 0.254))


if __name__ == "__main__":
    unittest.main()
