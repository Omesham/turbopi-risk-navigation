"""Exercise the entire bypass policy with synthetic LiDAR wall observations."""

import math
import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from avoidance_policy import AvoidancePolicy
from obstacle_geometry import (LidarView, LocalMap, build_lidar_surfaces, path_is_observed,
                               sampled_collision_risk, segment_segment_distance)


class WallBypassRouteTest(unittest.TestCase):
    """Verify that an observed rectangular wall triggers a continuous detour."""

    def test_bypass_reaches_goal_without_oscillating(self):
        # This wall exists only in the test fixture, never in the controller.
        bounds = (1.35, 1.65, -0.30, 0.30)
        radius = math.hypot(0.187 / 2, 0.162 / 2) + 0.13
        headings = {
            "forward": (1, 0), "forward_left": (2**-0.5, 2**-0.5),
            "forward_right": (2**-0.5, -2**-0.5), "left": (0, 1), "right": (0, -1),
        }
        motion_model = {"mean_error": {"x_error_cm": 0, "y_error_cm": 0},
                        "covariance": [[0.0006, 0], [0, 0.0006]]}

        def wall_range(origin, direction):
            """Return the first LiDAR ray hit against the test rectangle."""
            entry, exit_distance = -math.inf, math.inf
            for position, velocity, lower, upper in (
                (origin[0], direction[0], bounds[0], bounds[1]),
                (origin[1], direction[1], bounds[2], bounds[3]),
            ):
                if abs(velocity) < 1e-12:
                    if not lower <= position <= upper:
                        return math.inf
                    continue
                t1, t2 = (lower - position) / velocity, (upper - position) / velocity
                entry, exit_distance = max(entry, min(t1, t2)), min(exit_distance, max(t1, t2))
            return max(0.0, entry) if entry <= exit_distance and exit_distance >= 0 else math.inf

        def observe(x, y):
            sensor_origin = (x - 0.055, y)
            readings = tuple(wall_range(sensor_origin, (math.cos(-math.pi + i * math.pi / 180),
                                                         math.sin(-math.pi + i * math.pi / 180))) for i in range(360))
            view = LidarView((-0.055, 0), 0, -math.pi, math.pi / 180, 0.3, 12, readings)
            surfaces, _ = build_lidar_surfaces(view, 2.5)
            return LocalMap(surfaces, view)

        def corridor(local_map, name, distance):
            vec = headings[name]
            if not path_is_observed(local_map.lidar, vec, distance, radius, 2.5):
                return False
            end = (vec[0] * distance, vec[1] * distance)
            return all(segment_segment_distance((0, 0), end, s.start, s.end) > radius + s.padding + 0.025
                       for s in local_map.surfaces)

        policy = AvoidancePolicy()
        x, y = 0.0, 0.0
        sides = []
        for _ in range(40):
            local_map = observe(x, y)

            def assess(name):
                risk = sampled_collision_risk(local_map, headings[name], motion_model, 0.8, 0.2, 0.8, radius)
                covered = path_is_observed(local_map.lidar, headings[name], 0.16, radius, 2.5)
                return risk, covered

            chosen = policy.choose((x, y), (2.1, 0), 0, assess,
                                   lambda name, length: corridor(local_map, name, length))
            self.assertIsNotNone(chosen, f"Planner stopped at {(x, y)} in phase {policy.phase}")
            if chosen in ("left", "right") and policy.phase == "SIDESTEP":
                sides.append(chosen)
            dx, dy = headings[chosen]
            # Sideways steps are intentionally shorter, as seen in Gazebo logs.
            step = 0.08 if chosen in ("left", "right") else 0.16
            x, y = x + dx * step, y + dy * step
            policy.record_movement(chosen)
            if math.dist((x, y), (2.1, 0)) <= 0.17:
                break
        self.assertTrue(sides, "No lateral detour was attempted")
        self.assertEqual(set(sides), {"left"}, "The robot switched sides mid-bypass")
        self.assertLessEqual(math.dist((x, y), (2.1, 0)), 0.17)


if __name__ == "__main__":
    unittest.main()
