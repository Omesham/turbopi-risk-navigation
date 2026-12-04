"""Regression tests for committed-side obstacle avoidance decisions."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avoidance_policy import AvoidancePolicy, MAX_RISK


class TestAvoidancePolicy(unittest.TestCase):
    """Exercise navigation decisions without ROS 2 or a running simulator."""

    @staticmethod
    def assess(blocked=()):
        """Return a synthetic risk sensor that blocks named motions."""
        return lambda direction: (1.0, True) if direction in blocked else (0.0, True)

    def test_commits_to_one_flank_instead_of_oscillating(self):
        policy = AvoidancePolicy()
        assess = self.assess(("forward",))
        no_long_corridor = lambda direction, distance: False
        self.assertEqual(policy.choose((0.97, 0), (2.1, 0), 0, assess, no_long_corridor), "left")
        for i in range(5):
            policy.record_movement("left")
            self.assertEqual(policy.choose((0.97, (i + 1) * 0.08), (2.1, 0), 0, assess, no_long_corridor), "left")
        self.assertEqual(policy.phase, "SIDESTEP")
        self.assertEqual(policy.side, "left")

    def test_moves_forward_then_returns_only_after_passing(self):
        policy = AvoidancePolicy()
        blocked_forward = self.assess(("forward",))
        no_corridor = lambda direction, distance: False
        self.assertEqual(policy.choose((0.97, 0), (2.1, 0), 0, blocked_forward, no_corridor), "left")
        policy.record_movement("left")
        policy.record_movement("left")
        assess = self.assess()
        corridor = lambda direction, distance: True
        self.assertEqual(policy.choose((0.97, 0.6), (2.1, 0), 0, assess, corridor), "forward")
        self.assertEqual(policy.phase, "PASS")
        for count in range(3):
            policy.record_movement("forward")
            if count < 2:
                self.assertEqual(policy.choose((1.13 + count * 0.16, 0.6), (2.1, 0), 0, assess, corridor), "forward")
        self.assertEqual(policy.choose((1.61, 0.6), (2.1, 0), 0, assess, corridor), "forward_right")
        self.assertEqual(policy.phase, "RETURN")

    def test_return_stays_forward_when_goal_lane_unobserved(self):
        policy = AvoidancePolicy(phase="RETURN", side="left")
        assess = self.assess()
        blocked_return = lambda direction, distance: direction == "forward"
        self.assertEqual(policy.choose((1.8, 0.6), (2.1, 0), 0, assess, blocked_return), "forward")
        self.assertEqual(policy.phase, "RETURN")

    def test_lateral_direction_is_not_reversed_after_front_closes(self):
        policy = AvoidancePolicy(phase="PASS", side="left", pass_steps=1)
        assess = self.assess(("forward",))
        no_corridor = lambda direction, distance: False
        self.assertEqual(policy.choose((1.2, 0.6), (2.1, 0), 0, assess, no_corridor), "left")
        self.assertEqual(policy.phase, "SIDESTEP")
        self.assertEqual(policy.side, "left")

    def test_stops_if_committed_side_becomes_unsafe(self):
        policy = AvoidancePolicy(phase="SIDESTEP", side="left", side_steps=1)
        self.assertIsNone(policy.choose((1.0, 0.2), (2.1, 0), 0, self.assess(("left", "forward")), lambda a, b: False))

    def test_stops_after_side_step_budget(self):
        policy = AvoidancePolicy(phase="SIDESTEP", side="left", side_steps=16)
        self.assertIsNone(policy.choose((1.0, 1.2), (2.1, 0), 0, self.assess(("forward",)), lambda a, b: False))

    def test_five_percent_risk_threshold_preserved(self):
        policy = AvoidancePolicy()
        risk = lambda direction: (MAX_RISK + 0.01, True) if direction == "forward" else (0.0, True)
        self.assertEqual(policy.choose((0.97, 0), (2.1, 0), 0, risk, lambda a, b: False), "left")
        self.assertEqual(policy.phase, "SIDESTEP")

    def test_no_safe_side_stops(self):
        policy = AvoidancePolicy()
        self.assertIsNone(policy.choose((0.97, 0), (2.1, 0), 0, self.assess(("forward", "left", "right")), lambda a, b: False))


if __name__ == "__main__":
    unittest.main()
