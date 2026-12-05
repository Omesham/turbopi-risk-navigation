"""Persistent local obstacle-bypass decisions for calibrated mecanum movements.

Every selected movement is checked against the *current* fused LiDAR/depth map
and the calibrated motion-error covariance. A longer clear corridor is not
required to begin a safe 0.8-second step: the controller will replan after it.
"""

import logging
import math
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

LOGGER = logging.getLogger("avoidance_policy")

MAX_RISK = 0.05
STEP_DISTANCE = 0.16
MIN_SIDE_STEPS = 2
MIN_PASS_STEPS = 3
MAX_SIDE_STEPS = 16
LANE_TOLERANCE = 0.10

DIRECTIONS = {
    "forward": (1.0, 0.0),
    "forward_left": (2 ** -0.5, 2 ** -0.5),
    "forward_right": (2 ** -0.5, -(2 ** -0.5)),
    "left": (0.0, 1.0),
    "right": (0.0, -1.0),
}

RiskCheck = Callable[[str], Tuple[float, bool]]


@dataclass
class AvoidancePolicy:
    """Avoid a detected obstacle on one committed side, then regain the goal lane."""

    phase: str = "APPROACH"
    side: Optional[str] = None
    side_steps: int = 0
    pass_steps: int = 0

    @staticmethod
    def _assessment(name: str, assess: RiskCheck) -> Tuple[float, bool]:
        """Obtain an action's current sampled collision risk and scan coverage."""
        risk, observed = assess(name)
        return float(risk), bool(observed)

    def _safe(self, name: str, assess: RiskCheck) -> bool:
        """Require sensor coverage and collision risk no greater than 5%."""
        risk, observed = self._assessment(name, assess)
        return observed and math.isfinite(risk) and 0.0 <= risk <= MAX_RISK

    @staticmethod
    def _future_goal_distance(position, goal, heading, direction) -> float:
        """Estimate which safe movement will bring the robot nearer the goal."""
        ux, uy = DIRECTIONS[direction]
        dx = STEP_DISTANCE * (math.cos(heading) * ux - math.sin(heading) * uy)
        dy = STEP_DISTANCE * (math.sin(heading) * ux + math.cos(heading) * uy)
        return math.dist((position[0] + dx, position[1] + dy), goal)

    @staticmethod
    def _goal_lateral_error(position, goal, heading):
        """Compute goal offset along the robot's local left/right axis."""
        dx, dy = goal[0] - position[0], goal[1] - position[1]
        return -math.sin(heading) * dx + math.cos(heading) * dy

    def choose(self, position, goal, heading: float, assess: RiskCheck) -> Optional[str]:
        """Select one observed, low-risk step using persistent bypass state.

        The 16 cm movement is the horizon of the calibrated uncertainty model.
        Insisting on 45 cm of visible free space before any forward movement
        can indefinitely block a robot beside an occluding wall. Instead, each
        chosen 16 cm step is checked again just before and throughout movement.
        """
        if self.phase == "APPROACH":
            if self._safe("forward", assess):
                return "forward"
            candidates = [name for name in ("left", "right") if self._safe(name, assess)]
            if not candidates:
                LOGGER.warning("APPROACH BLOCKED: neither lateral step is safely observed")
                return None
            self.side = min(candidates, key=lambda name: (self._assessment(name, assess)[0], name != "left"))
            self.phase = "SIDESTEP"
            self.side_steps = 0
            self.pass_steps = 0
            LOGGER.info("BYPASS START: committed to %s side", self.side)
            return self.side

        if self.phase == "SIDESTEP":
            risk, observed = self._assessment("forward", assess)
            LOGGER.info("SIDESTEP CHECK: forward 16 cm | risk %.1f%% | observed=%s | side_steps=%d", 100 * risk, observed, self.side_steps)
            if self.side_steps >= MIN_SIDE_STEPS and self._safe("forward", assess):
                self.phase = "PASS"
                self.pass_steps = 0
                LOGGER.info("SIDE CLEAR: next 16 cm forward step is observed and below 5%% risk")
                return "forward"
            if self.side_steps >= MAX_SIDE_STEPS:
                LOGGER.warning("SIDESTEP LIMIT: forward step still unsafe/unobserved after %d movements", self.side_steps)
                return None
            if self.side is None or not self._safe(self.side, assess):
                LOGGER.warning("SIDESTEP BLOCKED: committed direction is no longer safe")
                return None
            return self.side

        if self.phase == "PASS":
            lateral_error = self._goal_lateral_error(position, goal, heading)
            toward = "forward_left" if lateral_error > 0 else "forward_right"
            if self.pass_steps >= MIN_PASS_STEPS and self._safe(toward, assess):
                self.phase = "RETURN"
                LOGGER.info("OBSTACLE PASSED: safe step toward goal lane detected")
                return self._return_motion(position, goal, heading, assess)
            if self._safe("forward", assess):
                return "forward"
            # The path ahead closed again; keep the same flank, not the opposite one.
            self.phase = "SIDESTEP"
            self.side_steps = 0
            LOGGER.info("FORWARD BLOCKED AGAIN: continuing bypass toward %s", self.side)
            return self.side if self.side and self._safe(self.side, assess) else None

        if self.phase == "RETURN":
            return self._return_motion(position, goal, heading, assess)

        raise ValueError(f"Unknown avoidance phase: {self.phase}")

    def _return_motion(self, position, goal, heading, assess: RiskCheck) -> Optional[str]:
        """Return toward the goal only through safe, observed short movements."""
        lateral_error = self._goal_lateral_error(position, goal, heading)
        if abs(lateral_error) < LANE_TOLERANCE:
            self.phase = "APPROACH"
            self.side = None
            LOGGER.info("GOAL LANE RECOVERED: normal approach resumed")
            return "forward" if self._safe("forward", assess) else None
        names = ("forward_left", "left") if lateral_error > 0 else ("forward_right", "right")
        candidates = [name for name in names if self._safe(name, assess)]
        if candidates:
            return min(candidates, key=lambda name: self._future_goal_distance(position, goal, heading, name))
        if self._safe("forward", assess):
            LOGGER.info("RETURN DELAYED: goal-side step unsafe, proceeding alongside obstacle")
            return "forward"
        LOGGER.warning("RETURN BLOCKED: neither goal-side nor forward movement is safely observed")
        return None

    def record_movement(self, direction: str) -> None:
        """Count a phase's successful commands after movement completes."""
        if self.phase == "SIDESTEP" and direction == self.side:
            self.side_steps += 1
        elif self.phase == "PASS" and direction == "forward":
            self.pass_steps += 1
