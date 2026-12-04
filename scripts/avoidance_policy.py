"""Stateful obstacle-bypass policy for risk-aware mecanum navigation.

The policy commits to one side of an observed obstacle instead of repeatedly
choosing left and right based on a single step's distance to the goal. Sensor
validation and collision-risk estimation are supplied by the caller.
"""

import logging
import math
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

LOGGER = logging.getLogger("avoidance_policy")

DIRECTIONS = {
    "forward": (1.0, 0.0),
    "forward_left": (1 / math.sqrt(2), 1 / math.sqrt(2)),
    "forward_right": (1 / math.sqrt(2), -1 / math.sqrt(2)),
    "left": (0.0, 1.0),
    "right": (0.0, -1.0),
}

MAX_RISK = 0.05
STEP_DISTANCE = 0.16
FORWARD_LOOKAHEAD = 0.45
RETURN_LOOKAHEAD = 0.40
MIN_SIDE_STEPS = 2
MIN_PASS_STEPS = 3
MAX_SIDE_STEPS = 16

RiskCheck = Callable[[str], Tuple[float, bool]]
ClearCheck = Callable[[str, float], bool]


@dataclass
class AvoidancePolicy:
    """Persist the chosen obstacle flank until a measured route opens."""

    phase: str = "APPROACH"
    side: Optional[str] = None
    side_steps: int = 0
    pass_steps: int = 0

    def _safe(self, name: str, assess: RiskCheck) -> bool:
        """Accept a motion only with observed space and collision risk <= 5%."""
        risk, observed = assess(name)
        if not math.isfinite(risk):
            return False
        return observed and 0.0 <= risk <= MAX_RISK

    @staticmethod
    def _projected_distance(position, goal, heading, direction) -> float:
        """Estimate remaining goal distance after one nominal robot-frame step."""
        vx, vy = DIRECTIONS[direction]
        dx = STEP_DISTANCE * (math.cos(heading) * vx - math.sin(heading) * vy)
        dy = STEP_DISTANCE * (math.sin(heading) * vx + math.cos(heading) * vy)
        return math.dist((position[0] + dx, position[1] + dy), goal)

    def choose(self, position, goal, heading: float, assess: RiskCheck, corridor_clear: ClearCheck) -> Optional[str]:
        """Select a safe motion while maintaining a single bypass direction.

        The clear-corridor callback checks observed free space ahead; it never
        extrapolates the calibrated 0.8-second motion model to longer commands.
        """
        if self.phase == "APPROACH":
            if self._safe("forward", assess):
                return "forward"

            # Choose a flank once. Prefer measured room; otherwise prefer left
            # for repeatable experiments. Never switch merely because the goal
            # is momentarily closer after stepping back toward the wall.
            candidates = [name for name in ("left", "right") if self._safe(name, assess)]
            if not candidates:
                LOGGER.warning("Front blocked; neither lateral direction is safe")
                return None
            self.side = min(candidates, key=lambda name: (not corridor_clear(name, FORWARD_LOOKAHEAD), name != "left"))
            self.phase = "SIDESTEP"
            self.side_steps = 0
            self.pass_steps = 0
            LOGGER.info("BYPASS START: committed to %s side", self.side)
            return self.side

        if self.phase == "SIDESTEP":
            if self.side_steps >= MIN_SIDE_STEPS and self._safe("forward", assess) and corridor_clear("forward", FORWARD_LOOKAHEAD):
                self.phase = "PASS"
                self.pass_steps = 0
                LOGGER.info("SIDE CLEAR: forward corridor observed for %.2f m", FORWARD_LOOKAHEAD)
                return "forward"
            if self.side_steps >= MAX_SIDE_STEPS:
                LOGGER.warning("No clear forward corridor after %d lateral steps; stopping", MAX_SIDE_STEPS)
                return None
            if not self.side or not self._safe(self.side, assess):
                LOGGER.warning("Committed lateral direction no longer safe; stopping")
                return None
            return self.side

        if self.phase == "PASS":
            # Do not return to the goal lane until beyond the obstacle. A
            # separate, longer *observed* return corridor avoids corner cutting.
            toward = "forward_right" if self.side == "left" else "forward_left"
            if self.pass_steps >= MIN_PASS_STEPS and self._safe(toward, assess) and corridor_clear(toward, RETURN_LOOKAHEAD):
                self.phase = "RETURN"
                LOGGER.info("OBSTACLE PASSED: beginning return toward goal lane")
                return self._return_motion(position, goal, heading, assess, corridor_clear)
            if self._safe("forward", assess):
                return "forward"
            # If the front closes again, continue around the same obstacle side.
            LOGGER.info("Forward corridor blocked again; resuming %s sidestep", self.side)
            self.phase = "SIDESTEP"
            self.side_steps = 0
            if self.side and self._safe(self.side, assess):
                return self.side
            LOGGER.warning("No safe continuation around obstacle")
            return None

        if self.phase == "RETURN":
            return self._return_motion(position, goal, heading, assess, corridor_clear)

        raise ValueError(f"Unknown avoidance phase: {self.phase}")

    def _return_motion(self, position, goal, heading, assess, corridor_clear) -> Optional[str]:
        """Return to the goal lane only through measured, collision-free space."""
        if abs(goal[1] - position[1]) < 0.10:
            self.phase = "APPROACH"
            self.side = None
            LOGGER.info("GOAL LANE RECOVERED: normal forward navigation")
            return "forward" if self._safe("forward", assess) else None

        toward = ("forward_right", "right") if goal[1] < position[1] else ("forward_left", "left")
        candidates = [name for name in toward if self._safe(name, assess) and corridor_clear(name, RETURN_LOOKAHEAD)]
        if candidates:
            return min(candidates, key=lambda name: self._projected_distance(position, goal, heading, name))
        # Stay beside the obstacle instead of cutting across an unseen corner.
        if self._safe("forward", assess):
            LOGGER.info("Goal lane not yet clear; continuing forward alongside obstacle")
            return "forward"
        LOGGER.warning("Neither return nor forward movement is safely observed; stopping")
        return None

    def record_movement(self, direction: str) -> None:
        """Advance the active phase only after a movement has actually run."""
        if self.phase == "SIDESTEP" and direction == self.side:
            self.side_steps += 1
        elif self.phase == "PASS" and direction == "forward":
            self.pass_steps += 1
