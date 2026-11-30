"""Navigate toward a goal using geometry and directional movement uncertainty."""

import heapq
import logging
import math

import rclpy

import choose_safe_direction as uncertainty
import navigate_to_goal as navigation

LOGGER = logging.getLogger("risk_aware_navigation")

MAX_RISK = 0.05
RISK_WEIGHT = 20.0
UNCERTAINTY_WEIGHT = 0.05

# Backward movement is excluded because no backward trials were collected.
# Rightward movement uses leftward statistics as an unvalidated proxy.
DIRECTION_MODEL = {
    "forward": "forward",
    "left": "sideways_left",
    "right": "sideways_left",
}

MOVEMENTS = {
    name: navigation.MOVEMENTS[name]
    for name in DIRECTION_MODEL
}


def movement_risk(start, direction, model):
    """Estimate the probability of entering the obstacle safety zone."""
    dx, dy = MOVEMENTS[direction]
    model_name = DIRECTION_MODEL[direction]
    params = model[model_name]

    scale = navigation.GRID_STEP * 100 / uncertainty.REFERENCE_COMMAND_CM
    mean_cm = float(params["mean_cm"]) * scale
    std_cm = float(params["std_cm"]) * scale

    if not math.isfinite(mean_cm) or not math.isfinite(std_cm) or std_cm <= 0:
        raise ValueError(f"Invalid uncertainty measurements: {model_name}")

    # Inflate rightward uncertainty because its behavior is unmeasured.
    if direction == "right":
        std_cm *= 2

    distance_m = uncertainty.distance_to_obstacle(
        start, (dx, dy), navigation.BOUNDS
    )

    risk = uncertainty.calculate_risk(
        mean_cm, std_cm, distance_m * 100
    )

    return risk, std_cm


def plan_risk_aware_route(start, model):
    """Find a route using A* with geometric and probabilistic safety checks."""
    step = navigation.GRID_STEP

    goal_index = (
        round((navigation.GOAL[0] - start[0]) / step),
        round((navigation.GOAL[1] - start[1]) / step),
    )

    def position(index):
        """Convert grid coordinates to positions in Gazebo."""
        return (start[0] + index[0] * step, start[1] + index[1] * step)

    def heuristic(index):
        """Estimate the remaining minimum number of grid movements."""
        return abs(index[0] - goal_index[0]) + abs(index[1] - goal_index[1])

    queue = [(heuristic((0, 0)), 0, (0, 0))]
    costs = {(0, 0): 0.0}
    previous = {}
    visited = set()

    while queue:
        _, cost, current = heapq.heappop(queue)

        if current in visited:
            continue

        visited.add(current)

        if math.dist(position(current), navigation.GOAL) <= navigation.GOAL_TOLERANCE:
            route = []

            while current != (0, 0):
                parent, direction = previous[current]
                route.append(direction)
                current = parent

            return list(reversed(route))

        for direction, (dx, dy) in MOVEMENTS.items():
            neighbor = (current[0] + dx, current[1] + dy)

            # Keep planning within the defined experimental area.
            if not -12 <= neighbor[0] <= 16 or not -12 <= neighbor[1] <= 12:
                continue

            start_pos = position(current)
            end_pos = position(neighbor)

            # Reject paths that intersect the expanded obstacle boundary.
            if not navigation.path_clear(start_pos, end_pos):
                continue

            risk, std_cm = movement_risk(start_pos, direction, model)

            # Reject movements whose estimated risk exceeds the limit.
            if risk > MAX_RISK:
                continue

            # Prefer shorter routes with lower risk and movement variability.
            movement_cost = (
                1.0
                + RISK_WEIGHT * risk
                + UNCERTAINTY_WEIGHT * std_cm
            )
            new_cost = cost + movement_cost

            if new_cost < costs.get(neighbor, math.inf):
                costs[neighbor] = new_cost
                previous[neighbor] = (current, direction)
                heapq.heappush(
                    queue,
                    (new_cost + heuristic(neighbor), new_cost, neighbor)
                )

    return []


def main():
    """Replan and move until the goal is reached or navigation must stop."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s"
    )

    node = None

    try:
        model = uncertainty.load_model()
        rclpy.init()
        node = navigation.Navigator()
        navigation.wait_for_state(node)

        if abs(node.heading) > math.radians(5):
            raise ValueError("Robot must initially face positive X.")

        LOGGER.info("Starting position: %s", node.position)
        LOGGER.info("Destination: %s", navigation.GOAL)
        LOGGER.info("Maximum estimated risk: %.1f%%", MAX_RISK * 100)
        LOGGER.warning("Rightward risk uses an unvalidated leftward proxy.")

        for step in range(1, navigation.MAX_STEPS + 1):
            remaining = math.dist(node.position, navigation.GOAL)

            if remaining <= navigation.GOAL_TOLERANCE:
                LOGGER.info("GOAL REACHED! Remaining: %.2f cm", remaining * 100)
                return

            # Recalculate the route using the robot's latest position.
            route = plan_risk_aware_route(node.position, model)

            if not route:
                LOGGER.warning("No acceptable route found. Stopping.")
                return

            direction = route[0]
            risk, std_cm = movement_risk(node.position, direction, model)

            LOGGER.info(
                "Step %d | Direction: %s | Risk: %.3f%% | SD: %.2f cm",
                step, direction, risk * 100, std_cm
            )

            navigation.move_step(node, direction)

        LOGGER.warning("Maximum number of steps reached.")

    except KeyboardInterrupt:
        LOGGER.warning("Navigation interrupted by user.")

    except (OSError, ValueError, TypeError, KeyError, RuntimeError, TimeoutError):
        LOGGER.exception("Risk-aware navigation failed.")
        raise

    finally:
        if node is not None:
            try:
                node.stop()
            except Exception:
                LOGGER.exception("Unable to send final stop commands.")
            finally:
                node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
