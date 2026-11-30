import json
import math
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

PROJECT = Path.home() / "turbopi-risk-navigation"
MODEL = PROJECT / "models/directional_uncertainty.json"

ROBOT_X_CM = 66.0
ROBOT_HALF_LENGTH_CM = 9.35
OBSTACLE_NEAR_EDGE_CM = 135.0
REFERENCE_COMMAND_CM = 17.5

def collision_probability(mean, std, clearance):
    if std <= 0:
        raise ValueError("Movement uncertainty must be positive.")
    return 0.5 * math.erfc((clearance - mean) / (std * math.sqrt(2)))

def main():
    with MODEL.open(encoding="utf-8") as file:
        forward = json.load(file)["forward"]

    clearance = OBSTACLE_NEAR_EDGE_CM - ROBOT_X_CM - ROBOT_HALF_LENGTH_CM
    print(f"Current obstacle clearance: {clearance:.2f} cm")

    for command_cm in (30, 60, 90):
        scale = command_cm / REFERENCE_COMMAND_CM
        mean = forward["mean_cm"] * scale
        std = forward["std_cm"] * scale
        risk = collision_probability(mean, std, clearance)

        print(f"Command: {command_cm} cm | Predicted movement: {mean:.2f} cm | Collision risk: {risk:.2%}")

if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError):
        logging.exception("Obstacle-risk assessment failed")
        raise
