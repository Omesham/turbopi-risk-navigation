import json
import logging
from pathlib import Path
from collision_risk import crossing_probability

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

ROOT = Path(__file__).resolve().parents[1]
WALL_X_CM = 25.0
ROBOT_LENGTH_CM = 18.7

def main():
    # Load the forward movement uncertainty measured from the TurboPi.
    model = json.loads((ROOT / "models" / "directional_uncertainty.json").read_text())
    forward = model["forward"]

    # Calculate the free space between the robot's front and the wall.
    clearance = WALL_X_CM - ROBOT_LENGTH_CM / 2

    if clearance <= 0:
        raise ValueError("The wall already overlaps the robot.")

    probability = crossing_probability(
        float(forward["mean_cm"]),
        float(forward["std_cm"]),
        clearance
    )

    print(f"Distance to wall from robot center: {WALL_X_CM:.2f} cm")
    print(f"Available clearance: {clearance:.2f} cm")
    print(f"Estimated collision probability: {probability:.2%}")

if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, TypeError):
        logging.exception("Wall collision calculation failed")
        raise SystemExit(1)
