import json
import logging
import math
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "directional_uncertainty.json"
OBSTACLE_DISTANCE_CM = 15.0

def crossing_probability(mean, std, distance):
    # Estimate the probability of crossing a distance threshold.
    if std <= 0:
        raise ValueError("Standard deviation must be positive.")

    z = (distance - mean) / (std * math.sqrt(2))
    return 0.5 * math.erfc(z)

def main():
    # Compare movement directions against the same distance threshold.
    with MODEL_PATH.open(encoding="utf-8") as file:
        model = json.load(file)

    for direction, params in model.items():
        probability = crossing_probability(
            float(params["mean_cm"]),
            float(params["std_cm"]),
            OBSTACLE_DISTANCE_CM
        )
        print(f"{direction}: estimated crossing risk = {probability:.2%}")

if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError):
        logging.exception("Collision-risk calculation failed")
        raise SystemExit(1)