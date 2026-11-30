import csv
import json
import logging
import statistics
from collections import defaultdict
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "motion_trials.csv"
OUTPUT = ROOT / "models" / "directional_uncertainty.json"

def main():
    # Collect movement measurements for each direction.
    groups = defaultdict(list)

    with DATA.open(newline="") as file:
        for row in csv.DictReader(file):
            groups[row["direction"]].append(float(row["distance_cm"]))

    # Estimate direction-specific movement bias and variability.
    model = {}

    for direction, distances in groups.items():
        if len(distances) < 2:
            raise ValueError(f"Insufficient trials for {direction}")

        mean = statistics.mean(distances)
        std = statistics.stdev(distances)

        model[direction] = {
            "trials": len(distances),
            "mean_cm": round(mean, 3),
            "std_cm": round(std, 3),
            "bias_cm": round(mean - 17.5, 3)
        }

    # Save reusable model parameters.
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(model, indent=4) + "\n")
    logging.info("Model saved to %s", OUTPUT)

if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, statistics.StatisticsError):
        logging.exception("Failed to fit uncertainty model")
        raise SystemExit(1)
