import csv
import logging
import statistics
from collections import defaultdict
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "motion_trials.csv"
COMMANDED_CM = 17.5

def analyze():
    # Group measured distances by movement direction.
    groups = defaultdict(list)

    with DATA_FILE.open(newline="") as file:
        for row in csv.DictReader(file):
            groups[row["direction"]].append(float(row["distance_cm"]))

    # Measure systematic error and variation for each direction.
    for direction, distances in groups.items():
        mean = statistics.mean(distances)
        std = statistics.stdev(distances)
        error = mean - COMMANDED_CM

        print(f"\nDirection: {direction}")
        print(f"Trials: {len(distances)}")
        print(f"Mean: {mean:.2f} cm")
        print(f"Standard deviation: {std:.2f} cm")
        print(f"Mean error: {error:+.2f} cm")

if __name__ == "__main__":
    try:
        analyze()
    except (OSError, ValueError, KeyError, statistics.StatisticsError):
        logging.exception("Failed to analyze movement data")
        raise SystemExit(1)
