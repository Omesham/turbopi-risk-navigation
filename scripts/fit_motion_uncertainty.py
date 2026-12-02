"""Fit direction-dependent motion error statistics from Gazebo trials."""

import csv
import json
import logging
import math
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger("uncertainty_model")

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "mecanum_motion_trials_timed.csv"
OUTPUT = ROOT / "models" / "mecanum_uncertainty_sim.json"
ERROR_KEYS = ("x_error_cm", "y_error_cm", "rotation_error_deg")
TIMING_KEYS = ("actual_outbound_duration_s", "actual_return_duration_s")


def sample_covariance(vectors, means):
    """Calculate covariance between position and rotation errors."""
    count = len(vectors)
    if count < 2:
        raise ValueError("Covariance requires at least two trials.")

    return [
        [
            sum((v[i] - means[i]) * (v[j] - means[j]) for v in vectors) / (count - 1)
            for j in range(3)
        ]
        for i in range(3)
    ]


def fit_motion(rows):
    """Estimate mean error, variability, covariance, and timing."""
    vectors = [
        [float(row[key]) for key in ERROR_KEYS]
        for row in rows
    ]

    means = [statistics.mean(v[i] for v in vectors) for i in range(3)]
    covariance = sample_covariance(vectors, means)
    standard_deviations = [math.sqrt(max(0.0, covariance[i][i])) for i in range(3)]

    timings = {
        key: {
            "mean_s": statistics.mean(float(row[key]) for row in rows),
            "std_s": statistics.stdev(float(row[key]) for row in rows),
        }
        for key in TIMING_KEYS
    }

    return {
        "n_trials": len(rows),
        "mean_error": dict(zip(ERROR_KEYS, means)),
        "std_error": dict(zip(ERROR_KEYS, standard_deviations)),
        "covariance": covariance,
        "error_order": list(ERROR_KEYS),
        "timing": timings,
    }


def main():
    """Train and save the simulation motion uncertainty model."""
    try:
        groups = defaultdict(list)

        with INPUT.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            required = {"motion", *ERROR_KEYS, *TIMING_KEYS}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError("Dataset is missing required experiment columns.")

            for row in reader:
                groups[row["motion"]].append(row)

        if len(groups) != 12 or sum(map(len, groups.values())) != 60:
            raise ValueError("Expected 60 trials across 12 motion types.")

        model = {
            "model_name": "turbopi_direction_aware_motion_uncertainty",
            "environment": "Gazebo",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_dataset": INPUT.name,
            "units": {"position_error": "cm", "rotation_error": "degrees"},
            "motions": {},
        }

        print(f"{'Motion':<20} {'X SD (cm)':>11} {'Y SD (cm)':>11} {'Rot SD (deg)':>14}")

        for name, rows in sorted(groups.items()):
            if len(rows) != 5:
                raise ValueError(f"Expected 5 trials for {name}, found {len(rows)}.")

            result = fit_motion(rows)
            model["motions"][name] = result
            sd = result["std_error"]

            print(
                f"{name:<20} "
                f"{sd['x_error_cm']:>11.4f} "
                f"{sd['y_error_cm']:>11.4f} "
                f"{sd['rotation_error_deg']:>14.4f}"
            )

        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(model, indent=2, allow_nan=False) + "\n", encoding="utf-8")

        LOGGER.info("Model trained using 60 Gazebo trials.")
        LOGGER.info("Saved model: %s", OUTPUT)

    except (OSError, ValueError, TypeError, KeyError, statistics.StatisticsError):
        LOGGER.exception("Motion uncertainty model training failed.")
        raise


if __name__ == "__main__":
    main()
