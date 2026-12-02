"""Run automated TurboPi motion experiments across all directions."""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger("batch_motion_trials")

# Test all eight mecanum translation directions.
TRANSLATIONS = [
    "forward",
    "backward",
    "left",
    "right",
    "forward_left",
    "forward_right",
    "backward_left",
    "backward_right",
]

# Additional experiments for rotation and combined movement.
ROTATIONS = [
    "rotate_left",
    "rotate_right",
    "forward_rotate",
    "sideways_rotate",
]


def run_experiments(trials, include_rotation):
    """Execute each experiment and stop if any motion test fails."""
    runner = Path(__file__).with_name("run_motion_trials.py")
    if not runner.is_file():
        raise FileNotFoundError(f"Experiment runner not found: {runner}")

    motions = TRANSLATIONS + (ROTATIONS if include_rotation else [])
    LOGGER.info("Starting %d experiments (%d trials each)", len(motions), trials)

    for index, motion in enumerate(motions, 1):
        LOGGER.info("Experiment %d/%d: %s", index, len(motions), motion)

        command = [
            sys.executable,
            str(runner),
            "--motion", motion,
            "--trials", str(trials),
        ]

        result = subprocess.run(command, check=False)

        if result.returncode != 0:
            raise RuntimeError(f"Experiment failed: {motion}")

    LOGGER.info("Completed %d experiments and %d trials.", len(motions), len(motions) * trials)


def main():
    """Read batch settings and execute the requested motion experiments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--include-rotation", action="store_true")
    args = parser.parse_args()

    if not 1 <= args.trials <= 100:
        parser.error("Trials must be between 1 and 100.")

    try:
        run_experiments(args.trials, args.include_rotation)
    except (OSError, RuntimeError):
        LOGGER.exception("Batch experiment failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
