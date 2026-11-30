import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "directional_uncertainty.json"

def main():
    # Load movement statistics measured from the physical robot.
    with MODEL_PATH.open() as file:
        model = json.load(file)

    for direction, parameters in model.items():
        mean = float(parameters["mean_cm"])
        std = float(parameters["std_cm"])

        # Estimate a movement range using two standard deviations.
        lower = max(0, mean - 2 * std)
        upper = mean + 2 * std

        print(f"{direction}: expected={mean:.2f} cm, range={lower:.2f}–{upper:.2f} cm")

if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError):
        logging.exception("Movement prediction failed")
        raise SystemExit(1)
