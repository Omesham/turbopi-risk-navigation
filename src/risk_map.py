"""Create one-step footprint-aware collision-risk maps from TurboPi pilot data.

The model assumes straight-line travel, a fixed chassis heading, and Gaussian
uncertainty in displacement along the commanded direction. Each cell represents
an obstacle-centre location, not a detected obstacle. Rectangular inflation of
the robot footprint conservatively approximates a circular obstacle.
"""

import csv
import json
import logging
import math
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "directional_uncertainty.json"
OUTPUT_DIR = ROOT / "reports" / "risk_maps"

# Preliminary manufacturer dimensions, including the chassis footprint.
ROBOT_LENGTH_CM = 18.7
ROBOT_WIDTH_CM = 16.2
OBSTACLE_RADIUS_CM = 2.0
GRID_MIN_CM = -20
GRID_MAX_CM = 40
GRID_STEP_CM = 2

# Coordinate convention: x points forward and y points left.
UNIT_VECTORS = {
    "forward": (1.0, 0.0),
    "sideways_left": (0.0, 1.0),
    "diagonal_forward_left": (math.sqrt(0.5), math.sqrt(0.5)),
}


def normal_upper_tail(value, mean, standard_deviation):
    """Return P(D >= value) for a Gaussian displacement D."""
    z = (value - mean) / (standard_deviation * math.sqrt(2.0))
    return 0.5 * math.erfc(z)


def first_contact_distance(x, y, ux, uy):
    """Find the first nonnegative path distance intersecting the inflated footprint."""
    half_length = ROBOT_LENGTH_CM / 2.0 + OBSTACLE_RADIUS_CM
    half_width = ROBOT_WIDTH_CM / 2.0 + OBSTACLE_RADIUS_CM
    start, end = 0.0, math.inf

    for coordinate, velocity, extent in ((x, ux, half_length), (y, uy, half_width)):
        if abs(velocity) < 1e-12:
            if abs(coordinate) > extent:
                return None
            continue
        near = (coordinate - extent) / velocity
        far = (coordinate + extent) / velocity
        start = max(start, min(near, far))
        end = min(end, max(near, far))
        if start > end:
            return None
    return start


def collision_risk(x, y, direction, mean, std):
    """Estimate chance of footprint contact anywhere during one forward path segment."""
    ux, uy = UNIT_VECTORS[direction]
    first_contact = first_contact_distance(x, y, ux, uy)
    if first_contact is None:
        return 0.0
    if first_contact <= 0:
        return 1.0

    # Condition the Gaussian on physical displacement being nonnegative.
    positive_mass = normal_upper_tail(0.0, mean, std)
    if positive_mass <= 0:
        raise ValueError("Movement model assigns negligible mass to positive distances")
    probability = normal_upper_tail(first_contact, mean, std) / positive_mass
    return max(0.0, min(1.0, probability))


def risk_color(probability):
    """Render high-risk cells red and low-risk cells nearly white."""
    red = 255
    green = round(250 * (1.0 - probability))
    blue = round(250 * (1.0 - probability))
    return f"#{red:02x}{green:02x}{blue:02x}"


def save_map(direction, mean, std):
    coordinates = list(range(GRID_MIN_CM, GRID_MAX_CM + 1, GRID_STEP_CM))
    cell_size = 14
    plot_size = len(coordinates) * cell_size
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{plot_size + 90}" height="{plot_size + 100}" viewBox="0 0 {plot_size + 90} {plot_size + 100}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="45" y="25" font-family="sans-serif" font-size="16">{direction.replace("_", " ")} — estimated swept-path collision risk</text>',
    ]
    rows = []

    for row_idx, y in enumerate(reversed(coordinates)):
        for col_idx, x in enumerate(coordinates):
            probability = collision_risk(x, y, direction, mean, std)
            rows.append((direction, x, y, f"{probability:.6f}"))
            svg.append(
                f'<rect x="{45 + col_idx * cell_size}" y="{40 + row_idx * cell_size}" '
                f'width="{cell_size}" height="{cell_size}" fill="{risk_color(probability)}"/>'
            )

    # Mark the robot's initial centre at (0, 0).
    origin_x = 45 + (0 - GRID_MIN_CM) // GRID_STEP_CM * cell_size + cell_size / 2
    origin_y = 40 + (GRID_MAX_CM - 0) // GRID_STEP_CM * cell_size + cell_size / 2
    svg.append(f'<circle cx="{origin_x}" cy="{origin_y}" r="4" fill="black"/>')
    svg.append(f'<text x="45" y="{plot_size + 65}" font-family="sans-serif" font-size="12">x: forward (cm) | y: left (cm) | black dot: starting centre</text>')
    svg.append(f'<text x="45" y="{plot_size + 82}" font-family="sans-serif" font-size="12">White = low risk; deep red = high risk. Hypothetical obstacle positions.</text>')
    svg.append('</svg>')

    (OUTPUT_DIR / f"{direction}.svg").write_text("\n".join(svg), encoding="utf-8")
    with (OUTPUT_DIR / f"{direction}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("direction", "obstacle_x_cm", "obstacle_y_cm", "collision_risk"))
        writer.writerows(rows)
    logging.info("Saved %s map with %d grid cells", direction, len(rows))


def main():
    with MODEL_PATH.open(encoding="utf-8") as file:
        model = json.load(file)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for direction in UNIT_VECTORS:
        if direction not in model:
            raise ValueError(f"Missing movement data for {direction}")
        mean = float(model[direction]["mean_cm"])
        std = float(model[direction]["std_cm"])
        if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
            raise ValueError(f"Invalid movement parameters for {direction}")
        save_map(direction, mean, std)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        logging.exception("Unable to generate risk maps")
        raise SystemExit(1)
