"""Face recognition demo — faceprints, distance, and a match threshold.

How face recognition works, in miniature (stdlib only, synthetic data):

1. Enrol — a face is turned into a list of numbers (a "faceprint" /
   embedding). Real systems use a trained neural network for this step;
   this demo uses small synthetic vectors so it runs anywhere.
2. Compare — a new faceprint is compared with each enrolled one using
   Euclidean distance. Small distance = similar faces.
3. Decide — if the closest distance is below a threshold, it is a match;
   otherwise, no match (e.g. phone stays locked).

No API keys, no downloads, no real faces or personal data.

Examples:
    python main.py --demo
    python main.py --verify 0.22,0.85,0.41,0.12,0.66,0.30,0.52,0.18
"""

from __future__ import annotations

import argparse
import math
import sys

DEFAULT_THRESHOLD = 0.6

# Synthetic enrolled faceprints (8 numbers each) — not real people.
DEMO_GALLERY: dict[str, list[float]] = {
    "Alice": [0.21, 0.87, 0.42, 0.11, 0.65, 0.31, 0.53, 0.17],
    "Bob": [0.78, 0.12, 0.55, 0.83, 0.20, 0.71, 0.09, 0.64],
    "Carol": [0.44, 0.39, 0.08, 0.62, 0.91, 0.15, 0.77, 0.33],
}


def distance(a: list[float], b: list[float]) -> float:
    """Euclidean distance between two faceprints of equal length."""
    if len(a) != len(b):
        raise ValueError("faceprints must have the same length")
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def verify(
    probe: list[float],
    gallery: dict[str, list[float]],
    threshold: float = DEFAULT_THRESHOLD,
) -> tuple[str | None, float | None]:
    """Return (best name or None, closest distance or None).

    A match needs the closest distance to be strictly below the threshold.
    An empty gallery returns (None, None).
    """
    if not gallery:
        return None, None
    best_name: str | None = None
    best_dist: float | None = None
    for name, enrolled in gallery.items():
        d = distance(probe, enrolled)
        if best_dist is None or d < best_dist:
            best_name, best_dist = name, d
    if best_dist is not None and best_dist < threshold:
        return best_name, best_dist
    return None, best_dist


def format_result(name: str | None, dist: float | None) -> str:
    """One-line human-readable verify result."""
    if dist is None:
        return "NO MATCH (empty gallery)"
    if name is None:
        return f"NO MATCH (distance {dist:.2f})"
    return f"MATCH: {name} (distance {dist:.2f})"


def run_demo() -> None:
    """Show one match and one no-match with synthetic probes."""
    near_alice = [0.22, 0.85, 0.41, 0.12, 0.66, 0.30, 0.52, 0.18]
    stranger = [0.05, 0.05, 0.95, 0.05, 0.05, 0.95, 0.05, 0.95]
    print("Enrolled:", ", ".join(DEMO_GALLERY))
    print("Probe near Alice ->", format_result(*verify(near_alice, DEMO_GALLERY)))
    print("Probe stranger   ->", format_result(*verify(stranger, DEMO_GALLERY)))


def parse_vector(text: str) -> list[float]:
    """Parse '0.1,0.2,...' into a list of floats."""
    return [float(part.strip()) for part in text.split(",") if part.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demo", action="store_true", help="run the synthetic demo")
    parser.add_argument(
        "--verify",
        metavar="VECTOR",
        help="comma-separated faceprint to verify against the demo gallery",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"match threshold (default {DEFAULT_THRESHOLD})",
    )
    args = parser.parse_args(argv)

    if args.verify:
        try:
            probe = parse_vector(args.verify)
            name, dist = verify(probe, DEMO_GALLERY, args.threshold)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        print(format_result(name, dist))
        return 0
    # Default and --demo both show the demo (nothing else to run offline).
    run_demo()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
