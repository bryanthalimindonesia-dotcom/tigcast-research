"""Re-score the recorded VISUELLE holdout using NumPy. Prints aggregates only."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


MODELS = ("category", "image", "tags_equal", "tags_image_equal")
PAIRS = (("image", "category"), ("tags_image_equal", "tags_equal"))


def close(observed, expected):
    if not math.isclose(observed, expected, rel_tol=0, abs_tol=1e-10):
        raise ValueError(f"Aggregate mismatch: {observed} versus {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="Authorized holdout predictions CSV")
    parser.add_argument("results", type=Path, help="Tigcast's aggregate RESULTS.json")
    args = parser.parse_args()
    recorded = json.loads(args.results.read_text(encoding="utf-8"))
    with args.predictions.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != recorded["audit"]["split_counts"]["test"]:
        raise ValueError("Holdout count differs from saved audit")
    dates, groups = np.unique([row["launch"] for row in rows], return_inverse=True)
    sizes = np.bincount(groups)
    actual = np.array([float(row["target"]) for row in rows])
    print(f"Products {len(rows)}, launch dates {len(dates)}")
    model_scores = {m["id"]: m["test"]["mae"] for m in recorded["methods"]}
    errors = {}
    for model in MODELS:
        predictions = np.array([float(row[model]) for row in rows])
        errors[model] = np.abs(actual - predictions)
        mae = errors[model].mean()
        close(mae, model_scores[model])
        print(f"{model}: MAE {mae:.6f}")
    for candidate, baseline in PAIRS:
        difference = errors[candidate] - errors[baseline]
        reference = recorded["paired_comparisons"][f"{candidate}_minus_{baseline}"]
        if reference["release_clusters"] != len(dates):
            raise ValueError("Launch-date count differs from saved audit")
        sums = np.bincount(groups, weights=difference)
        rng = np.random.default_rng(20261104)
        sample = rng.integers(0, len(dates), size=(reference["bootstrap_repeats"], len(dates)))
        estimates = sums[sample].sum(axis=1) / sizes[sample].sum(axis=1)
        lo, hi = np.quantile(estimates, [0.025, 0.975])
        point = difference.mean()
        for observed, key in ((point, "mae_difference"), (lo, "lower"), (hi, "upper")):
            close(observed, reference[key])
        print(f"{candidate} minus {baseline}: {point:.6f} [{lo:.6f}, {hi:.6f}]")


if __name__ == "__main__":
    main()
