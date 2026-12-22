"""Compare phase-two and extended features with identical HGB parameters.

This diagnostic uses only the development fit and tune folds. It does not
select a new model or inspect the untouched holdouts.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase3_optimisation import fit_and_score, partition


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_file")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = pd.read_csv(args.train_file)
    X = data.drop(columns=["imdb_id", "revenue", "rating"])
    index = np.arange(len(data))
    results = []
    for task, stratify in (("regression", None), ("classification", data["rating"])):
        _, fit, tune, _, _ = partition(index, stratify)
        names = (
            ("baseline_hgb_reg", "hgb_reg_baseparams_extended")
            if task == "regression" else
            ("baseline_hgb_cls", "hgb_cls_baseparams_extended")
        )
        y_fit = (
            np.log1p(data["revenue"].iloc[fit])
            if task == "regression" else data["rating"].iloc[fit]
        )
        y_tune = (
            data["revenue"].iloc[tune]
            if task == "regression" else data["rating"].iloc[tune]
        )
        for name in names:
            spec = {
                "name": name, "task": task,
                "features": "phase2" if name.startswith("baseline") else "extended",
            }
            _, _, result = fit_and_score(
                spec, X.iloc[fit], y_fit, X.iloc[tune], y_tune
            )
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
