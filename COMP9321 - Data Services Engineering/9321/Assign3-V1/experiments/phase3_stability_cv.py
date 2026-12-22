"""Three-fold stability check for frozen phase-three candidates.

Only the development fit fold is cross-validated. The tune fold and two
untouched holdouts are excluded from this diagnostic.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from phase3_optimisation import (
    SPECS, adjusted_predictions, make_candidate, partition, score_predictions,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_file")
    parser.add_argument("selection_file", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    selection = json.loads(args.selection_file.read_text(encoding="utf-8"))
    data = pd.read_csv(args.train_file)
    X = data.drop(columns=["imdb_id", "revenue", "rating"])
    index = np.arange(len(data))
    threshold = selection["selected_classification_threshold"]
    output = []

    for task, stratify, name in (
        ("regression", None, selection["selected_regression"]),
        ("classification", data["rating"], selection["selected_classification"]),
    ):
        _, fit, _, _, _ = partition(index, stratify)
        spec = next(item for item in SPECS if item["name"] == name)
        splitter = (
            StratifiedKFold(n_splits=3, shuffle=True, random_state=2026)
            if task == "classification" else
            KFold(n_splits=3, shuffle=True, random_state=2026)
        )
        splits = splitter.split(fit, data["rating"].iloc[fit] if stratify is not None else None)
        folds = []
        for fold_number, (inner_fit, inner_valid) in enumerate(splits, start=1):
            train_index = fit[inner_fit]
            valid_index = fit[inner_valid]
            pipeline = make_candidate(spec)
            y_train = (
                np.log1p(data["revenue"].iloc[train_index])
                if task == "regression" else data["rating"].iloc[train_index]
            )
            y_valid = (
                data["revenue"].iloc[valid_index]
                if task == "regression" else data["rating"].iloc[valid_index]
            )
            start = time.perf_counter()
            pipeline.fit(X.iloc[train_index], y_train)
            fit_seconds = time.perf_counter() - start
            start = time.perf_counter()
            prediction = (
                pipeline.predict(X.iloc[valid_index])
                if task == "regression" else
                adjusted_predictions(
                    pipeline, pipeline.predict_proba(X.iloc[valid_index]),
                    threshold["low"], threshold["high"],
                )
            )
            predict_seconds = time.perf_counter() - start
            result = {
                "fold": fold_number,
                "fit_rows": len(train_index),
                "validation_rows": len(valid_index),
                "fit_seconds": round(fit_seconds, 3),
                "predict_seconds": round(predict_seconds, 3),
                **score_predictions(task, y_valid, prediction),
            }
            folds.append(result)
            print(task, json.dumps(result, ensure_ascii=False), flush=True)
        metric = "rmsle" if task == "regression" else "macro_f1"
        values = [fold[metric] for fold in folds]
        output.append({
            "task": task, "name": name, "metric": metric,
            "folds": folds,
            "mean": round(statistics.mean(values), 5),
            "sample_sd": round(statistics.stdev(values), 5),
        })
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
