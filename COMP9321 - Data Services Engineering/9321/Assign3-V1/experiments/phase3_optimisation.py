"""Train-only model selection with two disjoint untouched validation sets.

Usage: python experiments/phase3_optimisation.py train.csv --output experiments/phase3_results.json
The supplied test set is never read. No final model or prediction CSV is written.
"""

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "4")

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score,
    mean_absolute_error, root_mean_squared_log_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from phase2_baselines import (
    CATEGORICAL_COLUMNS, LABELS, NUMERIC_COLUMNS, FeatureBuilder, SEED,
    make_pipeline as make_baseline_pipeline, split_values,
)


EXTRA_NUMERIC = [
    "title_length", "release_month_sin", "release_month_cos",
    "budget_per_runtime_log1p",
]
EXTRA_CATEGORICAL = [
    "genre_3", "country_2", "company_2", "lead_actor", "director",
    "spoken_language_1",
]


class ExtendedFeatureBuilder(FeatureBuilder):
    """Add a few deterministic features to the phase-two feature builder."""

    def transform(self, X):
        result = super().transform(X)
        release_date = pd.to_datetime(X["release_date"], errors="coerce")
        month = release_date.dt.month.astype(float)
        result["release_month_sin"] = np.sin(2 * np.pi * month / 12)
        result["release_month_cos"] = np.cos(2 * np.pi * month / 12)
        result["title_length"] = X["title"].fillna("").str.len()
        budget = pd.to_numeric(X["budget"], errors="coerce").clip(lower=0)
        runtime = pd.to_numeric(X["runtime"], errors="coerce")
        runtime = runtime.where(runtime.between(1, 400))
        result["budget_per_runtime_log1p"] = np.log1p(budget / runtime)

        genres = split_values(X["genres"])
        countries = split_values(X["production_countries"])
        companies = split_values(X["production_companies"])
        cast = split_values(X["cast"])
        spoken = split_values(X["spoken_languages"])
        result["genre_3"] = genres.map(lambda values: values[2] if len(values) > 2 else "Unknown")
        result["country_2"] = countries.map(lambda values: values[1] if len(values) > 1 else "Unknown")
        result["company_2"] = companies.map(lambda values: values[1] if len(values) > 1 else "Unknown")
        result["lead_actor"] = cast.map(lambda values: values[0] if values else "Unknown")
        result["director"] = X["director"].fillna("Unknown")
        result["spoken_language_1"] = spoken.map(
            lambda values: values[0] if values else "Unknown"
        )
        return result


def model_for(spec):
    name = spec["name"]
    if name == "hgb_reg_baseparams_extended":
        return HistGradientBoostingRegressor(
            max_iter=100, max_leaf_nodes=31, learning_rate=0.08,
            early_stopping=True, random_state=SEED,
        )
    if name == "hgb_cls_baseparams_extended":
        return HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=31, learning_rate=0.08,
            class_weight="balanced", early_stopping=True, random_state=SEED,
        )
    if name == "hgb_reg_extended_1":
        return HistGradientBoostingRegressor(
            max_iter=160, learning_rate=0.06, max_leaf_nodes=31,
            max_depth=7, l2_regularization=1, early_stopping=True,
            random_state=SEED,
        )
    if name == "hgb_reg_extended_2":
        return HistGradientBoostingRegressor(
            max_iter=220, learning_rate=0.04, max_leaf_nodes=20,
            max_depth=6, l2_regularization=3, early_stopping=True,
            random_state=SEED,
        )
    if name == "lightgbm_reg_1":
        return LGBMRegressor(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            max_depth=-1, reg_lambda=1, min_child_samples=25,
            colsample_bytree=0.9, random_state=SEED, n_jobs=4, verbosity=-1,
        )
    if name == "lightgbm_reg_2":
        return LGBMRegressor(
            n_estimators=450, learning_rate=0.035, num_leaves=15,
            max_depth=7, reg_lambda=3, min_child_samples=20,
            colsample_bytree=0.9, random_state=SEED, n_jobs=4, verbosity=-1,
        )
    if name == "catboost_reg_1":
        return CatBoostRegressor(
            iterations=450, depth=6, learning_rate=0.055, l2_leaf_reg=3,
            loss_function="RMSE", random_seed=SEED, thread_count=4,
            verbose=False, allow_writing_files=False,
        )
    if name == "catboost_reg_2":
        return CatBoostRegressor(
            iterations=600, depth=5, learning_rate=0.045, l2_leaf_reg=5,
            loss_function="RMSE", random_seed=SEED, thread_count=4,
            verbose=False, allow_writing_files=False,
        )
    if name == "hgb_cls_extended_1":
        return HistGradientBoostingClassifier(
            max_iter=160, learning_rate=0.06, max_leaf_nodes=31,
            max_depth=7, l2_regularization=1, class_weight="balanced",
            early_stopping=True, random_state=SEED,
        )
    if name == "hgb_cls_extended_2":
        return HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=20,
            max_depth=6, l2_regularization=3,
            class_weight=None,
            early_stopping=True, random_state=SEED,
        )
    if name == "lightgbm_cls_1":
        return LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=15,
            max_depth=7, reg_lambda=2, min_child_samples=25,
            class_weight="balanced", random_state=SEED, n_jobs=4,
            verbosity=-1,
        )
    if name == "lightgbm_cls_2":
        return LGBMClassifier(
            n_estimators=400, learning_rate=0.04, num_leaves=31,
            max_depth=8, reg_lambda=3, min_child_samples=20,
            class_weight=None,
            random_state=SEED, n_jobs=4, verbosity=-1,
        )
    if name == "catboost_cls_1":
        return CatBoostClassifier(
            iterations=450, depth=6, learning_rate=0.05, l2_leaf_reg=3,
            loss_function="MultiClass", auto_class_weights="Balanced",
            random_seed=SEED, thread_count=4,
            verbose=False, allow_writing_files=False,
        )
    raise ValueError(f"Unknown candidate: {name}")


SPECS = [
    {"name": "baseline_hgb_reg", "task": "regression", "features": "phase2"},
    *({"name": name, "task": "regression", "features": "extended"} for name in (
        "hgb_reg_extended_1", "hgb_reg_extended_2", "lightgbm_reg_1",
        "lightgbm_reg_2", "catboost_reg_1", "catboost_reg_2",
    )),
    {"name": "baseline_hgb_cls", "task": "classification", "features": "phase2"},
    *({"name": name, "task": "classification", "features": "extended"} for name in (
        "hgb_cls_extended_1", "hgb_cls_extended_2", "lightgbm_cls_1",
        "lightgbm_cls_2", "catboost_cls_1",
    )),
]


def make_candidate(spec):
    if spec["features"] == "phase2":
        baseline_name = "hist_gradient_boosting"
        if spec["task"] == "classification":
            baseline_name += "_balanced"
        return make_baseline_pipeline(spec["task"], baseline_name, True)
    preprocess = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC_COLUMNS + EXTRA_NUMERIC),
        ("categorical", OneHotEncoder(
            handle_unknown="infrequent_if_exist", min_frequency=40,
            sparse_output=False,
        ), CATEGORICAL_COLUMNS + EXTRA_CATEGORICAL),
    ], sparse_threshold=0)
    return Pipeline([
        ("features", ExtendedFeatureBuilder()),
        ("preprocess", preprocess),
        ("model", model_for(spec)),
    ])


def adjusted_predictions(pipeline, probabilities, low_multiplier, high_multiplier):
    classes = np.asarray(pipeline.named_steps["model"].classes_)
    multiplier = np.ones(len(classes))
    multiplier[classes == "Low"] = low_multiplier
    multiplier[classes == "High"] = high_multiplier
    return classes[np.argmax(probabilities * multiplier, axis=1)]


def score_predictions(task, truth, prediction):
    if task == "regression":
        prediction = np.maximum(0, np.expm1(prediction))
        return {
            "rmsle": round(root_mean_squared_log_error(truth, prediction), 5),
            "mae": round(mean_absolute_error(truth, prediction), 2),
        }
    report = classification_report(
        truth, prediction, labels=LABELS, output_dict=True, zero_division=0
    )
    return {
        "macro_f1": round(f1_score(truth, prediction, labels=LABELS, average="macro"), 5),
        "per_class": {
            label: {
                "precision": round(report[label]["precision"], 5),
                "recall": round(report[label]["recall"], 5),
                "f1": round(report[label]["f1-score"], 5),
                "support": int(report[label]["support"]),
            } for label in LABELS
        },
        "confusion_matrix": confusion_matrix(truth, prediction, labels=LABELS).tolist(),
    }


def fit_and_score(spec, X_fit, y_fit, X_eval, y_eval, multipliers=(1.0, 1.0)):
    pipeline = make_candidate(spec)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        start = time.perf_counter()
        pipeline.fit(X_fit, y_fit)
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        if spec["task"] == "classification":
            probabilities = pipeline.predict_proba(X_eval)
            prediction = adjusted_predictions(pipeline, probabilities, *multipliers)
        else:
            probabilities = None
            prediction = pipeline.predict(X_eval)
        predict_seconds = time.perf_counter() - start
    result = {
        "name": spec["name"], "task": spec["task"],
        "features": spec["features"],
        "fit_seconds": round(fit_seconds, 3),
        "predict_seconds": round(predict_seconds, 3),
        "feature_count": len(pipeline.named_steps["preprocess"].get_feature_names_out()),
        "warnings": [str(item.message) for item in caught],
        **score_predictions(spec["task"], y_eval, prediction),
    }
    return pipeline, probabilities, result


def threshold_search(pipeline, probabilities, truth):
    choices = (0.6, 0.75, 0.9, 1.0, 1.1, 1.25)
    best = {"low": 1.0, "high": 1.0, "macro_f1": -1.0}
    for low in choices:
        for high in choices:
            prediction = adjusted_predictions(pipeline, probabilities, low, high)
            score = f1_score(truth, prediction, labels=LABELS, average="macro")
            if score > best["macro_f1"]:
                best = {"low": low, "high": high, "macro_f1": round(score, 5)}
    return best


def partition(index, target=None):
    development, remaining = train_test_split(
        index, test_size=0.30, random_state=SEED,
        stratify=target if target is not None else None,
    )
    remaining_target = target.iloc[remaining] if target is not None else None
    holdout_a, holdout_b = train_test_split(
        remaining, test_size=0.50, random_state=2026,
        stratify=remaining_target if remaining_target is not None else None,
    )
    development_target = target.iloc[development] if target is not None else None
    fit, tune = train_test_split(
        development, test_size=0.20, random_state=SEED,
        stratify=development_target if development_target is not None else None,
    )
    assert len(set(fit) & set(tune)) == 0
    assert len(set(development) & set(holdout_a)) == 0
    assert len(set(development) & set(holdout_b)) == 0
    assert len(set(holdout_a) & set(holdout_b)) == 0
    return development, fit, tune, holdout_a, holdout_b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_file")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    data = pd.read_csv(args.train_file)
    assert data[["revenue", "rating"]].notna().all().all()
    assert data["revenue"].ge(0).all()
    X = data.drop(columns=["imdb_id", "revenue", "rating"])
    assert not {"imdb_id", "revenue", "rating"} & set(X.columns)
    index = np.arange(len(data))
    partitions = {
        "regression": partition(index),
        "classification": partition(index, data["rating"]),
    }
    for task, (development, fit, tune, holdout_a, holdout_b) in partitions.items():
        print("PARTITION", task, [len(x) for x in (development, fit, tune, holdout_a, holdout_b)], flush=True)

    def target(task, idx):
        values = data["revenue"].iloc[idx] if task == "regression" else data["rating"].iloc[idx]
        return np.log1p(values) if task == "regression" and idx is not None else values

    tune_runs = []
    fitted = {}
    for spec in SPECS:
        task = spec["task"]
        _, fit, tune, _, _ = partitions[task]
        y_fit = target(task, fit)
        y_tune = data["revenue"].iloc[tune] if task == "regression" else target(task, tune)
        pipeline, probabilities, result = fit_and_score(
            spec, X.iloc[fit], y_fit, X.iloc[tune], y_tune
        )
        tune_runs.append(result)
        if task == "classification":
            fitted[spec["name"]] = (pipeline, probabilities)
        print("TUNE", json.dumps(result, ensure_ascii=False), flush=True)

    best_reg = min(
        (run for run in tune_runs if run["task"] == "regression"),
        key=lambda run: run["rmsle"],
    )
    best_cls = max(
        (run for run in tune_runs if run["task"] == "classification"),
        key=lambda run: run["macro_f1"],
    )
    cls_pipeline, cls_probabilities = fitted[best_cls["name"]]
    cls_tune = partitions["classification"][2]
    threshold = threshold_search(
        cls_pipeline, cls_probabilities, data["rating"].iloc[cls_tune]
    )
    # Keep threshold adjustment only if it improves tune F1 by at least 0.003.
    if threshold["macro_f1"] < best_cls["macro_f1"] + 0.003:
        threshold = {"low": 1.0, "high": 1.0, "macro_f1": best_cls["macro_f1"]}
    print("SELECTED", best_reg["name"], best_cls["name"], threshold, flush=True)

    holdouts = []
    for task, names in (
        ("regression", ["baseline_hgb_reg", best_reg["name"]]),
        ("classification", ["baseline_hgb_cls", best_cls["name"]]),
    ):
        development, _, _, holdout_a, holdout_b = partitions[task]
        for name in dict.fromkeys(names):
            spec = next(item for item in SPECS if item["name"] == name)
            multipliers = (
                (threshold["low"], threshold["high"])
                if task == "classification" and name == best_cls["name"]
                else (1.0, 1.0)
            )
            pipeline = make_candidate(spec)
            start_fit = time.perf_counter()
            pipeline.fit(X.iloc[development], target(task, development))
            fit_seconds = time.perf_counter() - start_fit
            for label, holdout in (("A", holdout_a), ("B", holdout_b)):
                start_predict = time.perf_counter()
                if task == "regression":
                    prediction = pipeline.predict(X.iloc[holdout])
                    truth = data["revenue"].iloc[holdout]
                else:
                    probabilities = pipeline.predict_proba(X.iloc[holdout])
                    prediction = adjusted_predictions(pipeline, probabilities, *multipliers)
                    truth = data["rating"].iloc[holdout]
                predict_seconds = time.perf_counter() - start_predict
                result = {
                    "name": name, "task": task, "holdout": label,
                    "holdout_rows": len(holdout),
                    "fit_seconds": round(fit_seconds, 3),
                    "predict_seconds": round(predict_seconds, 3),
                    "multipliers": multipliers,
                    **score_predictions(task, truth, prediction),
                }
                holdouts.append(result)
                print("HOLDOUT", json.dumps(result, ensure_ascii=False), flush=True)

    cls_fit = partitions["classification"][1]
    source = data.iloc[cls_fit]
    rating_counts = source.groupby("vote_average")["rating"].nunique()
    pair_counts = source.groupby(["vote_average", "vote_count"])["rating"].nunique()
    leakage_probe = {
        "same_vote_average_multiple_labels": int((rating_counts > 1).sum()),
        "rows_with_ambiguous_vote_average": int(source["vote_average"].isin(rating_counts[rating_counts > 1].index).sum()),
        "same_vote_average_and_vote_count_multiple_labels": int((pair_counts > 1).sum()),
        "rating_counts_when_vote_average_zero": source.loc[source["vote_average"].eq(0), "rating"].value_counts().to_dict(),
    }
    output = {
        "random_state": SEED,
        "secondary_partition_seed": 2026,
        "partition_sizes": {
            task: dict(zip(("development", "fit", "tune", "holdout_a", "holdout_b"),
                           (len(x) for x in parts)))
            for task, parts in partitions.items()
        },
        "tune_runs": tune_runs,
        "selected_regression": best_reg["name"],
        "selected_classification": best_cls["name"],
        "selected_classification_threshold": threshold,
        "holdouts": holdouts,
        "leakage_probe": leakage_probe,
        "total_seconds": round(time.perf_counter() - start, 3),
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print("TOTAL_SECONDS", output["total_seconds"], flush=True)
    print("LEAKAGE_PROBE", json.dumps(leakage_probe), flush=True)


if __name__ == "__main__":
    main()
