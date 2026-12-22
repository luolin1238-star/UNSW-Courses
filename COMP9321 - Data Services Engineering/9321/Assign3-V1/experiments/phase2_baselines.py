"""Train-only baseline experiments for COMP9321 Assignment 3.

Usage: python experiments/phase2_baselines.py train.csv --output experiments/phase2_results.json
This script never reads the supplied test set or writes prediction CSV files.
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
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    root_mean_squared_log_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SEED = 42
LABELS = ["Low", "Medium", "High"]
NUMERIC_COLUMNS = [
    "budget_log1p", "budget_zero", "runtime", "invalid_runtime",
    "release_year", "release_month", "genre_count", "country_count",
    "company_count", "cast_count", "keyword_count", "overview_length",
    "tagline_length", "vote_average", "vote_count_log1p",
    "imdb_votes_log1p", "popularity_log1p",
]
CATEGORICAL_COLUMNS = [
    "original_language", "genre_1", "genre_2", "country_1", "company_1",
]
ENGAGEMENT_COLUMNS = [
    "vote_average", "vote_count_log1p", "imdb_votes_log1p", "popularity_log1p",
]
SOURCE_TO_FEATURE = {
    "vote_average": "vote_average",
    "vote_count": "vote_count_log1p",
    "imdb_votes": "imdb_votes_log1p",
    "popularity": "popularity_log1p",
}


def split_values(series, separator=","):
    return series.fillna("").astype(str).map(
        lambda value: [part.strip() for part in value.split(separator) if part.strip()]
    )


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Create deterministic row-level features without learning from validation data."""

    def __init__(self, include_engagement=True, excluded_engagement_field=None):
        self.include_engagement = include_engagement
        self.excluded_engagement_field = excluded_engagement_field

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        result = pd.DataFrame(index=X.index)
        budget = pd.to_numeric(X["budget"], errors="coerce")
        result["budget_log1p"] = np.log1p(budget.clip(lower=0))
        result["budget_zero"] = budget.eq(0).astype(int)

        runtime = pd.to_numeric(X["runtime"], errors="coerce")
        invalid_runtime = runtime.isna() | runtime.le(0) | runtime.gt(400)
        result["runtime"] = runtime.mask(invalid_runtime)
        result["invalid_runtime"] = invalid_runtime.astype(int)

        release_date = pd.to_datetime(X["release_date"], errors="coerce")
        result["release_year"] = release_date.dt.year.astype(float)
        result["release_month"] = release_date.dt.month.astype(float)

        genres = split_values(X["genres"])
        countries = split_values(X["production_countries"])
        companies = split_values(X["production_companies"])
        result["genre_count"] = genres.map(len)
        result["country_count"] = countries.map(len)
        result["company_count"] = companies.map(len)
        result["cast_count"] = split_values(X["cast"]).map(len)
        result["keyword_count"] = split_values(X["keywords"], "|").map(len)
        result["overview_length"] = X["overview"].fillna("").str.len()
        result["tagline_length"] = X["tagline"].fillna("").str.len()

        result["original_language"] = X["original_language"].fillna("Unknown")
        result["genre_1"] = genres.map(lambda values: values[0] if values else "Unknown")
        result["genre_2"] = genres.map(lambda values: values[1] if len(values) > 1 else "Unknown")
        result["country_1"] = countries.map(lambda values: values[0] if values else "Unknown")
        result["company_1"] = companies.map(lambda values: values[0] if values else "Unknown")

        if self.include_engagement:
            if self.excluded_engagement_field != "vote_average":
                result["vote_average"] = pd.to_numeric(X["vote_average"], errors="coerce")
            for source, destination in (
                ("vote_count", "vote_count_log1p"),
                ("imdb_votes", "imdb_votes_log1p"),
                ("popularity", "popularity_log1p"),
            ):
                if source == self.excluded_engagement_field:
                    continue
                value = pd.to_numeric(X[source], errors="coerce")
                result[destination] = np.log1p(value.clip(lower=0))
        return result


def make_pipeline(task, model_name, include_engagement, excluded_engagement_field=None):
    removed_feature = SOURCE_TO_FEATURE.get(excluded_engagement_field)
    numeric = [
        name for name in NUMERIC_COLUMNS
        if (include_engagement or name not in ENGAGEMENT_COLUMNS) and name != removed_feature
    ]
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), numeric),
            ("categorical", OneHotEncoder(
                handle_unknown="infrequent_if_exist", min_frequency=40, sparse_output=False
            ), CATEGORICAL_COLUMNS),
        ],
        sparse_threshold=0,
    )
    if task == "regression":
        model = (
            Ridge(alpha=20.0, solver="lsqr") if model_name == "ridge"
            else HistGradientBoostingRegressor(
                max_iter=100, max_leaf_nodes=31, learning_rate=0.08,
                early_stopping=True, random_state=SEED,
            )
        )
    elif model_name == "logistic":
        model = LogisticRegression(max_iter=250, tol=1e-3, random_state=SEED)
    elif model_name == "logistic_balanced":
        model = LogisticRegression(
            max_iter=250, tol=1e-3, class_weight="balanced", random_state=SEED
        )
    else:
        model = HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=31, learning_rate=0.08,
            class_weight="balanced", early_stopping=True, random_state=SEED,
        )
    return Pipeline([
        ("features", FeatureBuilder(
            include_engagement=include_engagement,
            excluded_engagement_field=excluded_engagement_field,
        )),
        ("preprocess", preprocess),
        ("model", model),
    ])


def run_fit(task, model_name, include_engagement, X_train, X_valid, y_train, y_valid,
            excluded_engagement_field=None):
    pipeline = make_pipeline(
        task, model_name, include_engagement, excluded_engagement_field
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        prediction = pipeline.predict(X_valid)
        predict_seconds = time.perf_counter() - start

    result = {
        "task": task,
        "model": model_name,
        "engagement_fields": (
            f"without_{excluded_engagement_field}" if excluded_engagement_field
            else "included" if include_engagement else "excluded"
        ),
        "fit_seconds": round(fit_seconds, 3),
        "predict_seconds": round(predict_seconds, 3),
        "transformed_feature_count": len(pipeline.named_steps["preprocess"].get_feature_names_out()),
        "warnings": [str(item.message) for item in caught],
    }
    if task == "regression":
        prediction = np.maximum(0, np.expm1(prediction))
        result["rmsle"] = round(root_mean_squared_log_error(y_valid, prediction), 5)
        result["mae"] = round(mean_absolute_error(y_valid, prediction), 2)
    else:
        result["macro_f1"] = round(f1_score(y_valid, prediction, labels=LABELS, average="macro"), 5)
        report = classification_report(
            y_valid, prediction, labels=LABELS, output_dict=True, zero_division=0
        )
        result["per_class"] = {
            label: {
                "precision": round(report[label]["precision"], 5),
                "recall": round(report[label]["recall"], 5),
                "f1": round(report[label]["f1-score"], 5),
                "support": int(report[label]["support"]),
            }
            for label in LABELS
        }
        result["confusion_matrix"] = confusion_matrix(
            y_valid, prediction, labels=LABELS
        ).tolist()
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_file")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    experiment_start = time.perf_counter()

    train = pd.read_csv(args.train_file)
    required = {"imdb_id", "revenue", "rating", *ENGAGEMENT_COLUMNS[:1],
                "vote_count", "imdb_votes", "popularity"}
    if not required.issubset(train.columns):
        raise ValueError(f"Missing required columns: {required - set(train.columns)}")
    if train[["revenue", "rating"]].isna().any().any():
        raise ValueError("Training targets contain missing values")
    if (train["revenue"] < 0).any():
        raise ValueError("RMSLE requires nonnegative revenue")
    X = train.drop(columns=["imdb_id", "revenue", "rating"])
    indices = np.arange(len(train))
    reg_train, reg_valid = train_test_split(indices, test_size=0.2, random_state=SEED)
    cls_train, cls_valid = train_test_split(
        indices, test_size=0.2, random_state=SEED, stratify=train["rating"]
    )

    # If one exact vote_average value has multiple labels, it cannot alone
    # define a deterministic rating label mapping in this training fold.
    vote_rating = train.iloc[cls_train].groupby("vote_average")["rating"].nunique()
    ambiguous_votes = vote_rating[vote_rating > 1].index
    relationship = {
        "training_fold_distinct_vote_averages": int(len(vote_rating)),
        "values_with_multiple_rating_labels": int(len(ambiguous_votes)),
        "rows_at_ambiguous_values": int(train.iloc[cls_train]["vote_average"].isin(ambiguous_votes).sum()),
        "rating_vote_average_medians": train.iloc[cls_train].groupby("rating")["vote_average"].median().to_dict(),
    }
    results = []
    for include_engagement in (False, True):
        for model_name in ("ridge", "hist_gradient_boosting"):
            results.append(run_fit(
                "regression", model_name, include_engagement,
                X.iloc[reg_train], X.iloc[reg_valid],
                np.log1p(train["revenue"].iloc[reg_train]), train["revenue"].iloc[reg_valid],
            ))
        for model_name in ("logistic", "logistic_balanced", "hist_gradient_boosting_balanced"):
            results.append(run_fit(
                "classification", model_name, include_engagement,
                X.iloc[cls_train], X.iloc[cls_valid],
                train["rating"].iloc[cls_train], train["rating"].iloc[cls_valid],
            ))
    for excluded_field in SOURCE_TO_FEATURE:
        results.append(run_fit(
            "regression", "hist_gradient_boosting", True,
            X.iloc[reg_train], X.iloc[reg_valid],
            np.log1p(train["revenue"].iloc[reg_train]), train["revenue"].iloc[reg_valid],
            excluded_engagement_field=excluded_field,
        ))
        results.append(run_fit(
            "classification", "hist_gradient_boosting_balanced", True,
            X.iloc[cls_train], X.iloc[cls_valid],
            train["rating"].iloc[cls_train], train["rating"].iloc[cls_valid],
            excluded_engagement_field=excluded_field,
        ))
    output = {
        "random_state": SEED,
        "validation_fraction": 0.2,
        "regression_train_rows": len(reg_train),
        "regression_validation_rows": len(reg_valid),
        "classification_train_rows": len(cls_train),
        "classification_validation_rows": len(cls_valid),
        "class_order": LABELS,
        "engagement_fields": ["vote_average", "vote_count", "imdb_votes", "popularity"],
        "vote_average_relationship": relationship,
        "runs": results,
        "total_seconds": round(time.perf_counter() - experiment_start, 3),
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print("TOTAL_SECONDS", output["total_seconds"], flush=True)
    print("VOTE_AVERAGE_RELATIONSHIP", json.dumps(relationship), flush=True)


if __name__ == "__main__":
    main()
