"""Train the selected movie models and write the required prediction files.

Usage: python3 student.py <train_file> <test_file>
"""

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "4")

import sys

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SEED = 42
RAW_FEATURES = [
    "title", "vote_average", "vote_count", "release_date", "runtime",
    "budget", "original_language", "overview", "popularity", "tagline",
    "genres", "production_companies", "production_countries",
    "spoken_languages", "cast", "director", "imdb_votes", "keywords",
]
NUMERIC_COLUMNS = [
    "budget_log1p", "budget_zero", "runtime", "invalid_runtime",
    "release_year", "release_month", "genre_count", "country_count",
    "company_count", "cast_count", "keyword_count", "overview_length",
    "tagline_length", "vote_average", "vote_count_log1p",
    "imdb_votes_log1p", "popularity_log1p", "title_length",
    "release_month_sin", "release_month_cos", "budget_per_runtime_log1p",
]
CATEGORICAL_COLUMNS = [
    "original_language", "genre_1", "genre_2", "country_1", "company_1",
    "genre_3", "country_2", "company_2", "lead_actor", "director",
    "spoken_language_1",
]


def split_values(series, separator=","):
    return series.fillna("").astype(str).map(
        lambda value: [part.strip() for part in value.split(separator) if part.strip()]
    )


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Create the fixed, row-level features selected in phase three."""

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
        cast = split_values(X["cast"])
        spoken = split_values(X["spoken_languages"])
        result["genre_count"] = genres.map(len)
        result["country_count"] = countries.map(len)
        result["company_count"] = companies.map(len)
        result["cast_count"] = cast.map(len)
        result["keyword_count"] = split_values(X["keywords"], "|").map(len)
        result["overview_length"] = X["overview"].fillna("").str.len()
        result["tagline_length"] = X["tagline"].fillna("").str.len()

        result["original_language"] = X["original_language"].fillna("Unknown")
        result["genre_1"] = genres.map(lambda values: values[0] if values else "Unknown")
        result["genre_2"] = genres.map(
            lambda values: values[1] if len(values) > 1 else "Unknown"
        )
        result["country_1"] = countries.map(
            lambda values: values[0] if values else "Unknown"
        )
        result["company_1"] = companies.map(
            lambda values: values[0] if values else "Unknown"
        )

        result["vote_average"] = pd.to_numeric(X["vote_average"], errors="coerce")
        for source, destination in (
            ("vote_count", "vote_count_log1p"),
            ("imdb_votes", "imdb_votes_log1p"),
            ("popularity", "popularity_log1p"),
        ):
            value = pd.to_numeric(X[source], errors="coerce")
            result[destination] = np.log1p(value.clip(lower=0))

        month = release_date.dt.month.astype(float)
        result["release_month_sin"] = np.sin(2 * np.pi * month / 12)
        result["release_month_cos"] = np.cos(2 * np.pi * month / 12)
        result["title_length"] = X["title"].fillna("").str.len()
        valid_runtime = runtime.where(runtime.between(1, 400))
        result["budget_per_runtime_log1p"] = np.log1p(
            budget.clip(lower=0) / valid_runtime
        )
        result["genre_3"] = genres.map(
            lambda values: values[2] if len(values) > 2 else "Unknown"
        )
        result["country_2"] = countries.map(
            lambda values: values[1] if len(values) > 1 else "Unknown"
        )
        result["company_2"] = companies.map(
            lambda values: values[1] if len(values) > 1 else "Unknown"
        )
        result["lead_actor"] = cast.map(
            lambda values: values[0] if values else "Unknown"
        )
        result["director"] = X["director"].fillna("Unknown")
        result["spoken_language_1"] = spoken.map(
            lambda values: values[0] if values else "Unknown"
        )
        return result


def make_pipeline(model):
    preprocess = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC_COLUMNS),
        ("categorical", OneHotEncoder(
            handle_unknown="infrequent_if_exist", min_frequency=40,
            sparse_output=False,
        ), CATEGORICAL_COLUMNS),
    ], sparse_threshold=0)
    return Pipeline([
        ("features", FeatureBuilder()),
        ("preprocess", preprocess),
        ("model", model),
    ])


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 student.py <train_file> <test_file>")
    train_file, test_file = sys.argv[1], sys.argv[2]
    train = pd.read_csv(train_file, usecols=RAW_FEATURES + ["revenue", "rating"])
    test = pd.read_csv(test_file, usecols=["imdb_id"] + RAW_FEATURES)
    X_train = train[RAW_FEATURES]
    X_test = test[RAW_FEATURES]

    regressor = make_pipeline(LGBMRegressor(
        n_estimators=300, learning_rate=0.05, num_leaves=31,
        max_depth=-1, reg_lambda=1, min_child_samples=25,
        colsample_bytree=0.9, random_state=SEED, n_jobs=4,
        verbosity=-1,
    ))
    regressor.fit(X_train, np.log1p(train["revenue"]))
    predicted_revenue = np.maximum(0, np.expm1(regressor.predict(X_test)))

    classifier = make_pipeline(LGBMClassifier(
        n_estimators=400, learning_rate=0.04, num_leaves=31,
        max_depth=8, reg_lambda=3, min_child_samples=20,
        class_weight=None, random_state=SEED, n_jobs=4,
        verbosity=-1,
    ))
    classifier.fit(X_train, train["rating"])
    probabilities = classifier.predict_proba(X_test)
    classes = np.asarray(classifier.named_steps["model"].classes_)
    multipliers = np.ones(len(classes))
    multipliers[classes == "Low"] = 1.10
    multipliers[classes == "High"] = 1.25
    predicted_rating = classes[np.argmax(probabilities * multipliers, axis=1)]

    if not np.isfinite(predicted_revenue).all() or (predicted_revenue < 0).any():
        raise ValueError("Revenue predictions must be finite and nonnegative")
    if not set(predicted_rating).issubset({"Low", "Medium", "High"}):
        raise ValueError("Unexpected rating prediction")
    if len(predicted_revenue) != len(test) or len(predicted_rating) != len(test):
        raise ValueError("Prediction row count does not match the test data")

    pd.DataFrame({
        "imdb_id": test["imdb_id"], "revenue": predicted_revenue,
    }).to_csv("student_regression.csv", index=False, encoding="utf-8")
    pd.DataFrame({
        "imdb_id": test["imdb_id"], "rating": predicted_rating,
    }).to_csv("student_classification.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
