"""Refit Stage 1 demand models on 2010-2014, preserving 2014 choices.

Run from the kit root: python src/freeze_stage1_demand.py
The 2010-2013 LightGBM is also saved for later 2014 out-of-sample errors.
This script performs no hyperparameter search and reads no target day after 2014.
"""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import dayahead as da  # noqa: E402
from src.stage1_demand import (  # noqa: E402
    ENGINEERED_WEATHER_FEATURES,
    FEATURE_SETS,
    SELECTED_LIGHTGBM_FEATURE_SET,
    SELECTED_LIGHTGBM_PARAMS,
    SELECTED_RIDGE_ALPHA,
    SELECTED_RIDGE_FEATURE_SET,
    lightgbm_model,
    make_day_example,
    regression_metrics,
    ridge_model,
)


ARTIFACT_DIR = ROOT / "artifacts" / "stage1_demand"
RESULTS_DIR = ROOT / "results"
DATA_END_STAMP = pd.Timestamp("2015-01-01 00:00:00")


def _load_through_2014(data_path: Path) -> pd.DataFrame:
    """Read exactly the fixed dataset's 2010-2014 rows, never 2015+ days."""
    first_day = pd.Timestamp("2010-01-01")
    after_last_day = pd.Timestamp("2015-01-01")
    expected_rows = (after_last_day - first_day).days * da.N_PERIODS
    df = pd.read_csv(
        data_path, parse_dates=["timestamp"], index_col="timestamp", nrows=expected_rows
    ).sort_index()
    if (len(df) != expected_rows
            or df.index.min() != first_day + pd.Timedelta("30min")
            or df.index.max() != DATA_END_STAMP
            or da.market_day(df.index).max() != pd.Timestamp("2014-12-31")):
        raise ValueError("unexpected 2010-2014 rows in the released dataset")
    return df


def _training_record(target_days, rows):
    return {
        "first_target_market_day": str(target_days.min().date()),
        "last_target_market_day": str(target_days.max().date()),
        "half_hour_rows": int(rows),
    }


def _save_and_verify(model, name, check_features):
    path = ARTIFACT_DIR / f"{name}.joblib"
    joblib.dump(model, path, compress=0)
    start = perf_counter()
    loaded = joblib.load(path)
    load_seconds = perf_counter() - start
    np.testing.assert_allclose(
        loaded.predict(check_features), model.predict(check_features), rtol=0, atol=0
    )
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "file_size_bytes": path.stat().st_size,
        "load_time_seconds": round(load_seconds, 6),
    }


def freeze(data_path: Path) -> dict:
    df = _load_through_2014(data_path)

    all_x, all_y = [], []
    baseline_1, baseline_7 = [], []
    for target_day in da.complete_days(df):
        if target_day < pd.Timestamp("2010-01-02") or target_day.year > 2014:
            continue
        x, y, history, weather_next = make_day_example(df, target_day)
        all_x.append(x)
        all_y.append(y)
        if target_day.year == 2014:
            baseline_1.append(da.baseline(history, weather_next, 1)["nsw_demand_mw"])
            baseline_7.append(da.baseline(history, weather_next, 7)["nsw_demand_mw"])

    x = pd.concat(all_x)
    y = pd.concat(all_y)
    target_days = da.market_day(x.index)
    pre_2014 = target_days.year <= 2013
    in_2014 = target_days.year == 2014
    if not (pre_2014.any() and in_2014.any() and in_2014.sum() == 365 * 48):
        raise ValueError("unexpected Stage 1 training or validation range")

    ridge_columns = FEATURE_SETS[SELECTED_RIDGE_FEATURE_SET]
    lightgbm_columns = FEATURE_SETS[SELECTED_LIGHTGBM_FEATURE_SET]
    if set(lightgbm_columns) & set(ENGINEERED_WEATHER_FEATURES):
        raise ValueError("selected LightGBM includes engineered temperature features")
    params = SELECTED_LIGHTGBM_PARAMS
    selected_lightgbm = lightgbm_model(
        params["n_estimators"], params["learning_rate"], params["num_leaves"]
    )
    if any(selected_lightgbm.get_params()[key] != value for key, value in params.items()):
        raise ValueError("LightGBM factory no longer matches the selected parameters")
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # These pre-refit scores use 2014 only as holdout. No 2014 labels enter
    # either model until the two frozen fits below.
    ridge_pre_refit = ridge_model(SELECTED_RIDGE_ALPHA)
    ridge_pre_refit.fit(x.loc[pre_2014, ridge_columns], y.loc[pre_2014])
    ridge_2014 = regression_metrics(
        y.loc[in_2014], ridge_pre_refit.predict(x.loc[in_2014, ridge_columns])
    )
    lightgbm_pre_refit = selected_lightgbm
    lightgbm_pre_refit.fit(x.loc[pre_2014, lightgbm_columns], y.loc[pre_2014])
    lightgbm_2014 = regression_metrics(
        y.loc[in_2014], lightgbm_pre_refit.predict(x.loc[in_2014, lightgbm_columns])
    )

    ridge_frozen = ridge_model(SELECTED_RIDGE_ALPHA)
    ridge_frozen.fit(x.loc[:, ridge_columns], y)
    lightgbm_frozen = lightgbm_model(
        params["n_estimators"], params["learning_rate"], params["num_leaves"]
    )
    lightgbm_frozen.fit(x.loc[:, lightgbm_columns], y)

    check_ridge = x.loc[in_2014, ridge_columns].iloc[:48]
    check_lightgbm = x.loc[in_2014, lightgbm_columns].iloc[:48]
    ridge_artifact = _save_and_verify(ridge_frozen, "ridge_frozen_2010_2014", check_ridge)
    lightgbm_artifact = _save_and_verify(
        lightgbm_frozen, "lightgbm_frozen_2010_2014", check_lightgbm
    )
    pre_refit_artifact = _save_and_verify(
        lightgbm_pre_refit, "lightgbm_selected_2010_2013", check_lightgbm
    )

    def record(algorithm, feature_set, columns, hyperparameters, training, artifact, validation):
        return {
            "algorithm": algorithm,
            "feature_set": feature_set,
            "number_of_features": len(columns),
            "feature_names": list(columns),
            "hyperparameters": hyperparameters,
            "training": training,
            "validation_2014_before_refit": {
                "mape_percent": validation[0], "mae_mw": validation[1]
            },
            "artifact": artifact,
        }

    train_pre_2014 = _training_record(target_days[pre_2014], pre_2014.sum())
    train_through_2014 = _training_record(target_days, len(x))
    metadata = {
        "schema_version": 1,
        "selection_period": {
            "training_target_market_days": "2010-01-02 through 2013-12-31",
            "validation_target_market_days": "2014-01-01 through 2014-12-31",
            "selection_metric": "2014 MAPE; MAE tie-break",
            "latest_market_day_used_for_refit": "2014-12-31",
        },
        "selected_demand_model": "lightgbm_frozen_2010_2014",
        "engineered_temperature_features_excluded_from_selected_lightgbm": list(
            ENGINEERED_WEATHER_FEATURES
        ),
        "official_2014_baselines": {
            "yesterday": dict(zip(("mape_percent", "mae_mw"), regression_metrics(
                y.loc[in_2014], pd.concat(baseline_1)
            ))),
            "last_week": dict(zip(("mape_percent", "mae_mw"), regression_metrics(
                y.loc[in_2014], pd.concat(baseline_7)
            ))),
        },
        "models": {
            "ridge_frozen_2010_2014": record(
                "Ridge", SELECTED_RIDGE_FEATURE_SET, ridge_columns,
                {"alpha": SELECTED_RIDGE_ALPHA, "preprocessing": "StandardScaler"},
                train_through_2014, ridge_artifact, ridge_2014,
            ),
            "lightgbm_frozen_2010_2014": record(
                "LGBMRegressor", SELECTED_LIGHTGBM_FEATURE_SET, lightgbm_columns,
                params, train_through_2014, lightgbm_artifact, lightgbm_2014,
            ),
            "lightgbm_selected_2010_2013": record(
                "LGBMRegressor", SELECTED_LIGHTGBM_FEATURE_SET, lightgbm_columns,
                params, train_pre_2014, pre_refit_artifact, lightgbm_2014,
            ),
        },
        "load_time_method": "joblib.load in the training process, imports already loaded",
        "environment_versions": {
            "python": sys.version.split()[0],
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "scikit-learn": version("scikit-learn"),
            "lightgbm": version("lightgbm"),
            "joblib": version("joblib"),
            "holidays": version("holidays"),
        },
    }
    json_path = RESULTS_DIR / "stage1_selection.json"
    json_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    _write_markdown(metadata, RESULTS_DIR / "stage1_selection.md")
    return metadata


def _write_markdown(metadata: dict, path: Path) -> None:
    models = metadata["models"]
    lines = [
        "# Stage 1 demand selection",
        "",
        "- Selection train target days: 2010-01-02 to 2013-12-31",
        "- Validation target days: 2014-01-01 to 2014-12-31",
        "- Frozen refit target days: 2010-01-02 to 2014-12-31",
        "- Selected model: `lightgbm_frozen_2010_2014`",
        "- Selected feature set: `lag + weather + calendar + interstate`",
        "- Selected LightGBM parameters: `n_estimators=600, learning_rate=0.05, "
        "num_leaves=31, max_depth=8, min_child_samples=30, random_state=9417, n_jobs=2`",
        "- Ridge parameters: `alpha=100`, `StandardScaler`",
        "",
        "## 2014 holdout results before refit",
        "",
        "| Model | MAPE (%) | MAE (MW) |",
        "| --- | ---: | ---: |",
    ]
    baselines = metadata["official_2014_baselines"]
    for label, metrics in (("Yesterday baseline", baselines["yesterday"]),
                           ("Last-week baseline", baselines["last_week"])):
        lines.append(f"| {label} | {metrics['mape_percent']:.4f} | {metrics['mae_mw']:.2f} |")
    for key in ("ridge_frozen_2010_2014", "lightgbm_frozen_2010_2014"):
        metrics = models[key]["validation_2014_before_refit"]
        lines.append(
            f"| {key} | {metrics['mape_percent']:.4f} | {metrics['mae_mw']:.2f} |"
        )
    lines.extend([
        "",
        "## Saved models",
        "",
        "| ID | Training target days | Rows | Features | Size (bytes) | Load (s) | Path |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ])
    for key, item in models.items():
        training = item["training"]
        artifact = item["artifact"]
        lines.append(
            f"| {key} | {training['first_target_market_day']} to "
            f"{training['last_target_market_day']} | {training['half_hour_rows']} | "
            f"{item['number_of_features']} | {artifact['file_size_bytes']} | "
            f"{artifact['load_time_seconds']:.6f} | `{artifact['path']}` |"
        )
    lines.extend([
        "",
        "## Exact feature names",
        "",
        "### Selected LightGBM (30)",
        "",
        *[f"- `{name}`" for name in models["lightgbm_frozen_2010_2014"]["feature_names"]],
        "",
        "### Ridge (34)",
        "",
        *[f"- `{name}`" for name in models["ridge_frozen_2010_2014"]["feature_names"]],
        "",
        "### Excluded from selected LightGBM",
        "",
        *[f"- `{name}`" for name in metadata["engineered_temperature_features_excluded_from_selected_lightgbm"]],
        "",
        "- Load timing method: `joblib.load` in the training process, imports already loaded",
        "- Environment versions: " + ", ".join(
            f"`{name}={value}`" for name, value in metadata["environment_versions"].items()
        ),
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path,
        default=ROOT / "data" / "nem_weather_halfhourly_2010_2026.csv",
    )
    args = parser.parse_args()
    metadata = freeze(args.data)
    for name, model in metadata["models"].items():
        artifact = model["artifact"]
        print(f"{name}: {artifact['path']}, {artifact['file_size_bytes']} bytes, "
              f"load {artifact['load_time_seconds']:.6f} s")
    print("results/stage1_selection.json")
    print("results/stage1_selection.md")


if __name__ == "__main__":
    main()
