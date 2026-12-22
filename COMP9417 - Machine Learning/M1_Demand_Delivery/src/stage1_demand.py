"""Stage 1 NSW demand comparison: 2010-2013 training, 2014 validation.

Run from the kit root: python src/stage1_demand.py
"""

import argparse
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import dayahead as da  # noqa: E402
from src.demand_features import FEATURE_NAMES, build_demand_features  # noqa: E402


ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
LGBM_CANDIDATES = tuple(product((300, 600), (0.03, 0.05), (15, 31)))

# Each step adds one group to the preceding set. The final step adds
# engineered Sydney temperature terms to the raw forecast-day weather.
LAG_FEATURES = tuple(name for name in FEATURE_NAMES if name.startswith("nsw_demand_"))
RAW_WEATHER_FEATURES = tuple(da.WEATHER_COLS)
CALENDAR_FEATURES = (
    "target_halfhour", "day_of_week", "is_weekend", "halfhour_sin",
    "halfhour_cos", "day_of_year_sin", "day_of_year_cos",
    "is_nsw_public_holiday",
)
INTERSTATE_FEATURES = ("vic_demand_d_same_period", "qld_demand_d_same_period")
ENGINEERED_WEATHER_FEATURES = (
    "syd_temp_squared", "syd_cooling_degrees_25",
    "syd_heating_degrees_18", "syd_temp_t_minus_d_same_period",
)
FEATURE_SETS = {
    "lag-only": LAG_FEATURES,
    "lag + weather": LAG_FEATURES + RAW_WEATHER_FEATURES,
    "lag + weather + calendar": LAG_FEATURES + RAW_WEATHER_FEATURES + CALENDAR_FEATURES,
    "lag + weather + calendar + interstate": (
        LAG_FEATURES + RAW_WEATHER_FEATURES + CALENDAR_FEATURES + INTERSTATE_FEATURES
    ),
    "full feature set": (
        LAG_FEATURES + RAW_WEATHER_FEATURES + CALENDAR_FEATURES
        + INTERSTATE_FEATURES + ENGINEERED_WEATHER_FEATURES
    ),
}
assert len(FEATURE_SETS["full feature set"]) == len(FEATURE_NAMES)
assert set(FEATURE_SETS["full feature set"]) == set(FEATURE_NAMES)

# Fixed after the 2014 Stage 1 comparison. Freeze scripts must not search again.
SELECTED_RIDGE_ALPHA = 100.0
SELECTED_RIDGE_FEATURE_SET = "full feature set"
SELECTED_LIGHTGBM_FEATURE_SET = "lag + weather + calendar + interstate"
SELECTED_LIGHTGBM_PARAMS = {
    "n_estimators": 600,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": 8,
    "min_child_samples": 30,
    "random_state": 9417,
    "n_jobs": 2,
}


def regression_metrics(truth, prediction):
    """Score deployable demand predictions with the official metrics."""
    prediction = np.clip(prediction, 0.0, 20000.0)
    return da.mape(truth, prediction), da.mae(truth, prediction)


def ridge_model(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def lightgbm_model(n_estimators, learning_rate, num_leaves):
    return LGBMRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        max_depth=8,
        min_child_samples=30,
        random_state=9417,
        n_jobs=2,
        importance_type="gain",
        verbosity=-1,
    )


def make_day_example(df: pd.DataFrame, target_day: pd.Timestamp):
    """Use the official day-ahead inputs and target, with a 28-day source window."""
    target_day = pd.Timestamp(target_day)
    start = target_day - pd.Timedelta(days=28) + pd.Timedelta("30min")
    end = target_day + pd.Timedelta(days=1)
    window = df.loc[start:end]
    history, weather_next = da.make_inputs(window, target_day)
    features = build_demand_features(history, weather_next)
    truth = da.targets(window, target_day)["nsw_demand_mw"]
    return features, truth, history, weather_next


def run_stage1(data_path: Path) -> None:
    df = da.load_dataset(data_path)
    # All later years are excluded before feature construction or model fitting.
    df = df.loc[: pd.Timestamp("2015-01-01 00:00:00")]
    all_x, all_y = [], []
    baseline_truth, baseline_1, baseline_7 = [], [], []

    for target_day in da.complete_days(df):
        if target_day <= pd.Timestamp("2010-01-01") or target_day.year > 2014:
            continue
        x, y, history, weather_next = make_day_example(df, target_day)
        all_x.append(x)
        all_y.append(y)
        if target_day.year == 2014:
            baseline_truth.append(y)
            baseline_1.append(da.baseline(history, weather_next, lag_days=1)["nsw_demand_mw"])
            baseline_7.append(da.baseline(history, weather_next, lag_days=7)["nsw_demand_mw"])

    x = pd.concat(all_x)
    y = pd.concat(all_y)
    years = da.market_day(x.index).year
    train = years <= 2013
    valid = years == 2014
    x_train, y_train = x.loc[train], y.loc[train]
    x_valid, y_valid = x.loc[valid], y.loc[valid]
    assert tuple(x.columns) == FEATURE_NAMES
    assert x_train.index.max() < x_valid.index.min()

    print(f"Features: {len(FEATURE_NAMES)}")
    print(f"Training: {len(x_train)} half-hours; validation: {len(x_valid)} half-hours")
    truth = pd.concat(baseline_truth)
    baseline_results = {}
    for label, chunks in (
        ("Same half-hour yesterday", baseline_1),
        ("Same half-hour last week", baseline_7),
    ):
        prediction = pd.concat(chunks)
        baseline_results[label] = (da.mape(truth, prediction), da.mae(truth, prediction))

    ridge_results = []
    print("\nRidge alpha search on full feature set")
    print(f"{'alpha':>8s} {'MAPE %':>9s} {'MAE MW':>10s}")
    for alpha in ALPHAS:
        model = ridge_model(alpha)
        model.fit(x_train, y_train)
        mape, mae = regression_metrics(y_valid, model.predict(x_valid))
        ridge_results.append((mape, mae, alpha, model))
        print(f"{alpha:8g} {mape:9.4f} {mae:10.2f}")
    best_ridge = min(ridge_results, key=lambda result: result[:2])

    lightgbm_results = []
    print("\nLightGBM candidate search on full feature set")
    print(f"{'trees':>6s} {'rate':>7s} {'leaves':>7s} {'MAPE %':>9s} {'MAE MW':>10s}")
    for n_estimators, learning_rate, num_leaves in LGBM_CANDIDATES:
        model = lightgbm_model(n_estimators, learning_rate, num_leaves)
        model.fit(x_train, y_train)
        mape, mae = regression_metrics(y_valid, model.predict(x_valid))
        lightgbm_results.append((mape, mae, n_estimators, learning_rate, num_leaves, model))
        print(f"{n_estimators:6d} {learning_rate:7.2f} {num_leaves:7d} {mape:9.4f} {mae:10.2f}")
    best_lightgbm = min(lightgbm_results, key=lambda result: result[:2])

    print("\nFeature-group ablation; fixed alpha and LightGBM parameters chosen above")
    print("feature_set,ridge_mape,ridge_mae,lightgbm_mape,lightgbm_mae")
    ablation_results = []
    for name, columns in FEATURE_SETS.items():
        if name == "full feature set":
            ridge_scores = best_ridge[:2]
            lightgbm_scores = best_lightgbm[:2]
            ridge = best_ridge[3]
            lightgbm = best_lightgbm[5]
        else:
            ridge = ridge_model(best_ridge[2])
            ridge.fit(x_train.loc[:, columns], y_train)
            ridge_scores = regression_metrics(y_valid, ridge.predict(x_valid.loc[:, columns]))
            lightgbm = lightgbm_model(*best_lightgbm[2:5])
            lightgbm.fit(x_train.loc[:, columns], y_train)
            lightgbm_scores = regression_metrics(
                y_valid, lightgbm.predict(x_valid.loc[:, columns])
            )
        print(f"{name},{ridge_scores[0]:.4f},{ridge_scores[1]:.2f},"
              f"{lightgbm_scores[0]:.4f},{lightgbm_scores[1]:.2f}")
        ablation_results.append((name, ridge_scores, lightgbm_scores, ridge, lightgbm))

    chosen_ridge = min(ablation_results, key=lambda result: result[1])
    chosen_lightgbm = min(ablation_results, key=lambda result: result[2])
    print("\nStage 1 comparison on 2014 after feature-group selection")
    print(f"{'Model':60s} {'MAPE %':>9s} {'MAE MW':>10s}")
    for label, metrics in baseline_results.items():
        print(f"{label:60s} {metrics[0]:9.4f} {metrics[1]:10.2f}")
    ridge_label = f"Best Ridge (alpha={best_ridge[2]:g}; {chosen_ridge[0]})"
    lgbm_label = (f"Best LightGBM ({best_lightgbm[2]} trees, "
                  f"rate={best_lightgbm[3]}, leaves={best_lightgbm[4]}; {chosen_lightgbm[0]})")
    print(f"{ridge_label:60s} {chosen_ridge[1][0]:9.4f} {chosen_ridge[1][1]:10.2f}")
    print(f"{lgbm_label:60s} {chosen_lightgbm[2][0]:9.4f} {chosen_lightgbm[2][1]:10.2f}")

    gain = pd.Series(
        chosen_lightgbm[4].feature_importances_, index=FEATURE_SETS[chosen_lightgbm[0]]
    )
    gain = gain.sort_values(ascending=False)
    gain_share = gain / gain.sum() * 100
    print("\nSelected LightGBM top 15 feature importance (gain)")
    print(f"{'feature':48s} {'gain':>14s} {'share %':>9s}")
    for name in gain.head(15).index:
        print(f"{name:48s} {gain[name]:14.0f} {gain_share[name]:9.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "nem_weather_halfhourly_2010_2026.csv",
    )
    args = parser.parse_args()
    run_stage1(args.data)


if __name__ == "__main__":
    main()
