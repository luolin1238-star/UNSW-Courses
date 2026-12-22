"""Evaluate the two untouched Stage 1 demand models day by day, 2015-2026.

Run from the kit root: python src/evaluate_frozen_demand.py
No estimator is fitted or tuned by this script.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import dayahead as da  # noqa: E402
from src.demand_features import FEATURE_NAMES  # noqa: E402
from src.stage1_demand import make_day_example  # noqa: E402


FIRST_DAY = pd.Timestamp("2015-01-01")
LAST_DAY = pd.Timestamp("2026-10-31")
MODEL_IDS = ("ridge_frozen_2010_2014", "lightgbm_frozen_2010_2014")
PREDICTIONS = {
    "Frozen Ridge": "ridge_prediction_mw",
    "Frozen LightGBM": "lightgbm_prediction_mw",
    "Yesterday baseline": "yesterday_baseline_mw",
    "Last-week baseline": "last_week_baseline_mw",
}
PLOT_MODELS = ("Frozen Ridge", "Frozen LightGBM", "Yesterday baseline")
COLORS = {
    "Frozen Ridge": "#2563eb",
    "Frozen LightGBM": "#16a34a",
    "Yesterday baseline": "#f97316",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_frozen_models(selection_path: Path):
    metadata = json.loads(selection_path.read_text(encoding="utf-8"))
    if (metadata["selection_period"]["latest_market_day_used_for_refit"] != "2014-12-31"
            or metadata["selected_demand_model"] != MODEL_IDS[1]):
        raise ValueError("Stage 1 selection metadata does not identify the expected frozen models")
    models, features, paths, hashes = {}, {}, {}, {}
    for model_id in MODEL_IDS:
        record = metadata["models"][model_id]
        if record["training"]["last_target_market_day"] != "2014-12-31":
            raise ValueError(f"{model_id} was not refit through 2014")
        names = tuple(record["feature_names"])
        if (len(names) != record["number_of_features"]
                or len(set(names)) != len(names)
                or not set(names).issubset(FEATURE_NAMES)):
            raise ValueError(f"invalid feature names for {model_id}")
        path = ROOT / record["artifact"]["path"]
        if path.stat().st_size != record["artifact"]["file_size_bytes"]:
            raise ValueError(f"artifact size changed: {path}")
        model = joblib.load(path)
        if model.n_features_in_ != len(names):
            raise ValueError(f"feature count mismatch: {model_id}")
        actual_names = tuple(
            model.feature_names_in_ if model_id.startswith("ridge") else model.feature_name_
        )
        if actual_names != names:
            raise ValueError(f"feature order mismatch: {model_id}")
        selected_params = record["hyperparameters"]
        if model_id.startswith("ridge"):
            if (model.named_steps["ridge"].alpha != selected_params["alpha"]
                    or model.named_steps["standardscaler"].__class__.__name__ != "StandardScaler"):
                raise ValueError("frozen Ridge configuration changed")
        elif any(model.get_params()[key] != value for key, value in selected_params.items()):
            raise ValueError("frozen LightGBM configuration changed")
        models[model_id] = model
        features[model_id] = names
        paths[model_id] = path
        hashes[model_id] = _sha256(path)
    return models, features, paths, hashes


def _check_day(target_day, x, truth, history, weather_next):
    if not (len(x) == len(truth) == len(weather_next) == da.N_PERIODS):
        raise ValueError(f"incomplete target day {target_day}")
    if (not x.index.equals(weather_next.index)
            or not truth.index.equals(weather_next.index)
            or not np.all(da.market_day(weather_next.index) == target_day)
            or da.market_day(history.index).max() != target_day - pd.Timedelta(days=1)
            or history.index.max() != target_day):
        raise ValueError(f"day-ahead cutoff or index mismatch on {target_day}")


def _metric_rows(predictions: pd.DataFrame, period: str) -> pd.DataFrame:
    rows = []
    for value, group in predictions.groupby(period, sort=True):
        for label, column in PREDICTIONS.items():
            rows.append({
                period: value,
                "model": label,
                "mape_pct": da.mape(group["actual_nsw_demand_mw"], group[column]),
                "mae_mw": da.mae(group["actual_nsw_demand_mw"], group[column]),
                "n_days": group["market_day"].nunique(),
                "n_halfhours": len(group),
            })
    return pd.DataFrame(rows)


def _overall_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "model": label,
            "mape_pct": da.mape(predictions["actual_nsw_demand_mw"], predictions[column]),
            "mae_mw": da.mae(predictions["actual_nsw_demand_mw"], predictions[column]),
            "n_days": predictions["market_day"].nunique(),
            "n_halfhours": len(predictions),
        }
        for label, column in PREDICTIONS.items()
    ])


def _monthly_rankings(monthly: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for label in PREDICTIONS:
        subset = monthly.loc[monthly["model"] == label]
        for rank_type, ascending in (("best", True), ("worst", False)):
            ordered = subset.sort_values(["mape_pct", "mae_mw"], ascending=ascending).head(10).copy()
            ordered.insert(1, "rank_type", rank_type)
            ordered.insert(2, "rank", range(1, len(ordered) + 1))
            frames.append(ordered)
    return pd.concat(frames, ignore_index=True)


def _yearly_comparison(yearly: pd.DataFrame) -> pd.DataFrame:
    mape = yearly.pivot(index="year", columns="model", values="mape_pct")
    mae = yearly.pivot(index="year", columns="model", values="mae_mw")
    baseline = mape["Yesterday baseline"]
    return pd.DataFrame({
        "year": mape.index,
        "ridge_vs_yesterday_mape_improvement_pct": 100 * (1 - mape["Frozen Ridge"] / baseline),
        "lightgbm_vs_yesterday_mape_improvement_pct": 100 * (1 - mape["Frozen LightGBM"] / baseline),
        "last_week_vs_yesterday_mape_improvement_pct": 100 * (1 - mape["Last-week baseline"] / baseline),
        "lightgbm_minus_ridge_mape_pp": mape["Frozen LightGBM"] - mape["Frozen Ridge"],
        "lightgbm_minus_ridge_mae_mw": mae["Frozen LightGBM"] - mae["Frozen Ridge"],
    }).reset_index(drop=True)


def _plot_metric_curve(metrics: pd.DataFrame, period: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for label in PLOT_MODELS:
        subset = metrics.loc[metrics["model"] == label]
        x = subset[period] if period == "year" else pd.to_datetime(subset[period])
        ax.plot(x, subset["mape_pct"], label=label, color=COLORS[label], linewidth=1.7)
    ax.set_title(f"Frozen demand models: {period}ly MAPE, 2015–2026")
    ax.set_ylabel("MAPE (%)")
    ax.set_xlabel("Market year" if period == "year" else "Market month")
    ax.grid(alpha=0.25)
    if period == "month":
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_xlim(FIRST_DAY, LAST_DAY)
    else:
        ax.set_xlim(FIRST_DAY.year, LAST_DAY.year)
    ax.legend(ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_period(predictions: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, path: Path) -> None:
    view = predictions.loc[(predictions["market_day"] >= start) & (predictions["market_day"] <= end)]
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(view["timestamp"], view["actual_nsw_demand_mw"], label="Actual", color="#111827", linewidth=1.5)
    for label in PLOT_MODELS:
        ax.plot(view["timestamp"], view[PREDICTIONS[label]], label=label,
                color=COLORS[label], linewidth=1.1, alpha=0.88)
    ax.set_title(f"NSW demand: target market days {start:%Y-%m-%d} to {end:%Y-%m-%d}")
    ax.set_ylabel("NSW demand (MW)")
    ax.set_xlabel("Interval-end timestamp (AEST)")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.grid(alpha=0.25)
    ax.legend(ncol=4, fontsize=9)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def evaluate(data_path: Path, selection_path: Path) -> None:
    models, features, artifact_paths, initial_hashes = _load_frozen_models(selection_path)
    df = da.load_dataset(data_path)
    target_days = [day for day in da.complete_days(df) if FIRST_DAY <= day <= LAST_DAY]
    expected_days = (LAST_DAY - FIRST_DAY).days + 1
    if (len(target_days) != expected_days
            or target_days[0] != FIRST_DAY or target_days[-1] != LAST_DAY):
        raise ValueError("evaluation dates are missing or incomplete")

    day_frames = []
    for target_day in target_days:
        x, truth, history, weather_next = make_day_example(df, target_day)
        _check_day(target_day, x, truth, history, weather_next)
        ridge_raw = np.asarray(models[MODEL_IDS[0]].predict(x.loc[:, features[MODEL_IDS[0]]]), dtype=float)
        lightgbm_raw = np.asarray(models[MODEL_IDS[1]].predict(x.loc[:, features[MODEL_IDS[1]]]), dtype=float)
        if not (np.isfinite(ridge_raw).all() and np.isfinite(lightgbm_raw).all()):
            raise ValueError(f"non-finite model prediction on {target_day}")
        yesterday = da.baseline(history, weather_next, 1)["nsw_demand_mw"].to_numpy(dtype=float)
        last_week = da.baseline(history, weather_next, 7)["nsw_demand_mw"].to_numpy(dtype=float)
        day_frames.append(pd.DataFrame({
            "market_day": target_day,
            "timestamp": weather_next.index,
            "target_halfhour": x["target_halfhour"].to_numpy(dtype=int),
            "actual_nsw_demand_mw": truth.to_numpy(dtype=float),
            "ridge_prediction_mw": np.clip(ridge_raw, 0.0, 20000.0),
            "lightgbm_prediction_mw": np.clip(lightgbm_raw, 0.0, 20000.0),
            "yesterday_baseline_mw": yesterday,
            "last_week_baseline_mw": last_week,
            "ridge_raw_prediction_mw": ridge_raw,
            "lightgbm_raw_prediction_mw": lightgbm_raw,
        }))
    predictions = pd.concat(day_frames, ignore_index=True)
    if (len(predictions) != expected_days * da.N_PERIODS
            or not predictions.groupby("market_day").size().eq(da.N_PERIODS).all()
            or predictions["timestamp"].duplicated().any()
            or not np.isfinite(predictions.select_dtypes(include="number").to_numpy()).all()):
        raise ValueError("prediction rows are missing, duplicated or non-finite")

    final_hashes = {model_id: _sha256(path) for model_id, path in artifact_paths.items()}
    if final_hashes != initial_hashes:
        raise ValueError("a frozen model artifact changed during evaluation")

    predictions.insert(2, "year", predictions["market_day"].dt.year)
    predictions.insert(3, "month", predictions["market_day"].dt.to_period("M").astype(str))
    results_dir = ROOT / "results"
    preds_dir = results_dir / "preds"
    plots_dir = results_dir / "plots"
    preds_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(preds_dir / "frozen_demand_halfhourly.csv", index=False, float_format="%.8f")

    yearly = _metric_rows(predictions, "year")
    monthly = _metric_rows(predictions, "month")
    overall = _overall_metrics(predictions)
    yearly_comparison = _yearly_comparison(yearly)
    monthly_rankings = _monthly_rankings(monthly)
    yearly.to_csv(results_dir / "demand_metrics_yearly.csv", index=False, float_format="%.8f")
    monthly.to_csv(results_dir / "demand_metrics_monthly.csv", index=False, float_format="%.8f")
    overall.to_csv(results_dir / "demand_metrics_overall.csv", index=False, float_format="%.8f")
    yearly_comparison.to_csv(results_dir / "demand_yearly_comparison.csv", index=False, float_format="%.8f")
    monthly_rankings.to_csv(results_dir / "demand_month_rankings.csv", index=False, float_format="%.8f")

    raw_checks = {}
    for model_id, column in ((MODEL_IDS[0], "ridge_raw_prediction_mw"),
                             (MODEL_IDS[1], "lightgbm_raw_prediction_mw")):
        values = predictions[column]
        ape = 100 * (values - predictions["actual_nsw_demand_mw"]).abs() / predictions["actual_nsw_demand_mw"]
        worst = ape.idxmax()
        raw_checks[model_id] = {
            "raw_min_mw": float(values.min()),
            "raw_max_mw": float(values.max()),
            "raw_below_zero_count": int((values < 0).sum()),
            "raw_above_20000_count": int((values > 20000).sum()),
            "absolute_percentage_error_over_50pct_count": int((ape > 50).sum()),
            "max_absolute_percentage_error_pct": float(ape.loc[worst]),
            "max_error_timestamp": str(predictions.loc[worst, "timestamp"]),
        }
    checks = {
        "first_market_day": str(FIRST_DAY.date()),
        "last_market_day": str(LAST_DAY.date()),
        "market_days": expected_days,
        "predictions_per_market_day": da.N_PERIODS,
        "half_hour_rows": len(predictions),
        "all_numeric_values_finite": True,
        "frozen_artifacts_sha256_unchanged": True,
        "fit_calls_in_evaluation_script": 0,
        "raw_prediction_range_checks": raw_checks,
        "artifact_sha256": final_hashes,
    }
    (results_dir / "demand_evaluation_checks.json").write_text(
        json.dumps(checks, indent=2) + "\n", encoding="utf-8"
    )

    _plot_metric_curve(yearly, "year", plots_dir / "demand_yearly_mape.png")
    _plot_metric_curve(monthly, "month", plots_dir / "demand_monthly_mape.png")
    periods = [(pd.Timestamp("2015-01-01"), pd.Timestamp("2015-01-07")),
               (pd.Timestamp("2026-10-25"), pd.Timestamp("2026-10-31"))]
    worst_month = pd.Timestamp(monthly_rankings.loc[
        (monthly_rankings["model"] == "Frozen LightGBM")
        & (monthly_rankings["rank_type"] == "worst")
        & (monthly_rankings["rank"] == 1), "month"
    ].iloc[0])
    worst_month_rows = predictions.loc[predictions["month"] == worst_month.strftime("%Y-%m")].copy()
    worst_month_rows["lightgbm_ape"] = (
        100 * (worst_month_rows["lightgbm_prediction_mw"] - worst_month_rows["actual_nsw_demand_mw"]).abs()
        / worst_month_rows["actual_nsw_demand_mw"]
    )
    daily_ape = worst_month_rows.groupby("market_day")["lightgbm_ape"].mean()
    worst_week_end = daily_ape.rolling(7).mean().idxmax()
    periods.append((worst_week_end - pd.Timedelta(days=6), worst_week_end))
    for start, end in dict.fromkeys(periods):
        _plot_period(
            predictions, start, end,
            plots_dir / f"demand_actual_vs_prediction_{start:%Y%m%d}_{end:%Y%m%d}.png",
        )

    print(f"Evaluated {expected_days} market days and {len(predictions)} half-hours")
    print(overall.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nYearly comparison to yesterday baseline and LightGBM minus Ridge:")
    print(yearly_comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nRaw prediction checks:")
    print(json.dumps(raw_checks, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path,
        default=ROOT / "data" / "nem_weather_halfhourly_2010_2026.csv",
    )
    parser.add_argument(
        "--selection", type=Path, default=ROOT / "results" / "stage1_selection.json"
    )
    args = parser.parse_args()
    evaluate(args.data, args.selection)


if __name__ == "__main__":
    main()
