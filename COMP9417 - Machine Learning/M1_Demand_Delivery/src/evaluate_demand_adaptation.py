"""Demand-only historical simulation with a fixed LightGBM configuration.

Retraining dates are the first target market days using the new model. A signal
observed at the end of market day D would therefore pass D+1 as its effective
date. No detector, tuning, or strategy selection is implemented here.

Run: python src/evaluate_demand_adaptation.py
"""

import argparse
import hashlib
import json
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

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
from src.stage1_demand import lightgbm_model, make_day_example  # noqa: E402


EVAL_START = pd.Timestamp("2015-01-01")
EVAL_END = pd.Timestamp("2026-10-31")
RETRAIN_DATES = tuple(pd.Timestamp(value) for value in (
    "2017-01-01", "2019-01-01", "2021-01-01", "2023-01-01", "2025-01-01"
))
FROZEN_ID = "lightgbm_frozen_2010_2014"
PREDICTION_COLUMNS = {
    "frozen": "frozen_lightgbm_mw",
    "expanding": "expanding_mw",
    "recent_2y": "recent_2y_mw",
    "recent_4y": "recent_4y_mw",
    "recent_6y": "recent_6y_mw",
    "yesterday": "yesterday_baseline_mw",
}


@dataclass(frozen=True)
class DemandStrategy:
    name: str
    retrain_dates: tuple[pd.Timestamp, ...]
    lookback_years: int | None = None  # None means expanding window.
    trigger_reason: str = "scheduled"


STRATEGIES = (
    DemandStrategy("expanding", RETRAIN_DATES, None, "scheduled_expanding"),
    DemandStrategy("recent_2y", RETRAIN_DATES, 2, "scheduled_recent_window"),
    DemandStrategy("recent_4y", RETRAIN_DATES, 4, "scheduled_recent_window"),
    DemandStrategy("recent_6y", RETRAIN_DATES, 6, "scheduled_recent_window"),
)


def training_mask(target_days: pd.DatetimeIndex, effective_day: pd.Timestamp,
                  lookback_years: int | None) -> np.ndarray:
    """Target days allowed in a retrain effective on effective_day."""
    effective_day = pd.Timestamp(effective_day).normalize()
    if lookback_years is not None and lookback_years <= 0:
        raise ValueError("lookback_years must be positive")
    lower = (pd.Timestamp("2010-01-02") if lookback_years is None
             else effective_day - pd.DateOffset(years=lookback_years))
    return np.asarray((target_days >= lower) & (target_days < effective_day))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_features(df: pd.DataFrame, feature_names: tuple[str, ...]):
    all_x, all_y, all_baseline = [], [], []
    for target_day in da.complete_days(df):
        if target_day < pd.Timestamp("2010-01-02") or target_day > EVAL_END:
            continue
        x, y, history, weather_next = make_day_example(df, target_day)
        if not (len(x) == len(y) == da.N_PERIODS
                and np.all(da.market_day(x.index) == target_day)
                and da.market_day(history.index).max() == target_day - pd.Timedelta(days=1)
                and history.index.max() == target_day):
            raise ValueError(f"invalid day-ahead inputs on {target_day}")
        all_x.append(x.loc[:, feature_names])
        all_y.append(y)
        if target_day >= EVAL_START:
            all_baseline.append(da.baseline(history, weather_next, 1)["nsw_demand_mw"])
    x = pd.concat(all_x)
    y = pd.concat(all_y)
    target_days = da.market_day(x.index)
    baseline = pd.concat(all_baseline)
    return x, y, target_days, baseline


def simulate_strategy(strategy: DemandStrategy, x: pd.DataFrame, y: pd.Series,
                      target_days: pd.DatetimeIndex, frozen_model, params: dict):
    """Return predictions and retrain log for a fixed schedule or supplied dates.

    Only rows with target market day before each effective date can enter fit.
    The same interface can accept later detector-provided effective dates.
    """
    dates = strategy.retrain_dates
    if (len(dates) > 6 or tuple(sorted(set(dates))) != dates
            or any(day < EVAL_START or day > EVAL_END for day in dates)):
        raise ValueError("retraining dates must be unique, sorted, in range, and at most six")
    eval_mask = np.asarray((target_days >= EVAL_START) & (target_days <= EVAL_END))
    predictions = np.empty(int(eval_mask.sum()), dtype=float)
    eval_days = target_days[eval_mask]
    x_eval = x.loc[eval_mask]
    current_model = frozen_model
    segment_start = EVAL_START
    logs = []
    for effective_day in (*dates, EVAL_END + pd.Timedelta(days=1)):
        segment = np.asarray((eval_days >= segment_start) & (eval_days < effective_day))
        if segment.any():
            raw = current_model.predict(x_eval.loc[segment])
            if not np.isfinite(raw).all():
                raise ValueError(f"non-finite prediction in {strategy.name}")
            predictions[segment] = np.clip(raw, 0.0, 20000.0)
        if effective_day > EVAL_END:
            break
        train = training_mask(target_days, effective_day, strategy.lookback_years)
        selected_days = target_days[train]
        if (not train.any() or selected_days.max() >= effective_day
                or selected_days.min() < pd.Timestamp("2010-01-02")):
            raise ValueError(f"future or empty training data at {effective_day}")
        model = lightgbm_model(
            params["n_estimators"], params["learning_rate"], params["num_leaves"]
        )
        if any(model.get_params()[key] != value for key, value in params.items()):
            raise ValueError("model factory no longer matches Stage 1 parameters")
        started = perf_counter()
        model.fit(x.loc[train], y.loc[train])
        fit_seconds = perf_counter() - started
        logs.append({
            "strategy": strategy.name,
            "retrain_effective_date": effective_day.strftime("%Y-%m-%d"),
            "training_start": selected_days.min().strftime("%Y-%m-%d"),
            "training_end": selected_days.max().strftime("%Y-%m-%d"),
            "training_days": int(selected_days.nunique()),
            "training_rows": int(train.sum()),
            "trigger_reason": strategy.trigger_reason,
            "lookback_years": strategy.lookback_years,
            "model_size_bytes": len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)),
            "fit_seconds": round(fit_seconds, 3),
        })
        current_model = model
        segment_start = effective_day
    if not np.isfinite(predictions).all():
        raise ValueError(f"incomplete predictions for {strategy.name}")
    return predictions, logs


def _metric_table(predictions: pd.DataFrame, period: str | None) -> pd.DataFrame:
    groups = [("overall", predictions)] if period is None else predictions.groupby(period, sort=True)
    rows = []
    for key, block in groups:
        for strategy, column in PREDICTION_COLUMNS.items():
            row = {
                "strategy": strategy,
                "mape_pct": da.mape(block["actual_nsw_demand_mw"], block[column]),
                "mae_mw": da.mae(block["actual_nsw_demand_mw"], block[column]),
                "n_days": block["market_day"].nunique(),
                "n_halfhours": len(block),
            }
            if period is not None:
                row[period] = key
            rows.append(row)
    cols = ([period] if period else []) + ["strategy", "mape_pct", "mae_mw", "n_days", "n_halfhours"]
    return pd.DataFrame(rows).loc[:, cols]


def _yearly_comparison(yearly: pd.DataFrame) -> pd.DataFrame:
    mape = yearly.pivot(index="year", columns="strategy", values="mape_pct")
    mae = yearly.pivot(index="year", columns="strategy", values="mae_mw")
    out = pd.DataFrame(index=mape.index)
    for name in PREDICTION_COLUMNS:
        out[f"{name}_mape_pct"] = mape[name]
        out[f"{name}_mae_mw"] = mae[name]
    for name in ("expanding", "recent_2y", "recent_4y", "recent_6y"):
        out[f"{name}_vs_frozen_mape_improvement_pct"] = 100 * (1 - mape[name] / mape["frozen"])
    return out.reset_index()


def _retrain_pre_post(predictions: pd.DataFrame, logs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for item in logs.itertuples(index=False):
        effective = pd.Timestamp(item.retrain_effective_date)
        periods = {
            "before": predictions.loc[
                (predictions["market_day"] >= effective - pd.Timedelta(days=90))
                & (predictions["market_day"] < effective)
            ],
            "after": predictions.loc[
                (predictions["market_day"] >= effective)
                & (predictions["market_day"] < effective + pd.Timedelta(days=90))
            ],
        }
        metrics = {}
        for label, block in periods.items():
            strategy_mape = da.mape(block["actual_nsw_demand_mw"], block[PREDICTION_COLUMNS[item.strategy]])
            frozen_mape = da.mape(block["actual_nsw_demand_mw"], block["frozen_lightgbm_mw"])
            metrics[f"{label}_mape_pct"] = strategy_mape
            metrics[f"{label}_frozen_mape_pct"] = frozen_mape
            metrics[f"{label}_vs_frozen_improvement_pct"] = 100 * (1 - strategy_mape / frozen_mape)
        rows.append({
            "strategy": item.strategy,
            "retrain_effective_date": item.retrain_effective_date,
            **metrics,
            "after_minus_before_mape_pp": metrics["after_mape_pct"] - metrics["before_mape_pct"],
            "change_in_vs_frozen_improvement_pp": (
                metrics["after_vs_frozen_improvement_pct"]
                - metrics["before_vs_frozen_improvement_pct"]
            ),
        })
    return pd.DataFrame(rows)


def _plot_monthly(monthly: pd.DataFrame, path: Path) -> None:
    colors = {"frozen": "#111827", "expanding": "#2563eb", "recent_2y": "#16a34a",
              "recent_4y": "#9333ea", "recent_6y": "#dc2626", "yesterday": "#f97316"}
    fig, ax = plt.subplots(figsize=(14, 5.5))
    for name in PREDICTION_COLUMNS:
        block = monthly.loc[monthly["strategy"] == name]
        ax.plot(pd.to_datetime(block["month"]), block["mape_pct"],
                label=name, color=colors[name], linewidth=1.35,
                linestyle="--" if name == "yesterday" else "-")
    for i, day in enumerate(RETRAIN_DATES):
        ax.axvline(day, color="#6b7280", alpha=0.4, linewidth=0.9,
                   label="scheduled retraining" if i == 0 else None)
    ax.set_xlim(EVAL_START, EVAL_END)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_title("Demand monthly MAPE: frozen and scheduled retraining")
    ax.set_xlabel("Market month")
    ax.set_ylabel("MAPE (%)")
    ax.grid(alpha=0.2)
    ax.legend(ncol=4, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(data_path: Path, selection_path: Path) -> None:
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    record = selection["models"][FROZEN_ID]
    if (selection["selected_demand_model"] != FROZEN_ID
            or record["training"]["last_target_market_day"] != "2014-12-31"
            or record["number_of_features"] != 30):
        raise ValueError("selected frozen LightGBM metadata changed")
    feature_names = tuple(record["feature_names"])
    params = record["hyperparameters"]
    artifact = ROOT / record["artifact"]["path"]
    initial_hash = _sha256(artifact)
    frozen_model = joblib.load(artifact)
    if (tuple(frozen_model.feature_name_) != feature_names
            or any(frozen_model.get_params()[key] != value for key, value in params.items())):
        raise ValueError("frozen model does not match Stage 1 selection")

    df = da.load_dataset(data_path)
    x, y, target_days, baseline = _build_features(df, feature_names)
    eval_mask = np.asarray((target_days >= EVAL_START) & (target_days <= EVAL_END))
    eval_days = target_days[eval_mask]
    expected_days = (EVAL_END - EVAL_START).days + 1
    if (eval_days.nunique() != expected_days or len(eval_days) != expected_days * da.N_PERIODS
            or eval_days.min() != EVAL_START or eval_days.max() != EVAL_END):
        raise ValueError("evaluation target days are incomplete")
    eval_x = x.loc[eval_mask]
    eval_y = y.loc[eval_mask]
    frozen_raw = frozen_model.predict(eval_x)
    if not np.isfinite(frozen_raw).all():
        raise ValueError("non-finite frozen prediction")
    frozen_pred = np.clip(frozen_raw, 0.0, 20000.0)
    if not baseline.index.equals(eval_x.index):
        raise ValueError("baseline index mismatch")

    predictions = pd.DataFrame({
        "market_day": eval_days,
        "timestamp": eval_x.index,
        "target_halfhour": eval_x["target_halfhour"].to_numpy(dtype=int),
        "actual_nsw_demand_mw": eval_y.to_numpy(dtype=float),
        "frozen_lightgbm_mw": frozen_pred,
        "yesterday_baseline_mw": baseline.to_numpy(dtype=float),
    })
    logs = []
    for strategy in STRATEGIES:
        predicted, entries = simulate_strategy(strategy, x, y, target_days, frozen_model, params)
        predictions[PREDICTION_COLUMNS[strategy.name]] = predicted
        logs.extend(entries)
        print(f"{strategy.name}: {len(entries)} retrains complete", flush=True)

    predictions.insert(2, "year", predictions["market_day"].dt.year)
    predictions.insert(3, "month", predictions["market_day"].dt.to_period("M").astype(str))
    if (not predictions.groupby("market_day").size().eq(da.N_PERIODS).all()
            or predictions["timestamp"].duplicated().any()
            or not np.isfinite(predictions.select_dtypes(include="number").to_numpy()).all()
            or _sha256(artifact) != initial_hash):
        raise ValueError("prediction integrity or frozen artifact check failed")
    if len(logs) != 5 * len(STRATEGIES):
        raise ValueError("unexpected retraining count")

    out = ROOT / "results"
    pred_dir = out / "preds" / "adaptation_monthly"
    plot_dir = out / "plots"
    pred_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out / "preds" / "demand_adaptation_halfhourly.csv",
                       index=False, float_format="%.8f")
    for month, block in predictions.groupby("month", sort=True):
        block.to_csv(pred_dir / f"{month}.csv", index=False, float_format="%.8f")
    overall = _metric_table(predictions, None)
    yearly = _metric_table(predictions, "year")
    monthly = _metric_table(predictions, "month")
    comparison = _yearly_comparison(yearly)
    log = pd.DataFrame(logs)
    pre_post = _retrain_pre_post(predictions, log)
    overall.to_csv(out / "demand_adaptation_overall.csv", index=False, float_format="%.8f")
    yearly.to_csv(out / "demand_adaptation_yearly.csv", index=False, float_format="%.8f")
    monthly.to_csv(out / "demand_adaptation_monthly.csv", index=False, float_format="%.8f")
    comparison.to_csv(out / "demand_strategy_yearly_comparison.csv", index=False, float_format="%.8f")
    log.to_csv(out / "demand_retraining_log.csv", index=False)
    pre_post.to_csv(out / "demand_retraining_pre_post_90d.csv", index=False, float_format="%.8f")
    _plot_monthly(monthly, plot_dir / "demand_adaptation_monthly_mape.png")
    checks = {
        "market_days": expected_days,
        "half_hour_rows": len(predictions),
        "predictions_per_market_day": da.N_PERIODS,
        "retrain_count_per_adapted_strategy": 5,
        "frozen_artifact_sha256_unchanged": True,
        "frozen_artifact_sha256": initial_hash,
        "selected_feature_names": list(feature_names),
        "fixed_hyperparameters": params,
        "retrain_effective_dates": [day.strftime("%Y-%m-%d") for day in RETRAIN_DATES],
        "recent_windows_years_compared_without_selection": [2, 4, 6],
        "all_predictions_finite": True,
        "all_predictions_in_0_20000_mw": bool(predictions[list(PREDICTION_COLUMNS.values())].ge(0).all().all()
                                               and predictions[list(PREDICTION_COLUMNS.values())].le(20000).all().all()),
    }
    (out / "demand_adaptation_checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print("\nOverall MAPE / MAE:")
    print(overall.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nYearly MAPE:")
    print(comparison.loc[:, ["year"] + [f"{name}_mape_pct" for name in PREDICTION_COLUMNS]].to_string(
        index=False, float_format=lambda value: f"{value:.4f}"
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=ROOT / "data" / "nem_weather_halfhourly_2010_2026.csv")
    parser.add_argument("--selection", type=Path,
                        default=ROOT / "results" / "stage1_selection.json")
    args = parser.parse_args()
    run(args.data, args.selection)


if __name__ == "__main__":
    main()
