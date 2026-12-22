# M1 Demand Regression Delivery

This is the group handoff package for M1 demand regression. It contains the feature code, model and evaluation scripts, tests, frozen Stage 1 models, and selected technical results. Raw data is not included.

## Current configuration and results

- Selected model: LightGBMRegressor.
- Selected LightGBM feature set: 30 features. Exact names and parameters are in `results/stage1_selection.json`.
- Stage 1 validation on 2014: MAPE 1.9989%.
- Frozen LightGBM evaluation, 2015-01-01 to 2026-10-31: overall MAPE 4.2889%.
- Periodic expanding-window retraining over the same period: overall MAPE 3.0699%.
- No drift detector is connected yet. M4 needs to provide detector signal dates for the drift-triggered strategy. The current demand strategy interface accepts effective target-day retraining dates.

## Files

| Path | Purpose |
| --- | --- |
| `src/demand_features.py` | Builds strictly day-ahead demand features. |
| `src/stage1_demand.py` | Builds training examples and runs Stage 1 Ridge/LightGBM selection and ablations. |
| `src/freeze_stage1_demand.py` | Refits the fixed Stage 1 configurations through 2014 and writes model artifacts and selection metadata. |
| `src/evaluate_frozen_demand.py` | Evaluates frozen Ridge and LightGBM against official baselines over 2015-2026. |
| `src/evaluate_demand_adaptation.py` | Simulates frozen, periodic expanding, and fixed recent-window demand strategies; logs retraining. |
| `tests/test_demand_leakage.py` | Checks market-day boundaries, target-day leakage, and feature-path consistency. |
| `tests/test_demand_adaptation_cutoff.py` | Checks that retraining uses only prior target days. |
| `artifacts/stage1_demand/*.joblib` | Frozen Ridge and LightGBM models trained through 2014, plus the pre-refit selected LightGBM trained through 2013. |
| `results/stage1_selection.json` | Machine-readable selected configurations, feature names, and Stage 1 results. |
| `results/demand_metrics_*.csv` | Frozen-model overall, yearly, and monthly metrics. |
| `results/demand_adaptation_*.csv` | Adaptation overall, yearly, and monthly metrics. |
| `results/demand_strategy_yearly_comparison.csv` | Yearly strategy MAPE comparison. |
| `results/demand_retraining_log.csv` | Retraining dates, training ranges, row counts, triggers, and model sizes. |
| `results/plots/*.png` | Frozen yearly/monthly and adaptation monthly MAPE curves. |

## Integration note

The scripts currently import `harness/dayahead.py` from the original project for the market-day definition, inputs, targets, official baselines, and metrics. Running these scripts from this package alone requires that harness and the original dataset. For final package integration, remove the feature code's harness dependency while preserving the same day-ahead behavior and feature names.
