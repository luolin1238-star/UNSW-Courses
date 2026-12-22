"""Build the self-contained Part I notebook from the verified experiment code."""

import ast
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell


ROOT = Path(__file__).resolve().parents[1]
PHASE2 = ROOT / "experiments" / "phase2_baselines.py"
PHASE3 = ROOT / "experiments" / "phase3_optimisation.py"
TEMPLATE = ROOT / "Assign3_v1.0.0.ipynb"
OUTPUT = ROOT / "student.ipynb"


def extract(path, name):
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            return ast.get_source_segment(source, node)
        if isinstance(node, ast.Assign):
            if any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
                return ast.get_source_segment(source, node)
    raise ValueError(f"Cannot find {name} in {path}")


def md(source):
    return new_markdown_cell(source.strip())


def code(source):
    return new_code_cell(source.strip())


phase2_sources = [
    extract(PHASE2, name) for name in (
        "SEED", "LABELS", "NUMERIC_COLUMNS", "CATEGORICAL_COLUMNS",
        "ENGAGEMENT_COLUMNS", "SOURCE_TO_FEATURE", "split_values",
    )
]
phase2_sources.append(
    extract(PHASE2, "FeatureBuilder").replace("class FeatureBuilder(", "class BaseFeatureBuilder(")
)
phase2_sources.append(
    extract(PHASE2, "make_pipeline")
    .replace("def make_pipeline(", "def make_baseline_pipeline(")
    .replace("FeatureBuilder(", "BaseFeatureBuilder(")
)

phase3_sources = [
    extract(PHASE3, name) for name in (
        "EXTRA_NUMERIC", "EXTRA_CATEGORICAL", "ExtendedFeatureBuilder",
        "model_for", "SPECS", "make_candidate", "adjusted_predictions",
        "score_predictions", "fit_and_score", "threshold_search", "partition",
    )
]
phase3_sources = [
    source.replace("ExtendedFeatureBuilder(FeatureBuilder)", "ExtendedFeatureBuilder(BaseFeatureBuilder)")
    for source in phase3_sources
]

notebook = nbformat.read(TEMPLATE, as_version=4)
notebook.cells = [
    md("""
# COMP9321 Assignment 3 — Part I: Task Analysis and Exploration

Student ID: student

This notebook documents the training-data analysis, feature engineering, model comparison, tuning, and validation used for Part II (revenue regression) and Part III (rating classification). It runs without the experiments directory. It reads only the supplied training data; the separate submission script produces predictions.
"""),
    md("""
## 1. Data exploration and cleaning

The unit of analysis is one movie. Revenue is the non-negative numerical target for regression; rating is the three-class target for classification. All observations below come from the training file. The code expects that file beside this notebook and never opens the supplied test file.
"""),
    code("""
import os
from pathlib import Path
import sys
import time
import warnings

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "4")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import classification_report, confusion_matrix, f1_score, mean_absolute_error, root_mean_squared_log_error
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings(
    "ignore",
    message=r"X does not have valid feature names, but LGBM(?:Regressor|Classifier) was fitted with feature names",
    category=UserWarning,
)

TRAIN_FILE = Path("train.csv")
train = pd.read_csv(TRAIN_FILE)
print(f"Python {sys.version.split()[0]}; training data: {train.shape[0]:,} rows x {train.shape[1]} columns")
print("Targets:", "revenue", "and", "rating")
"""),
    code("""
field_summary = pd.DataFrame({
    "dtype": train.dtypes.astype(str),
    "missing": train.isna().sum(),
    "missing_pct": (100 * train.isna().mean()).round(2),
    "unique_nonmissing": train.nunique(dropna=True),
})
display(field_summary)
print("Duplicate rows:", int(train.duplicated().sum()))
print("Duplicate imdb_id values:", int(train["imdb_id"].duplicated().sum()))
"""),
    md("""
The largest gaps are in tagline (33.59%), music_composer (28.51%), director_of_photography (17.60%), keywords (16.83%), and producers (10.68%). These fields should not cause wholesale row deletion. The final feature set uses empty text for length/count features and an explicit Unknown category for absent categorical values; numerical medians and one-hot category levels are fitted only on a training fold.
"""),
    code("""
revenue = train["revenue"]
rating_counts = train["rating"].value_counts().reindex(["Low", "Medium", "High"])
quality = pd.Series({
    "zero_budget": int(train["budget"].eq(0).sum()),
    "invalid_runtime_<=0_or_>400": int((train["runtime"].isna() | train["runtime"].le(0) | train["runtime"].gt(400)).sum()),
    "missing_release_date": int(train["release_date"].isna().sum()),
    "missing_overview": int(train["overview"].isna().sum()),
    "duplicate_title_and_release_date": int(train.duplicated(["title", "release_date"]).sum()),
})
display(pd.DataFrame({
    "revenue_original": revenue.describe(percentiles=[0.25, 0.5, 0.75, 0.95, 0.99]),
    "log1p_revenue": np.log1p(revenue).describe(percentiles=[0.25, 0.5, 0.75, 0.95, 0.99]),
}).round(2))
display(pd.DataFrame({"count": rating_counts, "percent": (100 * rating_counts / len(train)).round(2)}))
display(quality.to_frame("count"))
"""),
    code("""
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
axes[0].hist(revenue, bins=60, color="#4472c4")
axes[0].set(title="Reported revenue", xlabel="Revenue", ylabel="Movies")
axes[1].hist(np.log1p(revenue), bins=60, color="#2a8f78")
axes[1].set(title="Revenue after log1p", xlabel="log1p(revenue)", ylabel="Movies")
fig.tight_layout()
plt.show()
"""),
    md("""
Revenue is strongly right-skewed: the median is about 3.21 million, while the maximum exceeds 2.9 billion. All training targets are positive. Modelling log1p(revenue) reduces the influence of the largest releases and directly matches the logarithmic scale in RMSLE; predictions are later inverted with expm1 and clipped at zero.
"""),
    code("""
missing_top = (100 * train.isna().mean()).sort_values(ascending=False).head(10).sort_values()
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.barh(missing_top.index, missing_top.values, color="#a76d49")
ax.set(title="Fields with the most missing values", xlabel="Missing training rows (%)", ylabel="Field")
fig.tight_layout()
plt.show()
"""),
    md("""
The missingness is concentrated in descriptive text and contributor fields rather than targets. Keeping a missing/Unknown category lets the model use the available information without discarding movies.
"""),
    code("""
fig, ax = plt.subplots(figsize=(6, 3.5))
bars = ax.bar(rating_counts.index, rating_counts.values, color=["#ba6b62", "#4774af", "#57a689"])
for bar, count in zip(bars, rating_counts):
    ax.text(bar.get_x() + bar.get_width() / 2, count + 80, f"{count:,}", ha="center")
ax.set(title="Rating class balance", xlabel="Rating", ylabel="Training movies")
ax.set_ylim(0, rating_counts.max() * 1.12)
fig.tight_layout()
plt.show()
"""),
    md("""
Medium represents 83.45% of training movies, versus 11.88% Low and 4.66% High. Accuracy alone would conceal weak minority-class predictions, so classification is selected by Macro F1 and reported per class.
"""),
    code("""
fig, ax = plt.subplots(figsize=(7, 4))
hexplot = ax.hexbin(np.log1p(train["budget"]), np.log1p(revenue), gridsize=35, bins="log", mincnt=1, cmap="viridis")
fig.colorbar(hexplot, ax=ax, label="log10(movie count)")
ax.set(title="Budget and revenue on log scales", xlabel="log1p(budget)", ylabel="log1p(revenue)")
fig.tight_layout()
plt.show()
"""),
    md("""
Budget is informative but has 6,456 recorded zeros, which may mean unavailable rather than genuinely zero spending. The model therefore combines log1p(budget) with a zero-budget flag. Runtime values at or below zero and above 400 minutes are treated as invalid; their indicator is retained while the cleaned runtime is imputed within each training fold. Extreme revenue and budget values are kept because high-grossing films are part of the task, not automatically data errors.
"""),
    md("""
## 2. Feature engineering and selection

The following definitions reproduce the validated feature builders and pipelines. Multi-value fields are split deterministically: the first few genres/countries/companies are categories, while counts retain some information from the remaining values. The first cast member and director provide compact personnel signals; plot and tagline text contribute lengths rather than high-dimensional vocabulary. Rare one-hot categories are grouped at a training-fold frequency of 40, and unseen categories are handled at inference.
"""),
    code("\n\n".join(phase2_sources + phase3_sources[:3])),
    code("""
raw_features = [
    "title", "vote_average", "vote_count", "release_date", "runtime", "budget",
    "original_language", "overview", "popularity", "tagline", "genres",
    "production_companies", "production_countries", "spoken_languages",
    "cast", "director", "imdb_votes", "keywords",
]
X = train[raw_features]
example_features = ExtendedFeatureBuilder().transform(X.head(3))
display(example_features[[
    "budget_log1p", "budget_zero", "runtime", "invalid_runtime",
    "release_year", "release_month", "genre_1", "original_language",
    "country_1", "company_1", "lead_actor", "vote_average",
    "vote_count_log1p", "imdb_votes_log1p", "popularity_log1p",
]])
print("Engineered columns:", len(example_features.columns))
assert "imdb_id" not in X and "revenue" not in X and "rating" not in X
"""),
    md("""
The same target-free X is passed to two separate pipelines. Regression never receives rating or rating-derived features; classification never receives revenue or revenue-derived features. imdb_id is an output key, not a predictor. The stateless row-level builder may transform each fold separately; median imputation, scaling, low-frequency grouping, and one-hot fitting occur only inside each pipeline's fit call. Neither training nor preprocessing uses the test set, and the datasets are never concatenated.

Vote averages and counts are potentially strong proxies because they describe audience response after release. They are supplied raw predictors, not target-derived features created here. A training-fold check found identical vote_average values, and even identical (vote_average, vote_count) pairs, with different rating classes, so no simple deterministic label mapping was found. This does not establish the provenance of the rating label; the possibility of a shared underlying rating source remains a limitation.
"""),
    md("""
## 3. Validation design and model comparison

Stage 2 used one 80/20 split (stratified for classification). Stage 3 used a separate 70% development portion, split again into fit and tuning folds, plus two disjoint 15% holdouts. Results from these different protocols are presented separately. Model and threshold selection uses only the tuning fold; holdouts are inspected after choices are frozen.
"""),
    code("\n\n".join(phase3_sources[3:])),
    code("""
index = np.arange(len(train))
reg_dev, reg_fit, reg_tune, reg_a, reg_b = partition(index)
cls_dev, cls_fit, cls_tune, cls_a, cls_b = partition(index, train["rating"])
display(pd.DataFrame({
    "task": ["Regression", "Classification"],
    "development": [len(reg_dev), len(cls_dev)],
    "fit": [len(reg_fit), len(cls_fit)],
    "tune": [len(reg_tune), len(cls_tune)],
    "holdout_A": [len(reg_a), len(cls_a)],
    "holdout_B": [len(reg_b), len(cls_b)],
}))
"""),
    md("""
### 3.1 Earlier linear and HGB baselines (Stage 2 split)

These runs establish simpler reference models and show the class-weight trade-off. Their scores are not ranked against the Stage 3 tuning-fold scores below because the validation rows differ.
"""),
    code("""
reg_train2, reg_valid2 = train_test_split(index, test_size=0.2, random_state=SEED)
cls_train2, cls_valid2 = train_test_split(
    index, test_size=0.2, random_state=SEED, stratify=train["rating"]
)
stage2_rows = []
for task, names, fit_idx, valid_idx in [
    ("Regression", ["ridge", "hist_gradient_boosting"], reg_train2, reg_valid2),
    ("Classification", ["logistic", "logistic_balanced", "hist_gradient_boosting_balanced"], cls_train2, cls_valid2),
]:
    for name in names:
        model = make_baseline_pipeline(task.lower(), name, True)
        y_fit = np.log1p(train["revenue"].iloc[fit_idx]) if task == "Regression" else train["rating"].iloc[fit_idx]
        y_valid = train["revenue"].iloc[valid_idx] if task == "Regression" else train["rating"].iloc[valid_idx]
        start = time.perf_counter()
        model.fit(X.iloc[fit_idx], y_fit)
        fit_seconds = time.perf_counter() - start
        prediction = model.predict(X.iloc[valid_idx])
        if task == "Regression":
            prediction = np.maximum(0, np.expm1(prediction))
            score = root_mean_squared_log_error(y_valid, prediction)
            metric = "RMSLE"
        else:
            score = f1_score(y_valid, prediction, labels=LABELS, average="macro")
            metric = "Macro F1"
        stage2_rows.append({
            "task": task, "model": name, "metric": metric,
            "validation_score": round(score, 5),
            "fit_seconds": round(fit_seconds, 3),
        })
display(pd.DataFrame(stage2_rows))
"""),
    md("""
The ordinary logistic model predicts Medium for most movies. Balanced weighting raises minority recall but reduces Medium precision and recall; Macro F1 remains well below the tree model. For regression, HGB improves on Ridge. These are baseline observations on the Stage 2 split only.
"""),
    md("""
### 3.2 Candidate comparison on one Stage 3 tuning fold

All rows in each task's next table use the same fit and tuning indices. The compact search varies tree count, learning rate, leaf count, depth, and L2 regularisation; it is not an exhaustive grid search. HGB, LightGBM, and CatBoost are compared with the exact settings shown in the code. For classification, balanced and unweighted configurations test the precision/recall trade-off caused by the 83% Medium class.
"""),
    code("""
tune_runs = []
fitted_classifiers = {}
for spec in SPECS:
    task = spec["task"]
    fit_idx, tune_idx = (reg_fit, reg_tune) if task == "regression" else (cls_fit, cls_tune)
    y_fit = np.log1p(train["revenue"].iloc[fit_idx]) if task == "regression" else train["rating"].iloc[fit_idx]
    y_tune = train["revenue"].iloc[tune_idx] if task == "regression" else train["rating"].iloc[tune_idx]
    pipeline, probabilities, result = fit_and_score(
        spec, X.iloc[fit_idx], y_fit, X.iloc[tune_idx], y_tune
    )
    tune_runs.append(result)
    if task == "classification":
        fitted_classifiers[spec["name"]] = (pipeline, probabilities)

regression_comparison = pd.DataFrame([
    {"model": r["name"], "features": r["features"], "RMSLE": r["rmsle"],
     "MAE": r["mae"], "fit_seconds": r["fit_seconds"]}
    for r in tune_runs if r["task"] == "regression"
])
classification_comparison = pd.DataFrame([
    {"model": r["name"], "features": r["features"], "Macro F1": r["macro_f1"],
     "fit_seconds": r["fit_seconds"]}
    for r in tune_runs if r["task"] == "classification"
])
display(regression_comparison)
display(classification_comparison)
"""),
    md("""
More boosting rounds with a smaller learning rate can model interactions gradually, while leaf count and depth constrain tree complexity. L2 regularisation reduces sensitivity to narrow leaves. The selected regression LightGBM uses 300 trees, learning rate 0.05, 31 leaves, no depth cap, and L2 value 1. The selected classifier uses 400 trees, learning rate 0.04, 31 leaves, depth 8, L2 value 3, and no class weighting. In this split, unweighted classification improves minority precision enough to beat the balanced alternatives on Macro F1.
"""),
    code("""
best_reg = min((r for r in tune_runs if r["task"] == "regression"), key=lambda r: r["rmsle"])
best_cls = max((r for r in tune_runs if r["task"] == "classification"), key=lambda r: r["macro_f1"])
selected_classifier, tune_probabilities = fitted_classifiers[best_cls["name"]]
threshold = threshold_search(
    selected_classifier, tune_probabilities, train["rating"].iloc[cls_tune]
)
if threshold["macro_f1"] < best_cls["macro_f1"] + 0.003:
    threshold = {"low": 1.0, "high": 1.0, "macro_f1": best_cls["macro_f1"]}
display(pd.DataFrame([{
    "regression_model": best_reg["name"],
    "regression_tune_RMSLE": best_reg["rmsle"],
    "classification_model": best_cls["name"],
    "classification_default_Macro_F1": best_cls["macro_f1"],
    "Low_multiplier": threshold["low"],
    "Medium_multiplier": 1.0,
    "High_multiplier": threshold["high"],
    "classification_adjusted_Macro_F1": threshold["macro_f1"],
}]))
"""),
    md("""
The probability multipliers change the predicted class through argmax of adjusted model probabilities; they do not generate labels directly. The limited multiplier search is performed on the tuning fold only. Both multipliers and model parameters are then frozen before either holdout is scored.
"""),
    code("""
importance_rows = []
for task, selected_name in [("Regression", best_reg["name"]), ("Classification", best_cls["name"])]:
    if task == "Classification":
        selected_pipeline = fitted_classifiers[selected_name][0]
    else:
        spec = next(s for s in SPECS if s["name"] == selected_name)
        selected_pipeline = make_candidate(spec)
        selected_pipeline.fit(X.iloc[reg_fit], np.log1p(train["revenue"].iloc[reg_fit]))
    feature_names = selected_pipeline.named_steps["preprocess"].get_feature_names_out()
    split_counts = selected_pipeline.named_steps["model"].feature_importances_
    top = np.argsort(split_counts)[-10:][::-1]
    importance_rows.extend([
        {"task": task, "feature": feature_names[i], "tree_split_count": int(split_counts[i])}
        for i in top
    ])
display(pd.DataFrame(importance_rows))
"""),
    md("""
LightGBM split counts identify features used frequently in the fitted development model. They are descriptive rather than causal, and correlated vote/popularity fields may share importance. The Stage 2 ablation also showed a large classification drop when all four vote/popularity fields were removed (Macro F1 0.69565 to 0.50124 on that separate split); removing vote_average alone reduced it to 0.59534. This supports retaining the supplied raw fields while documenting the label-proxy risk. A controlled HGB check on the Stage 3 tuning fold found that the extra actor/company/time features alone did not improve HGB (RMSLE 2.05087 to 2.05306; Macro F1 0.69119 to 0.69036). LightGBM's gain cannot be attributed to those features alone.
"""),
    md("""
## 4. Frozen-model validation

The chosen parameters and probability multipliers above were fixed using development data. Each chosen model and its Stage 2 HGB comparator is refitted on the 70% development portion, then evaluated once on each disjoint holdout. This is still internal validation from train.csv, not a score on the supplied or hidden test set.
"""),
    code("""
holdout_rows = []
selected_classification_details = {}
for task, names, development, holdouts in [
    ("regression", ["baseline_hgb_reg", best_reg["name"]], reg_dev, [("A", reg_a), ("B", reg_b)]),
    ("classification", ["baseline_hgb_cls", best_cls["name"]], cls_dev, [("A", cls_a), ("B", cls_b)]),
]:
    for name in dict.fromkeys(names):
        spec = next(s for s in SPECS if s["name"] == name)
        pipeline = make_candidate(spec)
        y_dev = np.log1p(train["revenue"].iloc[development]) if task == "regression" else train["rating"].iloc[development]
        start = time.perf_counter()
        pipeline.fit(X.iloc[development], y_dev)
        fit_seconds = time.perf_counter() - start
        for label, valid_idx in holdouts:
            if task == "regression":
                prediction = pipeline.predict(X.iloc[valid_idx])
                truth = train["revenue"].iloc[valid_idx]
            else:
                probabilities = pipeline.predict_proba(X.iloc[valid_idx])
                multipliers = (
                    (threshold["low"], threshold["high"])
                    if name == best_cls["name"] else (1.0, 1.0)
                )
                prediction = adjusted_predictions(pipeline, probabilities, *multipliers)
                truth = train["rating"].iloc[valid_idx]
            metrics = score_predictions(task, truth, prediction)
            metric_name = "RMSLE" if task == "regression" else "Macro F1"
            holdout_rows.append({
                "task": task, "model": name, "holdout": label,
                metric_name: metrics["rmsle"] if task == "regression" else metrics["macro_f1"],
                "fit_seconds": round(fit_seconds, 3),
            })
            if task == "classification" and name == best_cls["name"]:
                selected_classification_details[label] = metrics
holdout_table = pd.DataFrame(holdout_rows)
display(holdout_table.loc[holdout_table["task"] == "regression", [
    "model", "holdout", "RMSLE", "fit_seconds",
]])
display(holdout_table.loc[holdout_table["task"] == "classification", [
    "model", "holdout", "Macro F1", "fit_seconds",
]])
"""),
    code("""
for label in ("A", "B"):
    detail = selected_classification_details[label]
    print(f"Selected classifier, holdout {label}: confusion matrix")
    display(pd.DataFrame(
        detail["confusion_matrix"],
        index=pd.Index(LABELS, name="Actual"),
        columns=pd.Index(LABELS, name="Predicted"),
    ))
    display(pd.DataFrame(detail["per_class"]).T[["precision", "recall", "f1", "support"]])
"""),
    md("""
Low and High attain useful precision, but their recall remains around 0.54–0.62: some minority-class movies are still assigned Medium. Medium precision and recall are both high. Across the two untouched holdouts, selected LightGBM regression RMSLE is 1.88099 and 1.98056 (mean 1.93078); selected LightGBM classification Macro F1 is 0.72315 and 0.75018 (mean 0.73666). The spread matters: the hidden test score is not guaranteed by either estimate.
"""),
    code("""
cv_rows = []
for task, fit_index, selected_name in [
    ("regression", reg_fit, best_reg["name"]),
    ("classification", cls_fit, best_cls["name"]),
]:
    spec = next(s for s in SPECS if s["name"] == selected_name)
    splitter = (
        KFold(n_splits=3, shuffle=True, random_state=2026)
        if task == "regression" else
        StratifiedKFold(n_splits=3, shuffle=True, random_state=2026)
    )
    labels_for_split = train["rating"].iloc[fit_index] if task == "classification" else None
    for fold, (inner_fit, inner_valid) in enumerate(
        splitter.split(fit_index, labels_for_split), start=1
    ):
        fit_rows, valid_rows = fit_index[inner_fit], fit_index[inner_valid]
        pipeline = make_candidate(spec)
        y_fit = np.log1p(train["revenue"].iloc[fit_rows]) if task == "regression" else train["rating"].iloc[fit_rows]
        pipeline.fit(X.iloc[fit_rows], y_fit)
        if task == "regression":
            prediction = pipeline.predict(X.iloc[valid_rows])
            score = score_predictions(task, train["revenue"].iloc[valid_rows], prediction)["rmsle"]
        else:
            prediction = adjusted_predictions(
                pipeline, pipeline.predict_proba(X.iloc[valid_rows]),
                threshold["low"], threshold["high"],
            )
            score = score_predictions(task, train["rating"].iloc[valid_rows], prediction)["macro_f1"]
        cv_rows.append({"task": task, "fold": fold, "score": score})
cv_table = pd.DataFrame(cv_rows)
display(cv_table)
display(cv_table.groupby("task")["score"].agg(["mean", "std"]).round(5))
"""),
    md("""
The three-fold check uses only the original development fit portion, with smaller training folds, and leaves the tuning and holdout portions out of this diagnostic. It assesses sensitivity to the training split rather than replacing the independent holdouts.

## 5. Final choice and practical limits

The submission script trains the selected LightGBM regressor and classifier once on all training rows. It applies the fitted preprocessing to test features, inverts the regression log transform, and applies the frozen Low 1.10 / Medium 1.00 / High 1.25 probability multipliers. It does not read test targets or combine the two datasets. The measured end-to-end time for that script was 4.667 seconds on my local Python 3.13 environment, including data loading and both CSV outputs; it was not measured on a CSE server.

This notebook records internal validation only. Target provenance for rating is not documented, so the raw vote_average signal remains a possible label proxy. The final script follows the assignment's prohibition on cross-target features, test-set training, hard-coded predictions, and hard-coded input paths.
"""),
]

notebook.metadata["kernelspec"] = {
    "display_name": "Python 3.13",
    "language": "python",
    "name": "python3",
}
notebook.metadata["language_info"] = {
    "name": "python",
    "version": "3.13.15",
    "file_extension": ".py",
    "mimetype": "text/x-python",
    "pygments_lexer": "ipython3",
}
nbformat.write(notebook, OUTPUT)
print(f"Created {OUTPUT.name} with {len(notebook.cells)} cells")
