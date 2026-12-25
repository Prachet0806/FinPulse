"""Reproduce the offline Telco proxy evaluation and allocator benchmark."""

import argparse
import hashlib
import sys
from pathlib import Path

# Support the same direct script invocation as the training CLI.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from configs.settings import (
    BASE_DIR,
    EXACT_ALLOCATION_MAX_CUSTOMERS,
    MONTHLY_BUDGET,
    RANDOM_SEED,
    RAW_DATA_PATH,
    TENURE_BINS,
    TEST_SIZE,
)
from decision_engine.optimizer import build_strategy_candidates
from decision_engine.portfolio_allocator import allocate_portfolio
from ingestion.loader import load_data
from ingestion.validator import validate_data
from intelligence.segmentation.segmenter import (
    SEGMENT_FEATURES,
    apply_segment_models,
    candidate_silhouette_scores,
)
from pipeline.model_bundle import train_and_evaluate

matplotlib.use("Agg")
from matplotlib import pyplot as plt


THRESHOLD = 0.5
COHORT_SIZES = (180, 200, 220)
REPEATS = 30
TIGHT_BUDGET = 250
METRICS_HEADER = "ROC-AUC | PR-AUC (AP) | Precision | Recall | Brier"
REASON_LABELS = {
    "missing_required_columns": "Missing required columns",
    "missing_customer_id": "Missing or blank customer ID",
    "invalid_tenure": "Missing, nonnumeric, non-finite, or negative tenure",
    "invalid_monthly_charges": "Missing, nonnumeric, non-finite, or negative monthly charges",
    "invalid_total_charges": "Negative or infinite total charges",
    "invalid_churn_label": "Missing or invalid churn label",
    "conflicting_customer_id": "Rows with conflicting records for the same customer ID",
}


def metrics_cells(labels, probabilities):
    predicted = probabilities >= THRESHOLD
    has_both_classes = labels.nunique() == 2
    scores = (
        roc_auc_score(labels, probabilities) if has_both_classes else None,
        average_precision_score(labels, probabilities) if has_both_classes else None,
        precision_score(labels, predicted, zero_division=0),
        recall_score(labels, predicted, zero_division=0),
        brier_score_loss(labels, probabilities),
    )
    return " | ".join("—" if score is None else f"{score:.3f}" for score in scores)


def baseline_predictions(bundle, train, train_transformed, holdout, scored, y_train):
    features = bundle["feature_columns"]
    train_features = apply_segment_models(train_transformed, bundle["segments"])[features]
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    logistic.fit(train_features, y_train)

    bins = [*TENURE_BINS, np.inf]
    train_tenure = pd.cut(train["tenure"], bins, include_lowest=True)
    holdout_tenure = pd.cut(holdout["tenure"], bins, include_lowest=True)
    prevalence = y_train.mean()
    rates = y_train.groupby(train_tenure, observed=True).mean()
    tenure_scores = holdout_tenure.map(rates).astype(float).fillna(prevalence)
    return {
        "Majority class (training prevalence)": np.full(len(holdout), prevalence),
        "Tenure only": tenure_scores.to_numpy(),
        "Logistic regression": logistic.predict_proba(scored[features])[:, 1],
        "Random Forest": scored["churn_probability"].to_numpy(),
    }


def write_calibration(labels, predictions, path):
    fig, (reliability, frequency) = plt.subplots(
        2, 1, figsize=(7.8, 6.5), sharex=True, height_ratios=(3, 1), layout="constrained"
    )
    reliability.plot([0, 1], [0, 1], linestyle="--", color="0.45", label="Perfect calibration")
    colors = ("#63656c", "#9d4705", "#00796e", "#3853a9")
    for (name, probabilities), color in zip(predictions.items(), colors):
        observed, predicted = calibration_curve(labels, probabilities, n_bins=10)
        reliability.plot(predicted, observed, "o-", label=name, color=color, markersize=5)
        frequency.hist(probabilities, bins=np.linspace(0, 1, 11), histtype="step", color=color)
    reliability.set(
        title="Churn probability calibration on the Telco proxy holdout",
        ylabel="Observed churn fraction", ylim=(-0.03, 1.03),
    )
    reliability.legend(loc="upper left", frameon=False)
    frequency.set(xlabel="Predicted churn probability", ylabel="Holdout rows", xlim=(0, 1))
    for axis in (reliability, frequency):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def benchmark_allocators(scored):
    rng = np.random.default_rng(RANDOM_SEED)
    net_values, costs = build_strategy_candidates(scored)
    for size in COHORT_SIZES:
        if size > len(scored):
            continue
        inputs = []
        for _ in range(REPEATS):
            cohort = scored.iloc[rng.choice(len(scored), size=size, replace=False)]
            cohort_values = {name: values.loc[cohort.index] for name, values in net_values.items()}
            cohort_costs = {name: values.loc[cohort.index] for name, values in costs.items()}
            inputs.append((cohort, cohort_values, cohort_costs))

        reference = None
        for budget in (MONTHLY_BUDGET, TIGHT_BUDGET):
            exact = pd.DataFrame([
                allocate_portfolio(*cohort_input, method="exact", budget=budget)[1]
                for cohort_input in inputs
            ])
            greedy = pd.DataFrame([
                allocate_portfolio(*cohort_input, method="greedy", budget=budget)[1]
                for cohort_input in inputs
            ])
            optimum = exact["total_net_value"]
            gaps = (optimum - greedy["total_net_value"]).round(2)
            if gaps.lt(0).any():
                raise RuntimeError(f"Greedy exceeded exact for {size} customers at ${budget:,.0f}")
            positive = optimum.gt(0)
            relative = 100 * gaps[positive] / optimum[positive]
            relative_cells = (
                f"{relative.mean():.2f}% | {relative.median():.2f}% | "
                f"{relative.quantile(0.95):.2f}% | {relative.max():.2f}%"
                if len(relative) else "— | — | — | —"
            )
            gap_row = (
                f"| {size} | ${budget:,.0f} | {REPEATS} | {gaps.gt(0).sum()} | {len(relative)} | "
                f"{relative_cells} | ${gaps.mean():,.2f} | ${gaps.max():,.2f} |"
            )
            value_lost = "—" if reference is None else f"{optimum.lt(reference).sum()}/{REPEATS}"
            max_cost = max(exact["total_cost"].max(), greedy["total_cost"].max())
            budget_row = (
                f"| {size} | ${budget:,.0f} | {exact['total_cost'].eq(budget).sum()}/{REPEATS} | "
                f"{greedy['total_cost'].eq(budget).sum()}/{REPEATS} | {value_lost} | ${max_cost:,.2f} |"
            )
            yield gap_row, budget_row
            if reference is None:
                reference = optimum


def render_report(data_path, data_bytes, bundle, evaluation, train, holdout, output_dir):
    validation = bundle["metadata"]["validation_report"]
    lf_csv = data_bytes.replace(b"\r\n", b"\n")
    scored, impact, _, _ = evaluation
    if not scored.index.equals(holdout.index):
        raise RuntimeError("Baseline holdout does not match the production evaluation")
    y_train = train["Churn"].eq("Yes").astype(int)
    y_holdout = holdout["Churn"].eq("Yes").astype(int)
    train_transformed = bundle["transformer"].transform(train)
    predictions = baseline_predictions(bundle, train, train_transformed, holdout, scored, y_train)

    lines = [
        "# Offline proxy results",
        "",
        "Generated by `python scripts/report_metrics.py` from the repository root.",
        "",
        f"- Input file `{data_path.name}`",
        f"- Raw CSV SHA-256 `{hashlib.sha256(data_bytes).hexdigest()}`",
        f"- CSV SHA-256 with LF line endings `{hashlib.sha256(lf_csv).hexdigest()}`",
        f"- Random seed `{RANDOM_SEED}` for the split, fitted models with randomized training, "
        "silhouette sampling, and allocator sampling",
        f"- {1 - TEST_SIZE:.0%}/{TEST_SIZE:.0%} stratified train/holdout after validation. "
        f"Training has {len(train):,} rows and {y_train.sum():,} churners ({y_train.mean():.1%}). "
        f"Holdout has {len(holdout):,} rows and {y_holdout.sum():,} churners ({y_holdout.mean():.1%}).",
        f"- Python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}, "
        f"pandas {pd.__version__}, NumPy {np.__version__}, SciPy {scipy.__version__}, "
        f"Matplotlib {matplotlib.__version__}",
        "",
        "## Churn prediction",
        "",
        f"All models use the same untouched holdout and a fixed churn threshold of `p ≥ {THRESHOLD:.2f}`. "
        "PR-AUC uses average precision (AP). Lower Brier is better. Precision and recall use "
        "zero for an undefined denominator.",
        "",
        f"| Model | {METRICS_HEADER} |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, probabilities in predictions.items():
        lines.append(f"| {name} | {metrics_cells(y_holdout, probabilities)} |")
    lines += [
        "",
        f"- **Majority class.** Every row receives the training churn prevalence ({y_train.mean():.1%}), "
        "so the 0.50 threshold gives the majority label on this dataset.",
        "- **Tenure only.** Scores are the training churn rate in the tenure buckets ending at "
        f"{', '.join(map(str, TENURE_BINS[1:]))} months, plus an open-ended last bucket. "
        "An empty bucket uses the overall training churn rate.",
        "- **Logistic regression.** L2-regularized logistic regression (C=1, unweighted) on the "
        "same inputs as the Random Forest, with standardization fit on training rows.",
        "- **Random Forest.** The current FinPulse bundle model, evaluated through the normal "
        "scoring path. All models use their original probability estimates.",
        "",
        "### Calibration",
        "",
        "The upper panel compares mean predicted probability and observed churn in nonempty "
        "equal-width bins (10 total). The lower panel shows how many predictions fall into "
        "each probability range. The diagonal marks ideal calibration.",
        "",
        "![Reliability curves and probability distributions for the four holdout models](images/calibration.png)",
        "",
        "### Random Forest by senior-citizen status",
        "",
        f"| SeniorCitizen (raw) | Rows | Churners | Churn rate | {METRICS_HEADER} |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if "SeniorCitizen" in holdout:
        groups = holdout["SeniorCitizen"].astype("string").fillna("Missing")
        for group in sorted(groups.unique()):
            mask = groups.eq(group)
            labels = y_holdout[mask]
            cells = metrics_cells(labels, predictions["Random Forest"][mask.to_numpy(dtype=bool)])
            lines.append(f"| {group} | {len(labels):,} | {labels.sum():,} | {labels.mean():.1%} | {cells} |")
    else:
        lines[-2:] = ["The input has no `SeniorCitizen` column."]
    lines += [
        "",
        "`SeniorCitizen` is not a model input. The table checks whether results still differ by group. "
        "Group estimates use the same 0.50 threshold. They describe this proxy split and "
        "carry different sample sizes and churn prevalence.",
        "",
        "## Segmentation",
        "",
        f"KMeans uses four standardized training features and scores silhouettes on "
        f"a reproducibly sampled subset of {min(len(train), 2000):,} training rows.",
        "",
        "| Candidate K | Silhouette | Selected |",
        "| ---: | ---: | :---: |",
    ]
    scaler, kmeans, medians = bundle["segments"]
    segment_features = train_transformed[SEGMENT_FEATURES]
    scaled = scaler.transform(segment_features.fillna(medians))
    for k, score in candidate_silhouette_scores(scaled).items():
        cell = "—" if score is None else f"{score:.4f}"
        selected = "Yes" if k == kmeans.n_clusters else ""
        lines.append(f"| {k} | {cell} | {selected} |")
    lines += [
        "",
        "## Quarantine and validation",
        "",
        f"Ingestion read {validation['n_input']:,} rows and kept {validation['n_output']:,}. "
        "One structurally invalid row can contribute to multiple reason counts.",
        "",
        "| Ingestion reason | Rows |",
        "| --- | ---: |",
    ]
    for reason, count in validation["quarantine_reasons"].items():
        lines.append(f"| {REASON_LABELS[reason]} | {count:,} |")
    lines += [
        f"| **Total quarantined (unique rows)** | **{validation['n_quarantined']:,}** |",
        "",
        f"Ingestion collapsed {validation['n_deduped']:,} exact duplicates. The loader and validator "
        f"found {validation['totalcharges_coerced_nulls']:,} missing or unparseable total-charge values "
        "before quarantine. Blank totals become zero for customers with zero tenure and use the "
        "training median otherwise.",
        "",
        f"On the scored holdout, {int(scored['is_clv_quarantined'].sum()):,} CLV results were flagged "
        "and set to zero because of invalid inputs or estimates. The simulator excluded "
        f"{impact['n_quarantined']:,} rows for unknown strategies, missing or non-finite inputs, "
        "churn probability outside [0, 1], or negative CLV.",
        "",
        "## Allocation benchmark",
        "",
        f"The benchmark draws {REPEATS} cohorts at each size from the scored holdout, without "
        "replacement within a cohort. Cohorts can overlap. The original seed and sampling order "
        f"are reused. Each cohort runs with the configured ${MONTHLY_BUDGET:,.0f} budget and a "
        f"${TIGHT_BUDGET:,.0f} stress-test budget, with identical eligible scenario values, costs, and caps. "
        "The benchmark forces both modes. Automatic allocation uses the exact solver up to "
        f"{EXACT_ALLOCATION_MAX_CUSTOMERS:,} customers and greedy above that or on a solver timeout. "
        "Explicit exact runs request zero relative solver gap and fail the report if the solver "
        "cannot complete within its 10-second limit.",
        "",
        "The gap is the exact objective minus the greedy objective. Relative gaps divide by the "
        "exact objective and exclude zero-objective cohorts. The objective is risk-adjusted "
        "scenario value, reported in simulated dollars.",
        "",
        "| Customers | Budget | Cohorts | Exact wins | Positive exact objective | Mean gap | Median gap | "
        "P95 gap | Max gap | Mean gap ($) | Max gap ($) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    benchmark = list(benchmark_allocators(scored))
    if benchmark:
        lines.extend(gap_row for gap_row, _ in benchmark)
        lines += [
            "",
            "### How often the budget binds",
            "",
            f"Full spend counts runs where spend equals the budget. The last count checks whether the "
            f"${TIGHT_BUDGET:,.0f} budget actually reduces the exact objective relative to the paired "
            f"${MONTHLY_BUDGET:,.0f} run. A reduced objective can also occur with unused budget because "
            "actions have discrete costs.",
            "",
            "| Customers | Budget | Exact spends full budget | Greedy spends full budget | "
            "Exact objective reduced vs. reference | Max spend (either mode) |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        lines.extend(budget_row for _, budget_row in benchmark)
    else:
        lines[-2:] = [f"The holdout has fewer than {min(COHORT_SIZES)} rows for the benchmark."]
    lines += [
        "",
        "The measured gaps apply to the sampled proxy cohorts under the configured scenario.",
        "",
        "See the [model card](model-card.md) for intended use, sensitive features, and limitations.",
    ]
    image_path = output_dir / "images" / "calibration.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    write_calibration(y_holdout, predictions, image_path)
    (output_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=RAW_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "docs")
    args = parser.parse_args()
    data_bytes = args.data_path.read_bytes()
    raw = load_data(args.data_path)
    if data_bytes != args.data_path.read_bytes():
        raise RuntimeError("Input file changed while loading")
    with threadpool_limits(limits=1):
        bundle, evaluation, _ = train_and_evaluate(raw, publish=False)
        clean = validate_data(raw, impute=False)
        train, holdout = train_test_split(
            clean, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=clean["Churn"]
        )
        render_report(
            args.data_path, data_bytes, bundle, evaluation, train, holdout, args.output_dir
        )
    print(f"Wrote {args.output_dir / 'results.md'} and {args.output_dir / 'images' / 'calibration.png'}")


if __name__ == "__main__":
    main()
