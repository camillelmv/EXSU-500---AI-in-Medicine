"""Compare the trained models with simple predictions that use no predictors.

Run train_models.py first. This script re-creates the same fixed train/test
splits, calculates simple baselines from the training portion only, and joins
their test scores with the already-saved model test scores.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from train_models import INPUT_CSV, SEED, TEST_SIZE


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_METRICS_CSV = PROJECT_DIR / "processed" / "model_results" / "model_metrics.csv"
OUTPUT_CSV = PROJECT_DIR / "processed" / "model_results" / "baseline_comparison.csv"


def make_binary_baseline(outcome, data):
    """Use the training-set positive rate as every test participant's score."""
    task = data.dropna(subset=[outcome]).copy()
    train, test = train_test_split(
        task,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=task[outcome].astype(int),
    )
    y_train = train[outcome].astype(int).to_numpy()
    y_test = test[outcome].astype(int).to_numpy()
    train_prevalence = float(y_train.mean())
    probabilities = np.full(len(y_test), train_prevalence, dtype=float)
    predicted = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()

    return {
        "outcome": outcome,
        "model": "training_prevalence_baseline",
        "n_total": len(task),
        "n_train": len(train),
        "n_test": len(test),
        "test_prevalence": float(y_test.mean()),
        "test_roc_auc": float(roc_auc_score(y_test, probabilities)),
        "test_average_precision": float(average_precision_score(y_test, probabilities)),
        "test_brier_score": float(brier_score_loss(y_test, probabilities)),
        "test_accuracy_at_0_5": float(accuracy_score(y_test, predicted)),
        "test_balanced_accuracy_at_0_5": float(
            balanced_accuracy_score(y_test, predicted)
        ),
        "test_sensitivity_at_0_5": float(tp / (tp + fn)) if (tp + fn) else np.nan,
        "test_specificity_at_0_5": float(tn / (tn + fp)) if (tn + fp) else np.nan,
        "test_tp": int(tp),
        "test_fp": int(fp),
        "test_tn": int(tn),
        "test_fn": int(fn),
    }


def make_numeric_baselines(outcome, data, stratify=None, ordinal=False):
    """Compare train-mean and train-median predictions on the held-out test set."""
    task = data.dropna(subset=[outcome]).copy()
    train, test = train_test_split(
        task,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=stratify,
    )
    y_train = train[outcome].astype(float).to_numpy()
    y_test = test[outcome].astype(float).to_numpy()
    predictions = [
        ("training_mean_baseline", float(np.mean(y_train))),
        ("training_median_baseline", float(np.median(y_train))),
    ]
    rows = []
    for name, constant in predictions:
        predicted = np.full(len(y_test), constant, dtype=float)
        row = {
            "outcome": outcome,
            "model": name,
            "n_total": len(task),
            "n_train": len(train),
            "n_test": len(test),
            "test_mae": float(mean_absolute_error(y_test, predicted)),
            "test_rmse": float(np.sqrt(mean_squared_error(y_test, predicted))),
        }
        if ordinal:
            predicted_class = np.clip(np.rint(predicted), 1, 5).astype(int)
            row["test_quadratic_weighted_kappa"] = float(
                cohen_kappa_score(
                    y_test.astype(int), predicted_class, weights="quadratic"
                )
            )
        rows.append(row)
    return rows


def main():
    if not INPUT_CSV.exists():
        raise SystemExit("Age-enriched data is missing. See the data setup in README.md.")
    if not MODEL_METRICS_CSV.exists():
        raise SystemExit("Model results are missing. Run train_models.py first.")

    data = pd.read_csv(INPUT_CSV)
    baseline_rows = []
    for outcome in ["sunburn_binary", "skin_cancer"]:
        baseline_rows.append(make_binary_baseline(outcome, data))

    count_task = data.dropna(subset=["sunburn_count"]).copy()
    baseline_rows.extend(
        make_numeric_baselines(
            "sunburn_count",
            data,
            stratify=count_task["sunburn_binary"].astype(int),
        )
    )

    reaction_task = data.dropna(subset=["skin_reaction_ordinal"]).copy()
    baseline_rows.extend(
        make_numeric_baselines(
            "skin_reaction_ordinal",
            data,
            stratify=reaction_task["skin_reaction_ordinal"].astype(int),
            ordinal=True,
        )
    )

    model_metrics = pd.read_csv(MODEL_METRICS_CSV)
    model_metrics = model_metrics[
        model_metrics["outcome"].isin(
            ["sunburn_binary", "skin_cancer", "sunburn_count", "skin_reaction_ordinal"]
        )
    ]
    comparison = pd.concat(
        [model_metrics, pd.DataFrame(baseline_rows)], ignore_index=True, sort=False
    )
    comparison.to_csv(OUTPUT_CSV, index=False)

    display_columns = [
        column
        for column in [
            "outcome",
            "model",
            "n_test",
            "test_prevalence",
            "test_roc_auc",
            "test_average_precision",
            "test_brier_score",
            "cutoff",
            "test_balanced_accuracy_at_0_5",
            "test_balanced_accuracy_at_cutoff",
            "test_mae",
            "test_rmse",
            "test_quadratic_weighted_kappa",
        ]
        if column in comparison.columns
    ]
    print("Baseline and model test scores:")
    print(comparison[display_columns].to_string(index=False))
    print(f"\nSaved comparison to: {OUTPUT_CSV}")
    print("For error and Brier scores, lower is better; for AUC and kappa, higher is better.")
    print("The baselines use training data only and make the same fixed test split as the models.")


if __name__ == "__main__":
    main()
