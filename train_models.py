"""Train and compare baseline models on the prepared NHANES 2009-2016 data.

This is an educational analysis, not a clinical tool. The script creates one
stratified 80/20 train/test split per outcome and runs 5-fold CV on training data.
Preprocessing is fitted inside each training fold to avoid information leakage.
"""
from pathlib import Path
import warnings

try:
    import numpy as np
    import pandas as pd
    from statsmodels.discrete.discrete_model import Logit, NegativeBinomial
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    from statsmodels.tools.tools import add_constant
    from sklearn.base import BaseEstimator, RegressorMixin
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        auc,
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        brier_score_loss,
        cohen_kappa_score,
        confusion_matrix,
        mean_absolute_error,
        mean_squared_error,
        roc_auc_score,
        make_scorer,
        precision_recall_curve,
        roc_curve,
    )
    from sklearn.model_selection import (
        StratifiedKFold,
        cross_val_predict,
        cross_validate,
        train_test_split,
    )
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
except ImportError as error:
    raise SystemExit(
        f"A required modeling package is missing: {error.name}. "
        "In the VS Code terminal, run: python -m pip install -r requirements.txt"
    )

PROJECT_DIR = Path(__file__).resolve().parent
INPUT_CSV = PROJECT_DIR / "processed" / "nhanes_2009_2016_with_age.csv"
OUTPUT_DIR = PROJECT_DIR / "processed" / "model_results"
SEED = 42
TEST_SIZE = 0.20
N_FOLDS = 5
FOREST_SETTINGS = {
    "skin_cancer": {"max_depth": 6, "min_samples_leaf": 15},
    "sunburn_binary": {"max_depth": 10, "min_samples_leaf": 30},
}
CANCER_VALIDATION_SPECIFICITY = 0.90

NUMERIC_PREDICTORS = ["DED120", "DED125", "RIDAGEYR"]
CATEGORICAL_PREDICTORS = ["DEQ034A", "DEQ034C", "DEQ034D"]
STATUS_FLAGS = [
    "DED120_not_applicable",
    "DED125_not_applicable",
    "DEQ034A_no_sun",
]
MODEL_INPUTS = NUMERIC_PREDICTORS + CATEGORICAL_PREDICTORS + STATUS_FLAGS


class NegativeBinomialRegressor(RegressorMixin, BaseEstimator):
    """Scikit-learn wrapper for statsmodels' NB2 count regression."""

    def __init__(self, maxiter=300):
        self.maxiter = maxiter

    def fit(self, X, y):
        X_array = np.asarray(X, dtype=float)
        y_array = np.asarray(y, dtype=float)
        design = add_constant(X_array, has_constant="add")
        model = NegativeBinomial(y_array, design, loglike_method="nb2")
        self.result_ = model.fit(disp=False, maxiter=self.maxiter)
        return self

    def predict(self, X):
        X_array = np.asarray(X, dtype=float)
        design = add_constant(X_array, has_constant="add")
        return np.asarray(self.result_.predict(exog=design), dtype=float)


class OrderedLogitRegressor(RegressorMixin, BaseEstimator):
    """Ordinal logistic model; predict the expected response category."""

    def __init__(self, maxiter=500):
        self.maxiter = maxiter

    def fit(self, X, y):
        X_array = np.asarray(X, dtype=float)
        y_array = np.asarray(y, dtype=int)
        self.categories_ = np.sort(np.unique(y_array))
        endog = pd.Series(pd.Categorical(y_array, categories=self.categories_, ordered=True))
        # OrderedModel estimates its own category thresholds; do not add a constant.
        model = OrderedModel(endog, X_array, distr="logit")
        self.result_ = model.fit(method="bfgs", disp=False, maxiter=self.maxiter)
        return self

    def predict(self, X):
        X_array = np.asarray(X, dtype=float)
        probabilities = np.asarray(
            self.result_.model.predict(self.result_.params, exog=X_array), dtype=float
        )
        return probabilities @ self.categories_.astype(float)


def make_preprocessor():
    """Fit imputation, scaling, and category encoding on training rows only."""
    numeric_steps = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_steps = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_steps, NUMERIC_PREDICTORS),
            ("responses", categorical_steps, CATEGORICAL_PREDICTORS),
        ],
        remainder="passthrough",
        sparse_threshold=0,
    )


def make_pipeline(model):
    return Pipeline([("prepare", make_preprocessor()), ("model", model)])


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def quadratic_weighted_kappa(y_true, y_pred):
    rounded = np.clip(np.rint(y_pred), 1, 5).astype(int)
    return cohen_kappa_score(y_true, rounded, weights="quadratic")


def format_coefficients(feature_names, params, pvalues, confidence_intervals):
    rows = []
    for name, beta, p_value, interval in zip(
        feature_names, params, pvalues, confidence_intervals
    ):
        rows.append(
            (str(name), float(beta), float(p_value), float(interval[0]), float(interval[1]))
        )
    return (
        "; ".join(f"{name}: {beta:.4f}" for name, beta, _, _, _ in rows),
        "; ".join(f"{name}: {p_value:.4g}" for name, _, p_value, _, _ in rows),
        "; ".join(f"{name}: {low:.4f}" for name, _, _, low, _ in rows),
        "; ".join(f"{name}: {high:.4f}" for name, _, _, _, high in rows),
    )


def logistic_coefficient_row(outcome, model_name, pipeline, X_train, y_train):
    """Refit on the transformed training fold to obtain logistic coefficient p-values."""
    if model_name != "logistic_regression":
        return None

    try:
        prepared = pipeline.named_steps["prepare"].transform(X_train)
        feature_names = pipeline.named_steps["prepare"].get_feature_names_out(MODEL_INPUTS)
        design = add_constant(prepared, has_constant="add")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = Logit(np.asarray(y_train, dtype=int), design).fit(disp=False)
        names = ["Intercept"] + [str(name) for name in feature_names]
        beta, p_value, ci95_low, ci95_high = format_coefficients(
            names,
            result.params,
            result.pvalues,
            result.conf_int(alpha=0.05),
        )
    except Exception as error:
        print(f"Could not calculate logistic coefficients for {outcome}: {error}")
        return None
    return {
        "outcome": outcome,
        "model": model_name,
        "beta": beta,
        "p_value": p_value,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
    }

def auprc_score(y_true, y_probability):
    precision, recall, _ = precision_recall_curve(
        y_true, y_probability
    )
    return float(auc(recall, precision))

def run_cv(model, X_train, y_train, outcome, seed_strata=None):
    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    strata = y_train if seed_strata is None else seed_strata
    folds = list(splitter.split(X_train, strata))

    if outcome in ["sunburn_binary", "skin_cancer"]:
        scoring = {
            "roc_auc": "roc_auc",
            "average_precision": "average_precision",
		"auprc": make_scorer(auprc_score, response_method="predict_proba"),
            "neg_brier": "neg_brier_score",
        }
    elif outcome == "skin_reaction_ordinal":
        scoring = {
            "neg_mae": "neg_mean_absolute_error",
            "neg_rmse": "neg_root_mean_squared_error",
            "quadratic_kappa": make_scorer(quadratic_weighted_kappa),
        }
    else:
        scoring = {
            "neg_mae": "neg_mean_absolute_error",
            "neg_rmse": "neg_root_mean_squared_error",
        }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=folds,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
    result = {"cv_folds": N_FOLDS}
    for name in scoring:
        values = scores[f"test_{name}"]
        if name.startswith("neg_"):
            name = name.removeprefix("neg_")
            values = -values
        result[f"cv_{name}_mean"] = float(np.mean(values))
        result[f"cv_{name}_std"] = float(np.std(values, ddof=1))
    return result


def make_binary_forest(outcome):
    return RandomForestClassifier(
        n_estimators=300, random_state=SEED, n_jobs=1, **FOREST_SETTINGS[outcome]
    )


def binary_train_test(task, outcome):
    y = task[outcome].astype(int)
    return train_test_split(
        task[MODEL_INPUTS], y, task, test_size=TEST_SIZE,
        random_state=SEED, stratify=y,
    )


def select_binary_cutoff(pipeline, outcome, X_train, y_train):
    """Choose the cutoff using only out-of-fold training probabilities."""
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    scores = cross_val_predict(
        pipeline, X_train, y_train, cv=folds, method="predict_proba"
    )[:, 1]
    fpr, tpr, cutoffs = roc_curve(y_train, scores, drop_intermediate=False)
    eligible = np.flatnonzero(np.isfinite(cutoffs))
    if outcome == "skin_cancer":
        eligible = eligible[1 - fpr[eligible] >= CANCER_VALIDATION_SPECIFICITY]
        if not len(eligible):
            return 1.0, "validation_specificity_at_least_90_percent"
        best = eligible[np.argmax(tpr[eligible])]
        rule = "validation_specificity_at_least_90_percent"
    else:
        best = eligible[np.argmax(tpr[eligible] - fpr[eligible])]
        rule = "validation_max_balanced_accuracy"
    return float(cutoffs[best]), rule


def evaluate_binary(outcome, model_name, model, data, metric_rows, prediction_rows, coefficient_rows):
    task = data.dropna(subset=[outcome]).copy()
    X_train, X_test, y_train, y_test, _, test_rows = binary_train_test(task, outcome)
    pipeline = make_pipeline(model)
    cv = run_cv(pipeline, X_train, y_train, outcome)
    pipeline.fit(X_train, y_train)
    coefficient_row = logistic_coefficient_row(
        outcome, model_name, pipeline, X_train, y_train
    )
    if coefficient_row is not None:
        coefficient_rows.append(coefficient_row)
    probability = pipeline.predict_proba(X_test)[:, 1]
    precision, recall, _ = precision_recall_curve(y_test, probability)
    predicted = (probability >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()

    metrics = {
        "outcome": outcome,
        "model": model_name,
        "n_total": len(task),
        "n_train": len(y_train),
        "n_test": len(y_test),
        "test_prevalence": float(y_test.mean()),
        "test_roc_auc": float(roc_auc_score(y_test, probability)),
        "test_average_precision": float(average_precision_score(y_test, probability)),
        "test_brier_score": float(brier_score_loss(y_test, probability)),
        "test_auprc": float(auc(recall, precision)),
        "test_accuracy_at_0_5": float(accuracy_score(y_test, predicted)),
        "test_balanced_accuracy_at_0_5": float(balanced_accuracy_score(y_test, predicted)),
        "test_sensitivity_at_0_5": float(tp / (tp + fn)) if (tp + fn) else np.nan,
        "test_specificity_at_0_5": float(tn / (tn + fp)) if (tn + fp) else np.nan,
        "test_tp": int(tp), "test_fp": int(fp), "test_tn": int(tn), "test_fn": int(fn),
        **cv,
    }
    cutoff = 0.5
    if model_name == "random_forest_classifier":
        cutoff, rule = select_binary_cutoff(pipeline, outcome, X_train, y_train)
        cutoff_predictions = (probability >= cutoff).astype(int)
        tn_cut, fp_cut, fn_cut, tp_cut = confusion_matrix(
            y_test, cutoff_predictions, labels=[0, 1]
        ).ravel()
        metrics.update({
            "cutoff": cutoff, "cutoff_rule": rule,
			"test_accuracy_at_cutoff": accuracy_score(y_test, cutoff_predictions),
            "test_balanced_accuracy_at_cutoff": balanced_accuracy_score(y_test, cutoff_predictions),
            "test_sensitivity_at_cutoff": tp_cut / (tp_cut + fn_cut),
            "test_specificity_at_cutoff": tn_cut / (tn_cut + fp_cut),
            "test_tp_at_cutoff": tp_cut, "test_fp_at_cutoff": fp_cut,
            "test_tn_at_cutoff": tn_cut, "test_fn_at_cutoff": fn_cut,
        })
    metric_rows.append(metrics)
    prediction_rows.append(
        pd.DataFrame(
            {
                "participant_id": test_rows["participant_id"].to_numpy(),
                "cycle": test_rows["cycle"].to_numpy(),
                "outcome": outcome,
                "model": model_name,
                "actual": y_test.to_numpy(),
                "predicted_class_at_0_5": predicted,
                "cutoff": cutoff,
                "predicted_class_at_cutoff": (probability >= cutoff).astype(int),
                "predicted_probability": probability,
            }
        )
    )


def evaluate_regression(
    outcome, model_name, model, data, metric_rows, prediction_rows,
    coefficient_rows, strata=None,
):
    task = data.dropna(subset=[outcome]).copy()
    X = task[MODEL_INPUTS]
    y = task[outcome].astype(float)
    X_train, X_test, y_train, y_test, train_rows, test_rows = train_test_split(
        X, y, task, test_size=TEST_SIZE, random_state=SEED, stratify=strata
    )
    pipeline = make_pipeline(model)
    train_strata = None
    if outcome == "sunburn_count":
        train_strata = train_rows["sunburn_binary"].astype(int)
    cv = run_cv(pipeline, X_train, y_train, outcome, seed_strata=train_strata)
    pipeline.fit(X_train, y_train)
    if model_name in ["negative_binomial_nb2", "ordinal_logistic"]:
        prepared = pipeline.named_steps["prepare"].transform(X_train)
        feature_names = pipeline.named_steps["prepare"].get_feature_names_out(MODEL_INPUTS)
        model_result = pipeline.named_steps["model"].result_

        if model_name == "negative_binomial_nb2":
            names = ["Intercept"] + [str(name) for name in feature_names]
            count = len(names)
            beta, p_value, ci95_low, ci95_high = format_coefficients(
                names,
                np.asarray(model_result.params[:count]),
                np.asarray(model_result.pvalues[:count]),
                np.asarray(model_result.conf_int(alpha=0.05)[:count]),
            )
        else:
            names = [str(name) for name in feature_names]
            count = len(names)
            beta, p_value, ci95_low, ci95_high = format_coefficients(
                names,
                np.asarray(model_result.params[:count]),
                np.asarray(model_result.pvalues[:count]),
                np.asarray(model_result.conf_int(alpha=0.05)[:count]),
            )

        coefficient_rows.append({
            "outcome": outcome,
            "model": model_name,
            "beta": beta,
            "p_value": p_value,
            "ci95_low": ci95_low,
            "ci95_high": ci95_high,
        })
    predicted = np.clip(pipeline.predict(X_test), 0, None)

    metrics = {
        "outcome": outcome,
        "model": model_name,
        "n_total": len(task),
        "n_train": len(y_train),
        "n_test": len(y_test),
        "test_mae": float(mean_absolute_error(y_test, predicted)),
        "test_rmse": rmse(y_test, predicted),
        **cv,
    }
    if outcome == "skin_reaction_ordinal":
        metrics["test_quadratic_weighted_kappa"] = float(
            quadratic_weighted_kappa(y_test, predicted)
        )
    metric_rows.append(metrics)
    prediction_rows.append(
        pd.DataFrame(
            {
                "participant_id": test_rows["participant_id"].to_numpy(),
                "cycle": test_rows["cycle"].to_numpy(),
                "outcome": outcome,
                "model": model_name,
                "actual": y_test.to_numpy(),
                "predicted_value": predicted,
            }
        )
    )
    if model_name == "negative_binomial_nb2":
        model_result = pipeline.named_steps["model"].result_
        with (OUTPUT_DIR / "negative_binomial_summary.txt").open("w", encoding="utf-8") as file:
            file.write(model_result.summary().as_text())
    if model_name == "ordinal_logistic":
        model_result = pipeline.named_steps["model"].result_
        with (OUTPUT_DIR / "ordinal_logistic_summary.txt").open("w", encoding="utf-8") as file:
            file.write(model_result.summary().as_text())


def main():
    if not INPUT_CSV.exists():
        raise SystemExit(
            "Age-enriched data is missing. See the data setup in README.md."
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(INPUT_CSV)
    metric_rows = []
    prediction_rows = []
    coefficient_rows = []

    print("Training on prepared pooled NHANES data...")
    print("Preprocessing is fitted separately inside each training fold.")
    print("Age and three special-response flags are included with the five original inputs.")
    print("Skin cancer positive includes MCQ230A-D codes 25, 32, or 33.")

    for outcome in ["sunburn_binary", "skin_cancer"]:
        binary_models = [
            ("logistic_regression", LogisticRegression(max_iter=2000, random_state=SEED)),
            ("random_forest_classifier", make_binary_forest(outcome)),
        ]
        for model_name, model in binary_models:
            evaluate_binary(
                outcome, model_name, model, data,
                metric_rows, prediction_rows, coefficient_rows,
            )
            print(f"Finished {outcome} / {model_name}")

    count_models = [
        ("negative_binomial_nb2", NegativeBinomialRegressor(maxiter=300)),
        (
            "random_forest_regressor",
            RandomForestRegressor(
                n_estimators=300, min_samples_leaf=5, random_state=SEED, n_jobs=1
            ),
        ),
    ]
    # Stratify count splits by whether the participant had any sunburn.
    count_task = data.dropna(subset=["sunburn_count"]).copy()
    count_strata = count_task["sunburn_binary"].astype(int)
    for model_name, model in count_models:
        evaluate_regression(
            "sunburn_count", model_name, model, data, metric_rows, prediction_rows,
            coefficient_rows, strata=count_strata,
        )
        print(f"Finished sunburn_count / {model_name}")

    ordinal_models = [
        ("ordinal_logistic", OrderedLogitRegressor(maxiter=500)),
        (
            "random_forest_regressor",
            RandomForestRegressor(
                n_estimators=300, min_samples_leaf=5, random_state=SEED, n_jobs=1
            ),
        ),
    ]
    ordinal_task = data.dropna(subset=["skin_reaction_ordinal"]).copy()
    for model_name, model in ordinal_models:
        evaluate_regression(
            "skin_reaction_ordinal", model_name, model, data, metric_rows, prediction_rows,
            coefficient_rows, strata=ordinal_task["skin_reaction_ordinal"].astype(int),
        )
        print(f"Finished skin_reaction_ordinal / {model_name}")

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    coefficients = pd.DataFrame(
        coefficient_rows,
        columns=["outcome", "model", "beta", "p_value", "ci95_low", "ci95_high"],
    )
    metrics_path = OUTPUT_DIR / "model_metrics.csv"
    predictions_path = OUTPUT_DIR / "test_predictions.csv"
    coefficients_path = OUTPUT_DIR / "model_coefficients.csv"
    metrics.to_csv(metrics_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    coefficients.to_csv(coefficients_path, index=False)

    print("\nTest-set metrics:")
    show_columns = [
        column for column in [
            "outcome", "model", "n_test", "test_roc_auc", "test_average_precision",
            "cv_auprc_mean", "cv_auprc_std", 
		"test_auprc", "test_brier_score", "cutoff",
            "test_balanced_accuracy_at_0_5", "test_balanced_accuracy_at_cutoff",
            "test_mae", "test_rmse", "test_quadratic_weighted_kappa",
        ] if column in metrics.columns
    ]
    print(metrics[show_columns].to_string(index=False))
    print(f"\nSaved metrics to: {metrics_path}")
    print(f"Saved test predictions to: {predictions_path}")
    print(f"Saved regression coefficients and p-values to: {coefficients_path}")
    print("\nCautions: results are unweighted NHANES sample estimates, not national estimates.")
    print("DEQ038Q values of 20 are top-coded as 20 or more and are treated as 20 here.")
    print("These exploratory models are not for clinical use.")


def show_columns(frame, columns):
    """Print only the columns that are useful in the brief console summary."""
    return frame[columns]


if __name__ == "__main__":
    main()
