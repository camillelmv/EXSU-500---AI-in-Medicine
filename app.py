"""Clinician-friendly educational demo for the NHANES skin project."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Import custom estimator classes before loading joblib files. Pickle needs the
# module containing those classes to be importable.
from train_models import NegativeBinomialRegressor, OrderedLogitRegressor  # noqa: F401


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "demo_models"
MODEL_MANIFEST_PATH = MODEL_DIR / "model_manifest.csv"
METRICS_PATH = PROJECT_DIR / "processed" / "model_results" / "model_metrics.csv"
BASELINE_PATH = PROJECT_DIR / "processed" / "model_results" / "baseline_comparison.csv"
COEFFICIENTS_PATH = PROJECT_DIR / "processed" / "model_results" / "model_coefficients.csv"

OUTCOME_LABELS = {
    "sunburn_binary": "Any sunburn",
    "skin_cancer": "Self-reported skin-cancer history",
    "sunburn_count": "Annual sunburn count",
    "skin_reaction_ordinal": "Ordinal skin-reaction category",
}
REGRESSION_MODEL_LABELS = {
    "logistic_regression": "Logistic regression",
    "negative_binomial_nb2": "Negative Binomial regression (NB2)",
    "ordinal_logistic": "Ordinal logistic regression",
}
FREQUENCY_LABELS = {
    2: "Most of the time",
    3: "Sometimes",
    4: "Rarely",
    5: "Never",
}

FREQUENCY_OPTIONS = {
    "Always": 1,
    "Most of the time": 2,
    "Sometimes": 3,
    "Rarely": 4,
    "Never": 5,
    "No answer / don't know": np.nan,
}
SHADE_OPTIONS = {
    **FREQUENCY_OPTIONS,
    "Does not go out in the sun": np.nan,
}
REACTION_LABELS = {
    1: "Severe sunburn with blisters",
    2: "Severe sunburn for a few days with peeling",
    3: "Mild burn with some tanning",
    4: "Skin turns darker without a sunburn",
    5: "Nothing would happen in half an hour",
}
OUTCOME_FILES = {
    "sunburn_binary": "sunburn_binary.joblib",
    "skin_cancer": "skin_cancer.joblib",
    "sunburn_count": "sunburn_count.joblib",
    "skin_reaction_ordinal": "skin_reaction_ordinal.joblib",
}


st.set_page_config(
    page_title="Sun Exposure and Skin Cancer History",
    page_icon="☀️",
    layout="centered",
)


@st.cache_resource
def load_models():
    models = {
        outcome: joblib.load(MODEL_DIR / filename)
        for outcome, filename in OUTCOME_FILES.items()
    }
    manifest = pd.read_csv(MODEL_MANIFEST_PATH).set_index("outcome")
    cutoffs = manifest["cutoff"].dropna().to_dict()
    return models, cutoffs


def outdoor_minutes_input(label, help_text, key):
    """Collect an NHANES-compatible outdoor-time value and status flag."""
    status = st.selectbox(
        label,
        ["Enter minutes", "No time outdoors", "Not applicable", "Unknown / not answered"],
        index=0,
        key=f"{key}_status",
        help=help_text,
    )
    value = np.nan
    not_applicable = 0
    if status == "Enter minutes":
        entered_minutes = st.number_input(
            f"{label} (minutes)",
            min_value=0,
            max_value=480,
            value=60,
            step=1,
            key=f"{key}_minutes",
            help=(
                "Enter 0 for no time outdoors. NHANES groups 1–14 minutes as 14; "
                "this form accepts 1–13 and maps them to 14 for the model."
            ),
        )
        # NHANES releases 1–14 minutes as the grouped value 14.
        value = 14 if 0 < entered_minutes <= 14 else entered_minutes
    elif status == "No time outdoors":
        value = 0
    elif status == "Not applicable":
        not_applicable = 1
    return value, not_applicable


def get_probability(pipeline, row, positive_class=1):
    classes = pipeline.named_steps["model"].classes_
    positive_index = int(np.where(classes == positive_class)[0][0])
    return float(pipeline.predict_proba(row)[0, positive_index])


def show_cutoff_status(score, cutoff):
    status = "Flagged in this demo" if score >= cutoff else "Below the demo cutoff"
    st.caption(f"{status} · Cutoff {cutoff:.2%}")


def display_coefficient_term(term):
    """Translate transformed model column names into readable labels."""
    if term == "Intercept":
        return "Intercept"

    numeric_labels = {
        "numeric__DED120": "Work/school outdoor time (minutes/day; log1p, standardized)",
        "numeric__DED125": "Other-days outdoor time (minutes/day; log1p, standardized)",
        "numeric__RIDAGEYR": "Age (years; log1p, standardized)",
    }
    if term in numeric_labels:
        return numeric_labels[term]

    category_prefixes = {
        "responses__DEQ034A_": "Stay in the shade",
        "responses__DEQ034C_": "Wear a long-sleeved shirt",
        "responses__DEQ034D_": "Use sunscreen",
    }
    for prefix, question in category_prefixes.items():
        if term.startswith(prefix):
            try:
                answer_code = int(float(term.removeprefix(prefix)))
            except ValueError:
                break
            answer = FREQUENCY_LABELS.get(answer_code, f"Response {answer_code}")
            return f"{question}: {answer} (vs Always)"

    status_labels = {
        "remainder__DED120_not_applicable": "Work/school outdoor time: not applicable",
        "remainder__DED125_not_applicable": "Other-days outdoor time: not applicable",
        "remainder__DEQ034A_no_sun": "Does not go out in the sun",
    }
    return status_labels.get(term, term)


def parse_serialized_estimates(serialized):
    """Parse the compact term/value strings written by train_models.py."""
    estimates = {}
    if pd.isna(serialized):
        return estimates
    for item in str(serialized).split(";"):
        if ":" not in item:
            continue
        term, value = item.rsplit(":", 1)
        try:
            estimates[term.strip()] = float(value.strip())
        except ValueError:
            continue
    return estimates


def load_regression_coefficient_table():
    """Return one readable row per coefficient and its model-based p-value."""
    if not COEFFICIENTS_PATH.is_file():
        return pd.DataFrame()

    coefficients = pd.read_csv(COEFFICIENTS_PATH)
    rows = []
    for _, model_row in coefficients.iterrows():
        if model_row["model"] not in REGRESSION_MODEL_LABELS:
            continue
        betas = parse_serialized_estimates(model_row["beta"])
        p_values = parse_serialized_estimates(model_row["p_value"])
        ci95_lows = parse_serialized_estimates(model_row.get("ci95_low", np.nan))
        ci95_highs = parse_serialized_estimates(model_row.get("ci95_high", np.nan))
        for term, beta in betas.items():
            p_value = p_values.get(term, np.nan)
            ci95_low = ci95_lows.get(term, np.nan)
            ci95_high = ci95_highs.get(term, np.nan)
            ci95 = (
                f"[{ci95_low:.4f}, {ci95_high:.4f}]"
                if np.isfinite(ci95_low) and np.isfinite(ci95_high)
                else "—"
            )
            rows.append(
                {
                    "Outcome": OUTCOME_LABELS.get(model_row["outcome"], model_row["outcome"]),
                    "Regression model": REGRESSION_MODEL_LABELS[model_row["model"]],
                    "Term": display_coefficient_term(term),
                    "Beta": f"{beta:.4f}",
                    "95% CI for beta": ci95,
                    "P-value": f"{p_value:.4g}" if np.isfinite(p_value) else "—",
                }
            )
    return pd.DataFrame(rows)


def show_evaluation_context():
    with st.expander("How these models performed in the project", expanded=False):
        st.write(
            "The values below summarize the separate held-out test group. They are "
            "research performance measures, not guarantees for any individual."
        )
        if METRICS_PATH.exists():
            metrics = pd.read_csv(METRICS_PATH)
            keep = [
                "outcome", "model", "n_test", "test_roc_auc",
                "test_average_precision", "test_auprc", "test_brier_score", "test_mae",
                "test_rmse", "test_quadratic_weighted_kappa",
                "cutoff", "test_balanced_accuracy_at_0_5", "test_balanced_accuracy_at_cutoff",
                "test_sensitivity_at_cutoff", "test_specificity_at_cutoff",
                "test_tp_at_cutoff", "test_fp_at_cutoff",
            ]
            st.dataframe(metrics[[c for c in keep if c in metrics.columns]], hide_index=True)
        st.subheader("Regression coefficients, 95% CIs, and p-values")
        coefficient_table = load_regression_coefficient_table()
        if coefficient_table.empty:
            st.warning(
                "Regression coefficients are not available. Include "
                "`processed/model_results/model_coefficients.csv` with the app."
            )
        else:
            model_choices = (
                coefficient_table[["Outcome", "Regression model"]]
                .drop_duplicates()
                .reset_index(drop=True)
            )
            selected_choice = st.selectbox(
                "Choose an outcome and regression model",
                options=model_choices.index.tolist(),
                format_func=lambda index: (
                    f"{model_choices.loc[index, 'Outcome']} · "
                    f"{model_choices.loc[index, 'Regression model']}"
                ),
            )
            selected_outcome = model_choices.loc[selected_choice, "Outcome"]
            selected_model = model_choices.loc[selected_choice, "Regression model"]
            displayed_coefficients = coefficient_table[
                (coefficient_table["Outcome"] == selected_outcome)
                & (coefficient_table["Regression model"] == selected_model)
            ]
            st.caption(
                "These are model-wide coefficients estimated from training data, not "
                "individual prediction explanations. Beta values are on the model scale; "
                "numeric inputs are log1p-transformed and standardized. Frequency answers "
                "are compared with Always. Forest models do not have a single Beta or "
                "p-value per input."
            )
            st.dataframe(displayed_coefficients, hide_index=True, use_container_width=True)
            st.caption(
                "Intervals are model-based 95% Wald confidence intervals on the beta scale. "
                "For binary logistic regression, beta is log odds; exponentiating beta and "
                "its interval gives an odds ratio and its interval. These intervals and "
                "p-values are unadjusted for multiple comparisons and not survey-weighted. "
                "They should not be treated as clinical evidence."
            )
        if BASELINE_PATH.exists():
            baselines = pd.read_csv(BASELINE_PATH)
            rows = baselines[baselines["model"].str.contains("baseline", na=False)]
            if not rows.empty:
                st.caption("Simple no-predictor baselines for comparison")
                show = [
                    "outcome", "model", "test_prevalence", "test_roc_auc",
                    "test_average_precision", "test_brier_score", "test_mae",
                    "test_rmse", "test_quadratic_weighted_kappa",
                ]
                st.dataframe(rows[[c for c in show if c in rows.columns]], hide_index=True)
        st.info(
            "The cutoffs are for the course demonstration. A flag describes model output for "
            "a survey outcome. The skin-cancer score refers to reported past history."
        )


st.title("Sun Exposure and Skin Cancer History")
st.write(
    "A small, educational demonstration of four machine-learning models trained "
    "using pooled NHANES 2009–2016 survey data."
)
st.warning(
    "COURSE DEMO ONLY — not a diagnostic, screening, triage, or treatment tool. "
    "Do not enter real patient information. Use hypothetical or teaching examples only."
)
st.info(
    "This is standard statistical machine learning, not an LLM or chatbot. "
    "It was developed from self-reported survey answers in adults aged 20–59; "
    "it has not been validated on clinical records or prospective patients."
)

if not MODEL_MANIFEST_PATH.is_file() or not all(
    (MODEL_DIR / name).is_file() for name in OUTCOME_FILES.values()
):
    st.error(
        "The saved demonstration models are missing. In the project terminal, "
        "run `python .\\save_demo_models.py` first."
    )
    st.stop()

with st.expander("What the input questions mean", expanded=False):
    st.markdown(
        "- **Outdoor minutes:** usual minutes outside and not under shade, "
        "between 9 a.m. and 5 p.m. during the past 30 days.\n"
        "- **Sun protection:** how often the person stays in shade, wears a "
        "long-sleeved shirt, and uses sunscreen on a very sunny day for more "
        "than one hour.\n"
        "- The form mirrors the survey inputs. It does not request names, dates "
        "of birth, medical record numbers, or other identifiers."
    )

with st.form("prediction_inputs"):
    age = st.number_input("Age (years)", min_value=20, max_value=59, value=40, step=1)
    st.subheader("Time outdoors in the past 30 days (minutes/day)")
    col1, col2 = st.columns(2)
    with col1:
        work_minutes, work_na = outdoor_minutes_input(
            "Work or school days (minutes/day)",
            "Usual outdoor minutes from 9 a.m. to 5 p.m. on work or school days.",
            "work",
        )
    with col2:
        other_minutes, other_na = outdoor_minutes_input(
            "Other days (minutes/day)",
            "Usual outdoor minutes from 9 a.m. to 5 p.m. on days not working or at school.",
            "other",
        )

    st.subheader("Sun-protection habits")
    col3, col4, col5 = st.columns(3)
    with col3:
        shade = st.selectbox("Stay in the shade", list(SHADE_OPTIONS.keys()), index=2)
    with col4:
        shirt = st.selectbox("Wear a long-sleeved shirt", list(FREQUENCY_OPTIONS.keys()), index=2)
    with col5:
        sunscreen = st.selectbox("Use sunscreen", list(FREQUENCY_OPTIONS.keys()), index=2)

    submitted = st.form_submit_button("Show educational estimates")

if submitted:
    shade_value = SHADE_OPTIONS[shade]
    no_sun_flag = int(shade == "Does not go out in the sun")

    record = pd.DataFrame(
        [
            {
                "DED120": work_minutes,
                "DED125": other_minutes,
                "RIDAGEYR": age,
                "DEQ034A": shade_value,
                "DEQ034C": FREQUENCY_OPTIONS[shirt],
                "DEQ034D": FREQUENCY_OPTIONS[sunscreen],
                "DED120_not_applicable": work_na,
                "DED125_not_applicable": other_na,
                "DEQ034A_no_sun": no_sun_flag,
            }
        ]
    )

    try:
        models, cutoffs = load_models()
        sunburn_probability = get_probability(models["sunburn_binary"], record)
        cancer_probability = get_probability(models["skin_cancer"], record)
        count_estimate = max(0.0, float(models["sunburn_count"].predict(record)[0]))
        ordinal_pipeline = models["skin_reaction_ordinal"]
        expected_reaction = float(ordinal_pipeline.predict(record)[0])
        reaction_category = int(np.clip(np.rint(expected_reaction), 1, 5))

        transformed = ordinal_pipeline.named_steps["prepare"].transform(record)
        ordinal_model = ordinal_pipeline.named_steps["model"]
        reaction_probabilities = np.asarray(
            ordinal_model.result_.model.predict(
                ordinal_model.result_.params, exog=transformed
            )
        )[0]

        st.header("Model estimates")
        st.caption("These are outputs from the course models, not clinical risk estimates.")
        result_col1, result_col2 = st.columns(2)
        with result_col1:
            st.metric("Estimated chance of reporting any sunburn", f"{sunburn_probability:.1%}")
            show_cutoff_status(sunburn_probability, cutoffs["sunburn_binary"])
        with result_col2:
            st.metric("Estimated chance of reported skin-cancer history", f"{cancer_probability:.1%}")
            show_cutoff_status(cancer_probability, cutoffs["skin_cancer"])

        result_col3, result_col4 = st.columns(2)
        with result_col3:
            st.metric("Estimated sunburn count in the past year", f"{count_estimate:.1f}")
            st.caption("Negative Binomial estimate; NHANES top-codes counts at 20 or more.")
        with result_col4:
            st.metric("Estimated skin-reaction category", f"{reaction_category} of 5")
            st.write(REACTION_LABELS[reaction_category])

        st.subheader("Model-estimated skin-reaction category probabilities")
        reaction_table = pd.DataFrame(
            {
                "Survey response": [REACTION_LABELS[i] for i in range(1, 6)],
                "Model-estimated probability": [f"{p:.1%}" for p in reaction_probabilities],
            }
        )
        st.table(reaction_table)
        st.warning(
            "The model was trained on a survey sample, not clinical patients. "
            "Do not use these estimates to diagnose, screen, reassure, or change care."
        )
    except Exception as error:
        st.error(f"The estimate could not be generated: {error}")

show_evaluation_context()

st.divider()
st.caption(
    "Educational prototype · NHANES 2009–2016 · No LLM used · "
    "No real patient data should be entered"
)
