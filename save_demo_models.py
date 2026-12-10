"""Build the four pipelines used by the educational Streamlit demo."""

from pathlib import Path

import joblib
import pandas as pd

from train_models import (
    INPUT_CSV,
    MODEL_INPUTS,
    NegativeBinomialRegressor,
    OrderedLogitRegressor,
    binary_train_test,
    make_binary_forest,
    make_pipeline,
    select_binary_cutoff,
)

MODEL_DIR = Path(__file__).resolve().parent / "demo_models"


def main():
    if not INPUT_CSV.is_file():
        raise SystemExit("Age-enriched data is missing. See the data setup in README.md.")

    data = pd.read_csv(INPUT_CSV)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    models = {
        "sunburn_binary": make_binary_forest("sunburn_binary"),
        "skin_cancer": make_binary_forest("skin_cancer"),
        "sunburn_count": NegativeBinomialRegressor(),
        "skin_reaction_ordinal": OrderedLogitRegressor(),
    }
    manifest = []
    for outcome, estimator in models.items():
        task = data.dropna(subset=[outcome])
        pipeline = make_pipeline(estimator)
        cutoff = None
        cutoff_rule = None
        if outcome in ("sunburn_binary", "skin_cancer"):
            X_fit, _, y_fit, _, _, _ = binary_train_test(task, outcome)
            cutoff, cutoff_rule = select_binary_cutoff(pipeline, outcome, X_fit, y_fit)
        else:
            X_fit, y_fit = task[MODEL_INPUTS], task[outcome]

        pipeline.fit(X_fit, y_fit)
        if isinstance(estimator, (NegativeBinomialRegressor, OrderedLogitRegressor)):
            # Inference uses new inputs. Omit fitted response and design arrays.
            estimator.result_.remove_data()

        model_path = MODEL_DIR / f"{outcome}.joblib"
        joblib.dump(pipeline, model_path, compress=3)
        manifest.append({
            "outcome": outcome,
            "model": type(estimator).__name__,
            "rows_fit": len(y_fit),
            "cutoff": cutoff,
            "cutoff_rule": cutoff_rule,
            "file": model_path.name,
        })
        print(f"Saved {outcome} demonstration model ({len(y_fit):,} rows): {model_path}")

    pd.DataFrame(manifest).to_csv(MODEL_DIR / "model_manifest.csv", index=False)


if __name__ == "__main__":
    main()
