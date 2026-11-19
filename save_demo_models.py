"""Fit the selected final demonstration models and save their full pipelines.

Evaluation metrics should be reported from train_models.py and
compare_baselines.py. This separate script refits selected models on all rows
with known outcomes for the educational demo only.
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression

from train_models import (
    MODEL_INPUTS,
    NegativeBinomialRegressor,
    OrderedLogitRegressor,
    SEED,
    make_pipeline,
)


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_CSV = PROJECT_DIR / "processed" / "nhanes_2009_2016_prepared.csv"
MODEL_DIR = PROJECT_DIR / "demo_models"


def main():
    if not INPUT_CSV.exists():
        raise SystemExit("Prepared data is missing. Run prepare_data.py first.")

    data = pd.read_csv(INPUT_CSV)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    models = {
        "sunburn_binary": LogisticRegression(max_iter=2000, random_state=SEED),
        "skin_cancer": LogisticRegression(max_iter=2000, random_state=SEED),
        "sunburn_count": NegativeBinomialRegressor(maxiter=300),
        "skin_reaction_ordinal": OrderedLogitRegressor(maxiter=500),
    }

    manifest = []
    for outcome, estimator in models.items():
        task = data.dropna(subset=[outcome]).copy()
        pipeline = make_pipeline(estimator)
        pipeline.fit(task[MODEL_INPUTS], task[outcome])
        model_path = MODEL_DIR / f"{outcome}.joblib"
        joblib.dump(pipeline, model_path, compress=3)
        manifest.append(
            {
                "outcome": outcome,
                "model": type(estimator).__name__,
                "rows_fit_after_evaluation": len(task),
                "file": model_path.name,
            }
        )
        print(f"Saved {outcome} demonstration model ({len(task):,} rows): {model_path}")

    manifest_path = MODEL_DIR / "model_manifest.csv"
    pd.DataFrame(manifest).to_csv(manifest_path, index=False)
    print(f"\nSaved model manifest: {manifest_path}")
    print("These full-data fits are for the educational demo, not new evaluation scores.")


if __name__ == "__main__":
    main()
