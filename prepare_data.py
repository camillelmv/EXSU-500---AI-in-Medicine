"""Prepare a cleaned, pooled NHANES table for later model training.

This script does not split data, impute missing values, or train models.
"""
from pathlib import Path

import pandas as pd

from audit_data import CYCLES, DATA_ROOT, clean_answers, load_and_join_cycles, read_xpt

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "processed"
OUTPUT_CSV = OUTPUT_DIR / "nhanes_2009_2016_with_age.csv"
OUTPUT_SUMMARY = OUTPUT_DIR / "preparation_summary.txt"

# Original survey predictors plus age in years at screening.
PREDICTORS = ["DED120", "DED125", "DEQ034A", "DEQ034C", "DEQ034D", "RIDAGEYR"]

# These are the four outcomes, each analyzed as a separate prediction task.
OUTCOMES = [
    "sunburn_binary",
    "sunburn_count",
    "skin_reaction_ordinal",
    "skin_cancer",
]

# Keep these columns so the special non-applicable answers can be reviewed.
STATUS_COLUMNS = [
    "DED120_not_applicable",
    "DED125_not_applicable",
    "DEQ034A_no_sun",
]


def merge_demographics(data):
    """Attach CDC screening age using the survey cycle and respondent ID."""
    frames = []
    for cycle, suffix in CYCLES:
        path = DATA_ROOT / cycle / f"DEMO_{suffix}.xpt"
        if not path.is_file():
            raise SystemExit(f"Missing demographics file: {path}. See README.md.")
        demographics = read_xpt(path)[["SEQN", "RIDAGEYR"]]
        frames.append(demographics.assign(cycle=cycle))

    ages = pd.concat(frames, ignore_index=True)
    merged = data.merge(ages, on=["cycle", "SEQN"], how="left", validate="one_to_one")
    if merged["RIDAGEYR"].isna().any():
        raise SystemExit("Some prepared rows do not have a matching NHANES age.")
    return merged


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading and matching the four NHANES cycles...")
    pooled = load_and_join_cycles()
    data = merge_demographics(clean_answers(pooled))

    # Retain only the ID, cycle, predictors, review flags, and cleaned outcomes.
    columns_to_save = [
        "participant_id", "SEQN", "cycle",
        *PREDICTORS,
        *STATUS_COLUMNS,
        *OUTCOMES,
    ]
    prepared = data[columns_to_save].copy()
    if prepared["participant_id"].duplicated().any():
        raise SystemExit("Duplicate cycle-tagged participant IDs found; stopping before saving.")

    lines = []

    def report(message=""):
        print(message)
        lines.append(message)

    report("NHANES 2009-2016 preparation summary")
    report("=" * 38)
    report(f"Participant-cycle rows saved: {len(prepared):,}")
    report(f"Unique cycle-tagged participant IDs: {prepared['participant_id'].nunique():,}")
    report("\nSurvey predictors and screening age:")
    report(", ".join(PREDICTORS))
    report("\nSkin cancer outcome definition:")
    report(
        "Positive when MCQ220=Yes and any of MCQ230A-D is 25 (melanoma), "
        "32 (skin, non-melanoma), or 33 (skin, type unknown)."
    )
    report(
        "Negative when MCQ220=No, or cancer is reported and all recorded cancer "
        "types are known non-skin types; otherwise uncertain/missing."
    )
    report("\nStatus flags kept for review (handled separately from the survey predictors):")
    report(", ".join(STATUS_COLUMNS))

    report("\nMissing predictor values:")
    report(prepared[PREDICTORS].isna().sum().to_string())
    report("\nStatus-flag counts:")
    report(prepared[STATUS_COLUMNS].sum().to_string())

    report("\nUsable rows per outcome")
    report("(Outcome must be known; missing predictors are retained for later pipeline imputation.)")
    for outcome in OUTCOMES:
        outcome_known = prepared[outcome].notna()
        complete_predictors = prepared.loc[outcome_known, PREDICTORS].notna().all(axis=1)
        report(f"\n{outcome}: {int(outcome_known.sum()):,} known outcomes")
        report(f"  Rows also complete on all six predictors: {int(complete_predictors.sum()):,}")
        report(prepared[outcome].value_counts(dropna=False).to_string())

    report("\nImportant: no train/test split, imputation, or model fitting was done.")
    prepared.to_csv(OUTPUT_CSV, index=False)
    OUTPUT_SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved prepared table to: {OUTPUT_CSV}")
    print(f"Saved summary to: {OUTPUT_SUMMARY}")


if __name__ == "__main__":
    main()
