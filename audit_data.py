"""Audit the harmonized NHANES 2009-2016 skin-cancer project data."""
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ImportError as error:
    raise SystemExit(
        f"A required package is missing: {error.name}. In the VS Code terminal, "
        "run: python -m pip install pandas"
    )

try:
    import pyreadstat
except ImportError:
    pyreadstat = None

PROJECT_DIR = Path(__file__).resolve().parent
# The year folders are inside this folder in your current project layout.
DATA_ROOT = PROJECT_DIR / "NHANES dataset"
CYCLES = [
    ("2009-2010", "F"),
    ("2011-2012", "G"),
    ("2013-2014", "H"),
    ("2015-2016", "I"),
]

DEQ_COLUMNS = [
    "SEQN", "DED031", "DEQ034A", "DEQ034C", "DEQ034D",
    "DEQ038G", "DEQ038Q", "DED120", "DED125",
]
MCQ_COLUMNS = ["SEQN", "MCQ220", "MCQ230A", "MCQ230B", "MCQ230C", "MCQ230D"]
CANCER_TYPE_COLUMNS = ["MCQ230A", "MCQ230B", "MCQ230C", "MCQ230D"]
# NHANES cancer-type codes: melanoma, non-melanoma skin cancer, and skin cancer
# where the respondent did not know the specific type.
SKIN_CANCER_TYPE_CODES = {25, 32, 33}


def read_xpt(path):
    """Read an XPT file, preferring pyreadstat when it is installed."""
    if pyreadstat is not None:
        frame, _metadata = pyreadstat.read_xport(str(path))
    else:
        frame = pd.read_sas(path, format="xport")
    frame.columns = [str(column).upper() for column in frame.columns]
    return frame


def show_counts(label, series):
    print(f"\n{label}")
    print(series.value_counts(dropna=False).to_string())


def load_and_join_cycles():
    """Match each cycle's DEQ and MCQ files by SEQN, then stack cycles."""
    frames = []
    for cycle, suffix in CYCLES:
        cycle_dir = DATA_ROOT / cycle
        deq_path = cycle_dir / f"DEQ_{suffix}.xpt"
        mcq_path = cycle_dir / f"MCQ_{suffix}.xpt"
        for path in (deq_path, mcq_path):
            if not path.exists():
                raise SystemExit(
                    f"Can't find {path}. Check that this file is in the "
                    f"'{cycle}' folder inside '{DATA_ROOT.name}'."
                )

        deq = read_xpt(deq_path)
        mcq = read_xpt(mcq_path)
        missing_deq = sorted(set(DEQ_COLUMNS) - set(deq.columns))
        missing_mcq = sorted(set(MCQ_COLUMNS) - set(mcq.columns))
        if missing_deq or missing_mcq:
            raise SystemExit(
                f"Required columns missing in {cycle}. DEQ: {missing_deq}; "
                f"MCQ: {missing_mcq}."
            )
        if deq["SEQN"].duplicated().any() or mcq["SEQN"].duplicated().any():
            raise SystemExit(f"Duplicate participant IDs found in {cycle}; stopping to prevent a bad merge.")

        joined = deq[DEQ_COLUMNS].merge(
            mcq[MCQ_COLUMNS], on="SEQN", how="left", validate="one_to_one", indicator=True
        )
        match_counts = joined["_merge"].value_counts()
        matched = int(match_counts.get("both", 0))
        unmatched = int(match_counts.get("left_only", 0))
        print(
            f"{cycle}: DEQ {len(deq):,} rows; MCQ {len(mcq):,} rows; "
            f"matched {matched:,}; unmatched DEQ participants {unmatched:,}"
        )
        joined = joined.drop(columns="_merge")
        joined["cycle"] = cycle
        # Include the cycle in the ID so a participant ID is unambiguous after pooling.
        joined["participant_id"] = cycle + "_" + joined["SEQN"].astype("int64").astype(str)
        frames.append(joined)

    return pd.concat(frames, ignore_index=True)


def clean_answers(data):
    """Create clean analysis columns while preserving the source answers."""
    df = data.copy()
    numeric_columns = DEQ_COLUMNS[1:] + MCQ_COLUMNS[1:]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Sunburn gate: 1 means a count follows; 2 means never; 7/9 are unknown.
    df["sunburn_binary"] = df["DEQ038G"].map({1: 1, 2: 0, 7: np.nan, 9: np.nan})
    count_answer = df["DEQ038Q"].replace({77777: np.nan, 99999: np.nan})
    df["sunburn_count"] = count_answer
    df.loc[df["DEQ038G"].eq(2), "sunburn_count"] = 0
    df.loc[df["DEQ038G"].isin([7, 9]), "sunburn_count"] = np.nan

    # Keep only the five ordered reaction choices for the ordinal outcome.
    df["skin_reaction_ordinal"] = df["DED031"].where(df["DED031"].isin([1, 2, 3, 4, 5]))

    # Correct the XPORT reader's tiny-number representation of true zeros.
    # CDC's documented valid minute values are 0 or 14-480 (with 14 meaning 1-14).
    for column in ["DED120", "DED125"]:
        tiny_zero = df[column].abs().lt(1e-70)
        df.loc[tiny_zero, column] = 0
        not_applicable = df[column].eq(3333)
        refused = df[column].eq(7777)
        dont_know = df[column].eq(9999)
        df[f"{column}_not_applicable"] = not_applicable.astype("int8")
        df[column] = df[column].mask(not_applicable | refused | dont_know)

    # DEQ034A code 6 means the person does not go out in the sun.
    df["DEQ034A_no_sun"] = df["DEQ034A"].eq(6).astype("int8")
    df.loc[~df["DEQ034A"].isin([1, 2, 3, 4, 5]), "DEQ034A"] = np.nan
    for column in ["DEQ034C", "DEQ034D"]:
        df.loc[~df[column].isin([1, 2, 3, 4, 5]), column] = np.nan

    # For 2009-2016, MCQ230A-D are cancer-type fields in all four cycles.
    # Include melanoma (25), non-melanoma skin cancer (32), and skin cancer
    # where the respondent did not know the type (33).
    cancer_types = df[CANCER_TYPE_COLUMNS]
    has_skin_type = cancer_types.isin(SKIN_CANCER_TYPE_CODES).any(axis=1)
    has_known_type = cancer_types.isin(range(10, 40)).any(axis=1)
    has_uncertain_type = cancer_types.isin([66, 77, 99]).any(axis=1)
    df["skin_cancer"] = np.nan
    df.loc[df["MCQ220"].eq(2), "skin_cancer"] = 0
    cancer_yes = df["MCQ220"].eq(1)
    df.loc[cancer_yes & has_skin_type, "skin_cancer"] = 1
    known_non_skin = cancer_yes & has_known_type & ~has_skin_type & ~has_uncertain_type
    df.loc[known_non_skin, "skin_cancer"] = 0
    return df


def main():
    print("Reading and matching the four NHANES cycles...")
    pooled = load_and_join_cycles()
    df = clean_answers(pooled)

    print(f"\nTotal pooled participant-cycle rows: {len(df):,}")
    print(f"Unique cycle-tagged participant IDs: {df['participant_id'].nunique():,}")

    print("\nCancer-label counts by cycle (0=no, 1=yes, NaN=uncertain)")
    print(pd.crosstab(df["cycle"], df["skin_cancer"], dropna=False).to_string())
    print("\nCancer-label counts, all cycles")
    show_counts("Skin cancer diagnosis", df["skin_cancer"])
    print("\nParticipants with each skin-cancer type code in MCQ230A-D")
    for code, label in [
        (25, "Melanoma"),
        (32, "Skin, non-melanoma"),
        (33, "Skin, type unknown"),
    ]:
        count = int(df[CANCER_TYPE_COLUMNS].eq(code).any(axis=1).sum())
        print(f"{code} ({label}): {count:,}")

    print("\nSunburn outcomes, all cycles")
    show_counts("Sunburn yes/no", df["sunburn_binary"])
    show_counts("Sunburn count (20 means 20 or more)", df["sunburn_count"])

    print("\nSkin reaction outcome, all cycles")
    print(f"'Other' answers (code 6), excluded from ordered outcome: {df['DED031'].eq(6).sum():,}")
    show_counts("Usable ordered skin-reaction answers (codes 1-5)", df["skin_reaction_ordinal"])

    predictors = ["DED120", "DED125", "DEQ034A", "DEQ034C", "DEQ034D"]
    print("\nMissing values among the five planned predictors after cleaning")
    print(df[predictors].isna().sum().to_string())
    for column in ["DED120", "DED125"]:
        print(f"{column} not-applicable code 3333: {df[f'{column}_not_applicable'].sum():,}")

    print("\nAudit complete. No model was trained and no participant-level file was saved.")


if __name__ == "__main__":
    main()
