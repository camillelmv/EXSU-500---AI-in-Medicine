# EXSU 500 — Skin Cancer Project

Team project for the EXSU 500 course at McGill University, Fall 2026.

## Project summary

This course project uses pooled NHANES 2009–2016 dermatology and medical
conditions survey data to explore four outcomes: sunburn occurrence, annual
sunburn count, ordered skin reaction to sun, and self-reported history of skin
cancer. For the cancer-history label, a positive response includes MCQ230A-D
codes 25 (melanoma), 32 (skin, non-melanoma), or 33 (skin, type unknown).

The analysis compares Logistic Regression and Random Forest classifiers for
binary outcomes, Negative Binomial regression and Random Forest regression for
sunburn count, and ordinal logistic regression and Random Forest regression for
skin reaction. Simple no-predictor baselines are also reported.

## Intended use and limitations

The website is an educational course demonstration only. It is not a
diagnostic, screening, triage, or treatment tool. Do not enter real patient
information. The outcome is self-reported past history, not future cancer
risk. The skin-cancer model missed all positive cases at the default 0.5
threshold in the held-out test set. These exploratory models have not been
validated on clinical records or prospective patients.

The app uses standard statistical machine learning; it does not use an LLM or
chatbot.

## Run the app

Install the packages listed in `requirements.txt`, then from the repository
root run:

```powershell
python .\save_demo_models.py
python -m streamlit run .\app.py
```

The app opens in a browser. Keep the terminal open while using it. For a
shareable website URL, deploy `app.py` from this GitHub repository through
Streamlit Community Cloud. See `APP_DEPLOY_GUIDE.md`.

## Data handling

The repository intentionally excludes the raw NHANES XPT files, the prepared
participant-level dataset, the virtual environment, and test predictions that
contain respondent IDs. `.gitignore` lists these exclusions. The demo model
files and aggregate evaluation metrics are included because the app needs
them.
