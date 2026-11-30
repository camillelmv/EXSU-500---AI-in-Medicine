# Website deployment checklist

The app is ready to be reviewed locally. It is not published yet.

## Before publishing

1. Review the `app.py` wording and the course-only safety notice.
2. Confirm the right GitHub repository, branch, and collaborators. This local
   project folder is not currently connected to a GitHub repository.
3. Make sure the repository excludes `skin-cancr.venv/`, `NHANES dataset/`,
   `processed/nhanes_2009_2016_with_age.csv`, and
   `processed/model_results/test_predictions.csv`. The root `.gitignore`
   lists these exclusions.
4. Keep the four `demo_models/*.joblib` model files, `app.py`,
   `demo_models/model_manifest.csv`, `train_models.py`, `requirements.txt`, and aggregate evaluation files
   available to the app. After regenerating the model results, also include
   `processed/model_results/model_coefficients.csv` so the evaluation table can
   show regression Betas and p-values.
5. Do not enter or invite others to enter real patient data. The demo is not
   validated or intended for clinical decisions.

## Create a Streamlit Community Cloud URL

1. Sign in at [share.streamlit.io](https://share.streamlit.io/) with the GitHub
   account that can access the repository.
2. Choose **Create app**, then select the repository and branch.
3. Set the app file path to `app.py`.
4. In **Advanced settings**, choose Python **3.12**, matching the Python
   environment used to create the saved model files.
5. Choose an available subdomain, review the public app settings, and deploy.

The deployed page will have a URL ending in `streamlit.app`. Publishing makes
the website reachable by its viewers; keep it clearly labeled as an
educational project demo, not validated clinical decision support.
