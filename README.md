# EXSU 500 Skin Cancer Project

This McGill University course project uses pooled NHANES 2009–2016 survey data
to model any sunburn, annual sunburn count, skin reaction to sun, and
self-reported skin cancer history. The cancer-history outcome includes
melanoma, non-melanoma skin cancer, and skin cancer of unknown type.

## Run the demo

Use Python 3.12. From the project folder, run:

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The four saved models and aggregate results are included. The form accepts
hypothetical examples for ages 20–59, the age range in the prepared survey
sample. It shows the estimated percentages for the two yes/no outcomes and
whether they meet their demo cutoffs.

This is an educational course demo. The skin cancer outcome is a report of a
past diagnosis. The model has no prospective or clinical validation and has
no role in diagnosis, screening, triage, or treatment. Use fictional inputs.

## Reproduce the results

Place the prepared file at `processed/nhanes_2009_2016_with_age.csv`. To
rebuild it from public data, put each cycle's dermatology, medical conditions,
and demographics XPT files in the matching directory inside `NHANES dataset/`.

| Cycle | Directory | Files |
| --- | --- | --- |
| 2009–2010 | `2009-2010` | `DEQ_F.xpt`, `MCQ_F.xpt`, [`DEMO_F.xpt`](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/DEMO_F.xpt) |
| 2011–2012 | `2011-2012` | `DEQ_G.xpt`, `MCQ_G.xpt`, [`DEMO_G.xpt`](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/DEMO_G.xpt) |
| 2013–2014 | `2013-2014` | `DEQ_H.xpt`, `MCQ_H.xpt`, [`DEMO_H.xpt`](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/DEMO_H.xpt) |
| 2015–2016 | `2015-2016` | `DEQ_I.xpt`, `MCQ_I.xpt`, [`DEMO_I.xpt`](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/DEMO_I.xpt) |

Run `python prepare_data.py` when starting with raw files. When the prepared
CSV is in place, run:

```sh
python train_models.py
python compare_baselines.py
python save_demo_models.py
```

Training adds `RIDAGEYR` (age in years at screening). The two binary demo
forests each use 300 trees. The cancer-history forest uses depth 6 and a
minimum of 15 records per leaf. The any-sunburn forest uses depth 10 and a
minimum of 30 records per leaf. The count and skin-reaction demos use negative
binomial regression and ordinal logistic regression, respectively.
Training keeps the observed class mix.

The cutoffs come from five-fold out-of-fold predictions inside the training
split. The cancer-history cutoff targets at least 90% training-validation
specificity. The sunburn cutoff maximizes training-validation balanced
accuracy. Each fitted binary demo model uses the same training split and
cutoff as its reported test results. The numeric demo models are refit on
all available labels after evaluation.

The console and `processed/model_results/model_metrics.csv` report balanced
accuracy at 0.50 and at the adjusted cutoff for the forests. Balanced
accuracy averages sensitivity and specificity. The full results also report
ranking, probability error, and count or ordinal metrics where applicable.
Results are unweighted and come from a fixed split of the pooled survey data.

The regression coefficient output includes model-based 95% Wald confidence
intervals for logistic, negative binomial, and ordinal logistic coefficients.
The intervals are on the beta scale. For binary logistic regression, exponentiate
the beta and both interval endpoints to express them as odds ratios. When
comparing with JASP, use the same analysis rows, predictor transformations,
category reference levels, model/link, and confidence-interval method. Estimates
can differ if any of these settings differ. These intervals are not
survey-weighted and are not prediction intervals.

## Calibration figure

After `train_models.py` creates the ignored participant-level
`processed/model_results/test_predictions.csv`, run:

```sh
python make_calibration_plot.py
```

The script writes `processed/model_results/calibration_curves.svg` and the
aggregate `calibration_curve_bins.csv`. The figure compares logistic regression
with the tuned random forest for the two binary outcomes, using five
equal-frequency bins and 95% Wilson intervals for the observed positive rates.
The skin-cancer panel is zoomed to 0–15% and shows wide uncertainty because the
held-out test set contains few positive reports. The script does not save or
copy participant-level predictions.

Raw data, prepared data, and respondent-level test predictions are excluded
from version control. The saved regression models retain the parameters
needed for prediction, and the demo can run without the original data.
