"""Interpret the two saved tuned random forests on their original test splits.
Run from the repository root with Python 3.12 and its pinned dependencies.
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score
from train_models import INPUT_CSV, MODEL_INPUTS, binary_train_test

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'processed' / 'model_results'
GROUPS = {
    'RIDAGEYR': ['RIDAGEYR'],
    'DED120': ['DED120', 'DED120_not_applicable'],
    'DED125': ['DED125', 'DED125_not_applicable'],
    'DEQ034A': ['DEQ034A', 'DEQ034A_no_sun'],
    'DEQ034C': ['DEQ034C'],
    'DEQ034D': ['DEQ034D'],
}
LABELS = {'RIDAGEYR': 'Age (years)', 'DED120': 'Outdoor time, workdays (min)',
          'DED125': 'Outdoor time, rest days (min)', 'DEQ034A': 'Staying in shade',
          'DEQ034C': 'Wearing long sleeves', 'DEQ034D': 'Sunscreen use'}
CATEGORIES = ['DEQ034A', 'DEQ034C', 'DEQ034D']
N_REPEATS = 30


def predict(model, X):
    pos = list(model.classes_).index(1)
    return model.predict_proba(X)[:, pos]


def main():
    if not INPUT_CSV.is_file():
        raise SystemExit(f'Missing {INPUT_CSV}. Restore the original prepared CSV or run python3 prepare_data.py with all raw XPT files.')
    data = pd.read_csv(INPUT_CSV)
    metrics = pd.read_csv(OUT / 'model_metrics.csv')
    pfi_rows, pdp_rows = [], []
    for outcome in ('sunburn_binary', 'skin_cancer'):
        task = data.dropna(subset=[outcome]).copy()
        _, X, _, y, _, _ = binary_train_test(task, outcome)
        X = X.loc[:, MODEL_INPUTS].copy()
        model = joblib.load(ROOT / 'demo_models' / f'{outcome}.joblib')
        baseline = predict(model, X)
        auc0, ap0 = roc_auc_score(y, baseline), average_precision_score(y, baseline)
        saved = metrics[(metrics.outcome == outcome) & (metrics.model == 'random_forest_classifier')].iloc[0]
        print(f'\n{outcome}: n={len(y)}, positives={int(y.sum())}, AUROC={auc0:.6f}, AP={ap0:.6f}', flush=True)
        if (len(y) != saved.n_test or not np.isclose(y.mean(), saved.test_prevalence, atol=1e-7)
                or not np.isclose(auc0, saved.test_roc_auc, atol=1e-5, rtol=0)
                or not np.isclose(ap0, saved.test_average_precision, atol=1e-5, rtol=0)):
            raise SystemExit('Saved test metrics do not match. Check data row order, model files and package versions before interpreting.')
        rng = np.random.default_rng(42)
        permutations = [rng.permutation(len(X)) for _ in range(N_REPEATS)]
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True, sharey=True)
        for ax, (feature, cols) in zip(axes.flat, GROUPS.items()):
            a, p = [], []
            for order in permutations:
                xp = X.copy()
                for col in cols:
                    xp[col] = X[col].to_numpy()[order]
                shuffled = predict(model, xp)
                a.append(auc0 - roc_auc_score(y, shuffled))
                p.append(ap0 - average_precision_score(y, shuffled))
            pfi_rows.append({'outcome': outcome, 'predictor': feature,
                             'auc_mean': np.mean(a), 'auc_sd': np.std(a, ddof=1),
                             'ap_mean': np.mean(p), 'ap_sd': np.std(p, ddof=1),
                             'n_test': len(X), 'repeats': N_REPEATS})
            # Vary only valid observed responses; for predictors with special-response
            # flags use applicable participants. Keep other variables unchanged.
            eligible = X[feature].notna()
            if len(cols) > 1:
                eligible &= X[cols[1]].eq(0)
            ref = X.loc[eligible].copy()
            observed = ref[feature].to_numpy()
            if feature in CATEGORIES:
                grid = np.sort(np.unique(observed[np.isin(observed, [1,2,3,4,5])]))
            elif feature == 'RIDAGEYR':
                grid = np.sort(np.unique(observed))
            else:
                grid = np.unique(np.quantile(observed, np.linspace(.05, .95, 25), method='nearest'))
            values = []
            for value in grid:
                xp = ref.copy()
                xp[feature] = value
                avg = float(predict(model, xp).mean())
                values.append(avg)
                pdp_rows.append({'outcome': outcome, 'predictor': feature,
                                 'value': value, 'mean_predicted_probability': avg,
                                 'n_reference': len(ref)})
            ax.plot(grid, np.array(values)*100, marker='o' if feature in CATEGORIES else None)
            if feature in CATEGORIES:
                ax.set_xticks([1,2,3,4,5])
            ax.set_title(LABELS[feature])
            ax.set_xlabel('Response level (1–5)' if feature in CATEGORIES else LABELS[feature])
            ax.grid(alpha=.2)
            print(f'  {feature}: AUROC drop {np.mean(a):.5f} ± {np.std(a, ddof=1):.5f}; AP drop {np.mean(p):.5f}; PDP n={len(ref)}', flush=True)
        fig.supylabel('Mean predicted probability (%)')
        fig.suptitle(outcome.replace('_', ' ').title() + ' — random forest partial dependence')
        fig.savefig(OUT / f'pdp_{outcome}.png', dpi=300)
        plt.close(fig)
    pfi = pd.DataFrame(pfi_rows).sort_values(['outcome','auc_mean'], ascending=[True,False])
    pdp = pd.DataFrame(pdp_rows)
    pfi.to_csv(OUT / 'rf_permutation_importance.csv', index=False)
    pdp.to_csv(OUT / 'rf_partial_dependence.csv', index=False)
    print('\nPermutation importance (decrease in AUROC and AP):')
    print(pfi.to_string(index=False, float_format=lambda x: f'{x:.5f}'))
    print(f'\nSaved CSVs and two PDP figures to {OUT}')


if __name__ == '__main__':
    main()
