# ─────────────────────────────────────────────────────────────
# v3_step3_tune.py
# STEP 3 — Hyperparameter tuning (option 5), about 1-2 hours
#
# Tries different model settings on a SAMPLE of the training data
# (to keep it fast) and scores each one on the VALIDATION set.
# Score = average of clean accuracy and accuracy under random ±5% attack,
# so the winner is accurate AND robust. The test set is never used.
#
# Uses the stage S2 setup: extended features, adversarial training,
# square-root class weights.
#
# Creates: v3/models/best_params.json
# Run: python v3_step3_tune.py
# ─────────────────────────────────────────────────────────────

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import time
import warnings
import numpy as np
from sklearn.metrics import accuracy_score
warnings.filterwarnings('ignore')

from v3_common import (
    STAGES, PARAMS_FILE, banner, load_data, build_matrix, softened_weights,
    weight_array, make_xgb, make_rf, predict_proba_chunked, save_json
)

N_TRIALS_XGB  = 12          # number of XGBoost settings to try
N_TRIALS_RF   = 6           # number of Random Forest settings to try
XGB_SAMPLE    = 4_000_000   # training rows used per XGBoost trial
RF_PER_CLASS_TUNE = 200_000 # rows per class used per RF trial

XGB_SPACE = {
    'max_depth':        [6, 8, 10, 12],
    'learning_rate':    [0.05, 0.1, 0.2],
    'min_child_weight': [1, 5, 10],
    'subsample':        [0.7, 0.8, 1.0],
    'colsample_bytree': [0.6, 0.8, 1.0],
}
RF_SPACE = {
    'n_estimators':      [200, 300],
    'max_depth':         [16, 20, 24, 28],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf':  [1, 3, 5],
    'max_features':      ['sqrt', 0.5],
}

banner("STEP 3 — Hyperparameter tuning (validation set only)")
cfg = STAGES['S2']
X_raw, y, split, meta = load_data()
fset = cfg['features']
idx_fit, idx_val = split['fit'], split['val']
k = len(meta['class_names'])
real_counts = np.bincount(y[idx_fit], minlength=k)
rng = np.random.default_rng(2026)

print("Building validation data...")
X_val = build_matrix(X_raw, idx_val, meta, fset)
X_val_adv = build_matrix(X_raw, idx_val, meta, fset, noise_seed=7)
y_val = y[idx_val]


def robust_training_data(rows, seed):
    X = np.empty((2 * len(rows), len(meta['features'][fset])), dtype=np.float32)
    build_matrix(X_raw, rows, meta, fset, out=X, start=0)
    build_matrix(X_raw, rows, meta, fset, noise_seed=seed, out=X, start=len(rows))
    return X, np.tile(y[rows], 2)


def score(model):
    c = accuracy_score(y_val, np.argmax(predict_proba_chunked(model, X_val), axis=1))
    a = accuracy_score(y_val, np.argmax(predict_proba_chunked(model, X_val_adv), axis=1))
    return c, a, (c + a) / 2


def random_setting(space):
    return {name: values[rng.integers(len(values))] for name, values in space.items()}


# ── XGBoost trials ───────────────────────────────────────────
rows = np.sort(np.random.default_rng(1).choice(idx_fit, min(XGB_SAMPLE, len(idx_fit)),
                                               replace=False))
banner(f"XGBoost: {N_TRIALS_XGB} trials on {len(rows):,} training rows (plus noisy copies)")
X, lab = robust_training_data(rows, seed=42)
sw = weight_array(lab, softened_weights(lab, real_counts, cfg['power']))

tried, xgb_results = set(), []
while len(xgb_results) < N_TRIALS_XGB:
    p = random_setting(XGB_SPACE)
    key = tuple(sorted(p.items()))
    if key in tried:
        continue
    tried.add(key)
    p = {kk: (float(v) if isinstance(v, float) else int(v)) for kk, v in p.items()}
    start = time.time()
    model = make_xgb(dict(p, n_estimators=1000), early_stopping=True)
    model.fit(X, lab, sample_weight=sw, eval_set=[(X_val, y_val)], verbose=False)
    model.set_params(device='cpu')
    c, a, s = score(model)
    xgb_results.append({'params': p, 'clean': c, 'attacked': a, 'score': s,
                        'trees': int(model.best_iteration) + 1})
    print(f"Trial {len(xgb_results):>2}: score {s:.4f} (clean {c:.4f}, attacked {a:.4f}) "
          f"trees {model.best_iteration + 1:>4}  {(time.time() - start) / 60:.1f} min  {p}")
del X, lab, sw

# ── Random Forest trials ─────────────────────────────────────
banner(f"Random Forest: {N_TRIALS_RF} trials")
parts = []
r2 = np.random.default_rng(2)
for c in range(k):
    rows_c = idx_fit[y[idx_fit] == c]
    parts.append(r2.choice(rows_c, min(len(rows_c), RF_PER_CLASS_TUNE), replace=False))
rows = np.sort(np.concatenate(parts))
X, lab = robust_training_data(rows, seed=43)
cw = softened_weights(lab, real_counts, cfg['power'])

tried, rf_results = set(), []
while len(rf_results) < N_TRIALS_RF:
    p = random_setting(RF_SPACE)
    key = tuple(sorted((kk, str(v)) for kk, v in p.items()))
    if key in tried:
        continue
    tried.add(key)
    p = {kk: (v if isinstance(v, str) else (float(v) if isinstance(v, float) else int(v)))
         for kk, v in p.items()}
    start = time.time()
    model = make_rf(p, class_weight=cw)
    model.fit(X, lab)
    c, a, s = score(model)
    rf_results.append({'params': p, 'clean': c, 'attacked': a, 'score': s})
    print(f"Trial {len(rf_results):>2}: score {s:.4f} (clean {c:.4f}, attacked {a:.4f}) "
          f"{(time.time() - start) / 60:.1f} min  {p}")
    del model
del X, lab

# ── Save the winners ─────────────────────────────────────────
best_x = max(xgb_results, key=lambda r: r['score'])
best_r = max(rf_results, key=lambda r: r['score'])
banner("Best settings")
print(f"XGBoost: {best_x['params']}  (score {best_x['score']:.4f})")
print(f"RF:      {best_r['params']}  (score {best_r['score']:.4f})")
save_json({'xgb': dict(best_x['params'], n_estimators=1000), 'rf': best_r['params'],
           'xgb_trials': xgb_results, 'rf_trials': rf_results,
           'note': 'chosen on the validation set; score = mean(clean, random-attack accuracy)'},
          PARAMS_FILE)
print(f"\nSaved: {PARAMS_FILE}")
banner("STEP 3 COMPLETE — next: python v3_step2_train.py S3   and   python v3_step2_train.py S3N")