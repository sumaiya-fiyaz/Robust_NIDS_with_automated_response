# ─────────────────────────────────────────────────────────────
# v3_step2_train.py
# STEP 2 — Train XGBoost + Random Forest for ONE stage, then choose
#          the ensemble voting weight on the validation set.
#
# Run it once per stage, with the stage name after the file name:
#   python v3_step2_train.py S0     (baseline, 22 features, no defences)
#   python v3_step2_train.py S1     (+ adversarial training + balancing)
#   python v3_step2_train.py S2     (+ extra features)
#   ... then step 3 (tuning) ...
#   python v3_step2_train.py S3     (+ tuned settings)
#   python v3_step2_train.py S3N    (S3 without adversarial training)
#
# Adversarial training (when on): every training row is used twice —
# once as it is, and once with a random ±5% size/timing change applied
# to the RAW values, with the engineered features re-calculated.
#
# Creates (in v3/models/): <stage>_xgb.pkl, <stage>_rf.pkl, <stage>_info.json
# ─────────────────────────────────────────────────────────────

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import sys
import time
import warnings
import numpy as np
import joblib
warnings.filterwarnings('ignore')

from v3_common import (
    STAGES, RF_PER_CLASS, XGB_TRAIN_FRACTION, banner, load_data, build_matrix,
    softened_weights, weight_array, make_xgb, make_rf, stage_params, stage_files,
    predict_proba_chunked, pick_weight, save_json
)

# ── Which stage? ─────────────────────────────────────────────
if len(sys.argv) < 2 or sys.argv[1] not in STAGES:
    raise SystemExit(f"Please give a stage name, e.g.:  python v3_step2_train.py S0\n"
                     f"Stages: {', '.join(STAGES)}")
stage = sys.argv[1]
cfg = STAGES[stage]
xgb_file, rf_file, info_file = stage_files(stage)

banner(f"STEP 2 — Training stage {stage}: {cfg['desc']}")
print(f"Features: {cfg['features']} | adversarial training: {cfg['adv']} | "
      f"class-weight power: {cfg['power']} | tuned: {cfg['tuned']}")

X_raw, y, split, meta = load_data()
fset = cfg['features']
idx_fit, idx_val = split['fit'], split['val']
k = len(meta['class_names'])
real_counts = np.bincount(y[idx_fit], minlength=k)
xgb_params, rf_params = stage_params(stage)
print(f"Number of features: {len(meta['features'][fset])}")

# ── Validation data (clean + attacked), used by XGBoost and for the weight ──
print("\nBuilding validation data...")
X_val = build_matrix(X_raw, idx_val, meta, fset)
X_val_adv = build_matrix(X_raw, idx_val, meta, fset, noise_seed=7)
y_val = y[idx_val]


def training_matrix(rows, seed):
    """Clean rows, plus (if adversarial training is on) a noisy copy underneath."""
    copies = 2 if cfg['adv'] else 1
    X = np.empty((len(rows) * copies, len(meta['features'][fset])), dtype=np.float32)
    build_matrix(X_raw, rows, meta, fset, out=X, start=0)
    if cfg['adv']:
        build_matrix(X_raw, rows, meta, fset, noise_seed=seed, out=X, start=len(rows))
    labels = np.tile(y[rows], copies)
    return X, labels


# ─────────────────────────────────────────────────────────────
# XGBOOST (GPU)
# ─────────────────────────────────────────────────────────────
banner(f"{stage}: XGBoost (GPU)")
if os.path.exists(xgb_file):
    print(f"Already exists — skipping: {xgb_file}")
    xgb = joblib.load(xgb_file)
else:
    rows = idx_fit
    if XGB_TRAIN_FRACTION < 1.0:
        rng = np.random.default_rng(42)
        rows = np.sort(rng.choice(idx_fit, int(len(idx_fit) * XGB_TRAIN_FRACTION),
                                  replace=False))
        print(f"Using {XGB_TRAIN_FRACTION:.0%} of training rows (XGB_TRAIN_FRACTION)")
    print("Building training data (this can take 10-20 minutes)...")
    X, lab = training_matrix(rows, seed=42)
    print(f"XGBoost training rows: {len(lab):,}")
    w = softened_weights(lab, real_counts, cfg['power'])
    print("Class weights:", {meta['class_names'][c]: round(v, 3) for c, v in w.items()})

    xgb = make_xgb(xgb_params, early_stopping=cfg['tuned'])
    start = time.time()
    xgb.fit(X, lab, sample_weight=weight_array(lab, w),
            eval_set=[(X_val, y_val)], verbose=50)
    print(f"XGBoost trained in {(time.time() - start) / 60:.1f} minutes")
    del X, lab
    xgb.set_params(device='cpu')
    joblib.dump(xgb, xgb_file)
    print(f"Saved: {xgb_file}")
xgb.set_params(device='cpu')

# ─────────────────────────────────────────────────────────────
# RANDOM FOREST (CPU) — capped sample, as before
# ─────────────────────────────────────────────────────────────
banner(f"{stage}: Random Forest (CPU)")
if os.path.exists(rf_file):
    print(f"Already exists — skipping: {rf_file}")
    rf = joblib.load(rf_file)
else:
    rng = np.random.default_rng(42)
    parts = []
    for c in range(k):
        rows_c = idx_fit[y[idx_fit] == c]
        parts.append(rng.choice(rows_c, min(len(rows_c), RF_PER_CLASS), replace=False))
    rows = np.sort(np.concatenate(parts))
    X, lab = training_matrix(rows, seed=43)
    print(f"RF training rows: {len(lab):,}")
    w = softened_weights(lab, real_counts, cfg['power'])
    rf = make_rf(rf_params, class_weight=w)
    start = time.time()
    print("Training Random Forest (about 10-40 minutes)...")
    rf.fit(X, lab)
    print(f"Random Forest trained in {(time.time() - start) / 60:.1f} minutes")
    del X, lab
    joblib.dump(rf, rf_file)
    print(f"Saved: {rf_file}")

# ─────────────────────────────────────────────────────────────
# CHOOSE THE ENSEMBLE WEIGHT (validation set only)
# ─────────────────────────────────────────────────────────────
Px_c, Px_a = predict_proba_chunked(xgb, X_val), predict_proba_chunked(xgb, X_val_adv)
Pr_c, Pr_a = predict_proba_chunked(rf, X_val), predict_proba_chunked(rf, X_val_adv)
w_best = pick_weight(Px_c, Px_a, Pr_c, Pr_a, y_val, stage)

save_json({'stage': stage, 'config': cfg, 'xgb_weight': w_best,
           'xgb_params': xgb_params, 'rf_params': rf_params,
           'xgb_best_iteration': getattr(xgb, 'best_iteration', None),
           'n_features': len(meta['features'][fset])}, info_file)
print(f"\nSaved: {info_file}")
banner(f"STAGE {stage} COMPLETE")