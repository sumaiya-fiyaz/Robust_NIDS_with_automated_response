# ─────────────────────────────────────────────────────────────
# v3_step4_specialist.py
# STEP 4 — DoS-vs-DDoS specialist (option 3), about 30-60 minutes
#
# A second XGBoost model that only learns DoS vs DDoS (the main
# source of errors). It is trained the same robust way as the main
# models (stage S2): extended features, adversarial training,
# square-root weights. Early stopping picks the number of trees.
#
# It then decides, on the VALIDATION set, how much to trust the
# specialist (alpha from 0.0 to 1.0). alpha = 0 means "the specialist
# does not help", and the system simply stays as stage S2.
#
# Creates: v3/models/specialist_xgb.pkl, specialist_info.json
# Run: python v3_step4_specialist.py
# ─────────────────────────────────────────────────────────────

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import time
import warnings
import numpy as np
import joblib
from sklearn.metrics import accuracy_score
warnings.filterwarnings('ignore')

from v3_common import (
    STAGES, SPECIALIST_STAGE, MODEL_DIR, banner, load_data, build_matrix,
    softened_weights, weight_array, make_xgb, stage_params, System,
    apply_specialist, predict_proba_chunked, save_json, check_exists, stage_files
)

PER_CLASS = 6_000_000      # max rows per class (DoS has about 6M)
ALPHAS = [round(a, 1) for a in np.arange(0.0, 1.01, 0.1)]
SPEC_FILE = MODEL_DIR + 'specialist_xgb.pkl'

banner("STEP 4 — DoS-vs-DDoS specialist")
cfg = STAGES[SPECIALIST_STAGE]
check_exists(stage_files(SPECIALIST_STAGE)[2],
             f"Train stage {SPECIALIST_STAGE} first: python v3_step2_train.py {SPECIALIST_STAGE}")
X_raw, y, split, meta = load_data()
fset = cfg['features']
names = meta['class_names']
dos, ddos = names.index('DoS'), names.index('DDoS')
idx_fit, idx_val = split['fit'], split['val']
xgb_params, _ = stage_params(SPECIALIST_STAGE)

print("Building validation data...")
X_val = build_matrix(X_raw, idx_val, meta, fset)
X_val_adv = build_matrix(X_raw, idx_val, meta, fset, noise_seed=7)
y_val = y[idx_val]

# ── Train the specialist ─────────────────────────────────────
if os.path.exists(SPEC_FILE):
    print(f"Already exists — skipping training: {SPEC_FILE}")
    spec = joblib.load(SPEC_FILE)
else:
    rng = np.random.default_rng(42)
    parts = []
    for c in (dos, ddos):
        rows_c = idx_fit[y[idx_fit] == c]
        parts.append(rng.choice(rows_c, min(len(rows_c), PER_CLASS), replace=False))
        print(f"  {names[c]}: {len(parts[-1]):,} rows")
    rows = np.sort(np.concatenate(parts))
    X = np.empty((2 * len(rows), len(meta['features'][fset])), dtype=np.float32)
    build_matrix(X_raw, rows, meta, fset, out=X, start=0)
    build_matrix(X_raw, rows, meta, fset, noise_seed=44, out=X, start=len(rows))
    lab = np.tile((y[rows] == dos).astype(np.int8), 2)        # 1 = DoS, 0 = DDoS

    real = np.array([np.sum(y[idx_fit] == ddos), np.sum(y[idx_fit] == dos)])  # [DDoS, DoS]
    w = softened_weights(lab, real, cfg['power'])
    print(f"Specialist training rows: {len(lab):,}")

    vmask = np.isin(y_val, [dos, ddos])
    spec = make_xgb(dict(xgb_params), early_stopping=True, binary=True)
    start = time.time()
    spec.fit(X, lab, sample_weight=weight_array(lab, w),
             eval_set=[(X_val[vmask], (y_val[vmask] == dos).astype(np.int8))], verbose=50)
    print(f"Specialist trained in {(time.time() - start) / 60:.1f} minutes")
    del X, lab
    spec.set_params(device='cpu')
    joblib.dump(spec, SPEC_FILE)
    print(f"Saved: {SPEC_FILE}")
spec.set_params(device='cpu')

# ── How much to trust the specialist? (validation set) ───────
banner("Choosing alpha on the validation set")
base = System(SPECIALIST_STAGE, meta)
P_c, P_a = base.proba_from_X(X_val), base.proba_from_X(X_val_adv)
S_c = predict_proba_chunked(spec, X_val)[:, 1]
S_a = predict_proba_chunked(spec, X_val_adv)[:, 1]

print(f"{'alpha':>6} {'Clean':>8} {'Attacked':>9} {'Score':>8}")
best = None
for al in ALPHAS:
    c = accuracy_score(y_val, np.argmax(apply_specialist(P_c, S_c, al, dos, ddos), axis=1))
    a = accuracy_score(y_val, np.argmax(apply_specialist(P_a, S_a, al, dos, ddos), axis=1))
    sc = (c + a) / 2
    print(f"{al:>6.1f} {c:>8.4f} {a:>9.4f} {sc:>8.4f}")
    if best is None or sc > best[1]:
        best = (al, sc)
print(f"\nBest alpha: {best[0]}"
      + (f"  (0 = the specialist does not help; the system stays as {SPECIALIST_STAGE})"
         if best[0] == 0 else ""))
save_json({'alpha': best[0], 'validation_score': best[1]}, MODEL_DIR + 'specialist_info.json')
banner("STEP 4 COMPLETE — next: python v3_step5_evaluate.py")