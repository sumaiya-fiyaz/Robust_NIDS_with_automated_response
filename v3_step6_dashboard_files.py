# ─────────────────────────────────────────────────────────────
# v3_step6_dashboard_files.py
# STEP 6 — Prepare the final system (S2) for the dashboard + SHAP
#          (about 10-20 minutes)
#
# What it does:
#   1. Packs the S2 XGBoost + Random Forest + the chosen voting weight
#      (XGBoost 0.6 / RF 0.4) into ONE file — WITHOUT retraining.
#   2. Safety check: the packed file must give the same answers as the
#      Step 5 evaluation on 2,000 test flows.
#   3. Builds the SHAP explainer on the S2 XGBoost model (it has the
#      biggest share of the vote, so it explains the real decision).
#   4. Explains 10 test flows, ranks all 32 features, checks Claim 4.
#
# Creates (in v3/models/): dashboard_ensemble.pkl, dashboard_shap.pkl
# Run: python v3_step6_dashboard_files.py
# ─────────────────────────────────────────────────────────────

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import warnings
import numpy as np
import joblib
import shap
warnings.filterwarnings('ignore')

from sklearn.ensemble import VotingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import Bunch

from v3_common import (
    STAGES, MODEL_DIR, banner, load_data, System, model_input, load_json,
    stage_files, check_exists
)

FINAL_STAGE = 'S2'                      # the system used in the dashboard
ENSEMBLE_FILE = MODEL_DIR + 'dashboard_ensemble.pkl'
SHAP_FILE = MODEL_DIR + 'dashboard_shap.pkl'
N_SAMPLES = 10

banner(f"STEP 6 — Dashboard files for the final system ({FINAL_STAGE})")
xgb_file, rf_file, info_file = stage_files(FINAL_STAGE)
check_exists(info_file, f"Train {FINAL_STAGE} first: python v3_step2_train.py {FINAL_STAGE}")

X_raw, y, split, meta = load_data()
fset = STAGES[FINAL_STAGE]['features']
features = meta['features'][fset]
names = meta['class_names']
idx_test = split['test']

xgb = joblib.load(xgb_file)
rf = joblib.load(rf_file)
xgb.set_params(device='cpu')
w_xgb = load_json(info_file)['xgb_weight']
w_rf = round(1 - w_xgb, 1)
print(f"Voting weights: XGBoost {w_xgb} / RF {w_rf}")
print(f"Features: {len(features)}")

# ── 1. Pack the ensemble (no retraining) ─────────────────────
ensemble = VotingClassifier(estimators=[('rf', rf), ('xgb', xgb)],
                            voting='soft', weights=[w_rf, w_xgb])
ensemble.estimators_ = [rf, xgb]                      # hand over the trained models
ensemble.named_estimators_ = Bunch(rf=rf, xgb=xgb)
ensemble.le_ = LabelEncoder().fit(np.arange(len(names)))
ensemble.classes_ = ensemble.le_.classes_

# ── 2. Safety check against the Step 5 system ────────────────
banner("Safety check — packed ensemble vs Step 5 system")
rows = idx_test[:2000]
raw = np.asarray(X_raw[rows], dtype=np.float32)
X = model_input(raw, meta, fset)
step5 = System(FINAL_STAGE, meta).proba_from_X(X)
packed = ensemble.predict_proba(X)
diff = float(np.max(np.abs(step5 - packed)))
same = bool(np.all(step5.argmax(1) == packed.argmax(1)))
print(f"Largest probability difference: {diff:.2e} (should be ~0)")
print(f"Same predicted labels:          {'YES' if same else 'NO'}")
if diff > 1e-5 or not same:
    raise SystemExit("Safety check FAILED — files not saved. Send this output to Claude.")
joblib.dump(ensemble, ENSEMBLE_FILE)
print(f"Saved: {ENSEMBLE_FILE}")

# ── 3. SHAP explainer on the S2 XGBoost ──────────────────────
banner("Building the SHAP explainer (XGBoost)")
explainer = shap.TreeExplainer(xgb)


def class_shap(sv, i, c, n):
    """SHAP values of flow i for class c, whatever shape SHAP returns."""
    if isinstance(sv, list):
        return np.asarray(sv[c])[i]
    a = np.asarray(sv)
    if a.ndim == 3:
        return a[i, :, c] if a.shape[1] == n else a[c, i, :]
    return a[i]


n = len(features)
Xs = X[:N_SAMPLES]
sv = explainer.shap_values(Xs)
proba = ensemble.predict_proba(Xs)
pred = proba.argmax(1)
truth = y[rows[:N_SAMPLES]]

banner(f"SHAP EXPLANATIONS — {N_SAMPLES} TEST FLOWS")
for i in range(N_SAMPLES):
    v = class_shap(sv, i, int(pred[i]), n)
    top = np.argsort(-np.abs(v))[:5]
    tag = "matches label" if pred[i] == truth[i] else "differs from label"
    print(f"Flow {i + 1} ({tag}) — predicted {names[pred[i]]}, true {names[truth[i]]}, "
          f"confidence {proba[i, pred[i]] * 100:.1f}%")
    for j in top:
        print(f"    {features[j]:<18} {v[j]:+.4f}")

# ── 4. Overall feature importance (2,000 flows) ──────────────
banner("OVERALL FEATURE IMPORTANCE (2,000 test flows)")
sv_big = explainer.shap_values(X)
per_class = np.stack([np.mean(np.abs(np.stack([class_shap(sv_big, i, c, n)
                                                for i in range(len(X))])), axis=0)
                      for c in range(len(names))])
overall = per_class.mean(0)
for r, j in enumerate(np.argsort(-overall), 1):
    print(f"{r:>3}. {features[j]:<18} {overall[j]:.4f}")
print("\nTop 3 per class:")
for c, nm in enumerate(names):
    print(f"  {nm}: " + ", ".join(features[j] for j in np.argsort(-per_class[c])[:3]))

# ── 5. Save + Claim 4 check ──────────────────────────────────
joblib.dump(explainer, SHAP_FILE)
reload_ok = len(class_shap(joblib.load(SHAP_FILE).shap_values(X[:1]), 0, int(pred[0]), n)) == n
nonzero = all(np.any(class_shap(sv, i, int(pred[i]), n) != 0) for i in range(N_SAMPLES))
banner("CLAIM 4 CHECK — SHAP explainability (v3)")
print(f"SHAP values non-zero for all {N_SAMPLES} flows: {'YES' if nonzero else 'NO'}")
print(f"Saved explainer reloads and works:      {'YES' if reload_ok else 'NO'}")
print(f"Claim 4 Status: {'PASS' if nonzero and reload_ok else 'CHECK OUTPUT ABOVE'}")
print(f"Saved: {SHAP_FILE}")
banner("STEP 6 COMPLETE — next: run the dashboard")