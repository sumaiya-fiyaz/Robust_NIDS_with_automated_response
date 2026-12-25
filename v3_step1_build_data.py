# ─────────────────────────────────────────────────────────────
# v3_step1_build_data.py
# STEP 1 — Prepare the data once (about 30-60 minutes)
#
# What it does:
#   1. Reads NIDS_centralised.csv in chunks and keeps ALL feature columns
#      as RAW values (not scaled), saved to v3/data/X_raw.npy on disk.
#      Cleaning is the same as Train.py (infinity -> missing -> filled).
#   2. Makes the SAME 80/20 split as Train.py (seed 42) — so the 8,726,272
#      test flows are exactly the same as in Sprints 1-2 and v2 —
#      and the SAME 5% validation set as v2.
#   3. Chooses the extra features (option 4) using TRAINING data only:
#      drops columns that are almost always the same value, and columns
#      that are near-copies (correlation >= 0.99) of a column already kept.
#   4. Fits the 0-1 scalers on TRAINING data only.
#
# Creates (in C:/Users/fathi/Documents/fyp/v3/data/):
#   X_raw.npy, y.npy, split.npz, meta.pkl
# Run: python v3_step1_build_data.py
# ─────────────────────────────────────────────────────────────

import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
warnings.filterwarnings('ignore')

from v3_common import (
    DATA_FILE, RAW_FILE, Y_FILE, SPLIT_FILE, META_FILE, BASE_FEATURES, ENGINEERED,
    CHUNK, banner, check_exists, make_features
)

READ_CHUNK = 500_000          # same chunk size as Train.py
NEAR_CONSTANT = 0.999         # drop a column if one value covers >= 99.9% of rows
NEAR_DUPLICATE = 0.99         # drop a column if |correlation| >= 0.99 with a kept one
SAMPLE_FOR_SELECTION = 2_000_000

banner("STEP 1 — Building the v3 data files")
check_exists(DATA_FILE, "NIDS_centralised.csv was not found.")

# ── 1a. Column names ─────────────────────────────────────────
header = pd.read_csv(DATA_FILE, nrows=5)
feature_cols = [c for c in header.columns if c != 'label']
print(f"Feature columns in the CSV: {len(feature_cols)}")
missing = [f for f in BASE_FEATURES if f not in feature_cols]
if missing:
    raise SystemExit(f"These Sprint 1 features are missing from the CSV: {missing}")
cols = {c: i for i, c in enumerate(feature_cols)}

# ── 1b. Pass 1: read only the labels (to know the size) ──────
print("\nPass 1 of 2: reading labels...")
label_parts = []
for chunk in pd.read_csv(DATA_FILE, usecols=['label'], chunksize=READ_CHUNK):
    label_parts.append(chunk['label'].astype(str).values)
labels = np.concatenate(label_parts)
del label_parts
class_names = sorted(np.unique(labels).tolist())     # same order as LabelEncoder
y = np.searchsorted(class_names, labels).astype(np.int8)
del labels
n = len(y)
print(f"Rows: {n:,}")
for i, name in enumerate(class_names):
    print(f"  {i} = {name:<15} {np.sum(y == i):>12,}")
np.save(Y_FILE, y)

# ── 1c. Pass 2: read all feature columns, clean, save raw values ──
print("\nPass 2 of 2: reading and cleaning all feature columns...")
X_raw = np.lib.format.open_memmap(RAW_FILE, mode='w+', dtype=np.float32,
                                  shape=(n, len(feature_cols)))
row = 0
for k, chunk in enumerate(pd.read_csv(DATA_FILE, usecols=feature_cols,
                                      chunksize=READ_CHUNK, low_memory=False)):
    chunk = chunk[feature_cols].apply(pd.to_numeric, errors='coerce')
    chunk = chunk.replace([np.inf, -np.inf], np.nan)
    for c in chunk.columns:                       
        if chunk[c].nunique() <= 2:
            chunk[c] = chunk[c].fillna(0)
        else:
            m = chunk[c].mean()
            chunk[c] = chunk[c].fillna(0 if pd.isna(m) else m)
    vals = chunk.values.astype(np.float32)
    X_raw[row:row + len(vals)] = vals
    row += len(vals)
    if (k + 1) % 10 == 0:
        print(f"  {row:,} rows done")
X_raw.flush()
assert row == n, "Row count changed between the two passes — stop and check"
print(f"Saved raw data: {RAW_FILE}")

# ── 1d. Same split as Train.py, same validation set as v2 ────
print("\nMaking the train / validation / test split...")
idx_train, idx_test = train_test_split(np.arange(n), test_size=0.2,
                                       random_state=42, stratify=y)
pos_fit, pos_val = train_test_split(np.arange(len(idx_train)), test_size=0.05,
                                    random_state=42, stratify=y[idx_train])
idx_fit = np.sort(idx_train[pos_fit])     # sorted = much faster reading from disk
idx_val = np.sort(idx_train[pos_val])
idx_test = np.sort(idx_test)
np.savez(SPLIT_FILE, fit=idx_fit, val=idx_val, test=idx_test)
print(f"Training rows:   {len(idx_fit):,}")
print(f"Validation rows: {len(idx_val):,}")
print(f"Test rows:       {len(idx_test):,}  (Sprints 1-2 test set: 8,726,272)")

# ── 1e. Choose extra features (training data only) ───────────
banner("Choosing extra features (option 4) — training data only")
rng = np.random.default_rng(42)
sample = np.sort(rng.choice(idx_fit, min(SAMPLE_FOR_SELECTION, len(idx_fit)), replace=False))
S = np.asarray(X_raw[sample], dtype=np.float64)

kept = list(BASE_FEATURES)
dropped = []
for c in feature_cols:
    if c in kept:
        continue
    v = S[:, cols[c]]
    _, counts = np.unique(v, return_counts=True)
    if counts.max() / len(v) >= NEAR_CONSTANT:
        dropped.append((c, 'almost always the same value'))
        continue
    dup = None
    for k_ in kept:
        u = S[:, cols[k_]]
        if np.std(u) == 0 or np.std(v) == 0:
            continue
        r = np.corrcoef(u, v)[0, 1]
        if abs(r) >= NEAR_DUPLICATE:
            dup = k_
            break
    if dup:
        dropped.append((c, f'near-copy of {dup}'))
        continue
    kept.append(c)

print(f"Kept {len(kept) - len(BASE_FEATURES)} extra features:")
for c in kept[len(BASE_FEATURES):]:
    print(f"  + {c}")
print("Not used:")
for c, why in dropped:
    print(f"  - {c:<18} ({why})")

features = {
    'base': list(BASE_FEATURES) + ENGINEERED,
    'extended': kept + ENGINEERED,
}
print(f"\nBase feature set:     {len(features['base'])} features")
print(f"Extended feature set: {len(features['extended'])} features")

# ── 1f. Fit the 0-1 scalers on training rows only ────────────
print("\nFitting the scalers on training data (chunk by chunk)...")
scalers = {}
for fset, names in features.items():
    sc = MinMaxScaler()
    for a in range(0, len(idx_fit), CHUNK):
        raw = np.asarray(X_raw[idx_fit[a:a + CHUNK]], dtype=np.float32)
        sc.partial_fit(make_features(raw, cols, names))
    scalers[fset] = sc
    print(f"  {fset} scaler ready")

joblib.dump({'feature_cols': feature_cols, 'cols': cols, 'class_names': class_names,
             'features': features, 'scalers': scalers}, META_FILE)
print(f"Saved: {META_FILE}")
banner("STEP 1 COMPLETE — next: python v3_step2_train.py S0")