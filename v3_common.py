# ─────────────────────────────────────────────────────────────
# v3_common.py
# SHARED TOOLBOX for the v3 experiment — you do NOT run this file.
#
# Every v3 step script imports this file, so all settings and helper
# functions live in ONE place. Change a setting here, then rerun.
#
# What is new in v3 (following Tafreshian & Zhang, 2025):
#   1. Noise is added to the RAW traffic values (before scaling), and the
#      3 engineered features are re-calculated afterwards, so they stay
#      consistent (e.g. Rate_x_IAT always equals Rate x IAT).
#   2. Related features change together, the way real traffic would:
#        - "size factor"  s : the attacker makes packets s times bigger/smaller
#        - "timing factor" t : the attacker sends packets t times slower/faster
#      Each factor is between 0.95 and 1.05 (±5%).
#   3. More features (option 4), tuning (option 5, tested — no real gain,
#      so the default settings are kept), and a DoS-vs-DDoS specialist (option 3).
#   4. A stronger "search attack" test: tries 49 combinations of s and t
#      per flow and keeps the one that fools the model most.
# ─────────────────────────────────────────────────────────────

import os
import json
import time
import numpy as np
import joblib
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, roc_auc_score
)

# ── PATHS ────────────────────────────────────────────────────
FYP       = os.environ.get("NIDS_FYP", "C:/Users/fathi/Documents/fyp/")
DATA_FILE = FYP + "NIDS_centralised.csv"
V3        = FYP + "v3/"                 # all v3 files go in this new folder
DATA_DIR  = V3 + "data/"
MODEL_DIR = V3 + "models/"
RESULT_DIR = V3 + "results/"
for _d in (V3, DATA_DIR, MODEL_DIR, RESULT_DIR):
    os.makedirs(_d, exist_ok=True)

RAW_FILE   = DATA_DIR + "X_raw.npy"      # all 43.6M rows, raw values (float32)
Y_FILE     = DATA_DIR + "y.npy"          # class numbers
SPLIT_FILE = DATA_DIR + "split.npz"      # which rows are train / validation / test
META_FILE  = DATA_DIR + "meta.pkl"       # column names, feature lists, scalers
PARAMS_FILE = MODEL_DIR + "best_params.json"
RESULTS_FILE = RESULT_DIR + "v3_results.json"

# ── GENERAL SETTINGS ─────────────────────────────────────────
DEVICE       = os.environ.get("NIDS_DEVICE", "cuda")   # XGBoost on the RTX 5070
NOISE        = 0.05        # ±5% — the size and timing factors are 0.95 ... 1.05
CHUNK        = 1_000_000   # rows processed at a time (keeps RAM low)
RF_PER_CLASS = 500_000     # RF sample cap per class — same as before

# If XGBoost training runs out of memory, lower this (e.g. 0.5 = use half
# of the training rows). 1.0 = use all of them.
XGB_TRAIN_FRACTION = 1.0

# The 19 features used in Sprints 1-2 (always kept)
BASE_FEATURES = [
    'Protocol Type', 'Rate', 'fin_flag_number', 'syn_flag_number',
    'rst_flag_number', 'psh_flag_number', 'ack_flag_number',
    'HTTP', 'HTTPS', 'DNS', 'SSH', 'TCP', 'UDP', 'ICMP',
    'AVG', 'IAT', 'Variance', 'Number', 'Tot size',
]
ENGINEERED = ['Rate_x_IAT', 'syn_x_Rate', 'IAT_div_AVG']

# ── HOW EACH RAW FEATURE CHANGES WHEN THE ATTACKER ADJUSTS TRAFFIC ──
# Based on the CICIoT2023 feature descriptions (Neto et al., 2023).
# s = size factor (packet lengths x s), t = timing factor (gaps x t).
# Features not listed here cannot be changed by the attacker
# (flags, protocols, packet counts, header length, TTL ...).
SIZE_LINEAR  = ['AVG', 'Tot size', 'Tot sum', 'Min', 'Max', 'Std', 'Radius']  # x s
SIZE_SQRT    = ['Magnitue']           # sqrt of average lengths      -> x sqrt(s)
SIZE_SQUARED = ['Covariance']         # covariance of lengths         -> x s^2
TIME_LINEAR  = ['IAT', 'flow_duration']                               # x t
TIME_INVERSE = ['Rate', 'Srate', 'Drate']   # packets per second      -> / t
# 'Variance' in CICIoT2023 is a RATIO of two variances, so it does not
# change when all packet sizes are scaled the same way.

# ── THE EXPERIMENT STAGES (cumulative, like Tafreshian's ablation) ──
#   features : 'base' (22) or 'extended' (base + extra CICIoT2023 features)
#   adv      : adversarial training on/off
#   power    : class-weight power (0 = no balancing, 0.5 = square root)
#   tuned    : use the tuned hyperparameters from step 3
STAGES = {
    'S0':  dict(features='base',     adv=False, power=0.0, tuned=False,
                desc='Baseline: 22 features, no defences'),
    'S1':  dict(features='base',     adv=True,  power=0.5, tuned=False,
                desc='+ adversarial training + balancing'),
    'S2':  dict(features='extended', adv=True,  power=0.5, tuned=False,
                desc='+ extra features'),
    'S3':  dict(features='extended', adv=True,  power=0.5, tuned=True,
                desc='+ hyperparameter tuning'),
    'S3N': dict(features='extended', adv=False, power=0.5, tuned=True,
                desc='S3 without adversarial training (for Claims 2 and 3)'),
    'S2N': dict(features='extended', adv=False, power=0.5, tuned=False,
                desc='S2 without adversarial training (for Claims 2 and 3)'),
}
# Tuning gave less than 0.1 points on validation, so the default settings
# (stage S2) are kept: S3 / S3N are NOT trained in the final run.
SPECIALIST_STAGE = 'S2'          # the specialist is added on top of this stage
CLAIM_PAIR = ('S2N', 'S2')       # (without, with) adversarial training — Claims 2 and 3

# Default model settings — identical to Sprints 1-2
DEFAULT_XGB = dict(n_estimators=300, max_depth=8, learning_rate=0.1,
                   subsample=0.8, colsample_bytree=0.8, min_child_weight=1)
DEFAULT_RF  = dict(n_estimators=300, max_depth=20, min_samples_split=10,
                   min_samples_leaf=5, max_features='sqrt')


# ─────────────────────────────────────────────────────────────
# SMALL HELPERS
# ─────────────────────────────────────────────────────────────
def banner(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def check_exists(path, hint):
    if not os.path.exists(path):
        raise SystemExit(f"\nMissing file: {path}\n{hint}")


def save_json(obj, path):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────
# LOADING THE PREPARED DATA (made by step 1)
# ─────────────────────────────────────────────────────────────
def load_data():
    """Returns raw data (read from disk only when needed), labels, split and meta."""
    check_exists(META_FILE, "Run step 1 first: python v3_step1_build_data.py")
    X_raw = np.load(RAW_FILE, mmap_mode='r')     # not loaded into RAM all at once
    y     = np.load(Y_FILE)
    split = np.load(SPLIT_FILE)
    meta  = joblib.load(META_FILE)
    return X_raw, y, split, meta


# ─────────────────────────────────────────────────────────────
# TURNING RAW ROWS INTO MODEL INPUT
# ─────────────────────────────────────────────────────────────
def perturb_raw(raw, cols, s, t):
    """
    Applies the size factor s and timing factor t (one value per row)
    to the raw columns that an attacker can change. Returns a new array.
    raw  : rows x all-columns (raw values)
    cols : dict  column name -> column number
    """
    out = raw.copy()
    s = s.astype(np.float32)[:, None]
    t = t.astype(np.float32)[:, None]

    def apply(names, factor):
        idx = [cols[n] for n in names if n in cols]
        if idx:
            out[:, idx] = out[:, idx] * factor

    apply(SIZE_LINEAR,  s)
    apply(SIZE_SQRT,    np.sqrt(s))
    apply(SIZE_SQUARED, s * s)
    apply(TIME_LINEAR,  t)
    apply(TIME_INVERSE, 1.0 / t)
    return out


def make_features(raw, cols, feature_names):
    """Picks the chosen raw features and adds the 3 engineered ones (re-calculated)."""
    raw_names = [f for f in feature_names if f not in ENGINEERED]
    X = raw[:, [cols[n] for n in raw_names]]
    rate, iat = raw[:, cols['Rate']], raw[:, cols['IAT']]
    syn,  avg = raw[:, cols['syn_flag_number']], raw[:, cols['AVG']]
    eng = np.column_stack([rate * iat, syn * rate, iat / (avg + 1)])
    return np.hstack([X, eng]).astype(np.float32)


def model_input(raw, meta, fset, s=None, t=None):
    """raw rows -> (optional attack) -> features -> scaled to [0,1]"""
    if s is not None:
        raw = perturb_raw(raw, meta['cols'], s, t)
    X = make_features(raw, meta['cols'], meta['features'][fset])
    X = meta['scalers'][fset].transform(X)
    return np.clip(X, 0, 1).astype(np.float32)


def random_factors(n, seed):
    """One random size factor and one random timing factor per row (±5%)."""
    rng = np.random.default_rng(seed)
    s = rng.uniform(1 - NOISE, 1 + NOISE, n)
    t = rng.uniform(1 - NOISE, 1 + NOISE, n)
    return s, t


def build_matrix(X_raw, rows, meta, fset, noise_seed=None, out=None, start=0):
    """
    Builds the model input for the given row numbers, in chunks (RAM safe).
    noise_seed=None -> clean data; a number -> random ±5% attack with that seed.
    If 'out' is given, writes into it starting at row 'start'.
    """
    n = len(rows)
    if out is None:
        out = np.empty((n, len(meta['features'][fset])), dtype=np.float32)
        start = 0
    if noise_seed is not None:
        s_all, t_all = random_factors(n, noise_seed)
    for a in range(0, n, CHUNK):
        b = min(a + CHUNK, n)
        raw = np.asarray(X_raw[rows[a:b]], dtype=np.float32)
        if noise_seed is None:
            out[start + a:start + b] = model_input(raw, meta, fset)
        else:
            out[start + a:start + b] = model_input(raw, meta, fset, s_all[a:b], t_all[a:b])
    return out


# ─────────────────────────────────────────────────────────────
# CLASS WEIGHTS (same idea as v2)
# ─────────────────────────────────────────────────────────────
def softened_weights(train_labels, real_counts, power):
    """
    power 1.0 -> every class looks equally common (fully balanced)
    power 0.5 -> square-root sizes (softer)      power 0.0 -> real sizes
    """
    k = len(real_counts)
    target = real_counts.astype(np.float64) ** (1.0 - power)
    target = target / target.sum()
    counts = np.bincount(train_labels, minlength=k).astype(np.float64)
    share = counts / counts.sum()
    with np.errstate(divide='ignore', invalid='ignore'):
        w = np.where(share > 0, target / share, 0.0)
    return {int(c): float(v) for c, v in enumerate(w)}


def weight_array(labels, wdict):
    lut = np.array([wdict[c] for c in range(len(wdict))], dtype=np.float32)
    return lut[labels]


# ─────────────────────────────────────────────────────────────
# MODELS
# ─────────────────────────────────────────────────────────────
def make_xgb(params, early_stopping=False, binary=False):
    from xgboost import XGBClassifier
    p = dict(params)
    extra = {}
    if early_stopping:
        p['n_estimators'] = max(p.get('n_estimators', 1000), 1000)
        extra['early_stopping_rounds'] = 30     # stop when validation stops improving
    return XGBClassifier(**p, device=DEVICE, tree_method='hist', random_state=42,
                         eval_metric='logloss' if binary else 'mlogloss',
                         verbosity=1, **extra)


def make_rf(params, class_weight):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(**params, class_weight=class_weight,
                                  random_state=42, n_jobs=4, verbose=0)


def stage_params(stage):
    """Default settings, or the tuned ones from step 3."""
    cfg = STAGES[stage]
    if not cfg['tuned']:
        return dict(DEFAULT_XGB), dict(DEFAULT_RF)
    check_exists(PARAMS_FILE, "Run step 3 first: python v3_step3_tune.py")
    best = load_json(PARAMS_FILE)
    return best['xgb'], best['rf']


def stage_files(stage):
    return (MODEL_DIR + f"{stage}_xgb.pkl", MODEL_DIR + f"{stage}_rf.pkl",
            MODEL_DIR + f"{stage}_info.json")


def predict_proba_chunked(model, X):
    out = []
    for a in range(0, len(X), CHUNK):
        out.append(model.predict_proba(X[a:a + CHUNK]).astype(np.float32))
    return np.vstack(out)


# ─────────────────────────────────────────────────────────────
# ENSEMBLE + SPECIALIST
# ─────────────────────────────────────────────────────────────
WEIGHT_GRID = [round(w, 1) for w in np.arange(0.0, 1.01, 0.1)]


def pick_weight(Px_c, Px_a, Pr_c, Pr_a, y, label):
    """Tries XGBoost weights 0.0-1.0 on VALIDATION data; score = mean(clean, attacked)."""
    print(f"\n{label}: choosing the voting weight on the validation set")
    print(f"{'XGB w':>6} {'Clean':>8} {'Attacked':>9} {'Score':>8}")
    best = None
    for w in WEIGHT_GRID:
        c = accuracy_score(y, np.argmax(w * Px_c + (1 - w) * Pr_c, axis=1))
        a = accuracy_score(y, np.argmax(w * Px_a + (1 - w) * Pr_a, axis=1))
        sc = (c + a) / 2
        print(f"{w:>6.1f} {c:>8.4f} {a:>9.4f} {sc:>8.4f}")
        if best is None or sc > best[1]:
            best = (w, sc)
    print(f"Best: XGBoost {best[0]:.1f} / RF {1 - best[0]:.1f}")
    return best[0]


def apply_specialist(P, P_spec_dos, alpha, dos, ddos):
    """
    Re-splits the DoS+DDoS probability using the specialist.
    alpha = how much to trust the specialist (0 = ignore it, 1 = fully).
    P_spec_dos = specialist's probability that the flow is DoS (not DDoS).
    """
    P = P.copy()
    mass = P[:, dos] + P[:, ddos]
    with np.errstate(divide='ignore', invalid='ignore'):
        own = np.where(mass > 0, P[:, dos] / mass, 0.5)
    share = alpha * P_spec_dos + (1 - alpha) * own
    P[:, dos] = mass * share
    P[:, ddos] = mass * (1 - share)
    return P


class System:
    """
    The complete detector for one stage: XGBoost + RF ensemble,
    plus (optionally) the DoS-vs-DDoS specialist.
    proba(raw_rows, s, t) gives class probabilities for raw rows,
    optionally under an attack (s, t).
    """
    def __init__(self, stage, meta, with_specialist=False):
        xf, rf_, inf = stage_files(stage)
        check_exists(inf, f"Train stage {stage} first (step 2).")
        self.meta = meta
        self.fset = STAGES[stage]['features']
        self.xgb = joblib.load(xf)
        self.rf = joblib.load(rf_)
        self.xgb.set_params(device='cpu')
        self.w = load_json(inf)['xgb_weight']
        self.spec = None
        if with_specialist:
            check_exists(MODEL_DIR + 'specialist_info.json',
                         "Run step 4 first: python v3_step4_specialist.py")
            self.spec = joblib.load(MODEL_DIR + 'specialist_xgb.pkl')
            self.spec.set_params(device='cpu')
            self.alpha = load_json(MODEL_DIR + 'specialist_info.json')['alpha']
            names = meta['class_names']
            self.dos, self.ddos = names.index('DoS'), names.index('DDoS')

    def proba_from_X(self, X):
        P = self.w * self.xgb.predict_proba(X) + (1 - self.w) * self.rf.predict_proba(X)
        if self.spec is not None and self.alpha > 0:
            P = apply_specialist(P, self.spec.predict_proba(X)[:, 1],
                                 self.alpha, self.dos, self.ddos)
        return P.astype(np.float32)

    def proba(self, raw, s=None, t=None):
        return self.proba_from_X(model_input(raw, self.meta, self.fset, s, t))


# ─────────────────────────────────────────────────────────────
# METRICS (same as before, plus macro-F1)
# ─────────────────────────────────────────────────────────────
def get_fpr(y_true, y_pred, k):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(k)))
    fprs = []
    for i in range(k):
        TN = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        FP = cm[:, i].sum() - cm[i, i]
        fprs.append(FP / (FP + TN) if (FP + TN) > 0 else 0)
    return float(np.mean(fprs))


def basic_metrics(y_true, P, k):
    pred = np.argmax(P, axis=1)
    try:
        auc = roc_auc_score(y_true, P, multi_class='ovr', average='weighted',
                            labels=list(range(k)))
    except Exception:
        auc = float('nan')
    return {
        'acc': float(accuracy_score(y_true, pred)),
        'f1_weighted': float(f1_score(y_true, pred, average='weighted', zero_division=0)),
        'f1_macro': float(f1_score(y_true, pred, average='macro', zero_division=0)),
        'precision': float(precision_score(y_true, pred, average='weighted', zero_division=0)),
        'recall': float(recall_score(y_true, pred, average='weighted', zero_division=0)),
        'fpr': get_fpr(y_true, pred, k),
        'auc': float(auc),
        'confusion_matrix': confusion_matrix(y_true, pred, labels=list(range(k))).tolist(),
    }


def latency_ms(fn, X):
    start = time.perf_counter()
    fn(X[:1000])
    return (time.perf_counter() - start) / 1000 * 1000