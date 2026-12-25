# ─────────────────────────────────────────────────────────────
# v3_step5_evaluate.py
# STEP 5 — Final test of every stage (run ONCE, at the end), 1-2 hours
#
# For every trained stage it measures, on the untouched test set:
#   1. Clean accuracy (8,726,272 test flows)
#   2. Accuracy under a RANDOM ±5% size/timing change (average case)
#   3. Accuracy under a SEARCH attack (worst case): for up to 5,000 attack
#      flows per attack class, it tries all 49 combinations of
#      size factor x timing factor (7 x 7 values between 0.95 and 1.05).
#      A flow only counts as correct if the model gets it right for ALL 49.
#      "Evaded as Benign" = the share of attack flows that at least one
#      combination made look Benign.
#
# Then prints:
#   - the cumulative ablation table (S0 -> S1 -> S2 -> S4)
#   - the Claim 2 / Claim 3 check (S2N vs S2)
#   - per-class results and the confusion matrix of the final system
#   - the extra 4-class view (DoS + DDoS counted as one "Flooding" class)
#
# Creates: v3/results/v3_results.json
# Run: python v3_step5_evaluate.py
# ─────────────────────────────────────────────────────────────

import os
import warnings
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
warnings.filterwarnings('ignore')

from v3_common import (
    STAGES, SPECIALIST_STAGE, CLAIM_PAIR, MODEL_DIR, RESULTS_FILE, CHUNK, NOISE, banner,
    load_data, random_factors, stage_files, System, basic_metrics, latency_ms,
    model_input, save_json
)

SEARCH_PER_CLASS = 5_000
GRID = np.linspace(1 - NOISE, 1 + NOISE, 7)        # 0.95, 0.9667, ... 1.05

banner("STEP 5 — Final evaluation on the test set")
X_raw, y, split, meta = load_data()
idx_test = split['test']
y_test = y[idx_test]
names = meta['class_names']
k = len(names)
benign = names.index('Benign')
print(f"Test flows: {len(idx_test):,}")

# Which systems can be evaluated?
systems = [s for s in STAGES if os.path.exists(stage_files(s)[2])]
if os.path.exists(MODEL_DIR + 'specialist_info.json'):
    systems.append('S4')
if not systems:
    raise SystemExit("No trained stages found. Run step 2 first.")
print("Systems to evaluate:", ", ".join(systems))
# The "final system" = the most complete one that exists (never S2N / S3N)
final_name = next(s for s in ['S4', 'S3', 'S2', 'S1', 'S0'] if s in systems)
print(f"Final system for the detailed report: {final_name}")

# The search-attack sample (same flows for every system)
rng = np.random.default_rng(123)
search_rows = []
for c in range(k):
    if c == benign:
        continue
    rows_c = np.where(y_test == c)[0]
    search_rows.append(rng.choice(rows_c, min(len(rows_c), SEARCH_PER_CLASS), replace=False))
search_rows = np.sort(np.concatenate(search_rows))
search_raw = np.asarray(X_raw[idx_test[search_rows]], dtype=np.float32)
search_y = y_test[search_rows]
print(f"Search-attack sample: {len(search_rows):,} attack flows")


def test_probabilities(system, attacked):
    """Probabilities for all test flows, clean or under random ±5% change (seed 42)."""
    out = np.empty((len(idx_test), k), dtype=np.float32)
    if attacked:
        s_all, t_all = random_factors(len(idx_test), 42)
    for a in range(0, len(idx_test), CHUNK):
        b = min(a + CHUNK, len(idx_test))
        raw = np.asarray(X_raw[idx_test[a:b]], dtype=np.float32)
        out[a:b] = system.proba(raw, s_all[a:b], t_all[a:b]) if attacked else system.proba(raw)
    return out


def search_attack(system):
    """Tries all 7 x 7 size/timing combinations on every sampled attack flow."""
    always_right = np.ones(len(search_y), dtype=bool)
    ever_benign = np.zeros(len(search_y), dtype=bool)
    ones = np.ones(len(search_y))
    for s in GRID:
        for t in GRID:
            pred = np.argmax(system.proba(search_raw, s * ones, t * ones), axis=1)
            always_right &= (pred == search_y)
            ever_benign |= (pred == benign)
    clean_pred = np.argmax(system.proba(search_raw), axis=1)
    return {'sample_clean_acc': float(np.mean(clean_pred == search_y)),
            'search_acc': float(np.mean(always_right)),
            'evaded_as_benign': float(np.mean(ever_benign))}


results = {}
final_P = None
for name in systems:
    banner(f"Evaluating {name}")
    stage = SPECIALIST_STAGE if name == 'S4' else name
    system = System(stage, meta, with_specialist=(name == 'S4'))
    print("Clean test set...")
    P_clean = test_probabilities(system, attacked=False)
    print("Random ±5% attack...")
    P_rand = test_probabilities(system, attacked=True)
    print("Search attack (49 combinations per flow)...")
    srch = search_attack(system)
    m = basic_metrics(y_test, P_clean, k)
    m_rand = basic_metrics(y_test, P_rand, k)
    X_lat = model_input(search_raw[:1000], meta, system.fset)
    results[name] = {
        'desc': (f'{SPECIALIST_STAGE} + DoS/DDoS specialist' if name == 'S4'
                 else STAGES[name]['desc']),
        'clean': m, 'random_attack_acc': m_rand['acc'],
        'random_attack_f1_macro': m_rand['f1_macro'],
        'random_drop': m['acc'] - m_rand['acc'], **srch,
        'latency_ms': latency_ms(system.proba_from_X, X_lat),
    }
    print(f"Clean acc {m['acc']:.4f} | random attack {m_rand['acc']:.4f} | "
          f"search attack {srch['search_acc']:.4f} (sample clean {srch['sample_clean_acc']:.4f})")
    if name == final_name:
        final_P = P_clean

# ─────────────────────────────────────────────────────────────
# ABLATION TABLE
# ─────────────────────────────────────────────────────────────
banner("RESULTS — CUMULATIVE ABLATION (test set)")
print(f"{'Sys':<5} {'Clean':>7} {'M-F1':>7} {'Prec':>7} {'FPR':>7} {'AUC':>7} "
      f"{'Random':>7} {'Drop':>6} | {'Sample':>7} {'Search':>7} {'→Benign':>8}  Description")
print("-" * 118)
for name in [s for s in ['S0', 'S1', 'S2', 'S3', 'S4', 'S2N', 'S3N'] if s in results]:
    r, c = results[name], results[name]['clean']
    print(f"{name:<5} {c['acc']:>7.4f} {c['f1_macro']:>7.4f} {c['precision']:>7.4f} "
          f"{c['fpr']:>7.4f} {c['auc']:>7.4f} {r['random_attack_acc']:>7.4f} "
          f"{r['random_drop'] * 100:>5.2f}% | {r['sample_clean_acc']:>7.4f} "
          f"{r['search_acc']:>7.4f} {r['evaded_as_benign']:>8.4f}  {r['desc']}")
print("\nClean / Random = accuracy on all 8.7M test flows (clean / random ±5% change)")
print("Sample / Search = accuracy on the attack-flow sample (clean / worst of 49 changes)")
print("→Benign = share of sampled attack flows that some change made look Benign")
print(f"\nFor context: answering 'DDoS' for every flow scores "
      f"{np.mean(y_test == names.index('DDoS')) * 100:.2f}%")

# ─────────────────────────────────────────────────────────────
# CLAIM 2 / CLAIM 3 — same settings, with vs without adversarial training
# ─────────────────────────────────────────────────────────────
without, with_ = CLAIM_PAIR
if without in results and with_ in results:
    banner(f"CLAIM 2 / CLAIM 3 CHECK — {without} (no adversarial training) vs {with_}")
    a, b = results[without], results[with_]
    print(f"Random attack drop: {a['random_drop'] * 100:.2f}% -> {b['random_drop'] * 100:.2f}%")
    print(f"Search attack acc:  {a['search_acc']:.4f} -> {b['search_acc']:.4f}")
    print(f"Evaded as Benign:   {a['evaded_as_benign']:.4f} -> {b['evaded_as_benign']:.4f}")
    print(f"Claim 3 holds if {with_} drops less and resists the search attack "
          f"better than {without}.")

# ─────────────────────────────────────────────────────────────
# FINAL SYSTEM — per class + 4-class view
# ─────────────────────────────────────────────────────────────
banner(f"FINAL SYSTEM {final_name} — per-class results (clean test set)")
pred = np.argmax(final_P, axis=1)
print(classification_report(y_test, pred, target_names=names, digits=4))
cm = np.array(results[final_name]['clean']['confusion_matrix'])
print("Confusion matrix (rows = true, columns = predicted):")
print(f"{'':<16}" + "".join(f"{n[:12]:>14}" for n in names))
for i, n in enumerate(names):
    print(f"{n:<16}" + "".join(f"{v:>14,}" for v in cm[i]))

dos, ddos = names.index('DoS'), names.index('DDoS')
merge = lambda v: np.where(v == dos, ddos, v)
flood_acc = accuracy_score(merge(y_test), merge(pred))
results[final_name]['four_class_flooding_acc'] = float(flood_acc)
print(f"\nExtra view — DoS and DDoS counted as one 'Flooding' class: {flood_acc * 100:.2f}%")

save_json({'systems': results, 'search_grid': GRID.tolist(),
           'search_sample_size': int(len(search_rows))}, RESULTS_FILE)
print(f"\nSaved: {RESULTS_FILE}")
banner("ALL v3 STEPS COMPLETE")