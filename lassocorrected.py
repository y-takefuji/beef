import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LassoCV, LassoLarsIC, ElasticNetCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy.stats import binomtest

warnings.filterwarnings("ignore")

# ----------------------------------------------------
# 0. Settings
# ----------------------------------------------------
TRAIN_PATH = "set10_rev.csv"
TEST_PATH = "test_rev.csv"
TARGET_COL = "y"
PRICE_COL = "116A_3"       # current price
HORIZON = 20               # forecast horizon in trading days
GAP = 40                   # CV gap (>= horizon; longer because of 12M/52w features)
N_SPLITS = 5
LASSO_ALPHA = 1.0          # fixed penalty for plain Lasso
N_BOOT = 5000
RNG_SEED = 42
DROP_FEATURES = ["Year"]   # non-extrapolating / date-label features

VARIANTS = {"scaled": True, "raw": False}   # tag -> apply StandardScaler?

SUMMARY_COLS = [
    "Method", "Directional accuracy", "95% CI (block bootstrap)",
    "Directional acc (non-overlap)", "95% CI (non-overlap, exact)", "n non-overlap", "MAE",
]

inner_cv = TimeSeriesSplit(n_splits=3, gap=GAP)

# ----------------------------------------------------
# 1. Helpers (3 significant digits)
# ----------------------------------------------------
def fmt3(v):
    """3 significant digits, trailing zeros kept (e.g. 0.680, 40.5, 647000)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "nan"
    v = float(v)
    if v == 0:
        return "0.00"
    magnitude = int(np.floor(np.log10(abs(v))))
    if abs(v) >= 1000:
        return f"{round(v, 2 - magnitude):.0f}"
    decimals = max(2 - magnitude, 0)
    return f"{round(v, decimals):.{decimals}f}"


def wilson_ci(k, n, z=1.96):
    """95% Wilson score interval (diagnostics only)."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def block_bootstrap_ci(hits, block_len=HORIZON, n_boot=N_BOOT, seed=RNG_SEED, alpha=0.05):
    """Moving-block bootstrap 95% CI for a proportion of 0/1 outcomes."""
    hits = np.asarray(hits, dtype=float)
    n = len(hits)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_len))
    starts_max = n - block_len
    props = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, starts_max + 1, size=n_blocks)
        sample = np.concatenate([hits[s:s + block_len] for s in starts])[:n]
        props[b] = sample.mean()
    return float(np.quantile(props, alpha / 2)), float(np.quantile(props, 1 - alpha / 2))


def paired_block_bootstrap_diff(hits_a, hits_b, block_len=HORIZON, n_boot=N_BOOT, seed=RNG_SEED):
    """Block bootstrap of the difference in directional accuracy (A - B)."""
    d = np.asarray(hits_a, float) - np.asarray(hits_b, float)
    n = len(d)
    if np.all(d == 0):
        return 0.0, 0.0, 0.0, 1.0
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_len))
    starts_max = n - block_len
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, starts_max + 1, size=n_blocks)
        s = np.concatenate([d[k:k + block_len] for k in starts])[:n]
        diffs[i] = s.mean()
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return float(d.mean()), float(lo), float(hi), float(p)

# ----------------------------------------------------
# 2. Load data
# ----------------------------------------------------
df = pd.read_csv(TRAIN_PATH)
df_test = pd.read_csv(TEST_PATH)

# ----------------------------------------------------
# 3. Features / target with leakage control
# ----------------------------------------------------
y_level_full = df[TARGET_COL].values
y_test_level = df_test[TARGET_COL].values

X_full = df.drop(columns=[TARGET_COL])
X_test_raw = df_test.drop(columns=[TARGET_COL])

X_full = X_full.drop(columns=X_full.select_dtypes(exclude=[np.number]).columns)
X_full = X_full.drop(columns=[c for c in DROP_FEATURES if c in X_full.columns])

missing = [c for c in X_full.columns if c not in X_test_raw.columns]
if missing:
    raise ValueError(f"Columns missing in test file: {missing}")
X_test_raw = X_test_raw[X_full.columns]

# Leakage fix 1: drop last HORIZON training rows (their targets fall inside the test period)
X = X_full.iloc[:-HORIZON].ffill()
y_level = y_level_full[:-HORIZON]

# Leakage fix 2: test features forward-filled from test data only (one bridge value)
bridge = X.iloc[[-1]]
X_test = pd.concat([bridge, X_test_raw], ignore_index=True).ffill().iloc[1:].reset_index(drop=True)

price_now = X[PRICE_COL].values
price_now_test = X_test[PRICE_COL].values
y_change = y_level - price_now
y_test_change = y_test_level - price_now_test

print(f"Train y range: {y_level.min():.3g} - {y_level.max():.3g}")
print(f"Test  y range: {y_test_level.min():.3g} - {y_test_level.max():.3g}")

# Baselines on the test period
up_share = float(np.mean(y_test_change > 0))
const_dir = "up" if up_share >= 0.5 else "down"
const_sign = 1 if const_dir == "up" else -1
const_hits = (np.sign(y_test_change) == const_sign).astype(int)
const_pred_change = np.full_like(y_test_change, np.abs(y_test_change).mean() * const_sign)
const_pred_level = price_now_test + const_pred_change
pers_pred_level = price_now_test.copy()
pers_hits = np.zeros(len(y_test_change), dtype=int)   # zero change has no direction
print(f"Test days with price rise: {fmt3(up_share)} | constant-direction ({const_dir}) accuracy: "
      f"{fmt3(const_hits.mean())}")

# ----------------------------------------------------
# 4. Models: every family in every variant
# ----------------------------------------------------
def make_pipe(estimator, scale):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))   # scaled variant only
    steps.append(("model", estimator))
    return Pipeline(steps)

FAMILIES = {
    "Lasso": lambda: Lasso(alpha=LASSO_ALPHA, max_iter=20000),
    "LassoCV": lambda: LassoCV(n_alphas=50, cv=inner_cv, max_iter=20000),
    "LassoLarsIC(BIC)": lambda: LassoLarsIC(criterion="bic"),
    "ElasticNetCV": lambda: ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], n_alphas=50,
                                         cv=inner_cv, max_iter=20000),
}

models = {}
for variant, scale in VARIANTS.items():
    for family, build in FAMILIES.items():
        models[f"{family} [{variant}]"] = make_pipe(build(), scale)

for name, m in models.items():
    print(f"{name:32s} StandardScaler applied: {'scaler' in m.named_steps}")

# ----------------------------------------------------
# 5. Final fit and test evaluation
# ----------------------------------------------------
print("\n===== Independent Test Evaluation (test_rev.csv) =====")

results, hits_store = {}, {}
test_rows, rows, offset_rows = [], [], []

def record(name, pred_level, hits, pred_change, variant):
    r2_l = r2_score(y_test_level, pred_level)
    r2_c = r2_score(y_test_change, pred_change)
    rmse = np.sqrt(mean_squared_error(y_test_level, pred_level))
    mae = mean_absolute_error(y_test_level, pred_level)
    bias = np.mean(y_test_level - pred_level)
    dir_acc = hits.mean()
    ci_lo, ci_hi = block_bootstrap_ci(hits)
    hits_no = hits[::HORIZON]
    k_no, n_no = int(hits_no.sum()), len(hits_no)
    dir_no = k_no / n_no
    ci_no = binomtest(k_no, n_no).proportion_ci(confidence_level=0.95, method="exact")
    per_off = [hits[o::HORIZON].mean() for o in range(HORIZON)]
    offset_rows.append({"model": name,
                        **{f"offset_{o}": fmt3(per_off[o]) for o in range(HORIZON)},
                        "offset_mean": fmt3(np.mean(per_off)),
                        "offset_min": fmt3(np.min(per_off)),
                        "offset_max": fmt3(np.max(per_off))})
    w_lo, w_hi = wilson_ci(int(hits.sum()), len(hits))
    test_rows.append({
        "model": name, "variant": variant, "R2 level": r2_l, "R2 change": r2_c,
        "RMSE": rmse, "MAE": mae, "Bias": bias, "Directional acc": dir_acc,
        "Wilson lo (diagnostic)": w_lo, "Wilson hi (diagnostic)": w_hi,
        "n non-overlap": n_no,
    })
    rows.append({
        "Method": name.split(" [")[0],
        "Variant": variant,
        "Directional accuracy": fmt3(dir_acc),
        "95% CI (block bootstrap)": f"[{fmt3(ci_lo)}, {fmt3(ci_hi)}]",
        "Directional acc (non-overlap)": fmt3(dir_no),
        "95% CI (non-overlap, exact)": f"[{fmt3(ci_no.low)}, {fmt3(ci_no.high)}]",
        "n non-overlap": n_no,
        "MAE": fmt3(mae),
    })
    return dict(r2_l=r2_l, r2_c=r2_c, rmse=rmse, mae=mae, bias=bias, dir_acc=dir_acc,
                ci=(ci_lo, ci_hi), dir_no=dir_no, ci_no=ci_no, n_no=n_no)

# Baselines (recorded once, variant "baseline")
pers_st = record("Persistence (zero change)", pers_pred_level, pers_hits,
                 np.zeros_like(y_test_change), "baseline")
const_st = record(f"Constant-direction ({const_dir})", const_pred_level, const_hits,
                  const_pred_change, "baseline")
results["Persistence (zero change)"] = pers_pred_level
results[f"Constant-direction ({const_dir})"] = const_pred_level
hits_store["Persistence (zero change)"] = pers_hits
hits_store[f"Constant-direction ({const_dir})"] = const_hits
print(f"Persistence baseline: R2={pers_st['r2_l']:.3g}, MAE={pers_st['mae']:.3g}, "
      f"Bias={pers_st['bias']:.3g}")

# Lasso-family models
for name, model in models.items():
    try:
        model.fit(X, y_change)
    except Exception as e:
        print(f"{name}: fit failed ({e})")
        continue
    pred_change = model.predict(X_test)
    pred_level = price_now_test + pred_change
    results[name] = pred_level

    hits = (np.sign(pred_change) == np.sign(y_test_change)).astype(int)
    hits_store[name] = hits

    variant = name.split("[")[1].rstrip("]")
    st = record(name, pred_level, hits, pred_change, variant)

    est = model.named_steps["model"]
    print(f"\n{name}")
    if hasattr(est, "alpha_"):
        print(f"  Selected alpha:      {fmt3(est.alpha_)}")
    if hasattr(est, "l1_ratio_"):
        print(f"  Selected l1_ratio:   {fmt3(est.l1_ratio_)}")
    print(f"  Non-zero coefficients: {int(np.sum(est.coef_ != 0))} / {len(est.coef_)}")
    print(f"  R2 (level):          {st['r2_l']:.3g}")
    print(f"  R2 (20d change):     {st['r2_c']:.3g}")
    print(f"  RMSE / MAE (level):  {st['rmse']:.3g} / {st['mae']:.3g}")
    print(f"  Bias (mean resid):   {st['bias']:.3g}")
    print(f"  Directional acc.:    {st['dir_acc']:.3g}  95% CI [{st['ci'][0]:.3g}, {st['ci'][1]:.3g}]")
    print(f"  Non-overlap (offset 0): {st['dir_no']:.3g}  95% CI [{st['ci_no'].low:.3g}, "
          f"{st['ci_no'].high:.3g}]  n={st['n_no']}")

pd.DataFrame(test_rows).to_csv("test_summary.csv", index=False)
pd.DataFrame(offset_rows).to_csv("nonoverlap_offsets.csv", index=False)

# ----------------------------------------------------
# 5b. Duplicate-prediction check
# ----------------------------------------------------
print("\n===== Duplicate hit-vector check =====")
names_all = list(hits_store)
dup_found = False
for i in range(len(names_all)):
    for j in range(i + 1, len(names_all)):
        a, b = names_all[i], names_all[j]
        if np.array_equal(hits_store[a], hits_store[b]):
            dup_found = True
            print(f"IDENTICAL hits: {a} == {b}")
        elif np.array_equal(results[a], results[b]):
            dup_found = True
            print(f"IDENTICAL predictions: {a} == {b}")
if not dup_found:
    print("No identical hit vectors or predictions across models.")

# ----------------------------------------------------
# 6. Summary tables
# ----------------------------------------------------
summary = pd.DataFrame(rows)
summary.to_csv("results_all.csv", index=False)
print("\nSaved results_all.csv")

for tag in VARIANTS:
    tab = summary[summary["Variant"] == tag][SUMMARY_COLS]
    tab.to_csv(f"results_{tag}.csv", index=False)
    print("\n" + "=" * 110)
    print(f"RESULTS [{tag.upper()}] (independent test, 3 significant digits)")
    print("=" * 110)
    print(tab.to_string(index=False))

# ----------------------------------------------------
# 7. Paired block-bootstrap comparisons
#    (a) within each variant vs. best model
#    (b) best model vs. persistence and constant-direction baselines
# ----------------------------------------------------
comp_rows = []
for tag in VARIANTS:
    names = [n for n in hits_store if n.endswith(f"[{tag}]")]
    best_name = max(names, key=lambda k: hits_store[k].mean())
    for name in names:
        if name == best_name:
            continue
        diff, lo, hi, p = paired_block_bootstrap_diff(hits_store[best_name], hits_store[name])
        comp_rows.append({
            "Variant": tag, "Best model": best_name.split(" [")[0],
            "Compared model": name.split(" [")[0],
            "Difference (best - model)": fmt3(diff), "95% CI low": fmt3(lo),
            "95% CI high": fmt3(hi), "p-value": fmt3(p),
        })
    for bname in ["Persistence (zero change)", f"Constant-direction ({const_dir})"]:
        diff, lo, hi, p = paired_block_bootstrap_diff(hits_store[best_name], hits_store[bname])
        comp_rows.append({
            "Variant": tag, "Best model": best_name.split(" [")[0],
            "Compared model": bname,
            "Difference (best - model)": fmt3(diff), "95% CI low": fmt3(lo),
            "95% CI high": fmt3(hi), "p-value": fmt3(p),
        })

comp = pd.DataFrame(comp_rows)
comp.to_csv("model_comparison.csv", index=False)
print("\n" + "=" * 90)
print("PAIRED COMPARISON (within each variant, plus baselines)")
print("=" * 90)
print(comp.to_string(index=False))

# ----------------------------------------------------
# 8. Save predictions
# ----------------------------------------------------
out = pd.DataFrame({"y_true": y_test_level, "price_now": price_now_test})
for name, p in results.items():
    out[f"pred_{name}"] = p
out.to_csv("test_predictions.csv", index=False)
print("\nSaved test_predictions.csv")

print("\nAll results created and saved. Terminating program.")
sys.exit(0)