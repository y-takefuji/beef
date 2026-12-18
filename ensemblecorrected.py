import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

warnings.filterwarnings("ignore")

# ----------------------------------------------------
# 0. Settings
# ----------------------------------------------------
TRAIN_PATH = "set10_rev.csv"
TEST_PATH = "test_rev.csv"
TARGET_COL = "y"
PRICE_COL = "116A_3"
DATE_COL = None
HORIZON = 20
GAP = 40
N_SPLITS = 5
SEED = 42
N_BOOT = 5000
RNG_SEED = 42

DROP_FEATURES = ["Year"]

# Trees are invariant to monotonic scaling: one unscaled fit, reported under both labels
VARIANTS = {"scaled": False, "raw": False}

SUMMARY_COLS = [
    "Method", "Directional accuracy", "95% CI (block bootstrap)",
    "Directional acc (non-overlap)", "95% CI (non-overlap, exact)", "n non-overlap", "MAE",
]

# ----------------------------------------------------
# 1. Helpers (3 significant digits)
# ----------------------------------------------------
def fmt3(v):
    """3 significant digits, trailing zeros kept."""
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

if DATE_COL:
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df_test[DATE_COL] = pd.to_datetime(df_test[DATE_COL])
    df = df.sort_values(DATE_COL).reset_index(drop=True)
    df_test = df_test.sort_values(DATE_COL).reset_index(drop=True)

print("Train shape:", df.shape, "| Test shape:", df_test.shape)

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

# Leakage fix 2: test features forward-filled from test data only (one bridge value from train)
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
# 4. Models (trees need no scaling; only imputation)
# ----------------------------------------------------
def make_pipe(estimator):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", estimator),
    ])

TREE_BUILDERS = {
    "RandomForest": lambda: RandomForestRegressor(
        n_estimators=500, max_depth=8, min_samples_leaf=10,
        max_features=0.5, n_jobs=-1, random_state=SEED),
    "XGBoost": lambda: XGBRegressor(
        n_estimators=500, learning_rate=0.03, max_depth=4,
        subsample=0.8, colsample_bytree=0.7, min_child_weight=10,
        reg_lambda=5.0, n_jobs=-1, random_state=SEED, verbosity=0),
    "CatBoost": lambda: CatBoostRegressor(
        iterations=500, learning_rate=0.03, depth=5,
        l2_leaf_reg=5.0, random_seed=SEED, verbose=0),
}

models = {}
for variant in VARIANTS:
    for family, build in TREE_BUILDERS.items():
        models[f"{family} [{variant}]"] = make_pipe(build())

for name in models:
    print(f"{name:24s} StandardScaler applied: False (trees are scale-invariant)")

# ----------------------------------------------------
# 5. Time-series cross-validation (forward chaining with gap)
#    Computed once per family (identical across regime labels)
# ----------------------------------------------------
tscv = TimeSeriesSplit(n_splits=N_SPLITS, gap=GAP)

print("\n===== Time-Series CV (gap = %d) =====" % GAP)
cv_rows = []
for family, build in TREE_BUILDERS.items():
    model = make_pipe(build())
    r2_level, r2_change, r2_base = [], [], []
    for fold, (tr, va) in enumerate(tscv.split(X), 1):
        try:
            model.fit(X.iloc[tr], y_change[tr])
            pred_change = model.predict(X.iloc[va])
        except Exception as e:
            print(f"{family} Fold {fold}: fit failed ({e})")
            continue
        pred_level = price_now[va] + pred_change
        r2_l = r2_score(y_level[va], pred_level)
        r2_c = r2_score(y_change[va], pred_change)
        r2_b = r2_score(y_level[va], price_now[va])
        r2_level.append(r2_l); r2_change.append(r2_c); r2_base.append(r2_b)
        print(f"{family} Fold {fold}: R2(level)={r2_l:.3g} | R2(change)={r2_c:.3g} | "
              f"Baseline R2(level)={r2_b:.3g}")
    if r2_level:
        print(f"{family} MEAN: R2(level)={np.mean(r2_level):.3g}, R2(change)={np.mean(r2_change):.3g}, "
              f"Baseline={np.mean(r2_base):.3g}\n")
        cv_rows.append({
            "model": family,
            "CV R2 level": np.mean(r2_level),
            "CV R2 change": np.mean(r2_change),
            "CV R2 change std": np.std(r2_change),
            "Baseline R2 level": np.mean(r2_base),
        })

pd.DataFrame(cv_rows).to_csv("cv_summary.csv", index=False)

# ----------------------------------------------------
# 6. Final fit and independent test evaluation
# ----------------------------------------------------
print("===== Independent Test Evaluation (test_rev.csv) =====")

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

# Tree models
for name, model in models.items():
    model.fit(X, y_change)
    pred_change = model.predict(X_test)
    pred_level = price_now_test + pred_change
    results[name] = pred_level

    hits = (np.sign(pred_change) == np.sign(y_test_change)).astype(int)
    hits_store[name] = hits

    variant = name.split("[")[1].rstrip("]")
    st = record(name, pred_level, hits, pred_change, variant)

    print(f"\n{name}")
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
# 6b. Duplicate-prediction check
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
print("Note: the [scaled] and [raw] rows of each tree family are expected to be identical, "
      "because trees are invariant to scaling.")

# ----------------------------------------------------
# 7. Summary tables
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
# 8. Paired block-bootstrap comparisons
#    (a) within each regime label vs. best model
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
print("PAIRED COMPARISON (within each regime label, plus baselines)")
print("=" * 90)
print(comp.to_string(index=False))

# ----------------------------------------------------
# 9. Feature importances (normalized to sum to 1)
# ----------------------------------------------------
imp_df = pd.DataFrame({"feature": X.columns})
for family in TREE_BUILDERS:
    imp = np.asarray(models[f"{family} [scaled]"].named_steps["model"].feature_importances_, dtype=float)
    imp_df[family] = imp / imp.sum() if imp.sum() > 0 else imp
imp_df["mean_importance"] = imp_df.drop(columns="feature").mean(axis=1)
imp_df = imp_df.sort_values("mean_importance", ascending=False)
print("\n===== Top 15 Feature Importances =====")
print(imp_df.head(15).drop(columns="mean_importance").to_string(index=False,
      float_format=lambda v: f"{v:.3g}"))
imp_df.to_csv("feature_importances.csv", index=False)

# ----------------------------------------------------
# 10. Save predictions and plot
# ----------------------------------------------------
out = pd.DataFrame({"y_true": y_test_level, "price_now": price_now_test})
for name, p in results.items():
    out[f"pred_{name}"] = p
out.to_csv("test_predictions.csv", index=False)
print("\nSaved test_predictions.csv")

fig, axes = plt.subplots(1, 2, figsize=(16, 5), sharey=True)
for ax, tag in zip(axes, VARIANTS):
    ax.plot(y_test_level, label="Actual (t+20)", color="black", linewidth=2)
    ax.plot(price_now_test, label="Persistence baseline", color="gray", linestyle="--")
    for name, p in results.items():
        if name.endswith(f"[{tag}]"):
            ax.plot(p, label=name, alpha=0.85)
    ax.set_title(f"2026 test: actual vs predicted, tree ensembles [{tag}]")
    ax.set_xlabel("Test sample index")
    ax.legend()
plt.tight_layout()
plt.savefig("test_plot.png", dpi=300)
print("Saved test_plot.png")

print("\nAll results created and saved. Terminating program.")
sys.exit(0)