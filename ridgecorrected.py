"""
Ridge-family Regression (Ridge, RidgeCV, BayesianRidge, ARDRegression) for 20-day-ahead beef price
- Each model is run in two variants: [scaled] (StandardScaler) and [raw] (no scaling)
- Target: 20-day price change (y - current price), converted back to price level
- Price-level feature (PRICE_COL) removed from predictors to prevent extrapolation
- Predicted change clipped to the training change range (count of clipped days reported)
- Leakage control: last HORIZON training rows excluded; test features forward-filled from test data only
- Time-series validation (forward chaining with gap, no shuffling)
- Output table: Method | Variant | Directional accuracy | 95% CI (block bootstrap) |
  Directional accuracy (non-overlap) | 95% CI (non-overlap, exact) | MAE
- Non-overlap accuracy pooled over all HORIZON starting offsets
- 3 significant digits throughout
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.linear_model import Ridge, RidgeCV, BayesianRidge, ARDRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")

# ----------------------------------------------------
# 0. Settings
# ----------------------------------------------------
TRAIN_PATH = "set10_rev.csv"
TEST_PATH = "test_rev.csv"
TARGET_COL = "y"
PRICE_COL = "116A_3"          # current price: used as baseline, NOT as a predictor
DATE_COL = None
HORIZON = 20
GAP = 40
N_SPLITS = 5
RIDGE_ALPHA = 100.0
RIDGECV_ALPHAS = np.logspace(-4, 4, 41)
N_BOOT = 5000
RNG_SEED = 42

DROP_FEATURES = ["Year"]
VARIANTS = {"scaled": True, "raw": False}

# ----------------------------------------------------
# 1. Helpers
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


def block_bootstrap_ci(hits, block_len=HORIZON, n_boot=N_BOOT, seed=RNG_SEED, alpha=0.05):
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


def pooled_nonoverlap(hits, horizon=HORIZON):
    k_tot, n_tot = 0, 0
    for off in range(horizon):
        h = hits[off::horizon]
        k_tot += int(h.sum())
        n_tot += len(h)
    return k_tot, n_tot


def paired_block_bootstrap_diff(hits_a, hits_b, block_len=HORIZON, n_boot=N_BOOT, seed=RNG_SEED):
    d = np.asarray(hits_a, float) - np.asarray(hits_b, float)
    n = len(d)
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

non_numeric = X_full.select_dtypes(exclude=[np.number]).columns.tolist()
if non_numeric:
    print("Non-numeric columns dropped:", non_numeric)
    X_full = X_full.drop(columns=non_numeric)

drop_now = [c for c in DROP_FEATURES if c in X_full.columns]
X_full = X_full.drop(columns=drop_now)
print("Dropped features:", drop_now)

missing = [c for c in X_full.columns if c not in X_test_raw.columns]
if missing:
    raise ValueError(f"Columns missing in test file: {missing}")
X_test_raw = X_test_raw[X_full.columns]

# Price level is the baseline, not a predictor: remove it from the feature matrix
price_train_full = X_full[PRICE_COL].values
price_test_full = X_test_raw[PRICE_COL].values
X_full = X_full.drop(columns=[PRICE_COL])
X_test_raw = X_test_raw.drop(columns=[PRICE_COL])

# Leakage fix 1: drop last HORIZON training rows
X = X_full.iloc[:-HORIZON].ffill()
y_level = y_level_full[:-HORIZON]
price_now = price_train_full[:-HORIZON]

# Leakage fix 2: one bridge row from training so test lags are defined
bridge = X.iloc[[-1]]
X_test = pd.concat([bridge, X_test_raw], ignore_index=True).ffill().iloc[1:].reset_index(drop=True)

# Test price baseline (from the test file itself, forward-filled consistent with features)
price_now_test = pd.Series(
    np.concatenate([[price_train_full[-HORIZON - 1]], price_test_full])
).ffill().values[1:]

print("Features used (price level removed):", X.shape[1])

y_change = y_level - price_now
y_test_change = y_test_level - price_now_test

CHG_MIN, CHG_MAX = y_change.min(), y_change.max()

print(f"Train y range: {y_level.min():.3g} - {y_level.max():.3g}")
print(f"Test  y range: {y_test_level.min():.3g} - {y_test_level.max():.3g}")
print(f"Train change range: {CHG_MIN:.3g} to {CHG_MAX:.3g}")
print(f"Test days: {len(y_test_level)}")

# Check whether any test feature falls outside the training range (extrapolation diagnostic)
z_out = ((X_test < X.min()) | (X_test > X.max())).mean()
print(f"Share of test feature cells outside train min/max: {fmt3(z_out.mean())}")

# ----------------------------------------------------
# 4. Models
# ----------------------------------------------------
def make_pipe(estimator, scale):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)

FAMILIES = {
    "Ridge": lambda scale: make_pipe(Ridge(alpha=RIDGE_ALPHA), scale),
    "RidgeCV": lambda scale: make_pipe(RidgeCV(alphas=RIDGECV_ALPHAS), scale),
    "BayesianRidge": lambda scale: make_pipe(BayesianRidge(), scale),
    "ARDRegression": lambda scale: make_pipe(ARDRegression(), scale),
}

models = {}
for variant, scale in VARIANTS.items():
    for family, build in FAMILIES.items():
        models[f"{family} [{variant}]"] = build(scale)

# ----------------------------------------------------
# 5. Time-series CV (diagnostics)
# ----------------------------------------------------
tscv = TimeSeriesSplit(n_splits=N_SPLITS, gap=GAP)

print("\n===== Time-Series CV (gap = %d) =====" % GAP)
cv_rows = []
for name, model in models.items():
    r2_level, r2_change, r2_base = [], [], []
    for fold, (tr, va) in enumerate(tscv.split(X), 1):
        model.fit(X.iloc[tr], y_change[tr])
        pred_change = np.clip(model.predict(X.iloc[va]), CHG_MIN, CHG_MAX)
        pred_level = price_now[va] + pred_change
        r2_l = r2_score(y_level[va], pred_level)
        r2_c = r2_score(y_change[va], pred_change)
        r2_b = r2_score(y_level[va], price_now[va])
        r2_level.append(r2_l); r2_change.append(r2_c); r2_base.append(r2_b)
        print(f"{name} Fold {fold}: R2(level)={r2_l:.3g} | R2(change)={r2_c:.3g} | "
              f"Baseline R2(level)={r2_b:.3g}")
    print(f"{name} MEAN: R2(level)={np.mean(r2_level):.3g}, R2(change)={np.mean(r2_change):.3g}, "
          f"Baseline={np.mean(r2_base):.3g}\n")
    cv_rows.append({
        "model": name,
        "CV R2 level": np.mean(r2_level),
        "CV R2 change": np.mean(r2_change),
        "CV R2 change std": np.std(r2_change),
        "Baseline R2 level": np.mean(r2_base),
    })

pd.DataFrame(cv_rows).to_csv("cv_summary_ridge.csv", index=False)

# ----------------------------------------------------
# 6. Final fit and independent test evaluation
# ----------------------------------------------------
print("===== Independent Test Evaluation (test_rev.csv) =====")
baseline_r2 = r2_score(y_test_level, price_now_test)
baseline_mae = mean_absolute_error(y_test_level, price_now_test)
print(f"Persistence baseline: R2={baseline_r2:.3g}, MAE={baseline_mae:.3g}")

results, raw_preds, hits_store = {}, {}, {}
test_rows, rows, diag_rows = [], [], []

for name, model in models.items():
    model.fit(X, y_change)
    raw_pred = model.predict(X_test)
    n_clip = int(np.sum((raw_pred < CHG_MIN) | (raw_pred > CHG_MAX)))
    pred_change = np.clip(raw_pred, CHG_MIN, CHG_MAX)
    pred_level = price_now_test + pred_change
    results[name] = pred_level
    raw_preds[name] = raw_pred

    hits = (np.sign(pred_change) == np.sign(y_test_change)).astype(int)
    hits_store[name] = hits

    r2_l = r2_score(y_test_level, pred_level)
    r2_c = r2_score(y_test_change, pred_change)
    rmse = np.sqrt(mean_squared_error(y_test_level, pred_level))
    mae = mean_absolute_error(y_test_level, pred_level)
    bias = np.mean(y_test_level - pred_level)

    dir_acc = hits.mean()
    ci_lo, ci_hi = block_bootstrap_ci(hits)

    k_no, n_no = pooled_nonoverlap(hits)
    dir_no = k_no / n_no
    ci_no = binomtest(k_no, n_no).proportion_ci(confidence_level=0.95, method="exact")

    method = name.split(" [")[0]
    variant = name.split("[")[1].rstrip("]")

    test_rows.append({"model": name, "R2 level": r2_l, "R2 change": r2_c,
                      "RMSE": rmse, "MAE": mae, "Bias": bias, "Directional acc": dir_acc})

    rows.append({
        "Method": method,
        "Variant": variant,
        "Directional accuracy": fmt3(dir_acc),
        "95% CI (block bootstrap)": f"[{fmt3(ci_lo)}, {fmt3(ci_hi)}]",
        "Directional accuracy (non-overlap)": fmt3(dir_no),
        "95% CI (non-overlap, exact)": f"[{fmt3(ci_no.low)}, {fmt3(ci_no.high)}]",
        "MAE": fmt3(mae),
    })

    est = model.named_steps["model"]
    diag_rows.append({
        "Method": method, "Variant": variant,
        "Clipped test days": n_clip,
        "R2 level": fmt3(r2_l), "R2 change": fmt3(r2_c),
        "RMSE": fmt3(rmse), "Bias": fmt3(bias),
        "Selected alpha": fmt3(est.alpha_) if hasattr(est, "alpha_") else "",
    })

    print(f"\n{name}")
    if method == "Ridge":
        print(f"  Fixed alpha:         {RIDGE_ALPHA:g}")
    if method == "RidgeCV":
        print(f"  Selected alpha:      {est.alpha_:.3g}")
    print(f"  R2 (level):          {r2_l:.3g}")
    print(f"  R2 (20d change):     {r2_c:.3g}")
    print(f"  RMSE / MAE (level):  {rmse:.3g} / {mae:.3g}")
    print(f"  Bias (mean resid):   {bias:.3g}")
    print(f"  Clipped test days:   {n_clip}")
    print(f"  Directional acc.:    {dir_acc:.3g}  95% CI [{ci_lo:.3g}, {ci_hi:.3g}]")
    print(f"  Non-overlap acc.:    {dir_no:.3g}  95% CI [{ci_no.low:.3g}, {ci_no.high:.3g}]  (n={n_no})")

pd.DataFrame(test_rows).to_csv("test_summary_ridge.csv", index=False)
pd.DataFrame(diag_rows).to_csv("diagnostics_ridge.csv", index=False)

summary = pd.DataFrame(rows)
summary.to_csv("results_ridge_all.csv", index=False)
print("\nSaved results_ridge_all.csv (scaled + raw, 8 rows)")

for tag in VARIANTS:
    tab = summary[summary["Variant"] == tag]
    tab.to_csv(f"results_ridge_{tag}.csv", index=False)
    print("\n" + "=" * 110)
    print(f"RESULTS [{tag.upper()}] (independent test)")
    print("=" * 110)
    print(tab.to_string(index=False))

# ----------------------------------------------------
# 7. RidgeCV diagnostics
# ----------------------------------------------------
print("\n" + "=" * 90)
print("RIDGECV DIAGNOSTICS")
print("=" * 90)
for tag in VARIANTS:
    name = f"RidgeCV [{tag}]"
    rcv = models[name].named_steps["model"]
    alpha = rcv.alpha_
    print(f"\n{name}")
    print(f"  Selected alpha: {fmt3(alpha)}  (grid {fmt3(RIDGECV_ALPHAS.min())} to {fmt3(RIDGECV_ALPHAS.max())})")
    if alpha >= RIDGECV_ALPHAS.max() * 0.999:
        print("  WARNING: selected alpha at UPPER grid edge")
    if alpha <= RIDGECV_ALPHAS.min() * 1.001:
        print("  WARNING: selected alpha at LOWER grid edge")

    coefs = rcv.coef_
    order = np.argsort(np.abs(coefs))[::-1][:5]
    print("  Top 5 coefficients by |value|:")
    for i in order:
        print(f"    {X.columns[i]}: {fmt3(coefs[i])}")
    print(f"  Intercept: {fmt3(rcv.intercept_)}")

    rp = raw_preds[name]
    print(f"  Predicted change (unclipped): mean {fmt3(rp.mean())}, std {fmt3(rp.std())}, "
          f"max |.| {fmt3(np.max(np.abs(rp)))}")
    print(f"  Actual change:               mean {fmt3(y_test_change.mean())}, "
          f"std {fmt3(y_test_change.std())}, max |.| {fmt3(np.max(np.abs(y_test_change)))}")

    err = np.abs(y_test_level - results[name])
    top = np.argsort(err)[::-1][:5]
    print("  Five largest absolute errors (test index: |error|, predicted level, actual level):")
    for t in top:
        print(f"    {t}: {fmt3(err[t])}, pred {fmt3(results[name][t])}, actual {fmt3(y_test_level[t])}")

# ----------------------------------------------------
# 8. Paired block-bootstrap comparison vs. best model within each variant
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
            "Variant": tag,
            "Best model": best_name.split(" [")[0],
            "Compared model": name.split(" [")[0],
            "Difference (best - model)": fmt3(diff),
            "95% CI low": fmt3(lo),
            "95% CI high": fmt3(hi),
            "p-value": fmt3(p),
        })

comp = pd.DataFrame(comp_rows)
comp.to_csv("model_comparison_ridge.csv", index=False)
print("\n" + "=" * 90)
print("PAIRED COMPARISON vs. best model (within each variant)")
print("=" * 90)
print(comp.to_string(index=False))

# ----------------------------------------------------
# 9. Save predictions and plot
# ----------------------------------------------------
out = pd.DataFrame({"y_true": y_test_level, "price_now": price_now_test})
for name, p in results.items():
    out[f"pred_{name}"] = p
out.to_csv("test_predictions_ridge.csv", index=False)
print("\nSaved test_predictions_ridge.csv")

fig, axes = plt.subplots(1, 2, figsize=(16, 5), sharey=True)
for ax, tag in zip(axes, VARIANTS):
    ax.plot(y_test_level, label="Actual (t+20)", color="black", linewidth=2)
    ax.plot(price_now_test, label="Persistence baseline", color="gray", linestyle="--")
    for name, p in results.items():
        if name.endswith(f"[{tag}]"):
            ax.plot(p, label=name, alpha=0.85)
    ax.set_title(f"2026 test: actual vs predicted, Ridge family [{tag}]")
    ax.set_xlabel("Test sample index")
    ax.legend()
plt.tight_layout()
plt.savefig("test_plot_ridge.png", dpi=120)
print("Saved test_plot_ridge.png")