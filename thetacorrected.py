import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from statsmodels.tsa.forecasting.theta import ThetaModel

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
MIN_HISTORY = 60
PERIOD = 1
N_BOOT = 5000
RNG_SEED = 42

THETA_CONFIGS = {
    "Theta(theta=2)":        dict(theta=2.0, method="auto", deseasonalize=False),
    "Theta(theta=3)":        dict(theta=3.0, method="auto", deseasonalize=False),
    "Theta(multiplicative)": dict(theta=2.0, method="multiplicative", deseasonalize=False),
}

VARIANTS = {"scaled": True, "raw": False}

SUMMARY_COLS = [
    "Method", "Variant", "Directional accuracy", "95% CI (block bootstrap)",
    "Directional accuracy (non-overlap)", "95% CI (non-overlap, exact)", "MAE",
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
    """Block bootstrap of the difference in directional accuracy (A - B).
    p-value is the two-sided bootstrap sign probability (1.0 if difference is exactly 0)."""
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


def nonoverlap_exact(hits, offset=0, horizon=HORIZON):
    """Exact binomial CI on the non-overlapping sub-sample starting at `offset`."""
    sub = hits[offset::horizon]
    k, n = int(sub.sum()), len(sub)
    ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
    return k / n, ci.low, ci.high, n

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
# 3. Price series / target
# ----------------------------------------------------
y_level = df[TARGET_COL].values
y_test_level = df_test[TARGET_COL].values

price_train = df[PRICE_COL].ffill().bfill().values.astype(float)
price_test_raw = df_test[PRICE_COL].copy()
price_all = pd.concat([pd.Series(price_train), price_test_raw], ignore_index=True).ffill()
price_test = price_all.iloc[len(price_train):].values.astype(float)

price_now = price_train
price_now_test = price_test

y_change = y_level - price_now
y_test_change = y_test_level - price_now_test

print(f"Train y range: {y_level.min():.3g} - {y_level.max():.3g}")
print(f"Test  y range: {y_test_level.min():.3g} - {y_test_level.max():.3g}")
if y_test_level.max() > y_level.max():
    print("NOTE: test prices exceed the training range (change target helps with this).")

# Constant-direction reference
up_share = float(np.mean(y_test_change > 0))
const_up_acc = max(up_share, 1 - up_share)
const_dir = "up" if up_share >= 0.5 else "down"
const_hits = (np.sign(y_test_change) == (1 if const_dir == "up" else -1)).astype(int)
print(f"Test days with price rise: {up_share:.3g} | constant-direction rule ({const_dir}) accuracy: {const_up_acc:.3g}")

# Scaling constants fitted on training prices only
PRICE_MEAN = float(price_train.mean())
PRICE_SD = float(price_train.std()) if price_train.std() > 0 else 1.0

def to_variant(series, standardize):
    series = np.asarray(series, dtype=float)
    return (series - PRICE_MEAN) / PRICE_SD if standardize else series

def from_variant(series, standardize):
    series = np.asarray(series, dtype=float)
    return series * PRICE_SD + PRICE_MEAN if standardize else series

# ----------------------------------------------------
# 4. Theta forecaster (rolling, expanding-window refit)
# ----------------------------------------------------
def theta_forecast_value(history, horizon, cfg):
    history = np.asarray(history, dtype=float)
    if len(history) < MIN_HISTORY:
        return history[-1]
    try:
        tm = ThetaModel(history, period=PERIOD,
                        deseasonalize=cfg.get("deseasonalize", False),
                        method=cfg.get("method", "auto"))
        res = tm.fit()
        fc = res.forecast(steps=horizon, theta=cfg.get("theta", 2.0))
        return float(np.asarray(fc)[-1])
    except Exception:
        return float(history[-1])


def rolling_theta_predict(full_price, idx_pred, cfg, standardize, horizon=HORIZON):
    full_v = to_variant(full_price, standardize)
    preds = np.empty(len(idx_pred))
    for j, t in enumerate(idx_pred):
        fc_v = theta_forecast_value(full_v[: t + 1], horizon, cfg)
        fc_price = from_variant(fc_v, standardize)
        preds[j] = fc_price - full_price[t]
    return preds

# ----------------------------------------------------
# 5. Time-series cross-validation (forward chaining with gap)
# ----------------------------------------------------
tscv = TimeSeriesSplit(n_splits=N_SPLITS, gap=GAP)
idx_all = np.arange(len(price_train))

print("\n===== Time-Series CV (gap = %d) =====" % GAP)
cv_rows = []
for variant, standardize in VARIANTS.items():
    for cfg_name, cfg in THETA_CONFIGS.items():
        name = f"{cfg_name} [{variant}]"
        r2_level, r2_change, r2_base = [], [], []
        for fold, (tr, va) in enumerate(tscv.split(idx_all), 1):
            pred_change = rolling_theta_predict(price_train, va, cfg, standardize)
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

pd.DataFrame(cv_rows).to_csv("cv_summary.csv", index=False)

# ----------------------------------------------------
# 6. Independent test evaluation
# ----------------------------------------------------
print("===== Independent Test Evaluation (test_rev.csv) =====")
full_price = np.concatenate([price_train, price_test])
test_idx = np.arange(len(price_train), len(full_price))

# Persistence baseline (zero price change)
pers_pred_level = price_now_test.copy()
pers_hits = (np.sign(np.zeros_like(y_test_change)) == np.sign(y_test_change)).astype(int)
# A zero-change forecast has no direction; its directional hits are set to 0 (no call made).
pers_r2 = r2_score(y_test_level, pers_pred_level)
pers_mae = mean_absolute_error(y_test_level, pers_pred_level)
pers_bias = np.mean(y_test_level - pers_pred_level)
pers_rmse = np.sqrt(mean_squared_error(y_test_level, pers_pred_level))
print(f"Persistence baseline: R2={pers_r2:.3g}, MAE={pers_mae:.3g}, RMSE={pers_rmse:.3g}, Bias={pers_bias:.3g}")

results = {"Persistence (zero change)": pers_pred_level}
hits_store = {"Persistence (zero change)": pers_hits,
              f"Constant-direction ({const_dir})": const_hits}
results[f"Constant-direction ({const_dir})"] = price_now_test + (
    np.abs(y_test_change).mean() if const_dir == "up" else -np.abs(y_test_change).mean())

test_rows = []
summary_rows = []
offset_rows = []

# Baseline rows
for bname, bhits, bpred in [
    ("Persistence (zero change)", pers_hits, pers_pred_level),
    (f"Constant-direction ({const_dir})", const_hits, results[f"Constant-direction ({const_dir})"]),
]:
    r2_l = r2_score(y_test_level, bpred)
    mae = mean_absolute_error(y_test_level, bpred)
    rmse = np.sqrt(mean_squared_error(y_test_level, bpred))
    bias = np.mean(y_test_level - bpred)
    dir_acc = bhits.mean()
    ci_lo, ci_hi = block_bootstrap_ci(bhits)
    dir_no, no_lo, no_hi, n_no = nonoverlap_exact(bhits, offset=0)
    per_off = [nonoverlap_exact(bhits, offset=o)[0] for o in range(HORIZON)]
    offset_rows.append({"model": bname,
                        **{f"offset_{o}": fmt3(per_off[o]) for o in range(HORIZON)},
                        "offset_mean": fmt3(np.mean(per_off)),
                        "offset_min": fmt3(np.min(per_off)),
                        "offset_max": fmt3(np.max(per_off))})
    w_lo, w_hi = wilson_ci(int(bhits.sum()), len(bhits))
    test_rows.append({"model": bname, "variant": "baseline", "R2 level": r2_l, "R2 change": np.nan,
                      "RMSE": rmse, "MAE": mae, "Bias": bias, "Directional acc": dir_acc,
                      "Wilson lo (diagnostic)": w_lo, "Wilson hi (diagnostic)": w_hi,
                      "n non-overlap (offset 0)": n_no})

# Theta models
for variant, standardize in VARIANTS.items():
    for cfg_name, cfg in THETA_CONFIGS.items():
        name = f"{cfg_name} [{variant}]"
        pred_change = rolling_theta_predict(full_price, test_idx, cfg, standardize)
        pred_level = price_now_test + pred_change
        results[name] = pred_level

        hits = (np.sign(pred_change) == np.sign(y_test_change)).astype(int)
        hits_store[name] = hits

        r2_l = r2_score(y_test_level, pred_level)
        r2_c = r2_score(y_test_change, pred_change)
        rmse = np.sqrt(mean_squared_error(y_test_level, pred_level))
        mae = mean_absolute_error(y_test_level, pred_level)
        bias = np.mean(y_test_level - pred_level)

        dir_acc = hits.mean()
        ci_lo, ci_hi = block_bootstrap_ci(hits)
        dir_no, no_lo, no_hi, n_no = nonoverlap_exact(hits, offset=0)
        per_off = [nonoverlap_exact(hits, offset=o)[0] for o in range(HORIZON)]
        offset_rows.append({"model": name,
                            **{f"offset_{o}": fmt3(per_off[o]) for o in range(HORIZON)},
                            "offset_mean": fmt3(np.mean(per_off)),
                            "offset_min": fmt3(np.min(per_off)),
                            "offset_max": fmt3(np.max(per_off))})
        w_lo, w_hi = wilson_ci(int(hits.sum()), len(hits))

        test_rows.append({"model": name, "variant": variant, "R2 level": r2_l, "R2 change": r2_c,
                          "RMSE": rmse, "MAE": mae, "Bias": bias, "Directional acc": dir_acc,
                          "Wilson lo (diagnostic)": w_lo, "Wilson hi (diagnostic)": w_hi,
                          "n non-overlap (offset 0)": n_no})
        summary_rows.append({
            "Method": cfg_name, "Variant": variant,
            "Directional accuracy": fmt3(dir_acc),
            "95% CI (block bootstrap)": f"[{fmt3(ci_lo)}, {fmt3(ci_hi)}]",
            "Directional accuracy (non-overlap)": fmt3(dir_no),
            "95% CI (non-overlap, exact)": f"[{fmt3(no_lo)}, {fmt3(no_hi)}]",
            "MAE": fmt3(mae),
        })

        print(f"\n{name}")
        print(f"  Options:             {cfg}")
        print(f"  Standardized input:  {standardize}")
        print(f"  R2 (level):          {r2_l:.3g}")
        print(f"  R2 (20d change):     {r2_c:.3g}")
        print(f"  RMSE / MAE (level):  {rmse:.3g} / {mae:.3g}")
        print(f"  Bias (mean resid):   {bias:.3g}")
        print(f"  Directional acc.:    {dir_acc:.3g}  95% CI [{ci_lo:.3g}, {ci_hi:.3g}]")
        print(f"  Non-overlap (offset 0): {dir_no:.3g}  95% CI [{no_lo:.3g}, {no_hi:.3g}]  n={n_no}")
        print(f"  Non-overlap across offsets: mean {fmt3(np.mean(per_off))}, "
              f"min {fmt3(np.min(per_off))}, max {fmt3(np.max(per_off))}")

pd.DataFrame(test_rows).to_csv("test_summary.csv", index=False)
pd.DataFrame(offset_rows).to_csv("nonoverlap_offsets.csv", index=False)

# Baseline summary file (persistence and constant-direction rule)
pd.DataFrame([r for r in test_rows if r["variant"] == "baseline"]).to_csv("baseline_summary.csv", index=False)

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

# ----------------------------------------------------
# 7. Summary tables
# ----------------------------------------------------
summary_all = pd.DataFrame(summary_rows)[SUMMARY_COLS]
summary_all.to_csv("summary_table.csv", index=False)

print("\n" + "=" * 130)
print("SUMMARY TABLE (independent test, 3 significant digits)")
print("=" * 130)
print(summary_all.to_string(index=False))

for tag in VARIANTS:
    summary_all[summary_all["Variant"] == tag].to_csv(f"summary_table_{tag}.csv", index=False)

# ----------------------------------------------------
# 8. Paired block-bootstrap comparisons
#    (a) within each variant vs. best Theta model
#    (b) each Theta model vs. the persistence and constant-direction baselines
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
# 9. Best Theta model per variant: fitted summary and empirical interval
# ----------------------------------------------------
best_intervals = {}
for tag, standardize in VARIANTS.items():
    best_row = min([r for r in test_rows if r["variant"] == tag], key=lambda r: r["MAE"])
    best_name = best_row["model"]
    best_cfg = THETA_CONFIGS[best_name.split(" [")[0]]
    print(f"\n===== Best model by test MAE [{tag}]: {best_name} =====")

    train_v = to_variant(price_train, standardize)
    tm = ThetaModel(train_v, period=PERIOD,
                    deseasonalize=best_cfg.get("deseasonalize", False),
                    method=best_cfg.get("method", "auto"))
    res = tm.fit()
    print(res.summary())

    tail_start = max(MIN_HISTORY, len(price_train) // 2)
    cal_idx = np.arange(tail_start, len(price_train))
    cal_pred = rolling_theta_predict(price_train, cal_idx, best_cfg, standardize)
    cal_resid = y_change[cal_idx] - cal_pred
    q_lo, q_hi = np.quantile(cal_resid, [0.025, 0.975])
    best_level = results[best_name]
    lo = best_level + q_lo
    hi = best_level + q_hi
    coverage = np.mean((y_test_level >= lo) & (y_test_level <= hi))
    print(f"Empirical 95% interval width: {np.mean(hi - lo):.3g}")
    print(f"Test points inside empirical 95% interval: {coverage:.3g}")
    best_intervals[tag] = (best_name, lo, hi)

# ----------------------------------------------------
# 10. Save predictions and plot
# ----------------------------------------------------
out = pd.DataFrame({"y_true": y_test_level, "price_now": price_now_test})
for name, p in results.items():
    out[f"pred_{name}"] = p
for tag, (best_name, lo, hi) in best_intervals.items():
    out[f"{best_name}_lo95"] = lo
    out[f"{best_name}_hi95"] = hi
out.to_csv("test_predictions.csv", index=False)
print("\nSaved test_predictions.csv")

fig, axes = plt.subplots(1, 2, figsize=(16, 5), sharey=True)
for ax, tag in zip(axes, VARIANTS):
    ax.plot(y_test_level, label="Actual (t+20)", color="black", linewidth=2)
    ax.plot(price_now_test, label="Persistence baseline", color="gray", linestyle="--")
    for name, p in results.items():
        if name.endswith(f"[{tag}]"):
            ax.plot(p, label=name, alpha=0.85)
    ax.set_title(f"2026 test: actual vs predicted, Theta [{tag}]")
    ax.set_xlabel("Test sample index")
    ax.legend()
plt.tight_layout()
plt.savefig("test_plot.png", dpi=300)
print("Saved test_plot.png")

print("\nAll results created and saved. Terminating program.")
sys.exit(0)