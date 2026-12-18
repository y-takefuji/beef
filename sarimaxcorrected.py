import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.model_selection import TimeSeriesSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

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
TOP_K_EXOG = 15
MAXITER = 200
N_BOOT = 5000
RNG_SEED = 42

SARIMAX_CONFIGS = {
    "SARIMAX_exog(0,0,0)": ((0, 0, 0), (0, 0, 0, 0)),
    "SARIMAX(1,0,0)":      ((1, 0, 0), (0, 0, 0, 0)),
    "SARIMAX(1,0,1)":      ((1, 0, 1), (0, 0, 0, 0)),
}

VARIANTS = {"scaled": True, "raw": False}   # tag -> standardize exog?
DROP_FEATURES = ["Year"]

SUMMARY_COLS = [
    "Method",
    "Directional accuracy",
    "95% CI (block bootstrap)",
    "Directional acc (non-overlap)",
    "95% CI (non-overlap, exact)",
    "n non-overlap",
    "MAE",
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
# 4. SARIMAX wrapper (imputer + optional scaler + top-K selection + SARIMAX)
# ----------------------------------------------------
class SarimaxModel:
    def __init__(self, order, seasonal_order, standardize, top_k=TOP_K_EXOG, maxiter=MAXITER):
        self.order = order
        self.seasonal_order = seasonal_order
        self.standardize = standardize
        self.top_k = top_k
        self.maxiter = maxiter

    def _prep(self, X_df):
        Z = self.imputer.transform(X_df[self.cols_all])
        if self.standardize:
            Z = self.scaler.transform(Z)
        return pd.DataFrame(Z, columns=self.cols_all)[self.cols_sel].values

    def fit(self, X_df, y_chg):
        self.cols_all = list(X_df.columns)
        self.imputer = SimpleImputer(strategy="median").fit(X_df)
        Z_imp = self.imputer.transform(X_df)
        self.scaler = StandardScaler().fit(Z_imp)
        Z = pd.DataFrame(self.scaler.transform(Z_imp) if self.standardize else Z_imp,
                         columns=self.cols_all)
        # Top-K by absolute correlation with target (train only); correlation is
        # scale-invariant, so the selected set is identical for both variants
        corr = Z.apply(lambda c: abs(np.corrcoef(c, y_chg)[0, 1]) if c.std() > 0 else 0.0)
        corr = corr.fillna(0.0)
        self.cols_sel = corr.sort_values(ascending=False).head(self.top_k).index.tolist()
        exog = Z[self.cols_sel].values
        mod = SARIMAX(y_chg, exog=exog, order=self.order,
                      seasonal_order=self.seasonal_order, trend="c",
                      enforce_stationarity=False, enforce_invertibility=False)
        self.res = mod.fit(disp=False, maxiter=self.maxiter)
        return self

    def predict(self, X_df, return_ci=False):
        exog = self._prep(X_df)
        fc = self.res.get_forecast(steps=len(exog), exog=exog)
        mean = np.asarray(fc.predicted_mean)
        if return_ci:
            return mean, np.asarray(fc.conf_int(alpha=0.05))
        return mean

    def coefs(self):
        return pd.Series(np.asarray(self.res.params), index=self.res.model.param_names)

models = {}
for variant, standardize in VARIANTS.items():
    for cfg, (order, seas) in SARIMAX_CONFIGS.items():
        models[f"{cfg} [{variant}]"] = SarimaxModel(order, seas, standardize=standardize)

# ----------------------------------------------------
# 5. Time-series cross-validation (forward chaining with gap)
# ----------------------------------------------------
tscv = TimeSeriesSplit(n_splits=N_SPLITS, gap=GAP)

print("\n===== Time-Series CV (gap = %d) =====" % GAP)
cv_rows = []
for name, model in models.items():
    r2_level, r2_change, r2_base = [], [], []
    for fold, (tr, va) in enumerate(tscv.split(X), 1):
        try:
            model.fit(X.iloc[tr], y_change[tr])
            pred_change = model.predict(X.iloc[va])
        except Exception as e:
            print(f"{name} Fold {fold}: fit failed ({e})")
            continue
        pred_level = price_now[va] + pred_change
        r2_l = r2_score(y_level[va], pred_level)
        r2_c = r2_score(y_change[va], pred_change)
        r2_b = r2_score(y_level[va], price_now[va])
        r2_level.append(r2_l); r2_change.append(r2_c); r2_base.append(r2_b)
        print(f"{name} Fold {fold}: R2(level)={r2_l:.3g} | R2(change)={r2_c:.3g} | "
              f"Baseline R2(level)={r2_b:.3g}")
    if r2_level:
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
# 6. Final fit and independent test evaluation
# ----------------------------------------------------
print("===== Independent Test Evaluation (test_rev.csv) =====")

results, results_ci, hits_store = {}, {}, {}
test_rows, summary_rows, offset_rows = [], [], []

def record(name, pred_level, hits, pred_change, variant, model=None):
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
        "AIC": model.res.aic if model is not None else np.nan,
        "BIC": model.res.bic if model is not None else np.nan,
        "n non-overlap": n_no,
    })
    summary_rows.append({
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

# Baselines (shared across variants; recorded once with variant "baseline")
pers_stats = record("Persistence (zero change)", pers_pred_level, pers_hits,
                    np.zeros_like(y_test_change), "baseline")
const_stats = record(f"Constant-direction ({const_dir})", const_pred_level, const_hits,
                     const_pred_change, "baseline")
results["Persistence (zero change)"] = pers_pred_level
results[f"Constant-direction ({const_dir})"] = const_pred_level
hits_store["Persistence (zero change)"] = pers_hits
hits_store[f"Constant-direction ({const_dir})"] = const_hits
print(f"Persistence baseline: R2={pers_stats['r2_l']:.3g}, MAE={pers_stats['mae']:.3g}, "
      f"Bias={pers_stats['bias']:.3g}")

# SARIMAX models
for name, model in models.items():
    model.fit(X, y_change)
    pred_change, ci_change = model.predict(X_test, return_ci=True)
    pred_level = price_now_test + pred_change
    results[name] = pred_level
    results_ci[name] = (price_now_test + ci_change[:, 0], price_now_test + ci_change[:, 1])

    hits = (np.sign(pred_change) == np.sign(y_test_change)).astype(int)
    hits_store[name] = hits

    variant = name.split("[")[1].rstrip("]")
    st = record(name, pred_level, hits, pred_change, variant, model=model)

    print(f"\n{name}")
    print(f"  Order / seasonal:    {model.order} / {model.seasonal_order}")
    print(f"  Exog standardized:   {model.standardize}")
    print(f"  AIC / BIC (train):   {model.res.aic:.3g} / {model.res.bic:.3g}")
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

# ----------------------------------------------------
# 7. Summary tables: one per variant, same format as the other methods
# ----------------------------------------------------
summary_all = pd.DataFrame(summary_rows)
summary_all.to_csv("summary_table_all.csv", index=False)

for tag in VARIANTS:
    tab = summary_all[summary_all["Variant"] == tag][SUMMARY_COLS]
    print("\n" + "=" * 110)
    print(f"SUMMARY TABLE [{tag}] (independent test, 3 significant digits)")
    print("=" * 110)
    print(tab.to_string(index=False))
    tab.to_csv(f"summary_table_{tag}.csv", index=False)

# ----------------------------------------------------
# 8. Paired block-bootstrap comparisons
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
# 9. Parameters and selected exogenous features (per variant, best MAE config)
# ----------------------------------------------------
for tag in VARIANTS:
    names = [n for n in models if n.endswith(f"[{tag}]")]
    best_name = min([r for r in test_rows if r["model"] in names], key=lambda r: r["MAE"])["model"]
    best = models[best_name]
    params = best.coefs()
    print(f"\n===== Parameters: {best_name} =====")
    print(params.to_string(float_format=lambda v: f"{v:.3g}"))
    print(f"Selected exogenous features ({len(best.cols_sel)}): {best.cols_sel}")
    params.rename("value").reset_index().rename(columns={"index": "parameter"}).to_csv(
        f"sarimax_parameters_{tag}.csv", index=False)

# ----------------------------------------------------
# 10. Save predictions and plots
# ----------------------------------------------------
out = pd.DataFrame({"y_true": y_test_level, "price_now": price_now_test})
for name, p in results.items():
    out[f"pred_{name}"] = p
for name, (lo, hi) in results_ci.items():
    out[f"{name}_lo95"] = lo
    out[f"{name}_hi95"] = hi
out.to_csv("test_predictions.csv", index=False)
print("\nSaved test_predictions.csv")

fig, axes = plt.subplots(1, 2, figsize=(16, 5), sharey=True)
for ax, tag in zip(axes, VARIANTS):
    ax.plot(y_test_level, label="Actual (t+20)", color="black", linewidth=2)
    ax.plot(price_now_test, label="Persistence baseline", color="gray", linestyle="--")
    for name, p in results.items():
        if name.endswith(f"[{tag}]"):
            ax.plot(p, label=name, alpha=0.85)
    ax.set_title(f"2026 test: actual vs predicted, SARIMAX [{tag}]")
    ax.set_xlabel("Test sample index")
    ax.legend()
plt.tight_layout()
plt.savefig("test_plot.png", dpi=300)
print("Saved test_plot.png")

print("\nAll results created and saved. Terminating program.")
sys.exit(0)