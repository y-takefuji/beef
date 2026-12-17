"""
Lasso-family Regression (Lasso, LassoCV, LassoLarsIC, ElasticNetCV) for 20-day-ahead beef price
- Each model is run in two variants: [scaled] (StandardScaler) and [raw] (no scaling)
- Target: 20-day price change (y - current price), converted back to price level
- Leakage control: final training set excludes the last HORIZON rows whose targets
  fall inside the test period; test features are forward-filled from test data only
- Reported metrics: directional accuracy with moving-block bootstrap 95% CI,
  non-overlapping directional accuracy (every HORIZON-th day) with exact 95% CI,
  and MAE. All numbers use 3 significant digits.
- Paired block-bootstrap comparison of each model against the best model
  WITHIN the same variant (scaled vs scaled, raw vs raw)
"""

import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LassoCV, LassoLarsIC, ElasticNetCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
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

VARIANTS = {"scaled": True, "raw": False}   # both regimes, explicit

inner_cv = TimeSeriesSplit(n_splits=3, gap=GAP)

# ----------------------------------------------------
# 1. Helpers (3 significant digits)
# ----------------------------------------------------
def fmt3(v):
    """Format to 3 significant digits, keeping trailing zeros (e.g. 0.680, 40.5, 647000)."""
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

# Sanity check: confirm which pipelines contain a scaler
for name, m in models.items():
    print(f"{name:32s} StandardScaler applied: {'scaler' in m.named_steps}")

# ----------------------------------------------------
# 5. Final fit and test evaluation (same format for every model)
# ----------------------------------------------------
rows = []
hits_store = {}
for name, model in models.items():
    model.fit(X, y_change)
    pred_change = model.predict(X_test)
    pred_level = price_now_test + pred_change

    hits = (np.sign(pred_change) == np.sign(y_test_change)).astype(int)
    hits_store[name] = hits

    mae = mean_absolute_error(y_test_level, pred_level)
    dir_acc = hits.mean()
    ci_lo, ci_hi = block_bootstrap_ci(hits)

    hits_no = hits[::HORIZON]
    k_no, n_no = int(hits_no.sum()), len(hits_no)
    dir_no = k_no / n_no
    ci_no = binomtest(k_no, n_no).proportion_ci(confidence_level=0.95, method="exact")

    rows.append({
        "Method": name.split(" [")[0],
        "Variant": name.split("[")[1].rstrip("]"),
        "Directional accuracy": fmt3(dir_acc),
        "95% CI (block bootstrap)": f"[{fmt3(ci_lo)}, {fmt3(ci_hi)}]",
        "Directional acc (non-overlap)": fmt3(dir_no),
        "95% CI (non-overlap, exact)": f"[{fmt3(ci_no.low)}, {fmt3(ci_no.high)}]",
        "n non-overlap": n_no,
        "MAE": fmt3(mae),
    })

summary = pd.DataFrame(rows)
summary.to_csv("results_all.csv", index=False)

for tag in VARIANTS:
    tab = summary[summary["Variant"] == tag].drop(columns="Variant")
    print("\n" + "=" * 90)
    print(f"RESULTS [{tag.upper()}] (independent test)")
    print("=" * 90)
    print(tab.to_string(index=False))
    tab.to_csv(f"results_{tag}.csv", index=False)

# ----------------------------------------------------
# 6. Paired block-bootstrap comparison vs. best model WITHIN each variant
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
            "Best model": best_name,
            "Compared model": name,
            "Difference (best - model)": fmt3(diff),
            "95% CI low": fmt3(lo),
            "95% CI high": fmt3(hi),
            "p-value": fmt3(p),
        })

comp = pd.DataFrame(comp_rows)
print("\n" + "=" * 90)
print("PAIRED COMPARISON vs. best model (within each variant)")
print("=" * 90)
print(comp.to_string(index=False))
comp.to_csv("model_comparison.csv", index=False)