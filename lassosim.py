"""
Overlap trading simulation for the Lasso family (20-day-ahead beef price change).
- Same data handling, leakage control, and model definitions as lassocorrected.py
- Each model is run in two variants: [scaled] (StandardScaler) and [raw] (no scaling)
- Overlap method: every test day opens a position held for HORIZON days,
  so daily P&L is serially dependent. No non-overlapping subsample is used.
- Trading rule on every test day (buy low, sell after 20 days):
    predicted change > 0  -> LONG  : P&L_t = +(realized 20d change_t) - cost
    predicted change < 0  -> SHORT : P&L_t = -(realized 20d change_t) - cost
    predicted change == 0 -> NO TRADE (P&L_t = 0)
- Benchmarks:
    No trade       : P&L = 0. Primary profitability test: model mean P&L > 0 means profit.
    Always-long    : buys every day. Shows how much the test-period price trend alone earns.
    Always-short   : shorts every day. Shows how much the trend alone earns when prices fall.
- Inference: moving-block bootstrap, block length 20, 5,000 resamples, CIs only.
  No p-values are computed or reported.
- Reported per model:
    overlap directional accuracy with 95% CI
    mean P&L per day with 95% CI, total P&L, win/loss days
- Comparisons (CI of mean P&L difference, no p-values):
    each model vs NO TRADE (primary), vs always-long, vs always-short
- Outputs:
    trading_daily_lasso.csv              : day-by-day signal and P&L
    trading_overlap_summary_lasso.csv    : per-model absolute results and baselines
    trading_overlap_comparison_lasso.csv : differences vs no trade, always-long, always-short (CIs)
    trading_overlap_equity_lasso.png     : cumulative P&L curves
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LassoCV, Lasso, LassoLarsIC, ElasticNetCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ----------------------------------------------------
# 0. Settings
# ----------------------------------------------------
TRAIN_PATH = "set10_rev.csv"
TEST_PATH = "test_rev.csv"
TARGET_COL = "y"
PRICE_COL = "116A_3"
HORIZON = 20
BLOCK_LEN = 20
N_BOOT = 5000
RNG_SEED = 42
COST_PER_TRADE = 0.0          # charged each time a new position is opened (¢/lb)
GAP = 40
N_SPLITS = 5
DROP_FEATURES = ["Year"]
VARIANTS = {"scaled": True, "raw": False}

# ----------------------------------------------------
# 1. Helpers
# ----------------------------------------------------
def fmt3(v):
    """3 significant digits."""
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


def block_bootstrap_means(x, block_len=BLOCK_LEN, n_boot=N_BOOT, seed=RNG_SEED):
    """Moving-block bootstrap distribution of the mean of a daily series."""
    x = np.asarray(x, float)
    n = len(x)
    block_len = max(1, min(block_len, n))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_len))
    starts_max = n - block_len
    means = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, starts_max + 1, size=n_blocks)
        sample = np.concatenate([x[s:s + block_len] for s in starts])[:n]
        means[i] = sample.mean()
    return means


def block_ci(x):
    """Moving-block bootstrap 95% CI for the mean of x."""
    m = block_bootstrap_means(x)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def paired_block_ci_diff(a, b):
    """Moving-block bootstrap 95% CI for mean(a) - mean(b). CI only."""
    d = np.asarray(a, float) - np.asarray(b, float)
    diffs = block_bootstrap_means(d)
    return float(d.mean()), float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))

# ----------------------------------------------------
# 2. Load data and build features (identical to lassocorrected.py)
# ----------------------------------------------------
df = pd.read_csv(TRAIN_PATH)
df_test = pd.read_csv(TEST_PATH)

y_level_full = df[TARGET_COL].values
y_test_level = df_test[TARGET_COL].values

X_full = df.drop(columns=[TARGET_COL])
X_test_raw = df_test.drop(columns=[TARGET_COL])
X_full = X_full.drop(columns=X_full.select_dtypes(exclude=[np.number]).columns)
X_full = X_full.drop(columns=[c for c in DROP_FEATURES if c in X_full.columns])
X_test_raw = X_test_raw[X_full.columns]

# Leakage control
X = X_full.iloc[:-HORIZON].ffill()
y_level = y_level_full[:-HORIZON]
bridge = X.iloc[[-1]]
X_test = pd.concat([bridge, X_test_raw], ignore_index=True).ffill().iloc[1:].reset_index(drop=True)

price_now = X[PRICE_COL].values
price_now_test = X_test[PRICE_COL].values
y_change = y_level - price_now
y_test_change = y_test_level - price_now_test     # realized 20-day change, every test day

# ----------------------------------------------------
# 3. Models: every Lasso family in every variant
# ----------------------------------------------------
def make_pipe(estimator, scale):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)

FAMILIES = {
    "Lasso": lambda s: make_pipe(Lasso(alpha=1.0, max_iter=10000), s),
    "LassoCV": lambda s: make_pipe(LassoCV(n_alphas=50, cv=TimeSeriesSplit(n_splits=3),
                                           max_iter=10000), s),
    "LassoLarsIC(BIC)": lambda s: make_pipe(LassoLarsIC(criterion="bic", max_iter=10000), s),
    "ElasticNetCV": lambda s: make_pipe(ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9],
                                                     cv=TimeSeriesSplit(n_splits=3),
                                                     max_iter=10000), s),
}

models = {}
for variant, scale in VARIANTS.items():
    for family, build in FAMILIES.items():
        models[f"{family} [{variant}]"] = build(scale)

# ----------------------------------------------------
# 4. Overlap trading simulation on every test day
# ----------------------------------------------------
def pnl_from_signal(signal, realized, cost):
    """Daily P&L on overlapping positions. Cost is charged on the day a new
    position opens (signal nonzero and different from the previous day)."""
    prev = np.concatenate([[0], signal[:-1]])
    entries = (signal != 0) & (signal != prev)
    return signal * realized - cost * entries

n_test = len(y_test_change)
pnl_store, hits_store = {}, {}
summary_rows, daily_rows = [], []

def record(label, variant, sig, pred_change=None):
    pnl = pnl_from_signal(sig, y_test_change, COST_PER_TRADE)
    traded = sig != 0
    hits = (sig == np.sign(y_test_change)).astype(float)   # overlap: all test days
    dir_acc = hits.mean()
    d_lo, d_hi = block_ci(hits)
    m_lo, m_hi = block_ci(pnl)
    summary_rows.append({
        "Model": label, "Variant": variant,
        "Directional acc (overlap)": fmt3(dir_acc),
        "95% CI directional (block bootstrap)": f"[{fmt3(d_lo)}, {fmt3(d_hi)}]",
        "n days traded": int(traded.sum()),
        "Total P&L": fmt3(pnl.sum()),
        "Mean P&L per day": fmt3(pnl.mean()),
        "95% CI mean P&L (block bootstrap)": f"[{fmt3(m_lo)}, {fmt3(m_hi)}]",
        "Win days": int(np.sum(pnl > 0)),
        "Loss days": int(np.sum(pnl < 0)),
    })
    pnl_store[(label, variant)] = pnl
    hits_store[(label, variant)] = hits
    if pred_change is not None:
        for t in range(n_test):
            daily_rows.append({
                "Model": label, "Variant": variant, "test_day": t,
                "current_price": round(float(price_now_test[t]), 3),
                "predicted_change": round(float(pred_change[t]), 3),
                "signal": int(sig[t]),
                "realized_change": round(float(y_test_change[t]), 3),
                "pnl": round(float(pnl[t]), 3),
            })

# Baselines
record("No trade", "baseline", np.zeros(n_test))
record("Always-long", "baseline", np.ones(n_test))
record("Always-short", "baseline", -np.ones(n_test))

# Models
for name, model in models.items():
    model.fit(X, y_change)
    pred_change = model.predict(X_test)
    sig = np.sign(pred_change)
    base, variant = name.split(" [")[0], name.split("[")[1].rstrip("]")
    record(base, variant, sig, pred_change)

summary = pd.DataFrame(summary_rows)
summary.to_csv("trading_overlap_summary_lasso.csv", index=False)
pd.DataFrame(daily_rows).to_csv("trading_daily_lasso.csv", index=False)

print("=" * 130)
print(f"OVERLAP TRADING SIMULATION - LASSO FAMILY (every test day, {HORIZON}-day hold, "
      f"block bootstrap block={BLOCK_LEN}, cost per entry={COST_PER_TRADE})")
print("=" * 130)
print(summary.to_string(index=False))

# ----------------------------------------------------
# 5. Comparisons: CI of mean-P&L difference (no p-values)
#    Primary: vs No trade (profitability). Secondary: vs fixed directional bets.
# ----------------------------------------------------
comp_rows = []
for name in models:
    base, variant = name.split(" [")[0], name.split("[")[1].rstrip("]")
    row_pnl = pnl_store[(base, variant)]
    for ref in ["No trade", "Always-long", "Always-short"]:
        d, lo, hi = paired_block_ci_diff(row_pnl, pnl_store[(ref, "baseline")])
        comp_rows.append({
            "Model": base, "Variant": variant,
            "Reference": ref,
            "Mean P&L diff": fmt3(d),
            "95% CI low": fmt3(lo),
            "95% CI high": fmt3(hi),
        })
comp = pd.DataFrame(comp_rows)
comp.to_csv("trading_overlap_comparison_lasso.csv", index=False)
print("\n" + "=" * 130)
print("MEAN P&L DIFFERENCE vs REFERENCE - LASSO FAMILY "
      "(moving-block bootstrap, block=20; CI only)")
print("=" * 130)
print(comp.to_string(index=False))

# ----------------------------------------------------
# 6. Cumulative P&L plot
# ----------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 5), sharey=True)
for ax, tag in zip(axes, VARIANTS):
    for name in models:
        base, variant = name.split(" [")[0], name.split("[")[1].rstrip("]")
        if variant == tag:
            ax.plot(np.cumsum(pnl_store[(base, variant)]), label=base, alpha=0.9)
    ax.plot(np.cumsum(pnl_store[("Always-long", "baseline")]),
            label="Always-long", color="green", linestyle="--")
    ax.plot(np.cumsum(pnl_store[("Always-short", "baseline")]),
            label="Always-short", color="gray", linestyle="--")
    ax.axhline(0, color="black", linewidth=0.8, label="No trade")
    ax.set_title(f"Cumulative P&L, 2026 test (overlap, Lasso family) [{tag}]")
    ax.set_xlabel("Test day")
    ax.set_ylabel("Cumulative P&L (¢/lb)")
    ax.legend()
plt.tight_layout()
plt.savefig("trading_overlap_equity_lasso.png", dpi=300)
print("\nSaved trading_overlap_summary_lasso.csv, trading_daily_lasso.csv, "
      "trading_overlap_comparison_lasso.csv, trading_overlap_equity_lasso.png")