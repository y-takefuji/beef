"""
Rank-based Linear Regression (Jaeckel, Wilcoxon, HBR, Rank-Transform) for 20-day-ahead beef price
- Each model is run in two variants: [scaled] (StandardScaler) and [raw] (no scaling)
- Target: 20-day price change (y - current price), converted back to price level
- Leakage control: last HORIZON training rows excluded (their targets fall in the test period);
  test features forward-filled from test data only
- Time-series validation (forward chaining with gap, no shuffling)
- Reported per model (same format as the Lasso analysis): directional accuracy with
  moving-block bootstrap 95% CI, non-overlapping directional accuracy (every HORIZON-th day)
  with exact 95% CI, n, MAE
- Paired block-bootstrap comparison of each model against the best model within each variant
- All numbers use 3 significant digits
- Outputs:
    results_all.csv        : combined table, scaled + raw (8 rows)
    results_scaled.csv     : scaled rows only (4 rows)
    results_raw.csv        : raw rows only (4 rows)
    model_comparison.csv   : paired comparisons within each variant
    cv_summary_rank.csv    : time-series CV diagnostics
    test_summary_rank.csv  : full test diagnostics (R2, RMSE, bias, etc.)
    test_predictions_rank.csv : predictions
    test_plot_hbr.png, test_plot_hbr.pdf : HBR (scaled and raw) vs actual, 2026 test period, single graph

Models
  Jaeckel       : R-estimator, Jaeckel dispersion with Wilcoxon scores (no penalty)
  Wilcoxon      : Wilcoxon-score rank regression with a small L2 shrinkage
  HBR           : High-Breakdown Rank estimator (weighted pairwise Wilcoxon dispersion,
                  leverage weights from robust Mahalanobis distance via MCD on
                  highly variable features)
  RankTransform : OLS on rank-transformed features and target
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import binomtest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.covariance import MinCovDet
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
PRICE_COL = "116A_3"
DATE_COL = None
HORIZON = 20
GAP = 40
N_SPLITS = 5

WIL_L2 = 1.0
RT_L2 = 0.0
HBR_MAX_PAIRS = 20000
HBR_N_HVF = 20
HBR_N_BINS = 10
RANDOM_STATE = 0
N_BOOT = 5000
RNG_SEED = 42

DROP_FEATURES = ["Year"]

VARIANTS = {"scaled": True, "raw": False}   # both regimes, explicit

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
    """95% Wilson score interval for a proportion k/n (used in diagnostics)."""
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


def select_highly_variable(X, n_top, n_bins=HBR_N_BINS):
    """HVG-style selection on raw (unscaled) features (mean-binned normalized dispersion)."""
    X = np.asarray(X, dtype=float)
    p = X.shape[1]
    n_top = int(min(max(n_top, 1), p))
    mean = X.mean(axis=0)
    var = X.var(axis=0)
    if p < 2 * n_bins:
        return np.sort(np.argsort(var)[::-1][:n_top])
    disp = var / np.maximum(np.abs(mean), 1e-8)
    disp = np.log(np.maximum(disp, 1e-12))
    mean_log = np.log1p(np.abs(mean))
    edges = np.unique(np.quantile(mean_log, np.linspace(0, 1, n_bins + 1)))
    bin_id = np.clip(np.digitize(mean_log, edges[1:-1]), 0, len(edges) - 2)
    norm_disp = np.zeros(p)
    for b in np.unique(bin_id):
        idx = np.where(bin_id == b)[0]
        if len(idx) < 2:
            norm_disp[idx] = 0.0
            continue
        sd = disp[idx].std()
        norm_disp[idx] = (disp[idx] - disp[idx].mean()) / (sd if sd > 0 else 1.0)
    norm_disp[var <= 0] = -np.inf
    return np.sort(np.argsort(norm_disp)[::-1][:n_top])

# ----------------------------------------------------
# 2. Rank-based regression estimators
# ----------------------------------------------------
def wilcoxon_scores(n):
    """Wilcoxon score function a(i) = sqrt(12) * (i/(n+1) - 0.5), i = 1..n."""
    return np.sqrt(12.0) * (np.arange(1, n + 1) / (n + 1.0) - 0.5)


class JaeckelRegressor(BaseEstimator, RegressorMixin):
    """Jaeckel's R-estimator with Wilcoxon scores, minimised with L-BFGS-B."""
    def __init__(self, l2=0.0, max_iter=500):
        self.l2 = l2
        self.max_iter = max_iter

    def _dispersion(self, b, X, y, scores):
        e = y - X @ b
        order = np.argsort(e, kind="mergesort")
        grad_e = np.empty_like(e)
        grad_e[order] = scores
        D = np.sum(scores * e[order])
        g = -(X.T @ grad_e)
        if self.l2 > 0:
            D += self.l2 * np.sum(b ** 2)
            g = g + 2 * self.l2 * b
        return D, g

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, p = X.shape
        scores = wilcoxon_scores(n)
        b0 = LinearRegression().fit(X, y).coef_
        res = minimize(self._dispersion, b0, args=(X, y, scores), jac=True,
                       method="L-BFGS-B", options={"maxiter": self.max_iter})
        self.coef_ = res.x
        self.intercept_ = float(np.median(y - X @ self.coef_))
        return self

    def predict(self, X):
        return self.intercept_ + np.asarray(X, dtype=float) @ self.coef_


class WilcoxonRegressor(JaeckelRegressor):
    """Wilcoxon-score rank regression with L2 shrinkage."""
    def __init__(self, l2=WIL_L2, max_iter=500):
        super().__init__(l2=l2, max_iter=max_iter)


class HBRRegressor(BaseEstimator, RegressorMixin):
    """
    High-Breakdown Rank (HBR) estimator.
    D(b) = sum_{i<j} w_ij |e_i - e_j|, leverage weights from MCD Mahalanobis distances
    on highly variable features (selected on the raw features).
    scale=True standardizes features internally; scale=False uses raw imputed features.
    """
    def __init__(self, scale=True, max_pairs=HBR_MAX_PAIRS, n_hvf=HBR_N_HVF,
                 n_bins=HBR_N_BINS, random_state=RANDOM_STATE, max_iter=500):
        self.scale = scale
        self.max_pairs = max_pairs
        self.n_hvf = n_hvf
        self.n_bins = n_bins
        self.random_state = random_state
        self.max_iter = max_iter

    def _leverage_weights(self, X_raw, X_used):
        n, p = X_used.shape
        k = int(min(self.n_hvf, max(1, n // 3), p))
        self.hvf_idx_ = select_highly_variable(X_raw, k, self.n_bins)
        Z = X_used[:, self.hvf_idx_]
        try:
            mcd = MinCovDet(random_state=self.random_state).fit(Z)
            d = np.sqrt(mcd.mahalanobis(Z))
        except Exception:
            d = np.sqrt(np.sum((Z - np.median(Z, axis=0)) ** 2, axis=1))
        cutoff = np.sqrt(np.percentile(d ** 2, 90)) if np.all(np.isfinite(d)) else 1.0
        cutoff = max(cutoff, 1e-8)
        return np.minimum(1.0, cutoff / np.maximum(d, 1e-8))

    def _dispersion(self, b, X, y, I, J, W):
        e = y - X @ b
        diff = e[I] - e[J]
        s = np.sign(diff)
        D = np.sum(W * np.abs(diff))
        coeff = -W * s
        g = (X[I] - X[J]).T @ coeff
        return D, g

    def _transform(self, X):
        X = np.asarray(X, dtype=float)
        return self.scaler_.transform(X) if self.scale else X

    def fit(self, X, y):
        X_raw = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, p = X_raw.shape
        rng = np.random.RandomState(self.random_state)

        if self.scale:
            self.scaler_ = StandardScaler().fit(X_raw)
        Xu = self._transform(X_raw)

        w = self._leverage_weights(X_raw, Xu)

        total = n * (n - 1) // 2
        if total <= self.max_pairs:
            I, J = np.triu_indices(n, k=1)
        else:
            I = rng.randint(0, n, size=self.max_pairs)
            J = rng.randint(0, n, size=self.max_pairs)
            keep = I != J
            I, J = I[keep], J[keep]
        W = 1.0 / (w[I] * w[J])
        W = W / W.mean()

        b0 = LinearRegression().fit(Xu, y).coef_
        res = minimize(self._dispersion, b0, args=(Xu, y, I, J, W), jac=True,
                       method="L-BFGS-B", options={"maxiter": self.max_iter})
        self.coef_ = res.x
        self.intercept_ = float(np.median(y - Xu @ self.coef_))
        self.leverage_weights_ = w
        return self

    def predict(self, X):
        return self.intercept_ + self._transform(X) @ self.coef_


class RankTransformRegressor(BaseEstimator, RegressorMixin):
    """Rank-transform regression: OLS (optionally ridge) on ECDF ranks of X and y."""
    def __init__(self, l2=RT_L2):
        self.l2 = l2

    @staticmethod
    def _ecdf_map(sorted_ref, values):
        n = len(sorted_ref)
        left = np.searchsorted(sorted_ref, values, side="left")
        right = np.searchsorted(sorted_ref, values, side="right")
        return ((left + right) / 2.0 + 0.5) / (n + 1.0)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.sorted_X_ = [np.sort(X[:, j]) for j in range(X.shape[1])]
        self.sorted_y_ = np.sort(y)
        Xr = np.column_stack([self._ecdf_map(self.sorted_X_[j], X[:, j])
                              for j in range(X.shape[1])])
        yr = self._ecdf_map(self.sorted_y_, y)
        self.lin_ = Ridge(alpha=self.l2).fit(Xr, yr) if self.l2 > 0 else LinearRegression().fit(Xr, yr)
        self.coef_ = self.lin_.coef_
        self.intercept_ = float(self.lin_.intercept_)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        Xr = np.column_stack([self._ecdf_map(self.sorted_X_[j], X[:, j])
                              for j in range(X.shape[1])])
        yr_pred = np.clip(self.lin_.predict(Xr), 0.0, 1.0)
        return np.quantile(self.sorted_y_, yr_pred)

# ----------------------------------------------------
# 3. Load data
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
# 4. Features / target with leakage control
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

# ----------------------------------------------------
# 5. Models: every family in every variant
# ----------------------------------------------------
def make_pipe(estimator, scale):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)

FAMILIES = {
    "Jaeckel": lambda scale: make_pipe(JaeckelRegressor(l2=0.0), scale),
    "Wilcoxon": lambda scale: make_pipe(WilcoxonRegressor(l2=WIL_L2), scale),
    # HBR scales internally (after variance-based feature selection), so no pipeline scaler
    "HBR": lambda scale: make_pipe(HBRRegressor(scale=scale), scale=False),
    # Ranks are scale-invariant; the pipeline scaler is applied only in the [scaled] variant
    "RankTransform": lambda scale: make_pipe(RankTransformRegressor(l2=RT_L2), scale),
}

models = {}
for variant, scale in VARIANTS.items():
    for family, build in FAMILIES.items():
        models[f"{family} [{variant}]"] = build(scale)

for name, m in models.items():
    print(f"{name:26s} StandardScaler applied: {'scaler' in m.named_steps}")

# ----------------------------------------------------
# 6. Time-series cross-validation (forward chaining with gap) - diagnostics
# ----------------------------------------------------
tscv = TimeSeriesSplit(n_splits=N_SPLITS, gap=GAP)

print("\n===== Time-Series CV (gap = %d) =====" % GAP)
cv_rows = []
for name, model in models.items():
    r2_level, r2_change, r2_base = [], [], []
    for fold, (tr, va) in enumerate(tscv.split(X), 1):
        model.fit(X.iloc[tr], y_change[tr])
        pred_change = model.predict(X.iloc[va])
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

pd.DataFrame(cv_rows).to_csv("cv_summary_rank.csv", index=False)

# ----------------------------------------------------
# 7. Final fit and independent test evaluation (same format for every model)
# ----------------------------------------------------
print("===== Independent Test Evaluation (test_rev.csv) =====")
baseline_r2 = r2_score(y_test_level, price_now_test)
baseline_mae = mean_absolute_error(y_test_level, price_now_test)
print(f"Persistence baseline: R2={baseline_r2:.3g}, MAE={baseline_mae:.3g}")

results = {}
hits_store = {}
test_rows = []
rows = []

for name, model in models.items():
    model.fit(X, y_change)
    pred_change = model.predict(X_test)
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

    hits_no = hits[::HORIZON]
    k_no, n_no = int(hits_no.sum()), len(hits_no)
    dir_no = k_no / n_no
    ci_no = binomtest(k_no, n_no).proportion_ci(confidence_level=0.95, method="exact")

    test_rows.append({
        "model": name, "R2 level": r2_l, "R2 change": r2_c,
        "RMSE": rmse, "MAE": mae, "Bias": bias, "Directional acc": dir_acc,
    })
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

    print(f"\n{name}")
    print(f"  R2 (level):          {r2_l:.3g}")
    print(f"  R2 (20d change):     {r2_c:.3g}")
    print(f"  RMSE / MAE (level):  {rmse:.3g} / {mae:.3g}")
    print(f"  Bias (mean resid):   {bias:.3g}")
    print(f"  Directional acc.:    {dir_acc:.3g}  95% CI [{ci_lo:.3g}, {ci_hi:.3g}]")

pd.DataFrame(test_rows).to_csv("test_summary_rank.csv", index=False)

summary = pd.DataFrame(rows)
summary.to_csv("results_all.csv", index=False)
print("\nSaved results_all.csv (scaled + raw, 8 rows)")

for tag in VARIANTS:
    tab = summary[summary["Variant"] == tag].drop(columns="Variant")
    tab.to_csv(f"results_{tag}.csv", index=False)
    print("\n" + "=" * 90)
    print(f"RESULTS [{tag.upper()}] (independent test)")
    print("=" * 90)
    print(tab.to_string(index=False))

# ----------------------------------------------------
# 8. Paired block-bootstrap comparison vs. best model WITHIN each variant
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
comp.to_csv("model_comparison.csv", index=False)
print("\n" + "=" * 90)
print("PAIRED COMPARISON vs. best model (within each variant)")
print("=" * 90)
print(comp.to_string(index=False))

# ----------------------------------------------------
# 9. HBR details (leverage weights and selected highly variable features)
# ----------------------------------------------------
for tag in VARIANTS:
    hbr = models[f"HBR [{tag}]"].named_steps["model"]
    w = hbr.leverage_weights_
    print(f"\n===== HBR [{tag}] =====")
    print(f"Down-weighted training points (w < 1): {int(np.sum(w < 1))} / {len(w)}")
    print(f"Min / mean leverage weight:            {fmt3(w.min())} / {fmt3(w.mean())}")
    print(f"Highly variable features used ({len(hbr.hvf_idx_)}):")
    print("  " + ", ".join(X.columns[hbr.hvf_idx_]))

# ----------------------------------------------------
# 10. Save predictions and plot (HBR scaled and raw in ONE graph)
# ----------------------------------------------------
out = pd.DataFrame({"y_true": y_test_level, "price_now": price_now_test})
for name, p in results.items():
    out[f"pred_{name}"] = p
out.to_csv("test_predictions_rank.csv", index=False)
print("\nSaved test_predictions_rank.csv")

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(y_test_level, label="Actual (t+20)", color="black", linewidth=2)
ax.plot(price_now_test, label="Persistence baseline", color="gray", linestyle="--")
ax.plot(results["HBR [scaled]"], label="HBR [scaled]", color="tab:red", alpha=0.9)
ax.plot(results["HBR [raw]"], label="HBR [raw]", color="tab:blue", alpha=0.9)
ax.set_title("2026 test: actual vs predicted, HBR (scaled and raw)")
ax.set_xlabel("Test sample index")
ax.set_ylabel("Beef price (¢/lb)")
ax.legend()
plt.tight_layout()
plt.savefig("test_plot_hbr.png", dpi=300)
plt.savefig("test_plot_hbr.pdf")
plt.close(fig)
print("Saved test_plot_hbr.png and test_plot_hbr.pdf")