"""
Stage 4 Robustness Check
========================
Re-fits the XGBoost model EXCLUDING `fare_range_width` to remove
the mechanical leakage between fare_mid and fare_range_width.

Both quantities are derived from the same underlying (low, high) bounds,
so including range_width as a predictor of fare_mid trivially inflates
its importance. This script identifies the TRUE secondary signal in
the dataset after that artifact is removed.
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from openpyxl import load_workbook
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score, KFold
from sklearn.inspection import permutation_importance

import xgboost as xgb
import shap

warnings.filterwarnings("ignore")
os.makedirs("outputs/figures", exist_ok=True)

# ── Reload and reconstruct dataset (same as main pipeline) ──────────────────
DEVICE_MAP = {
    7:  ("iOS",     "iOS_1"), 8:  ("iOS",     "iOS_2"), 9:  ("iOS",     "iOS_3"),
    10: ("Android", "And_1"), 11: ("Android", "And_2"), 12: ("Android", "And_3"),
}

def parse_fare(val):
    if val is None: return np.nan, np.nan
    s = str(val).replace("₹", "").replace(",", "").strip()
    if "-" in s:
        parts = s.split("-")
        try:
            lo, hi = float(parts[0]), float(parts[1])
            return (lo + hi) / 2.0, hi - lo
        except ValueError:
            return np.nan, np.nan
    try:
        v = float(s); return v, 0.0
    except ValueError:
        return np.nan, np.nan

def parse_distance(val):
    if val is None: return np.nan
    m = re.search(r"([\d.]+)", str(val))
    return float(m.group(1)) if m else np.nan

wb = load_workbook("data/observations.xlsx", read_only=True)
ws = wb.active
data_rows = list(ws.iter_rows(values_only=True))[3:]

records = []
for r in data_rows:
    if r[0] is None or not isinstance(r[0], int): continue
    hour = r[2].hour if hasattr(r[2], "hour") else np.nan
    distance = parse_distance(r[6])
    is_div = int(r[13] == "D")
    for col_idx, (os_name, acc_id) in DEVICE_MAP.items():
        mid, width = parse_fare(r[col_idx])
        records.append({
            "hour": hour, "os": os_name, "account": acc_id,
            "fare_mid": mid, "fare_range_width": width,
            "distance_km": distance, "is_divergent": is_div,
        })

df = pd.DataFrame(records).dropna(subset=["fare_mid"])
le = LabelEncoder()
df["account_enc"] = le.fit_transform(df["account"])
df["os_enc"] = (df["os"] == "iOS").astype(int)

# ── Two model configurations ────────────────────────────────────────────────
configs = {
    "WITH_range_width (original)": ["distance_km", "hour", "os_enc",
                                     "account_enc", "fare_range_width", "is_divergent"],
    "WITHOUT_range_width (corrected)": ["distance_km", "hour", "os_enc",
                                         "account_enc", "is_divergent"],
}

results = {}

for name, feature_cols in configs.items():
    print(f"\n{'='*60}")
    print(f"MODEL: {name}")
    print(f"{'='*60}")
    print(f"Features: {feature_cols}")

    X = df[feature_cols].values
    y = df["fare_mid"].values

    model = xgb.XGBRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbosity=0
    )

    cv_scores = cross_val_score(model, X, y, cv=KFold(5, shuffle=True, random_state=42),
                                 scoring="r2")
    print(f"\n5-fold CV R² : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    model.fit(X, y)
    explainer = shap.Explainer(model, X)
    shap_values = explainer(X)
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    sorted_idx = np.argsort(mean_abs_shap)[::-1]

    print("\nSHAP feature ranking (mean |SHAP|):")
    for rank, i in enumerate(sorted_idx, 1):
        print(f"   {rank}. {feature_cols[i]:20s} ₹{mean_abs_shap[i]:.2f}")

    results[name] = {
        "features": feature_cols,
        "cv_r2_mean": cv_scores.mean(),
        "cv_r2_std":  cv_scores.std(),
        "mean_abs_shap": mean_abs_shap,
        "sorted_idx": sorted_idx,
    }

# ── Side-by-side figure ─────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, (name, res) in zip(axes, results.items()):
    feat_cols = res["features"]
    sorted_idx = res["sorted_idx"]
    vals = res["mean_abs_shap"][sorted_idx]
    labels = [feat_cols[i] for i in sorted_idx]
    colors = ["#d85a30" if l == "fare_range_width" else
              "#ba7517" if l in ["account_enc", "os_enc"] else
              "#4e9a8f" for l in labels]
    bars = ax.bar(labels, vals, color=colors, edgecolor="white", linewidth=0.8)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + max(vals)*0.01,
                f"₹{v:.1f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_ylabel("Mean |SHAP| value (₹)")
    ax.set_title(f"{name}\nCV R² = {res['cv_r2_mean']:.3f}")
    ax.tick_params(axis="x", rotation=30)

plt.suptitle("Figure R1 — Robustness Check: SHAP Importance With vs Without Mechanical Leakage",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/figures/figR1_robustness_check.pdf", bbox_inches="tight")
plt.savefig("outputs/figures/figR1_robustness_check.png", bbox_inches="tight", dpi=150)
plt.close()

print("\n[Saved] figR1_robustness_check.pdf/.png")

# ── Permutation importance cross-check (independent method) ─────────────────
print(f"\n{'='*60}")
print("CROSS-CHECK: Permutation Importance (corrected model)")
print(f"{'='*60}")
feat_cols = configs["WITHOUT_range_width (corrected)"]
X = df[feat_cols].values
y = df["fare_mid"].values
model = xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                          random_state=42, verbosity=0)
model.fit(X, y)
perm = permutation_importance(model, X, y, n_repeats=30, random_state=42)
order = perm.importances_mean.argsort()[::-1]
for rank, i in enumerate(order, 1):
    print(f"   {rank}. {feat_cols[i]:20s} ΔR² = {perm.importances_mean[i]:.4f} ± {perm.importances_std[i]:.4f}")

print("\nDone.")
