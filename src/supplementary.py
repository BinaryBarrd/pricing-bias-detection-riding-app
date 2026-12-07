"""
Supplementary analyses (not used for the main results)
======================================================

  S1  XGBoost model of the fare with SHAP feature attribution.
      Cross-validation keeps each route entirely in training or testing.
      Range width is excluded because it scales with the fare and would leak it.
  S2  Width of the price range the app shows, compared with the fare level.

Run from the repo root:
    python src/supplementary.py

Writes figures/supplementary/ and results/supplementary.json.
"""

import json
import os
import re
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import statsmodels.formula.api as smf
import xgboost as xgb
from openpyxl import load_workbook
from scipy import stats
from sklearn.model_selection import GroupKFold, cross_val_score

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "observations.xlsx")
FIG = os.path.join(ROOT, "figures", "supplementary")
RES = os.path.join(ROOT, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)
SEED = 42

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "legend.frameon": False,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"  [figure] supplementary/{name}")


DEVICES = {7: ("iOS", "iOS_1"), 8: ("iOS", "iOS_2"), 9: ("iOS", "iOS_3"),
           10: ("Android", "And_1"), 11: ("Android", "And_2"), 12: ("Android", "And_3")}
ACCOUNTS = [a for _, a in DEVICES.values()]
rows = []
for r in list(load_workbook(DATA, read_only=True).active.iter_rows(values_only=True))[3:]:
    if not isinstance(r[0], int):
        continue
    for col, (os_name, acc) in DEVICES.items():
        s = str(r[col]).replace("₹", "").replace(",", "").strip()
        lo, hi = (float(p) for p in s.split("-")[:2]) if "-" in s else (float(s), float(s))
        rows.append(dict(route=r[0], hour=r[2].hour, dist=float(re.search(r"[\d.]+", str(r[6])).group()),
                         ios=int(os_name == "iOS"), acc=ACCOUNTS.index(acc), mid=(lo + hi) / 2,
                         width=hi - lo, split=int(r[13] == "D")))
df = pd.DataFrame(rows)
out = {}

# S1 - ML attribution
print("S1 - XGBoost + SHAP")
feats = ["dist", "hour", "ios", "acc", "split"]
names = {"dist": "Distance", "hour": "Hour", "ios": "iOS (vs Android)", "acc": "Account", "split": "Split route"}
kw = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
          colsample_bytree=0.8, random_state=SEED, verbosity=0)
r2 = cross_val_score(xgb.XGBRegressor(**kw), df[feats], df.mid, cv=GroupKFold(5),
                     groups=df.route, scoring="r2")
model = xgb.XGBRegressor(**kw).fit(df[feats], df.mid)
sv = shap.TreeExplainer(model)(df[feats])
imp = pd.Series(np.abs(sv.values).mean(axis=0), index=feats).sort_values(ascending=False)
print(f"  R2 (grouped by route) = {r2.mean():.3f} +- {r2.std():.3f}")
print("  Mean |SHAP| (Rs): " + ", ".join(f"{names[k]} {v:.1f}" for k, v in imp.items()))
out["ml"] = dict(r2_grouped_by_route=round(float(r2.mean()), 4),
                 mean_abs_shap_rs={names[k]: round(float(v), 2) for k, v in imp.items()})

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.barh([names[k] for k in imp.index[::-1]], imp.values[::-1], color=BLUE, height=0.55)
for y, v in enumerate(imp.values[::-1]):
    ax.text(v + 1, y, f"Rs {v:.0f}", va="center", color=INK)
ax.set_xlabel("Average effect on predicted fare, mean |SHAP| (Rs)")
ax.set_title("What the model uses to predict the fare")
save(fig, "figS1_shap_importance")

# S2 - range width
print("S2 - Range width")
rt = df.groupby("route").agg(mid=("mid", "mean"), width=("width", "mean"), split=("split", "first"))
rho = stats.spearmanr(rt.width, rt.mid).correlation
rel = rt.width / rt.mid
mw = stats.mannwhitneyu(rel[rt.split == 1], rel[rt.split == 0]).pvalue
fit = smf.ols("np.log(width) ~ np.log(mid) + split", data=rt).fit(cov_type="HC3")
print(f"  Spearman(width, fare) = {rho:.2f}; width as % of fare: split {100 * rel[rt.split == 1].mean():.1f}% "
      f"vs others {100 * rel[rt.split == 0].mean():.1f}% (p = {mw:.3f})")
out["range_width"] = dict(spearman_width_vs_fare=round(float(rho), 3),
                          width_pct_of_fare=dict(split=round(float(100 * rel[rt.split == 1].mean()), 2),
                                                 other=round(float(100 * rel[rt.split == 0].mean()), 2)),
                          mannwhitney_p=round(float(mw), 4),
                          split_effect_pct_controlling_fare=round(float(100 * (np.exp(fit.params["split"]) - 1)), 1),
                          split_effect_p=round(float(fit.pvalues["split"]), 4))

fig, ax = plt.subplots(figsize=(6, 3.6))
for s, c, lbl in [(0, BLUE, "All 6 agree"), (1, ORANGE, "Quotes split")]:
    g = rt[rt.split == s]
    ax.scatter(g.mid, g.width, s=26, color=c, edgecolor=SURFACE, linewidth=1, label=lbl, alpha=0.9)
ax.set_xlabel("Average quoted fare (Rs)"); ax.set_ylabel("Width of shown range (Rs)")
ax.set_title(f"Range width scales with the fare (rho = {rho:.2f})")
ax.legend(loc="upper left")
save(fig, "figS2_range_width")

with open(os.path.join(RES, "supplementary.json"), "w") as fh:
    json.dump(out, fh, indent=2)
print("Done - figures/supplementary/, results/supplementary.json")
