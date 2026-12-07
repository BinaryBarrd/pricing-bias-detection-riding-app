"""
Ola fare audit (Varanasi, June 2025) - main analysis
====================================================

Data: 100 routes. Each route was quoted at about the same moment on 6 real
accounts (3 iOS, 3 Android): 600 fare quotes. Every quote is a range "lo-hi";
we use its midpoint.

Run from the repo root:
    pip install -r requirements.txt
    python src/pipeline.py

Writes figures/, tables/ and results/results.json.

Stages
  0  Load the data
  1  How often quotes split, and by how much (overall and per day)
  2  iPhone vs Android, same route and moment (overall and per day)
  3  One iPhone vs one Android: the 9 possible pairs
  4  Accounts and quote levels on split routes, per day
  5  Save tables and results
"""

import json
import os
import re
import warnings
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.patches import Patch
from openpyxl import load_workbook
from scipy import stats

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "observations.xlsx")
FIG = os.path.join(ROOT, "figures")
TAB = os.path.join(ROOT, "tables")
RES = os.path.join(ROOT, "results")
for d in (FIG, TAB, RES):
    os.makedirs(d, exist_ok=True)

SEED = 42
N_BOOT = 10_000
rng = np.random.default_rng(SEED)
R = {}  # every reported number


def num(x, nd=4):
    if x is None:
        return None
    x = float(x)
    return None if np.isnan(x) else round(x, nd)


def pct(log_ratio):
    """log ratio -> percent difference"""
    return 100 * (np.exp(log_ratio) - 1)


def header(t):
    print("\n" + "=" * 64 + f"\n{t}\n" + "=" * 64)


# ── Figure style (validated reference palette, light mode) ──────────────────
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#a8a7a1", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"  [figure] {name}")


# ═══════════════════════════════════════════════════════════════════════════
# STAGE 0 - load
# ═══════════════════════════════════════════════════════════════════════════
header("STAGE 0 - Load data")

DEVICES = {7: ("iOS", "iOS_1"), 8: ("iOS", "iOS_2"), 9: ("iOS", "iOS_3"),
           10: ("Android", "And_1"), 11: ("Android", "And_2"), 12: ("Android", "And_3")}
IOS = ["iOS_1", "iOS_2", "iOS_3"]
AND = ["And_1", "And_2", "And_3"]
ACCOUNTS = IOS + AND


def parse_fare(v):
    s = str(v).replace("₹", "").replace(",", "").strip()
    if "-" in s:
        lo, hi = (float(p) for p in s.split("-")[:2])
    else:
        lo = hi = float(s)
    return lo, hi


def parse_km(v):
    m = re.search(r"([\d.]+)", str(v))
    return float(m.group(1)) if m else np.nan


rows = []
for r in list(load_workbook(DATA, read_only=True).active.iter_rows(values_only=True))[3:]:
    if not isinstance(r[0], int):
        continue
    for col, (os_name, acc) in DEVICES.items():
        lo, hi = parse_fare(r[col])
        rows.append(dict(route=r[0], date=r[1].date(), hour=r[2].hour, dist=parse_km(r[6]),
                         os=os_name, acc=acc, lo=lo, hi=hi, mid=(lo + hi) / 2,
                         split=int(r[13] == "D")))
df = pd.DataFrame(rows)
df["day"] = pd.to_datetime(df.date).dt.strftime("%d %b")
DAYS = sorted(df.day.unique(), key=lambda d: pd.to_datetime(d + " 2025"))

wide = df.pivot(index="route", columns="acc", values="mid")[ACCOUNTS]
rt = df.groupby("route").agg(day=("day", "first"), hour=("hour", "first"), dist=("dist", "first"),
                             split=("split", "first"), minq=("mid", "min"), maxq=("mid", "max"),
                             mid=("mid", "mean"))
rt["ios_avg"] = wide[IOS].mean(axis=1)
rt["and_avg"] = wide[AND].mean(axis=1)
rt["gap_pct"] = 100 * (rt.maxq - rt.minq) / rt.minq
rt["log_ios_and"] = np.log(rt.ios_avg / rt.and_avg)

n_quotes = df.groupby("route").apply(lambda g: g[["lo", "hi"]].drop_duplicates().shape[0])
label_ok = bool(((n_quotes > 1).astype(int) == rt.split).all())
print(f"Quotes: {len(df)} | routes: {len(rt)} | days: {', '.join(DAYS)}")
print(f"Split label matches the quotes on every route: {label_ok}")
R["data"] = dict(n_quotes=len(df), n_routes=len(rt), label_consistent=label_ok,
                 routes_per_day={d: int((rt.day == d).sum()) for d in DAYS},
                 dist_km_range=[num(rt.dist.min(), 1), num(rt.dist.max(), 1)])

# ═══════════════════════════════════════════════════════════════════════════
# STAGE 1 - how often quotes split, and by how much
# ═══════════════════════════════════════════════════════════════════════════
header("STAGE 1 - Quote splits")

within_ios = (wide[IOS].max(axis=1) - wide[IOS].min(axis=1)) > 0
within_and = (wide[AND].max(axis=1) - wide[AND].min(axis=1)) > 0


def split_summary(g):
    s = g[g.split == 1]
    return dict(routes=len(g), split_routes=int(g.split.sum()), split_rate=num(g.split.mean(), 3),
                median_gap_pct=num(s.gap_pct.median(), 1) if len(s) else None,
                mean_gap_pct=num(s.gap_pct.mean(), 1) if len(s) else None,
                max_gap_rs=num((s.maxq - s.minq).max(), 1) if len(s) else None)


day_rows = {d: split_summary(rt[rt.day == d]) for d in DAYS}
day_rows["All"] = split_summary(rt)
for d, v in day_rows.items():
    print(f"  {d:7s}: {v['split_routes']:2d}/{v['routes']:3d} routes split | median gap {v['median_gap_pct']}%")
print(f"  iOS phones disagree with each other on {within_ios.sum()} routes; Android on {within_and.sum()}")
print(f"  Every quote shown as a range: {(df.hi > df.lo).all()} "
      f"(mean width Rs {(df.hi - df.lo).mean():.0f}, {100 * ((df.hi - df.lo) / df.mid).mean():.0f}% of fare)")
R["splits"] = dict(by_day=day_rows,
                   routes_ios_phones_disagree=int(within_ios.sum()),
                   routes_android_phones_disagree=int(within_and.sum()),
                   all_quotes_are_ranges=bool((df.hi > df.lo).all()),
                   mean_range_width_rs=num((df.hi - df.lo).mean(), 1))

# Figure 1 - overview
nS = int(rt.split.sum())
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw=dict(width_ratios=[1, 1.6]))
ax[0].bar(["All 6 agree", "Quotes split"], [100 - nS, nS], color=[BLUE, ORANGE], width=0.55)
for i, v in enumerate([100 - nS, nS]):
    ax[0].text(i, v + 1.5, str(v), ha="center", color=INK, fontweight="bold")
ax[0].set_ylabel("Routes"); ax[0].set_ylim(0, 70)
ax[0].set_title("Same trip, same moment, 6 phones")
cross = (rt.ios_avg - rt.and_avg)[rt.split == 1]
labels = ["iOS phones disagree\nwith each other", "Android phones disagree\nwith each other",
          "iOS average higher", "Android average higher"]
vals = [int(within_ios.sum()), int(within_and.sum()), int((cross > 0).sum()), int((cross < 0).sum())]
ax[1].barh(labels[::-1], vals[::-1], color=INK2, height=0.55)
for y, v in enumerate(vals[::-1]):
    ax[1].text(v + 0.8, y, str(v), va="center", color=INK)
ax[1].set_xlabel("Routes"); ax[1].set_title("Splits happen within each OS, not between them")
save(fig, "fig1_overview")

# Figure 2 - splits by day
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
rates = [100 * day_rows[d]["split_rate"] for d in DAYS]
gaps = [day_rows[d]["median_gap_pct"] for d in DAYS]
ax[0].bar(DAYS, rates, color=ORANGE, width=0.5)
for i, (v, d) in enumerate(zip(rates, DAYS)):
    ax[0].text(i, v + 2, f"{v:.0f}%\n({day_rows[d]['split_routes']}/{day_rows[d]['routes']})",
               ha="center", color=INK, fontsize=9)
ax[0].set_ylim(0, 100); ax[0].set_ylabel("Routes where quotes split (%)")
ax[0].set_title("How often quotes split")
ax[1].bar(DAYS, gaps, color=ORANGE, width=0.5)
for i, v in enumerate(gaps):
    ax[1].text(i, v + 1.5, f"{v:.0f}%", ha="center", color=INK, fontsize=9)
ax[1].set_ylim(0, max(gaps) * 1.25); ax[1].set_ylabel("Median gap on split routes (% of cheapest)")
ax[1].set_title("How big the split was")
save(fig, "fig2_splits_by_day")

# ═══════════════════════════════════════════════════════════════════════════
# STAGE 2 - iPhone vs Android
# ═══════════════════════════════════════════════════════════════════════════
header("STAGE 2 - iPhone vs Android (route-paired)")


def boot_ci(x, n=N_BOOT):
    x = np.asarray(x)
    means = rng.choice(x, (n, len(x))).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


ios_rows = []
for label, g in [("All", rt)] + [(d, rt[rt.day == d]) for d in DAYS]:
    lo, hi = boot_ci(g.log_ios_and)
    p = stats.wilcoxon(g.ios_avg, g.and_avg).pvalue
    ios_rows.append(dict(days=label, routes=len(g), ios_vs_android_pct=num(pct(g.log_ios_and.mean()), 2),
                         ci95_low=num(pct(lo), 2), ci95_high=num(pct(hi), 2), wilcoxon_p=num(p)))
    print(f"  {label:7s} n={len(g):3d}: iPhone vs Android {pct(g.log_ios_and.mean()):+.1f}% "
          f"(95% CI {pct(lo):+.1f}% to {pct(hi):+.1f}%), Wilcoxon p = {p:.4f}")
ios_tab = pd.DataFrame(ios_rows)
ios_tab.to_csv(os.path.join(TAB, "iphone_vs_android.csv"), index=False)

d_split = (rt.ios_avg - rt.and_avg)[(rt.split == 1) & (rt.ios_avg != rt.and_avg)]
sign = stats.binomtest(int((d_split > 0).sum()), len(d_split), 0.5)
print(f"  Split routes: iPhone average higher on {(d_split > 0).sum()}, Android on {(d_split < 0).sum()} "
      f"(sign test p = {sign.pvalue:.3f})")
R["iphone_vs_android"] = dict(
    method="Route-level ratio of the mean iPhone quote to the mean Android quote; "
           f"bootstrap 95% CI over routes ({N_BOOT} resamples); Wilcoxon signed-rank test",
    results=ios_rows,
    split_routes_direction=dict(iphone_higher=int((d_split > 0).sum()),
                                android_higher=int((d_split < 0).sum()), sign_test_p=num(sign.pvalue)))

# Figure 3 - iPhone vs Android with CIs
fig, ax = plt.subplots(figsize=(7, 3.2))
labels = [f"{r['days']} ({r['routes']} routes)" for r in ios_rows][::-1]
for y, r in enumerate(ios_rows[::-1]):
    ax.plot([r["ci95_low"], r["ci95_high"]], [y, y], color=INK2, lw=2, solid_capstyle="round")
    ax.plot(r["ios_vs_android_pct"], y, "o", ms=8, color=INK if r["days"] == "All" else INK2,
            markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.text(r["ci95_high"] + 0.25, y, f"{r['ios_vs_android_pct']:+.1f}%", va="center", color=INK, fontsize=9)
ax.axvline(0, color=MUTED, lw=1, ls="--")
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
ax.set_xlim(min(r["ci95_low"] for r in ios_rows) - 0.5, max(r["ci95_high"] for r in ios_rows) + 1.5)
ax.set_xlabel("iPhone vs Android quote, same route and moment (%, 95% CI)\n"
              "← Android dearer        iPhone dearer →")
ax.set_title("No iPhone premium")
save(fig, "fig3_iphone_vs_android")

# ═══════════════════════════════════════════════════════════════════════════
# STAGE 3 - one iPhone vs one Android: the 9 pairs
# ═══════════════════════════════════════════════════════════════════════════
header("STAGE 3 - Single-pair comparisons")
pair_rows = []
for i, a in product(IOS, AND):
    diff = wide[i] - wide[a]
    p = stats.wilcoxon(wide[i], wide[a]).pvalue if (diff != 0).any() else 1.0
    lo, hi = boot_ci(diff)
    verdict = ("iPhone pays more" if p < 0.05 and diff.mean() > 0 else
               "Android pays more" if p < 0.05 and diff.mean() < 0 else "No difference")
    pair_rows.append(dict(iphone=i, android=a, mean_diff_rs=num(diff.mean(), 2), ci95_low=num(lo, 2),
                          ci95_high=num(hi, 2), iphone_dearer_routes=int((diff > 0).sum()),
                          android_dearer_routes=int((diff < 0).sum()), wilcoxon_p=num(p), verdict=verdict))
pairs = pd.DataFrame(pair_rows).sort_values("mean_diff_rs", ascending=False).reset_index(drop=True)
pairs.to_csv(os.path.join(TAB, "phone_pairs.csv"), index=False)
print(pairs[["iphone", "android", "mean_diff_rs", "wilcoxon_p", "verdict"]].to_string(index=False))
counts = pairs.verdict.value_counts().to_dict()
print("  Verdicts:", counts)
R["phone_pairs"] = dict(method="Each iPhone account vs each Android account on the same 100 routes; "
                               "Wilcoxon signed-rank test (p < 0.05); bootstrap 95% CI of the mean difference",
                        verdict_counts=counts, pairs=pair_rows)

# Figure 4 - the 9 pairs (main figure)
colors = {"iPhone pays more": ORANGE, "Android pays more": BLUE, "No difference": MUTED}
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for y, r in pairs.iloc[::-1].reset_index(drop=True).iterrows():
    c = colors[r.verdict]
    ax.plot([r.ci95_low, r.ci95_high], [y, y], color=c, lw=2.5, solid_capstyle="round")
    ax.plot(r.mean_diff_rs, y, "o", ms=8, color=c, markeredgecolor=SURFACE, markeredgewidth=1.5)
ax.axvline(0, color=MUTED, lw=1, ls="--")
ax.set_yticks(range(len(pairs)))
ax.set_yticklabels([f"{r.iphone} vs {r.android}" for r in pairs.iloc[::-1].itertuples()])
ax.set_xlabel("iPhone minus Android quote, same trip and moment (Rs, 95% CI)")
ax.set_title("One iPhone vs one Android: the answer depends on which two phones")
ax.legend(handles=[Patch(color=colors[k], label=f"{k} ({counts.get(k, 0)})") for k in colors],
          loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
save(fig, "fig4_phone_pairs")

# ═══════════════════════════════════════════════════════════════════════════
# STAGE 4 - accounts and quote levels on split routes, per day
# ═══════════════════════════════════════════════════════════════════════════
header("STAGE 4 - Accounts and quote levels per day")
acc_rows, level_rows = [], []
groups = [("All", rt.index)] + [(d, rt.index[rt.day == d]) for d in DAYS]
for label, idx in groups:
    w = wide.loc[idx]
    fr = stats.friedmanchisquare(*[w[a] for a in ACCOUNTS]).pvalue
    dev = w.sub(w.mean(axis=1), axis=0).mean()
    sp = rt.loc[idx]
    cheap = w[sp.split == 1].idxmin(axis=1).value_counts().reindex(ACCOUNTS, fill_value=0)
    acc_rows.append(dict(days=label, routes=len(idx), friedman_p=float(f"{fr:.3g}"),
                         **{f"{a}_dev_rs": num(dev[a], 1) for a in ACCOUNTS},
                         **{f"{a}_cheapest_on_split": int(cheap[a]) for a in ACCOUNTS}))
    # quote levels on split vs other routes, same distance and hour
    row = dict(days=label, routes=len(idx))
    if sp.split.nunique() == 2:
        f_hour = " + C(hour)" if sp.hour.nunique() > 1 else ""
        for col, name in [("minq", "cheapest"), ("maxq", "highest")]:
            fit = smf.ols(f"np.log({col}) ~ np.log(dist){f_hour} + split", data=sp).fit(cov_type="HC3")
            row[f"{name}_quote_pct"] = num(pct(fit.params["split"]), 1)
            row[f"{name}_quote_p"] = num(fit.pvalues["split"])
    level_rows.append(row)
    print(f"  {label:7s}: accounts differ p = {fr:.2g} | "
          f"highest quote on split routes {row.get('highest_quote_pct')}% (p = {row.get('highest_quote_p')}) | "
          f"cheapest {row.get('cheapest_quote_pct')}%")
acc_tab = pd.DataFrame(acc_rows)
acc_tab.to_csv(os.path.join(TAB, "accounts_by_day.csv"), index=False)
lvl_tab = pd.DataFrame(level_rows)
lvl_tab.to_csv(os.path.join(TAB, "quote_levels_by_day.csv"), index=False)
R["accounts_by_day"] = dict(method="Friedman test across the 6 accounts, routes as blocks; "
                                   "mean deviation from the route average (Rs)", results=acc_rows)
R["quote_levels_by_day"] = dict(method="OLS of log quote on log distance (+ hour) and a split-route flag, "
                                       "HC3 errors; effect in %", results=level_rows)

# ═══════════════════════════════════════════════════════════════════════════
# STAGE 5 - save
# ═══════════════════════════════════════════════════════════════════════════
pd.DataFrame(day_rows).T.rename_axis("days").to_csv(os.path.join(TAB, "splits_by_day.csv"))
rt.drop(columns="log_ios_and").round(3).to_csv(os.path.join(TAB, "route_level_data.csv"))
with open(os.path.join(RES, "results.json"), "w") as fh:
    json.dump(R, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
header("Done - figures/, tables/, results/results.json")
