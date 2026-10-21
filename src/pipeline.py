"""
Ola fare audit (Varanasi) - corrected reanalysis pipeline
=========================================================

Data: 100 routes, each quoted at the same moment on 6 real accounts
(3 iOS, 3 Android) = 600 fare quotes. Every quote is a range "lo-hi".

Run from the repo root:
    pip install -r requirements.txt
    python src/pipeline.py

Writes figures to figures/, tables to tables/, numbers to results/results.json.

Stages
  0  Load data, build a long table (600 rows) and a route table (100 rows)
  1  Descriptive numbers (how often prices split, how big the gaps are)
  2  Hypothesis tests (OS effect, account effect, time-of-day effect)
  3  Regressions with route fixed effects (OS model and account model kept separate)
  4  MAIN RESULT: when prices split, is the cheapest quote or the highest quote elevated?
  5  ML check (XGBoost + SHAP), cross-validated by route so routes never leak
  6  Range-width check (is the shown range wider on split routes, once fare level is controlled?)
  7  Outlier routes (z-scores)
  8  Save all numbers

Fixes compared with the first version
  - Account test now compares accounts on the SAME route (Friedman), instead of
    pooling all routes (Kruskal-Wallis), which let trip length drown the signal.
  - OS and account are never in the same regression: each account has exactly one
    OS, so the OS coefficient in that model was not identifiable.
  - Range width is judged relative to fare level, at route level (n=100), not
    across 600 non-independent rows.
  - ML cross-validation groups by route; random K-fold put the same route in
    train and test and inflated R^2.
  - SHAP for "divergent" is reported with direction, not only as a magnitude.
"""

import json
import os
import re
import warnings
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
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
R = {}  # all reported numbers


def num(x, nd=4):
    """Plain float for JSON."""
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


# ── Figure style (validated reference palette, light mode) ──────────────────
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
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


def header(t):
    print("\n" + "=" * 64 + f"\n{t}\n" + "=" * 64)


# ═══════════════════════════════════════════════════════════════════════════
# STAGE 0 - load
# ═══════════════════════════════════════════════════════════════════════════
header("STAGE 0 - Load data")

DEVICES = {7: ("iOS", "iOS_1"), 8: ("iOS", "iOS_2"), 9: ("iOS", "iOS_3"),
           10: ("Android", "And_1"), 11: ("Android", "And_2"), 12: ("Android", "And_3")}
ACCOUNTS = ["iOS_1", "iOS_2", "iOS_3", "And_1", "And_2", "And_3"]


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
        rows.append(dict(route=r[0], hour=r[2].hour, pickup=r[4], dropoff=r[5],
                         dist=parse_km(r[6]), os=os_name, acc=acc,
                         lo=lo, hi=hi, mid=(lo + hi) / 2, width=hi - lo,
                         D=int(r[13] == "D")))
df = pd.DataFrame(rows)
df["ios"] = (df.os == "iOS").astype(int)

wide = df.pivot(index="route", columns="acc", values="mid")[ACCOUNTS]
rt = df.groupby("route").agg(dist=("dist", "first"), hour=("hour", "first"), D=("D", "first"),
                             mid=("mid", "mean"), minq=("mid", "min"), maxq=("mid", "max"),
                             width=("width", "mean")).reset_index()
rt["gap"] = rt.maxq - rt.minq
rt["rel_width"] = rt.width / rt.mid
rt["ios_avg"] = wide[ACCOUNTS[:3]].mean(1).values
rt["and_avg"] = wide[ACCOUNTS[3:]].mean(1).values

# The D/C label in the sheet should mean "the six quotes are not all identical".
n_quotes = df.groupby("route").apply(lambda g: g[["lo", "hi"]].drop_duplicates().shape[0])
label_ok = bool(((n_quotes > 1).astype(int).values == rt.D.values).all())
print(f"Rows: {len(df)} | routes: {len(rt)} | accounts: {df.acc.nunique()}")
print(f"D/C label matches the quotes on every route: {label_ok}")
R["data"] = dict(n_quotes=len(df), n_routes=len(rt), label_consistent=label_ok,
                 dist_km_range=[num(rt.dist.min(), 1), num(rt.dist.max(), 1)],
                 hours=sorted(int(h) for h in rt.hour.unique()))

# ═══════════════════════════════════════════════════════════════════════════
# STAGE 1 - descriptive
# ═══════════════════════════════════════════════════════════════════════════
header("STAGE 1 - Descriptive")

nD = int(rt.D.sum())
within_ios = wide[ACCOUNTS[:3]].max(1) - wide[ACCOUNTS[:3]].min(1)
within_and = wide[ACCOUNTS[3:]].max(1) - wide[ACCOUNTS[3:]].min(1)
gaps = rt.loc[rt.D == 1, "gap"]
pct_gap = (rt.gap / rt.minq * 100)[rt.D == 1]

print(f"Routes where the 6 quotes split: {nD}/100")
print(f"Every quote shown as a range: {(df.width > 0).all()} "
      f"(mean width Rs {df.width.mean():.0f}, {100 * (df.width / df.mid).mean():.0f}% of fare)")
print(f"Gap on split routes: median Rs {gaps.median():.0f}, mean Rs {gaps.mean():.0f}, max Rs {gaps.max():.0f}")
print(f"Gap as % of cheapest quote: median {pct_gap.median():.0f}%, mean {pct_gap.mean():.0f}%")
print(f"iOS phones disagree with each other on {(within_ios > 0).sum()} routes; "
      f"Android phones on {(within_and > 0).sum()}")

R["descriptive"] = dict(
    n_divergent=nD, n_convergent=100 - nD, all_quotes_are_ranges=bool((df.width > 0).all()),
    mean_range_width_rs=num(df.width.mean(), 1), mean_range_width_pct=num(100 * (df.width / df.mid).mean(), 1),
    gap_rs=dict(median=num(gaps.median(), 1), mean=num(gaps.mean(), 1), max=num(gaps.max(), 1),
                over_50=int((gaps > 50).sum()), over_100=int((gaps > 100).sum())),
    gap_pct_of_cheapest=dict(median=num(pct_gap.median(), 1), mean=num(pct_gap.mean(), 1)),
    routes_within_ios_disagree=int((within_ios > 0).sum()),
    routes_within_android_disagree=int((within_and > 0).sum()))

# Figure 1 - how often prices split, and where the disagreement sits
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw=dict(width_ratios=[1, 1.6]))
ax[0].bar(["All 6 agree", "Quotes split"], [100 - nD, nD], color=[BLUE, ORANGE], width=0.55)
for i, v in enumerate([100 - nD, nD]):
    ax[0].text(i, v + 1.5, str(v), ha="center", color=INK, fontweight="bold")
ax[0].set_ylabel("Routes"); ax[0].set_ylim(0, 70); ax[0].set_title("Same trip, same moment, 6 phones")
lab = ["iOS phones disagree\nwith each other", "Android phones disagree\nwith each other",
       "iOS average higher", "Android average higher"]
cross = (rt.ios_avg - rt.and_avg)[rt.D == 1]
vals = [(within_ios > 0).sum(), (within_and > 0).sum(), (cross > 0).sum(), (cross < 0).sum()]
ax[1].barh(lab[::-1], vals[::-1], color=INK2, height=0.55)
for y, v in enumerate(vals[::-1]):
    ax[1].text(v + 0.8, y, str(v), va="center", color=INK)
ax[1].set_xlabel("Routes"); ax[1].set_title("Splits happen inside each OS, not between them")
save(fig, "fig1_divergence_overview")

# Figure 2 - gap size on split routes
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.hist(gaps, bins=15, color=ORANGE, edgecolor=SURFACE, linewidth=2)
ax.axvline(gaps.median(), color=INK, lw=1.2, ls="--")
ax.text(gaps.median() + 4, ax.get_ylim()[1] * 0.9, f"median Rs {gaps.median():.0f}", color=INK)
ax.set_xlabel("Highest minus lowest quote on the route (Rs)"); ax.set_ylabel("Routes")
ax.set_title(f"Size of the price split on the {nD} split routes")
save(fig, "fig2_gap_magnitude")

# ═══════════════════════════════════════════════════════════════════════════
# STAGE 2 - tests
# ═══════════════════════════════════════════════════════════════════════════
header("STAGE 2 - Hypothesis tests")

# 2a OS: route-paired comparison of iOS average vs Android average
w = stats.wilcoxon(rt.ios_avg, rt.and_avg)
d_os = rt.ios_avg - rt.and_avg
print(f"2a OS (Wilcoxon, route-paired): iOS - Android = Rs {d_os.mean():.2f}, p = {w.pvalue:.4f}")
nz = d_os[(rt.D == 1) & (d_os != 0)]
sign = stats.binomtest(int((nz > 0).sum()), len(nz), 0.5)
print(f"   Direction on split routes: iOS higher {(nz > 0).sum()} vs Android higher {(nz < 0).sum()}, p = {sign.pvalue:.3f}")

# 2b Account: Friedman test, each route is its own block
fr = stats.friedmanchisquare(*[wide[a] for a in ACCOUNTS])
dev = wide.sub(wide.mean(1), axis=0)
w2 = wide.drop(columns="iOS_2")
fr2 = stats.friedmanchisquare(*[w2[a] for a in w2])
kendall_w = fr.statistic / (len(wide) * (len(ACCOUNTS) - 1))
print(f"2b Accounts (Friedman, blocked by route): p = {fr.pvalue:.2e}, Kendall's W = {kendall_w:.3f}")
print(f"   Without iOS_2: p = {fr2.pvalue:.4f}")
print("   Average distance from route mean (Rs): " +
      ", ".join(f"{a} {dev[a].mean():+.1f}" for a in ACCOUNTS))

# Post-hoc pairwise Wilcoxon, Holm-corrected
pairs = []
for a, b in combinations(ACCOUNTS, 2):
    diff = wide[a] - wide[b]
    p = stats.wilcoxon(wide[a], wide[b]).pvalue if (diff != 0).any() else 1.0
    pairs.append(dict(a=a, b=b, mean_diff_rs=diff.mean(), p_raw=p))
pairs = pd.DataFrame(pairs).sort_values("p_raw").reset_index(drop=True)
m = len(pairs)
pairs["p_holm"] = np.minimum(1, np.maximum.accumulate((m - pairs.index) * pairs.p_raw))
pairs.round(4).to_csv(os.path.join(TAB, "account_pairwise_tests.csv"), index=False)
print(f"   Pairwise differences significant after Holm correction: {(pairs.p_holm < 0.05).sum()}/{m}")
print(pairs[pairs.p_holm < 0.05][["a", "b", "mean_diff_rs", "p_holm"]].round(3).to_string(index=False))

# 2c Time of day: Fisher-style check is not possible for 8x2; use chi-square + permutation p
ct = pd.crosstab(rt.hour, rt.D)
chi2, p_chi, _, exp = stats.chi2_contingency(ct)
rng = np.random.default_rng(SEED)
perm = [stats.chi2_contingency(pd.crosstab(rt.hour, rng.permutation(rt.D.values)))[0] for _ in range(5000)]
p_perm = (np.sum(np.array(perm) >= chi2) + 1) / 5001
print(f"2c Hour vs split (chi-square): p = {p_chi:.3f}, permutation p = {p_perm:.3f} "
      f"(smallest expected cell {exp.min():.1f}, so trust the permutation p)")

R["tests"] = dict(
    os=dict(test="Wilcoxon signed-rank, route-paired", mean_ios_minus_android_rs=num(d_os.mean(), 2),
            p=num(w.pvalue), sign_test_split_routes=dict(ios_higher=int((nz > 0).sum()),
                                                         android_higher=int((nz < 0).sum()), p=num(sign.pvalue))),
    accounts=dict(test="Friedman, blocked by route", p=num(fr.pvalue, 10), kendall_w=num(kendall_w),
                  p_without_iOS_2=num(fr2.pvalue, 6),
                  mean_dev_from_route_mean_rs={a: num(dev[a].mean(), 2) for a in ACCOUNTS},
                  n_pairs_significant_holm=int((pairs.p_holm < 0.05).sum())),
    hour=dict(test="chi-square with permutation p", p_chi2=num(p_chi), p_permutation=num(p_perm),
              split_rate_by_hour={int(h): num(rt[rt.hour == h].D.mean(), 2) for h in sorted(rt.hour.unique())}))

# Figure 3 - account effect, same-route comparison
fig, ax = plt.subplots(figsize=(7, 3.6))
means = dev.mean()
se = dev.std() / np.sqrt(len(dev))
cols = [ORANGE if a.startswith("iOS") else BLUE for a in ACCOUNTS]
ax.bar(ACCOUNTS, means, yerr=1.96 * se, color=cols, width=0.55, capsize=3, ecolor=INK2)
ax.axhline(0, color=INK2, lw=0.8)
ax.set_ylabel("Rs above / below the route average")
ax.set_title(f"Accounts get different prices for the same trip (Friedman p = {fr.pvalue:.1e})")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=ORANGE, label="iOS account"), Patch(color=BLUE, label="Android account")],
          loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.12))
save(fig, "fig3_account_effect")

# ═══════════════════════════════════════════════════════════════════════════
# STAGE 3 - regressions
# ═══════════════════════════════════════════════════════════════════════════
header("STAGE 3 - Regressions (route fixed effects, SEs clustered by route)")
# Route fixed effects absorb distance, hour, and location: each route was quoted once.
clu = dict(cov_type="cluster", cov_kwds={"groups": df.route})
m_os = smf.ols("mid ~ C(route) + ios", data=df).fit(**clu)
m_acc = smf.ols("mid ~ C(route) + C(acc, Treatment('And_1'))", data=df).fit(**clu)
m_os_log = smf.ols("np.log(mid) ~ C(route) + ios", data=df).fit(**clu)
f_acc = m_acc.f_test(" , ".join(f"C(acc, Treatment('And_1'))[T.{a}] = 0" for a in ACCOUNTS if a != "And_1"))
print(f"3a OS model:      iOS effect = Rs {m_os.params['ios']:+.2f} (p = {m_os.pvalues['ios']:.3f}); "
      f"in % terms {100 * (np.exp(m_os_log.params['ios']) - 1):+.1f}%")
print(f"3b Account model: joint test of account effects p = {float(f_acc.pvalue):.2e} "
      "(OS left out on purpose: it is fully determined by account)")
acc_coef = {k.split("T.")[1].rstrip("]"): (m_acc.params[k], m_acc.pvalues[k])
            for k in m_acc.params.index if "acc" in k}
for a, (c, p) in acc_coef.items():
    print(f"   {a} vs And_1: Rs {c:+.2f} (p = {p:.3f})")
with open(os.path.join(TAB, "regressions.txt"), "w") as fh:
    fh.write("Model 3a: mid ~ route FE + iOS (SE clustered by route)\n")
    fh.write(m_os.summary().tables[1].as_text().split("\n")[0] + "\n")
    fh.write(f"iOS: coef {m_os.params['ios']:.3f}, se {m_os.bse['ios']:.3f}, p {m_os.pvalues['ios']:.4f}\n\n")
    fh.write("Model 3b: mid ~ route FE + account (baseline And_1, SE clustered by route)\n")
    for a, (c, p) in acc_coef.items():
        fh.write(f"{a}: coef {c:.3f}, p {p:.4f}\n")
    fh.write(f"Joint F-test of account effects: p {float(f_acc.pvalue):.3e}\n")
R["regressions"] = dict(
    os_model=dict(ios_coef_rs=num(m_os.params["ios"], 2), p=num(m_os.pvalues["ios"]),
                  ios_effect_pct=num(100 * (np.exp(m_os_log.params["ios"]) - 1), 2)),
    account_model=dict(joint_p=num(float(f_acc.pvalue), 10),
                       coef_vs_And_1={a: dict(rs=num(c, 2), p=num(p)) for a, (c, p) in acc_coef.items()}))

# ═══════════════════════════════════════════════════════════════════════════
# STAGE 4 - MAIN RESULT: cheapest vs highest quote on split routes
# ═══════════════════════════════════════════════════════════════════════════
header("STAGE 4 - Main result: which quote is elevated when prices split?")
# Compare split and non-split routes of similar length and hour.
print(f"Distance: split routes {rt[rt.D == 1].dist.mean():.1f} km vs others {rt[rt.D == 0].dist.mean():.1f} km "
      f"(Mann-Whitney p = {stats.mannwhitneyu(rt[rt.D == 1].dist, rt[rt.D == 0].dist).pvalue:.3f})")


def split_effect(col, data):
    f = smf.ols(f"np.log({col}) ~ np.log(dist) + C(hour) + D", data=data).fit(cov_type="HC3")
    return 100 * (np.exp(f.params["D"]) - 1), f.pvalues["D"], f


boot = {"minq": [], "maxq": [], "mid": []}
for _ in range(2000):
    s = rt.sample(len(rt), replace=True, random_state=rng.integers(1e9))
    if s.D.nunique() < 2:
        continue
    for col in boot:
        try:
            boot[col].append(split_effect(col, s)[0])
        except Exception:
            pass

main = {}
for col, name in [("minq", "cheapest quote"), ("mid", "average quote"), ("maxq", "highest quote")]:
    eff, p, fit = split_effect(col, rt)
    lo, hi = np.percentile(boot[col], [2.5, 97.5])
    main[col] = dict(effect_pct=num(eff, 1), ci95=[num(lo, 1), num(hi, 1)], p=num(p))
    print(f"  {name:15s}: {eff:+.1f}% on split routes  (95% CI {lo:+.1f}% to {hi:+.1f}%, p = {p:.4f})")

cheap = wide[rt.set_index("route").D == 1].idxmin(1).value_counts().reindex(ACCOUNTS, fill_value=0)
high = wide[rt.set_index("route").D == 1].idxmax(1).value_counts().reindex(ACCOUNTS, fill_value=0)
print("  Times each account had the cheapest / highest quote on split routes:")
print("   " + ", ".join(f"{a} {cheap[a]}/{high[a]}" for a in ACCOUNTS))
R["main_result"] = dict(
    description="Effect of being a split route on each quote, controlling log distance and hour (HC3 SE), "
                "bootstrap 95% CI over routes (2000 resamples)",
    **main, cheapest_count=cheap.to_dict(), highest_count=high.to_dict())

# Figure 4 - main result: fare per km for cheapest and highest quote
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for i, (col, title) in enumerate([("minq", "Cheapest of the 6 quotes"), ("maxq", "Highest of the 6 quotes")]):
    for d, c, lbl in [(0, BLUE, "All 6 agree"), (1, ORANGE, "Quotes split")]:
        s = rt[rt.D == d]
        ax[i].scatter(s.dist, s[col], s=26, color=c, edgecolor=SURFACE, linewidth=1, label=lbl, alpha=0.9)
        xs = np.linspace(rt.dist.min(), rt.dist.max(), 50)
        b = np.polyfit(np.log(s.dist), np.log(s[col]), 1)
        ax[i].plot(xs, np.exp(np.polyval(b, np.log(xs))), color=c, lw=2)
    ax[i].set_xscale("log"); ax[i].set_yscale("log")
    ax[i].set_xlabel("Trip distance (km, log scale)"); ax[i].set_ylabel("Quoted fare midpoint (Rs, log scale)")
    e = main[col]
    ax[i].set_title(f"{title}: {e['effect_pct']:+.0f}% on split routes "
                    f"(CI {e['ci95'][0]:+.0f} to {e['ci95'][1]:+.0f}%)")
ax[0].legend(loc="upper left")
save(fig, "fig4_main_result_min_vs_max")

# ═══════════════════════════════════════════════════════════════════════════
# STAGE 5 - ML check
# ═══════════════════════════════════════════════════════════════════════════
header("STAGE 5 - ML check (XGBoost + SHAP, grouped by route)")
import shap
import xgboost as xgb
from sklearn.model_selection import GroupKFold, KFold, cross_val_score

df["acc_code"] = df.acc.map({a: i for i, a in enumerate(ACCOUNTS)})
y = df.mid.values
xgb_kw = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
              colsample_bytree=0.8, random_state=SEED, verbosity=0)
sets = {"with range width (leaks)": ["dist", "hour", "ios", "acc_code", "D", "width"],
        "without range width": ["dist", "hour", "ios", "acc_code", "D"]}
ml = {}
for name, feats in sets.items():
    X = df[feats].values
    r2_random = cross_val_score(xgb.XGBRegressor(**xgb_kw), X, y,
                                cv=KFold(5, shuffle=True, random_state=SEED), scoring="r2").mean()
    r2_group = cross_val_score(xgb.XGBRegressor(**xgb_kw), X, y,
                               cv=GroupKFold(5), groups=df.route, scoring="r2").mean()
    ml[name] = dict(features=feats, r2_random_kfold=num(r2_random), r2_grouped_by_route=num(r2_group))
    print(f"  {name:26s}: R2 random K-fold {r2_random:.3f} | grouped by route {r2_group:.3f}")

feats = sets["without range width"]
model = xgb.XGBRegressor(**xgb_kw).fit(df[feats], y)
sv = shap.TreeExplainer(model)(df[feats])
imp = pd.Series(np.abs(sv.values).mean(0), index=feats).sort_values(ascending=False)
d_idx = feats.index("D")
shap_D_dir = sv.values[df.D == 1, d_idx].mean() - sv.values[df.D == 0, d_idx].mean()
print("  Mean |SHAP| (Rs): " + ", ".join(f"{k} {v:.1f}" for k, v in imp.items()))
print(f"  Direction for 'split route': +Rs {shap_D_dir:.1f} on split vs non-split rows")
ml["shap_mean_abs_rs"] = {k: num(v, 2) for k, v in imp.items()}
ml["shap_split_route_direction_rs"] = num(shap_D_dir, 2)
R["ml"] = ml

nice = {"dist": "Distance", "hour": "Hour", "ios": "iOS (vs Android)", "acc_code": "Account", "D": "Split route"}
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.barh([nice[k] for k in imp.index[::-1]], imp.values[::-1], color=BLUE, height=0.55)
for yy, v in enumerate(imp.values[::-1]):
    ax.text(v + 1, yy, f"Rs {v:.0f}", va="center", color=INK)
ax.set_xlabel("Average effect on predicted fare, mean |SHAP| (Rs)")
ax.set_title("What drives the fare (range width removed to avoid leakage)")
save(fig, "fig5_shap_importance")

# ═══════════════════════════════════════════════════════════════════════════
# STAGE 6 - range width check
# ═══════════════════════════════════════════════════════════════════════════
header("STAGE 6 - Is the shown range wider on split routes?")
rho = stats.spearmanr(rt.width, rt.mid).correlation
mw = stats.mannwhitneyu(rt[rt.D == 1].rel_width, rt[rt.D == 0].rel_width)
fw = smf.ols("np.log(width) ~ np.log(mid) + D", data=rt).fit(cov_type="HC3")
print(f"  Range width tracks fare level: Spearman rho = {rho:.2f}")
print(f"  Width as % of fare: split {100 * rt[rt.D == 1].rel_width.mean():.1f}% vs "
      f"others {100 * rt[rt.D == 0].rel_width.mean():.1f}% (Mann-Whitney p = {mw.pvalue:.3f})")
print(f"  log width ~ log fare + split: split effect {100 * (np.exp(fw.params['D']) - 1):+.1f}% (p = {fw.pvalues['D']:.3f})")
R["range_width"] = dict(spearman_width_vs_fare=num(rho, 3),
                        rel_width_pct=dict(split=num(100 * rt[rt.D == 1].rel_width.mean(), 2),
                                           other=num(100 * rt[rt.D == 0].rel_width.mean(), 2)),
                        mannwhitney_p=num(mw.pvalue),
                        split_effect_pct_controlling_fare=num(100 * (np.exp(fw.params["D"]) - 1), 1),
                        p=num(fw.pvalues["D"]))

fig, ax = plt.subplots(figsize=(6, 3.6))
for d, c, lbl in [(0, BLUE, "All 6 agree"), (1, ORANGE, "Quotes split")]:
    s = rt[rt.D == d]
    ax.scatter(s.mid, s.width, s=26, color=c, edgecolor=SURFACE, linewidth=1, label=lbl, alpha=0.9)
ax.set_xlabel("Average quoted fare (Rs)"); ax.set_ylabel("Width of shown range (Rs)")
ax.set_title(f"Range width just scales with fare (rho = {rho:.2f})")
ax.legend(loc="upper left")
save(fig, "fig6_range_width")

# ═══════════════════════════════════════════════════════════════════════════
# STAGE 7 - outlier routes
# ═══════════════════════════════════════════════════════════════════════════
header("STAGE 7 - Outlier routes")
rt["gap_pct"] = rt.gap / rt.minq * 100
rt["z"] = stats.zscore(rt.gap_pct)
out = rt[rt.z > 2].sort_values("gap_pct", ascending=False)
info = df.groupby("route")[["pickup", "dropoff"]].first()
out = out.join(info, on="route")
out[["route", "pickup", "dropoff", "dist", "hour", "minq", "maxq", "gap", "gap_pct", "z"]].round(2).to_csv(
    os.path.join(TAB, "outlier_routes.csv"), index=False)
print(f"  Routes with an unusually large split (z > 2 on % gap): {len(out)}")
print(out[["route", "dist", "hour", "minq", "maxq", "gap_pct"]].round(1).to_string(index=False))
R["outliers"] = dict(n=len(out), routes=[int(x) for x in out.route])

# ═══════════════════════════════════════════════════════════════════════════
# STAGE 8 - save
# ═══════════════════════════════════════════════════════════════════════════
rt.round(3).to_csv(os.path.join(TAB, "route_level_data.csv"), index=False)
with open(os.path.join(RES, "results.json"), "w") as fh:
    json.dump(R, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
header("Done - results/results.json, figures/, tables/")
