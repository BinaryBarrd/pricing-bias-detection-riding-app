## 1 Box-plot of fares by OS (with median labels, outliers hidden only on display)

```python
import matplotlib.pyplot as plt

# Compute medians once on the full data
meds = tidy.groupby("os")["price"].median().round(2)

plt.figure(figsize=(8,6))
ax = tidy.boxplot(column="price", by="os", grid=False, showfliers=False,
                  patch_artist=True, boxprops=dict(facecolor="#a6cee3", alpha=0.7))
plt.suptitle("")
plt.title("Fare Distribution by OS (medians annotated; outliers hidden)")
plt.ylabel("₹ fare")
plt.ylim(0, tidy["price"].quantile(0.95))          # visual zoom only

# Add ₹-labels
for i, os in enumerate(["Android", "iOS"], start=1):
    y = meds[os]
    plt.text(i, y+5, f"₹{y}", ha="center", va="bottom",
             fontweight="bold", color="darkred")

plt.show()
```

--- <br><br>

## 2 Histogram of **max–min price gaps** across the six devices

```python
import numpy as np

gap = raw[price_cols].max(axis=1) - raw[price_cols].min(axis=1)

plt.figure(figsize=(8,5))
plt.hist(gap.dropna(), bins=20, edgecolor="k")
plt.title("Histogram of Price Gaps (max–min across 6 devices)")
plt.xlabel("₹ gap")
plt.ylabel("Count")
plt.show()
```

--- <br><br>

## 3 **Slope plot** – paired Android vs iOS means for divergent rows

```python
plt.figure(figsize=(7,6))
d_rows = raw[raw["State"].str.upper()=="D"]       # or 'state' if already lower-case
for _, r in d_rows.iterrows():
    a = r[["price_android1","price_android2","price_android3"]].mean()
    i = r[["price_ios1","price_ios2","price_ios3"]].mean()
    color = "#007acc" if i<a else "#d62728"        # blue = Android>iOS, red = iOS>Android
    plt.plot([0,1], [a,i], marker="o", color=color, alpha=0.8)

plt.xticks([0,1], ["Android mean", "iOS mean"])
plt.title("Paired Android vs iOS Fare per Divergent Observation")
plt.ylabel("₹ fare")
plt.grid(axis="y", alpha=0.3)
plt.show()
```

--- <br><br>

## 4 **SHAP beeswarm** (global view)

```python
import shap
shap.plots.beeswarm(shap.Explanation(values=sv, base_values=None, data=X, feature_names=X.columns),
                    max_display=10, show=True)
```

--- <br><br>

## 5 Horizontal **bar chart of mean(|SHAP|)** impacts

```python
import pandas as pd

abs_sv = np.abs(sv)
shap_mean = abs_sv.mean(axis=0)
order = shap_mean.sort_values(ascending=True)

plt.figure(figsize=(6,4))
order.plot(kind="barh", color="#ff7f00")
plt.title("Average ₹ Impact per Feature (mean |SHAP|)")
plt.xlabel("₹")
for idx, v in enumerate(order):
    plt.text(v+1, idx, f"₹{v:.0f}", va="center")
plt.show()
```

--- <br><br>

## 6 **Big-impact bar chart** (95ᵗʰ-pctile |SHAP|)

```python
shap_p95 = pd.Series(np.percentile(abs_sv, 95, axis=0), index=X.columns).sort_values(ascending=True)

plt.figure(figsize=(6,4))
shap_p95.plot(kind="barh", color="#6a3d9a")
plt.title("95th-Percentile ₹ Impact per Feature")
plt.xlabel("₹")
for idx, v in enumerate(shap_p95):
    plt.text(v+1, idx, f"₹{v:.0f}", va="center")
plt.show()
```

--- <br><br>

## 7 **DBSCAN cluster count bar**

```python
from sklearn.cluster import DBSCAN
mat = raw[price_cols].dropna().values
cl = DBSCAN(eps=15, min_samples=3).fit(mat)

pd.Series(cl.labels_).value_counts().sort_index().plot(kind="bar", figsize=(6,4))
plt.title("DBSCAN Cluster Sizes (-1 = noise)")
plt.xlabel("Cluster label")
plt.ylabel("Row count")
plt.show()
```

--- <br><br>

## 8 **Convergence-streak length histogram**

```python
streaks, cnt = [], 0
for s in raw.sort_values("timestamp")["State"].str.upper():
    cnt = cnt+1 if s=="C" else 0
    if s!="C" and cnt: streaks.append(cnt); cnt=0
if cnt: streaks.append(cnt)

plt.figure(figsize=(6,4))
plt.hist(streaks, bins=range(1,max(streaks)+2), edgecolor="k")
plt.title("Histogram of Convergence-Streak Lengths")
plt.xlabel("Consecutive identical-fare readings")
plt.ylabel("Count")
plt.show()
```
