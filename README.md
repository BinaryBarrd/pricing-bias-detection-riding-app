# Ola Fare Audit — Varanasi (IIT-BHU Research Internship 2025)

A field audit of quote-stage pricing on Ola. The same trip was quoted at the same moment on 6 real accounts (3 iOS, 3 Android) across 100 routes in Varanasi: 600 quotes in total.

**Main result:** on 58 of 100 routes the quotes split. When they split, the cheapest quote is normal, but the highest is about 37% above comparable routes (95% CI +18% to +57%). Accounts are priced differently for the same trip; OS is not the reason.

See **[FINDINGS.md](FINDINGS.md)** for all results, limits, and what changed from the first analysis.

![Main result](figures/fig4_main_result_min_vs_max.png)

## Repository

```
data/observations.xlsx     raw quotes (100 routes x 6 accounts)
src/pipeline.py            full analysis, stages 0-8
figures/                   all figures (PNG + PDF)
tables/                    regression output, pairwise tests, route-level data, outlier routes
results/results.json       every reported number
docs/                      original report and analysis plan
FINDINGS.md                plain-language results
```

## Run

```bash
pip install -r requirements.txt
python src/pipeline.py
```

It runs in about a minute and rewrites `figures/`, `tables/` and `results/`. The seed is fixed, so results are reproducible.

## Figures

| File | Shows |
|---|---|
| fig1_divergence_overview | How often prices split, and that splits happen within each OS |
| fig2_gap_magnitude | Size of the split on split routes |
| fig3_account_effect | Each account's price vs the route average |
| fig4_main_result_min_vs_max | Cheapest vs highest quote on split and non-split routes (main figure) |
| fig5_shap_importance | ML feature importance (range width excluded) |
| fig6_range_width | Range width scales with fare level |
