# Summer Research Internship, IIT-BHU 2025
## Alorithmic Pricing Bias detection in a popular Ride_Hailing Platform
Aim of our research group was to do a ground-up investigation on the possible existence of dark patterns and algorithmic pricing bias (against iOS users) in a popular ride-hailing application in India. 
## The Start
The story of us getting our hands dirty with this project is no less dramatic. Upon our (the group of researchers) arrival in the city of Varanasi for our internship, while trying to book a taxi from railway station to our homestay we noticed something fishy, two of ours devices showed different prices for the same drop-off location, same route and at the same time. This blewup our minds, and interestingly the fare difference occured between iOS and android devices where the iOS one quoting higher rates.

Immediately we understood, something isn't going right. The very next day after a formal introduction to our Professor, we brought this to his notice, this issue


## The Audit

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
