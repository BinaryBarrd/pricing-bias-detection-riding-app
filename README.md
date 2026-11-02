# Summer Research Internship, IIT-BHU 2025
## Alorithmic Pricing Bias detection in a popular Ride_Hailing Platform
Aim of our research group was to do a ground-up investigation on the possible existence of dark patterns and algorithmic pricing bias (against iOS users) in a popular ride-hailing application in India. 
## The Start
The story of us getting our hands dirty with this project is no less dramatic. Upon our (the group of researchers) arrival in the city of Varanasi for our internship, while trying to book a taxi from railway station to our homestay we noticed something fishy, two of ours devices showed different prices for the same drop-off location, same route and at the same time. This blewup our minds, and interestingly the fare difference occured between iOS and android devices where the iOS one quoting higher rates.

Immediately we understood, something isn't going right. The very next day after a formal introduction to our Professor, we brought this to his notice. He too had faced the same issue with multiple delivery, E-commerce, and ride hailing apps. He told us about dark patterns. We decided to work on the same issue.



## The Audit

A field audit of quote-stage pricing on Ola. The same trip was quoted at about the same moment on 6 real accounts (3 iOS, 3 Android) across 100 routes in Varanasi, 17–19 June 2025: 600 quotes in total.

The question it tests: do ride-hailing apps charge iPhone users more? In January 2025, India's Central Consumer Protection Authority [issued notices to Ola and Uber](https://www.etvbharat.com/en/!business/ccpa-issues-notices-to-ola-uber-for-alleged-unfair-pricing-practices-joshi-enn25012303276) over this allegation.

**Main results:**
- **No iPhone premium.** iPhone quotes averaged 1.1% *lower* than Android (95% CI −2.2% to 0.0%).
- **Two-phone comparisons contradict each other.** Of the 9 possible iPhone–Android pairs, 3 say iPhone users pay more, 3 say Android users pay more, and 3 find no difference, on the same trips at the same moments.
- **Quotes for the same trip often differ** (58 of 100 routes), usually by a few percent. Large gaps happened almost only on the first day, mostly involving one account.

See **[FINDINGS.md](FINDINGS.md)** for all results, what we can't claim, and which earlier claims were dropped.

![How often quotes split](figures/fig1_divergence_overview.png)

## Repository

```
data/observations.xlsx     raw quotes (100 routes x 6 accounts)
src/pipeline.py            analysis, stages 0-8 (day-by-day and phone-pair checks to be added)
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
| fig3_account_effect | Each account's price vs the route average (pools all days; superseded) |
| fig4_main_result_min_vs_max | Cheapest vs highest quote on split and non-split routes (pools all days; superseded) |
| fig5_shap_importance | ML feature importance (range width excluded) |
| fig6_range_width | Range width scales with fare level |
