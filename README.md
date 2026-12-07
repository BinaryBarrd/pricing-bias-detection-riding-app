# Summer Research Internship, IIT-BHU 2025
## Algorithmic Pricing Bias Detection in a Popular Ride-Hailing Platform

Aim of our research group was to do a ground-up investigation on the possible existence of dark patterns and algorithmic pricing bias (against iOS users) in a popular ride-hailing application in India.

## The Start
The story of us getting our hands dirty with this project is no less dramatic. Upon our (the group of researchers) arrival in the city of Varanasi for our internship, while trying to book a taxi from the railway station to our homestay, we noticed something fishy: two of our devices showed different prices for the same drop-off location, same route and at the same time. This blew our minds, and interestingly the fare difference occurred between iOS and Android devices, with the iOS one quoting higher rates.

Immediately we understood something isn't going right. The very next day, after a formal introduction to our Professor, we brought this issue to his notice, and that is how this audit began.

## The Audit

A field audit of quote-stage pricing on Ola. The same trip was quoted at about the same moment on 6 real accounts (3 iOS, 3 Android) across 100 routes in Varanasi, 17–19 June 2025: 600 quotes in total.

The question it tests: **do ride-hailing apps charge iPhone users more?** In January 2025, India's Central Consumer Protection Authority [issued notices to Ola and Uber](https://www.etvbharat.com/en/!business/ccpa-issues-notices-to-ola-uber-for-alleged-unfair-pricing-practices-joshi-enn25012303276) over this allegation.

### Main results

- **No iPhone premium.** iPhone quotes averaged 1.1% *lower* than Android quotes for the same trip at the same moment (95% CI −2.3% to −0.05%).
- **One-to-one phone comparisons contradict each other.** Of the 9 possible iPhone–Android pairs, 3 say iPhone users pay more, 3 say Android users pay more, and 3 find no difference, on the same trips at the same moments.
- **Quotes for the same trip often differ.** The six quotes split on 58 of 100 routes. Splits were large on the first day (median gap 55%) and small on the next two (4% and 1%).

![One iPhone vs one Android: the answer depends on which two phones](figures/fig4_phone_pairs.png)

See **[FINDINGS.md](FINDINGS.md)** for the full results.

## Repository

```
data/observations.xlsx       raw quotes (100 routes x 6 accounts) with field notes
src/pipeline.py              main analysis: splits, iPhone vs Android, phone pairs, per-day results
src/supplementary.py         supplementary analyses: ML attribution (XGBoost + SHAP), range width
figures/                     main figures (PNG + PDF); supplementary figures in figures/supplementary/
tables/                      result tables (CSV)
results/results.json         every number reported in FINDINGS.md
results/supplementary.json   numbers from the supplementary analyses
docs/Final_Report_V1.docx    original internship report (2025)
FINDINGS.md                  results in plain language
```

## Run

```bash
pip install -r requirements.txt
python src/pipeline.py         # main results, about 30 seconds
python src/supplementary.py    # optional
```

Both scripts rewrite their figures, tables and results. Seeds are fixed, so results are reproducible.

## Figures

| File | Shows |
|---|---|
| fig1_overview | How often the six quotes split, and that splits happen within each OS |
| fig2_splits_by_day | How often quotes split, and by how much, on each day |
| fig3_iphone_vs_android | iPhone vs Android quotes, overall and per day, with 95% confidence intervals |
| fig4_phone_pairs | The 9 one-iPhone-vs-one-Android comparisons and their verdicts |
| supplementary/figS1_shap_importance | What an XGBoost model uses to predict the fare |
| supplementary/figS2_range_width | The width of the shown price range scales with the fare |

## Team

Aditya Bansal, Divyansh Garg, Aditya Sharma, Adit Lalwani, Shourya Tiwari, Ansh Bandi and Devansh Mittal, under the guidance of Dr. N.S. Rajput, Professor, Department of Electronics Engineering, IIT (BHU), Varanasi. Summer Training, 2025.
