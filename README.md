# Algorithmic Pricing Bias Detection in a Popular Ride-Hailing Platform

**Do ride-hailing apps charge iPhone users more?** We tested this on Ola in Varanasi, India, by asking six phones (three iPhones, three Android phones) for the price of the same trip at the same moment, on 100 different routes. That gave us 600 price quotes to compare.

**In short:**
- **No iPhone premium.** On average, iPhones were quoted about 1% *less* than Android phones for the same trip.
- **Comparing just two phones is unreliable.** Depending on which iPhone and which Android phone you pick, our data "proves" that iPhones pay more, that Android phones pay more, or that there is no difference.
- **Prices for the same trip often differ anyway.** The six phones disagreed on 58 of 100 routes. The differences were large on the first day and small afterwards.

---

## Why we did this

Aim of our research group was to do a ground-up investigation on the possible existence of dark patterns and algorithmic pricing bias (against iOS users) in a popular ride-hailing application in India.

### The Start
The story of us getting our hands dirty with this project is no less dramatic. Upon our (the group of researchers) arrival in the city of Varanasi for our internship, while trying to book a taxi from the railway station to our homestay, we noticed something fishy: two of our devices showed different prices for the same drop-off location, same route and at the same time. This blew our minds, and interestingly the fare difference occurred between iOS and Android devices, with the iOS one quoting higher rates.

Immediately we understood something isn't going right. The very next day, after a formal introduction to our Professor, we brought this issue to his notice, and that is how this audit began.

### The bigger picture
We weren't the only ones to notice. In January 2025, India's Central Consumer Protection Authority [issued notices to Ola and Uber](https://www.etvbharat.com/en/!business/ccpa-issues-notices-to-ola-uber-for-alleged-unfair-pricing-practices-joshi-enn25012303276) over claims that they charge different prices depending on whether you use an iPhone or an Android phone. Evidence like ours at the railway station, two phones showing two prices, is easy to collect but hard to interpret. We wanted to test the claim properly.

---

## How the audit worked

1. **Six phones, real accounts.** Three iPhones and three Android phones, each logged into a different person's existing Ola account.
2. **Same trip, same moment.** For each route, all six phones searched for the same pickup and drop-off at about the same time, and we recorded the price each one was shown.
3. **100 routes over three days.** Routes across Varanasi, from 0.7 km to 26 km long, quoted on 17, 18 and 19 June 2025. Every search was screen-recorded.
4. **Price ranges.** Ola shows a price *range* (for example "₹195–295") rather than one fixed price. We use the middle of the range.

A few terms used below:
- **Split:** a route where the six phones did *not* all show the same price.
- **Gap:** on a split route, the difference between the highest and lowest of the six prices, as a percentage of the lowest.
- **95% confidence interval (CI):** the range the true value very likely falls in, given our data. If the interval sits entirely on one side of zero, the difference is unlikely to be chance.
- **p-value:** how likely a difference this large would be if there were really no difference. Below 0.05 is the usual cut-off for "significant".

---

## Findings

### 1. The six phones often disagreed, but not along iPhone vs Android lines

![Overview of quote splits](figures/fig1_overview.png)

On **58 of 100 routes**, the six phones were not all shown the same price. If the app priced by phone type, the disagreements should be between iPhones and Android phones. They weren't: the three iPhones disagreed *with each other* on 48 routes, and the three Android phones on 44. Where prices split, the iPhone average was higher on 24 routes and the Android average on 28, which is close to a coin toss.

### 2. Big differences on the first day, small ones after

![Quote splits by day](figures/fig2_splits_by_day.png)

| Day | Routes | Routes where prices split | Typical gap on a split route |
|---|---|---|---|
| 17 June | 35 | 25 (71%) | 55% |
| 18 June | 49 | 28 (57%) | 4% |
| 19 June | 16 | 5 (31%) | 1% |

On the first day, when prices split, the highest price was typically 55% above the lowest. In other words, a trip quoted at ₹190 on one phone would typically be about ₹295 on another. On the next two days splits were rarer and much smaller, typically a few rupees. The single largest gap was ₹353, on 18 June.

### 3. No iPhone premium

![iPhone vs Android quotes](figures/fig3_iphone_vs_android.png)

For each route, we compared the average price shown to the three iPhones with the average shown to the three Android phones.

| Days | Routes | iPhone vs Android | 95% CI |
|---|---|---|---|
| All | 100 | −1.1% | −2.3% to −0.05% |
| 17 June | 35 | −4.1% | −6.3% to −2.0% |
| 18 June | 49 | +0.3% | −0.8% to +1.6% |
| 19 June | 16 | +0.9% | −0.3% to +3.2% |

Overall, iPhones were quoted slightly **less**, and the whole confidence interval is below zero, so the data rules out an iPhone premium. On the two later days, the difference is too small to tell apart from zero.

### 4. Comparing two phones can give any answer

![One iPhone vs one Android](figures/fig4_phone_pairs.png)

This is the key finding. Imagine you hold one iPhone and one Android phone and compare their prices over all 100 trips, as we did at the railway station. With three phones of each kind, there are 9 possible pairs. Each dot above is one pair, and the line around it is its 95% confidence interval.

- **3 pairs** say iPhones pay more (orange).
- **3 pairs** say Android phones pay more (blue).
- **3 pairs** show no difference (grey).

Same trips, same moments, opposite conclusions. The reason: each phone is more than its operating system. It is also a different account with its own history, a slightly different GPS location, a different network, and a search made a second or two apart. Comparing two phones mixes all of these together, so it can't show whether the operating system is what changes the price.

### 5. Individual accounts were priced differently on the first day

Comparing each account against the others on the same routes:

| Day | Were accounts priced differently? | Cheapest phone on split routes |
|---|---|---|
| 17 June | Yes (p < 0.0001) | iOS_2, on 23 of 25 |
| 18 June | No (p = 0.42) | Varied |
| 19 June | No (p = 0.61) | Varied |

On 17 June, one iPhone account (iOS_2) was quoted ₹71 below the route average and one Android account (And_3) ₹23 below, while the other four phones were ₹22–25 above. This is why the pairs in finding 4 disagree so strongly. Using only 18–19 June, 8 of the 9 pairs show no significant difference.

### 6. Every price is a range

![Range width vs fare](figures/supplementary/figS2_range_width.png)

All 600 quotes were shown as ranges rather than fixed prices, on average ₹130 wide, which is about 39% of the fare. The width simply grows with the price of the trip (correlation 0.95): a ₹500 trip gets a wider range than a ₹150 trip.

### Extra: what predicts the fare?

![What predicts the fare](figures/supplementary/figS1_shap_importance.png)

We also trained a machine-learning model (XGBoost) to predict the fare and asked which inputs it relies on (using SHAP values). Trip distance matters most, then time of day, then whether the route's prices split. Whether the phone is an iPhone barely matters, about ₹1 on average.

---

## What this means

- **A screenshot of two phones is not proof.** Two phones can show different prices for many reasons. Our data shows that this kind of comparison can point either way, depending on which phones you happen to hold.
- **Testing device-based pricing needs a careful setup:** several phones of each type, the same trips at the same moment, and comparisons repeated over many routes and days.
- **For this platform and period, we found no evidence that iPhone users were charged more.**

---

## Repository

```
data/observations.xlsx       raw quotes (100 routes x 6 phones) with field notes
src/pipeline.py              main analysis (findings 1-5)
src/supplementary.py         range width and machine-learning analyses (finding 6 and Extra)
figures/                     main figures (PNG + PDF); extra figures in figures/supplementary/
tables/                      result tables (CSV)
results/results.json         every number in this README and FINDINGS.md
results/supplementary.json   numbers from the supplementary analyses
docs/Final_Report_V1.docx    original project report (2025)
FINDINGS.md                  detailed results with exact statistics
```

## Run it yourself

```bash
pip install -r requirements.txt
python src/pipeline.py         # main results, about 30 seconds
python src/supplementary.py    # optional extras
```

Both scripts rebuild their figures, tables and results from the raw data. Random seeds are fixed, so you get the same numbers every time.

## Team

Devansh Mittal, Ansh Bandi, Shourya Tiwari, Aditya Bansal, Aditya Sharma, Adit Lalwani and Divyansh Garg, under the guidance of Dr. N.S. Rajput, Professor, Department of Electronics Engineering, IIT (BHU), Varanasi.
