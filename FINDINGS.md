# Findings

All numbers come from `src/pipeline.py` and are saved in `results/results.json` and `tables/`.

## The question

Do ride-hailing apps in India charge iPhone users more than Android users for the same ride? In January 2025, India's Central Consumer Protection Authority [issued notices to Ola and Uber](https://www.etvbharat.com/en/!business/ccpa-issues-notices-to-ola-uber-for-alleged-unfair-pricing-practices-joshi-enn25012303276) over exactly this allegation. This audit tests it on Ola.

## Setup

- **Where and when:** Varanasi, 17–19 June 2025 (35, 49 and 16 routes on each day).
- **What:** 100 routes. For each route, the same trip was quoted on 6 phones at about the same moment: 3 iOS and 3 Android, 600 quotes in total.
- **Accounts:** each phone used an existing personal account.
- **Quotes:** the app shows every quote as a price range ("Rs lo–hi"). We use its midpoint.
- **Evidence:** every route has a screen recording, and many have field notes.

## Results

### 1. No iPhone premium

Average of the 3 iPhone quotes vs the average of the 3 Android quotes on the same route, with a bootstrap 95% confidence interval over routes:

| Days | Routes | iPhone vs Android | 95% CI |
|---|---|---|---|
| All | 100 | −1.1% | −2.3% to −0.05% |
| 17 June | 35 | −4.1% | −6.3% to −2.0% |
| 18 June | 49 | +0.3% | −0.8% to +1.6% |
| 19 June | 16 | +0.9% | −0.3% to +3.2% |

Across all routes, iPhone quotes were slightly *lower*, and the data rules out even a 1% iPhone premium. On routes where the quotes split, the iPhone average was higher on 24 routes and the Android average on 28 (sign test p = 0.68). *(fig3)*

### 2. One-to-one phone comparisons contradict each other

Each iPhone account compared with each Android account on the same 100 trips at the same moments (Wilcoxon signed-rank test):

| iPhone | Android | Mean difference (Rs) | 95% CI | Verdict |
|---|---|---|---|---|
| iOS_1 | And_3 | +18.5 | +10.5 to +27.2 | iPhone pays more (p < 0.001) |
| iOS_3 | And_3 | +15.8 | +6.9 to +25.0 | iPhone pays more (p < 0.001) |
| iOS_1 | And_1 | +4.9 | +1.2 to +9.6 | iPhone pays more (p = 0.007) |
| iOS_3 | And_1 | +2.2 | −2.7 to +7.6 | No difference (p = 0.13) |
| iOS_1 | And_2 | −1.4 | −7.9 to +3.3 | No difference (p = 0.90) |
| iOS_3 | And_2 | −4.1 | −13.5 to +2.8 | No difference (p = 0.95) |
| iOS_2 | And_3 | −18.7 | −29.4 to −9.2 | Android pays more (p = 0.001) |
| iOS_2 | And_1 | −32.3 | −47.7 to −18.0 | Android pays more (p < 0.001) |
| iOS_2 | And_2 | −38.6 | −55.0 to −24.2 | Android pays more (p < 0.001) |

Three pairs say iPhone users pay more, three say Android users pay more, and three find no difference. A comparison of two phones depends on which two phones are compared: each phone also brings its own account, location fix, network and timing, so a single pair cannot isolate the effect of the OS. *(fig4)*

### 3. Quotes for the same trip often differ

| Day | Routes | Routes where quotes split | Median gap on split routes | Largest gap |
|---|---|---|---|---|
| 17 June | 35 | 25 (71%) | 55% | Rs 310 |
| 18 June | 49 | 28 (57%) | 4% | Rs 353 |
| 19 June | 16 | 5 (31%) | 1% | Rs 117 |
| All | 100 | 58 (58%) | 15% | Rs 353 |

"Gap" is the highest minus the lowest of the six quotes, as a percentage of the lowest. iOS phones disagreed with each other on 48 routes and Android phones on 44, so splits happen within each OS, not between them. *(fig1, fig2)*

### 4. Account differences were concentrated on the first day

Comparing the six accounts on the same routes (Friedman test, routes as blocks):

| Days | Accounts priced differently? | Cheapest phone on split routes |
|---|---|---|
| 17 June | Yes (p < 0.0001) | iOS_2 on 23 of 25 |
| 18 June | No (p = 0.42) | Spread across all six |
| 19 June | No (p = 0.61) | Spread across accounts |

On 17 June, iOS_2 averaged Rs 71 below the route average and And_3 Rs 23 below, while the other four phones were Rs 22–25 above. Most of the pair differences in result 2 come from this day: using only 18–19 June, 8 of the 9 pairs show no significant difference. *(tables/accounts_by_day.csv)*

### 5. Every quote is a range

All 600 quotes were shown as price ranges rather than fixed prices, on average Rs 130 wide (39% of the fare). The width grows with the fare (Spearman correlation 0.95). *(supplementary/figS2)*

## Supplementary

`src/supplementary.py` fits an XGBoost model of the fare and explains it with SHAP. With cross-validation that keeps each route entirely in training or testing, the model reaches R² = 0.29. Distance matters most, then hour, then whether the route's quotes split; the phone's OS barely matters (mean |SHAP| Rs 1). *(supplementary/figS1)*
