# Findings (corrected analysis)

All numbers come from `src/pipeline.py` and are saved in `results/results.json`.

## Setup

100 routes in Varanasi. For each route, the same trip was quoted at the same moment on 6 real accounts (3 iOS, 3 Android), giving 600 quotes. Every quote is a range ("Rs lo–hi"); we use its midpoint as the fare.

## What we can claim

**1. Prices often split for the same trip at the same moment.**
On 58 of 100 routes the six quotes were not all the same. On those routes the gap between the highest and lowest quote had a median of Rs 50 (15% of the cheapest quote) and reached Rs 353. *(Fig 1, Fig 2)*

**2. When prices split, someone gets an inflated quote. The cheapest quote stays normal.**
Comparing split and non-split routes of the same distance and hour (both groups average 6.7 km):

| Quote on the route | Difference on split routes | 95% CI | p |
|---|---|---|---|
| Cheapest of the 6 | +3% | −10% to +18% | 0.64 |
| Average of the 6 | +26% | +9% to +45% | 0.002 |
| Highest of the 6 | **+37%** | +18% to +57% | <0.001 |

So a split is not the whole route becoming pricier. A normal price is still on offer to some accounts, while others are shown a surge-like price for the identical trip. No single rider can see this; it only appears when several accounts are queried together. *(Fig 4 — main figure)*

**3. Accounts are treated differently, but not by OS.**
Comparing accounts on the same route (Friedman test), accounts differ clearly (p < 0.0001). This holds even without the most extreme account (p = 0.0001). iOS_2 averaged Rs 27 below the route average; iOS_1 and And_2 were about Rs 10–12 above. On split routes, iOS_1 had the highest quote 32 of 58 times, and iOS_2 had the cheapest 29 of 58 times. *(Fig 3)*

**4. No iOS premium.**
iOS accounts paid Rs 6 *less* on average than Android on the same route (Wilcoxon p = 0.13). On split routes, iOS was higher 24 times and Android 28 times (p = 0.68). Any OS difference is driven by individual accounts (mainly iOS_2), not by the OS.

**5. Every quote is a range, never a fixed price.**
All 600 quotes were ranges, on average Rs 130 wide (39% of the fare).

## What we cannot claim

- **Why accounts differ.** With 6 accounts we cannot separate ride history, payment method, app version, or account age.
- **That splitting causes higher prices.** Split routes and inflated quotes occur together; the direction is not shown.
- **That range width is a separate opacity signal.** Range width simply scales with fare (correlation 0.95). Relative to fare, it is the same on split and non-split routes (39.4% vs 38.8%, p = 0.70). *(Fig 6)*
- **A time-of-day effect.** Split rates vary by hour, but not significantly (permutation p = 0.13).
- **Generalization.** One city, one platform, three days, 6 accounts.

## Notes on methods

- **ML is supporting evidence only.** When cross-validation keeps each route entirely in train or test (the honest setup), XGBoost without range width reaches R² = 0.29. The earlier R² of 0.76 came from the same route appearing in both train and test. SHAP ranks distance, then hour, then "split route" (which raises the predicted fare by about Rs 57). OS barely matters. *(Fig 5)*
- **Range width was removed from the ML model** because it scales almost exactly with fare and leaks the answer.
- **Six routes had very large splits** (more than 2 SD on % gap), all at 17:00–19:00 and all short trips (0.8–4.3 km). See `tables/outlier_routes.csv`.

## Changes from the first analysis

| Earlier claim | Corrected |
|---|---|
| No account effect (Kruskal-Wallis p = 0.52) | Strong account effect. The old test pooled all routes, so trip length drowned the signal. |
| iOS coefficient −6.3, p = 0.04 in a model with account effects | Not valid: each account has one OS, so OS and account can't both be in that model. |
| Range width is a novel opacity signal | Not supported once fare level is controlled. |
| ML R² 0.76 | 0.29 with route-grouped cross-validation. |
| "Split routes add Rs 28" (mean \|SHAP\|) | That number is a size, not a direction. The direction is +Rs 57; the regression in Finding 2 is the main evidence. |
