# Findings

*Updated 23 October 2026. This replaces the earlier version of this file, whose headline results came almost entirely from one day of data collection (see "Superseded claims").*

## Research direction

The paper tests the allegation that ride-hailing apps in India charge iPhone users more than Android users for the same ride. In January 2025, the Central Consumer Protection Authority (CCPA) [issued notices to Ola and Uber](https://www.etvbharat.com/en/!business/ccpa-issues-notices-to-ola-uber-for-alleged-unfair-pricing-practices-joshi-enn25012303276) over exactly this claim. Our data was collected five months later.

**Core claim:** a synchronized field audit finds no iPhone premium on Ola. It also shows that the two-phone comparisons behind the public allegation can produce either verdict, because a phone's OS is mixed up with its account, location and timing. Device-pricing claims need a stronger audit design before they are treated as proof.

## Setup

- **Where and when:** Varanasi, 17–19 June 2025 (35, 49 and 16 routes on each day).
- **What:** 100 routes. For each route, the same trip was quoted on 6 phones at about the same moment: 3 iOS and 3 Android, 600 quotes in total.
- **Accounts:** each phone used an existing personal account with its own ride history. Payment method and coupons were not standardized.
- **Timing and network:** quotes were taken by tapping each phone by hand, so they can be a few seconds apart. Phones were on different SIMs or Wi-Fi networks.
- **Quotes:** every quote is a price range ("Rs lo–hi"). We use its midpoint. No rides were booked.
- **Evidence:** each route has a screen recording, and 56 routes have a field note.

## What holds up

### 1. No iPhone premium, and the data rules one out

| Days | Routes | iPhone vs Android | 95% CI |
|---|---|---|---|
| All | 100 | −1.1% | −2.2% to 0.0% |
| 18–19 June | 65 | +0.5% | −0.5% to +1.6% |
| 17 June | 35 | −4.1% | −6.3% to −1.9% |

Comparison: average of the 3 iPhone quotes vs average of the 3 Android quotes on the same route (bootstrap CI over routes). The data excludes an iPhone premium of even 2%. On split routes, the iPhone average was higher on 24 routes and the Android average on 28 (p = 0.68).

### 2. Comparing one iPhone with one Android gives contradictory answers

The data has 9 possible iPhone–Android pairs. Each pair was compared on the same 100 trips at the same moments (Wilcoxon signed-rank test):

| iPhone | Android | Mean difference (Rs) | Verdict |
|---|---|---|---|
| iOS_1 | And_1 | +4.9 | iPhone pays more (p = 0.007) |
| iOS_1 | And_3 | +18.5 | iPhone pays more (p < 0.001) |
| iOS_3 | And_3 | +15.8 | iPhone pays more (p < 0.001) |
| iOS_2 | And_1 | −32.3 | Android pays more (p < 0.001) |
| iOS_2 | And_2 | −38.6 | Android pays more (p < 0.001) |
| iOS_2 | And_3 | −18.7 | Android pays more (p = 0.001) |
| iOS_1 | And_2 | −1.4 | No difference (p = 0.90) |
| iOS_3 | And_1 | +2.2 | No difference (p = 0.13) |
| iOS_3 | And_2 | −4.1 | No difference (p = 0.95) |

Three pairs say iPhone users pay more, three say Android users pay more, and three find no difference. The verdict depends on which two phones are compared. Each phone also brings its own account, location fix, network and tap timing, so a two-phone check cannot isolate the OS.

### 3. Quotes for the same trip often differ, usually by a little

| Day | Routes | Routes where quotes split | Median gap on split routes |
|---|---|---|---|
| 17 June | 35 | 25 (71%) | 55% of the cheapest quote |
| 18 June | 49 | 28 (57%) | 4% |
| 19 June | 16 | 5 (31%) | 1% |
| All | 100 | 58 (58%) | 15% |

"Gap" means the highest minus the lowest of the 6 quotes. Every one of the 600 quotes was a range rather than a fixed price, on average Rs 130 wide (39% of the fare). The range simply grows with the fare (correlation 0.95), so its width is not a separate signal.

### 4. Field notes record everyday reasons quotes can differ

The non-routine field notes (16 routes) record:
- the pickup point moving automatically when the network changed, or while searching (2 routes)
- a different trip distance on one phone for the same pickup (4 routes)
- prices changing after refreshing, clearing the cache, toggling airplane mode, restarting the phone or reinstalling the app (9 routes)

These are not proof of what caused any split. They show that quotes depend on app state and location fixes, which a two-phone comparison does not control. Most of these interventions happened on 18–19 June, not 17 June.

## The 17 June episode

Large splits and account differences come almost entirely from the first day:

| | 17 June (35 routes) | 18–19 June (65 routes) |
|---|---|---|
| Median gap on split routes | 55% | 1–4% |
| Highest quote on split vs other routes, same distance | +97% (p < 0.001) | +5% (p = 0.57) |
| Accounts priced differently (Friedman test, by route) | p < 0.0001 | p = 0.29 |
| Cheapest phone on split routes | iOS_2 on 23 of 25 | spread across all 6 |

On 17 June, iOS_2 averaged Rs 71 below the route average, And_3 Rs 23 below, and the other four phones Rs 22–25 above. We do not yet know why. Possible causes include a coupon or offer, a different ride type, a different pickup point, or account history. **The screen recordings for 17 June, especially iOS_2's, need checking before the paper describes this episode.**

## What we cannot claim

- **Personalized or account-targeted pricing.** The account effect exists only on one day and is mostly one phone.
- **That the app inflates quotes when prices split.** This also holds only on 17 June.
- **Why quotes differ.** Account, location fix, network, app state and tap timing were not controlled separately.
- **That range width signals opacity.** It tracks the fare.
- **Anything beyond this setting:** one city, one platform, three days, six accounts.

## Superseded claims

| Earlier claim | Status |
|---|---|
| iOS users pay more (original report) | Not supported. iOS was 1.1% cheaper on average. |
| No account effect (Kruskal-Wallis, p = 0.52) | Wrong test. A same-route test finds a strong effect, but only on 17 June. |
| "When prices split, the highest quote is +37%" (previous version of this file) | True only when pooling the days. 17 June: +97%. 18–19 June: +5%, not significant. |
| "Accounts are priced differently for the same trip" (previous version of this file) | Holds only for 17 June. |
| Range width is a new opacity signal | Not supported once fare level is controlled. |
| ML R² = 0.76 | 0.29 when the same route can't appear in both training and testing. |

## Notes on code and figures

- The day-by-day and phone-pair numbers above come from checks not yet added to `src/pipeline.py`. They will be added in the next pipeline update.
- `fig3_account_effect` and `fig4_main_result_min_vs_max` pool all three days, so they overstate the account and split effects. Don't use them in the paper as they are.
- `fig1_divergence_overview`, `fig2_gap_magnitude` and `fig6_range_width` remain accurate.
