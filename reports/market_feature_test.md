# Market price as a model feature

Generated 2026-12-08 03:47 UTC by src/market_feature_test.py. Features: 30214 games, 2024-01-01 to 2026-12-06.

Market rows parsed: 12747 (polymarket: 9801, kalshi: 2946)
Matched to a series: 11677; unmatched: 1070
  polymarket: series-winner markets matched 3323 of 3628 (92%)
  kalshi: series-winner markets matched 2645 of 2946 (90%)
  kalshi: vendor start minus OE first-game time, hours (p10/p50/p90): [-0.8, -0.14, 0.53]
  polymarket: vendor start minus OE first-game time, hours (p10/p50/p90): [-0.25, -0.12, 0.02]
Most common unmatched names: BIG (106), The Ruddy Sack (71), Vitality Rising Bees (37), MVK Academy (37), Orzeł Barcząca Esports (35), Saigon Warriors (33), Mental Rush (33), Verdant (29), Team Paradox (28), LEO (27), GIANTX PRIDE (27), G2 HEL (26), essences (24), ØTF (24), Orzel Barczaca Esports (24), G2 NORD (23), Deer Gaming (23), Gamespace Mediterranean College Esports (22), JD Gaming (21), BOMBA Team (21), WLGaming Esports (21), Oh My God (21), SK Gaming Avarosa (20), Invictus Gaming (20), Valerion (19)
Games with a market price: 7882 in 3502 series (2025: 510, 2026: 7372); game 1s: 3502
By league (games): LPL 668, EM 655, LCKC 510, LCK 509, LEC 394, PRM 314, CBLOL 299, LCP 298, LCS 283, NACL 254, LFL 248, ROL 239, EWC 221, TCL 208, WLDs 206

## 1. Log-loss of each source on the same games

| Source | All games | Game 1s |
|---|---|---|
| ship_nodraft | 0.6339 (n=7882) | 0.6342 (n=3502) |
| ship_full | 0.6342 (n=7882) | 0.6353 (n=3502) |
| wf_nodraft | 0.6438 (n=7882) | 0.6450 (n=3502) |
| wf_full | 0.6406 (n=7882) | 0.6424 (n=3502) |
| mkt_open | 0.6438 (n=7882) | 0.6366 (n=3502) |
| mkt_t24 | 0.6121 (n=5687) | 0.6031 (n=2491) |
| mkt_t6 | 0.6100 (n=7630) | 0.5999 (n=3374) |
| mkt_t1 | 0.6073 (n=7832) | 0.5950 (n=3477) |
| mkt_close | 0.6056 (n=7882) | 0.5935 (n=3502) |

## 2. Gate tests (blend cross-fit by quarter, scored out of sample)

Base -> new. Gain = base log-loss minus new. CI resamples whole series.

| Test | n | Base ll | New ll | Gain | 95% CI | Gate |
|---|---|---|---|---|---|---|
| FEATURE wf_nodraft -> +open | 7882 | 0.6438 | 0.6290 | +0.0148 | [+0.0106, +0.0190] | PASS |
| EDGE mkt_open -> +wf_nodraft | 7882 | 0.6438 | 0.6290 | +0.0147 | [+0.0106, +0.0191] | PASS |
|   tier-1 only: FEATURE wf_nodraft +open | 2723 | 0.6569 | 0.6469 | +0.0101 | [+0.0038, +0.0165] | PASS |
|   tier-1 only: EDGE mkt_open +wf_nodraft | 2723 | 0.6520 | 0.6469 | +0.0051 | [-0.0014, +0.0118] | fail |
| FEATURE wf_nodraft -> +close | 7882 | 0.6438 | 0.6037 | +0.0401 | [+0.0334, +0.0466] | PASS |
| EDGE mkt_close -> +wf_nodraft | 7882 | 0.6056 | 0.6037 | +0.0019 | [+0.0002, +0.0035] | fail |
|   tier-1 only: FEATURE wf_nodraft +close | 2723 | 0.6569 | 0.6311 | +0.0259 | [+0.0168, +0.0353] | PASS |
|   tier-1 only: EDGE mkt_close +wf_nodraft | 2723 | 0.6313 | 0.6311 | +0.0002 | [-0.0028, +0.0032] | fail |
| FEATURE wf_full -> +open | 7882 | 0.6406 | 0.6268 | +0.0138 | [+0.0098, +0.0179] | PASS |
| EDGE mkt_open -> +wf_full | 7882 | 0.6438 | 0.6268 | +0.0169 | [+0.0125, +0.0215] | PASS |
|   tier-1 only: FEATURE wf_full +open | 2723 | 0.6519 | 0.6440 | +0.0079 | [+0.0017, +0.0142] | PASS |
|   tier-1 only: EDGE mkt_open +wf_full | 2723 | 0.6520 | 0.6440 | +0.0080 | [+0.0011, +0.0150] | PASS |
| FEATURE wf_full -> +close | 7882 | 0.6406 | 0.6031 | +0.0375 | [+0.0312, +0.0440] | PASS |
| EDGE mkt_close -> +wf_full | 7882 | 0.6056 | 0.6031 | +0.0025 | [+0.0006, +0.0043] | PASS |
|   tier-1 only: FEATURE wf_full +close | 2723 | 0.6519 | 0.6308 | +0.0211 | [+0.0119, +0.0301] | PASS |
|   tier-1 only: EDGE mkt_close +wf_full | 2723 | 0.6313 | 0.6308 | +0.0005 | [-0.0029, +0.0039] | fail |
| FEATURE ship_nodraft -> +open | 7882 | 0.6339 | 0.6237 | +0.0102 | [+0.0068, +0.0136] | PASS |
| EDGE mkt_open -> +ship_nodraft | 7882 | 0.6438 | 0.6237 | +0.0201 | [+0.0157, +0.0247] | PASS |
|   tier-1 only: FEATURE ship_nodraft +open | 2723 | 0.6457 | 0.6417 | +0.0040 | [-0.0013, +0.0091] | fail |
|   tier-1 only: EDGE mkt_open +ship_nodraft | 2723 | 0.6520 | 0.6417 | +0.0103 | [+0.0027, +0.0177] | PASS |
| FEATURE ship_nodraft -> +close | 7882 | 0.6339 | 0.6034 | +0.0305 | [+0.0249, +0.0364] | PASS |
| EDGE mkt_close -> +ship_nodraft | 7882 | 0.6056 | 0.6034 | +0.0022 | [+0.0004, +0.0041] | PASS |
|   tier-1 only: FEATURE ship_nodraft +close | 2723 | 0.6457 | 0.6307 | +0.0149 | [+0.0069, +0.0230] | PASS |
|   tier-1 only: EDGE mkt_close +ship_nodraft | 2723 | 0.6313 | 0.6307 | +0.0005 | [-0.0027, +0.0041] | fail |
| FEATURE ship_full -> +open | 7882 | 0.6342 | 0.6230 | +0.0112 | [+0.0076, +0.0148] | PASS |
| EDGE mkt_open -> +ship_full | 7882 | 0.6438 | 0.6230 | +0.0208 | [+0.0160, +0.0255] | PASS |
|   tier-1 only: FEATURE ship_full +open | 2723 | 0.6433 | 0.6391 | +0.0042 | [-0.0013, +0.0097] | fail |
|   tier-1 only: EDGE mkt_open +ship_full | 2723 | 0.6520 | 0.6391 | +0.0129 | [+0.0051, +0.0207] | PASS |
| FEATURE ship_full -> +close | 7882 | 0.6342 | 0.6030 | +0.0313 | [+0.0258, +0.0370] | PASS |
| EDGE mkt_close -> +ship_full | 7882 | 0.6056 | 0.6030 | +0.0026 | [+0.0007, +0.0046] | PASS |
|   tier-1 only: FEATURE ship_full +close | 2723 | 0.6433 | 0.6303 | +0.0130 | [+0.0047, +0.0215] | PASS |
|   tier-1 only: EDGE mkt_close +ship_full | 2723 | 0.6313 | 0.6303 | +0.0010 | [-0.0026, +0.0046] | fail |

Blend coefficients [intercept, model logit, market logit], mean (min..max) over held-out quarters:
- wf_nodraft|open: +0.072 (+0.008..+0.114), +0.618 (+0.577..+0.645), +0.783 (+0.731..+0.835)
- wf_nodraft|close: +0.096 (+0.058..+0.122), +0.129 (+0.044..+0.163), +1.075 (+1.031..+1.164)
- wf_full|open: +0.067 (-0.002..+0.110), +0.654 (+0.604..+0.683), +0.760 (+0.706..+0.806)
- wf_full|close: +0.090 (+0.046..+0.119), +0.184 (+0.131..+0.205), +1.041 (+1.001..+1.118)
- ship_nodraft|open: +0.013 (-0.019..+0.032), +0.727 (+0.694..+0.759), +0.667 (+0.612..+0.731)
- ship_nodraft|close: +0.077 (+0.050..+0.099), +0.191 (+0.090..+0.233), +1.029 (+0.984..+1.133)
- ship_full|open: +0.019 (-0.011..+0.038), +0.705 (+0.669..+0.735), +0.687 (+0.635..+0.752)
- ship_full|close: +0.072 (+0.046..+0.095), +0.222 (+0.124..+0.268), +1.009 (+0.963..+1.113)

## 3. Betting simulation vs the opening price (no margin; exchange mids)

Bet the side where the predictor's game-1 probability beats the series-implied open by an edge threshold. Flat 1 unit at the open price. CLV = beats the close.

| Predictor | Edge >= | Bets | Win% | ROI | Mean CLV | CLV 95% CI |
|---|---|---|---|---|---|---|
| wf_full | 0.03 | 2960 | 50.7% | +12.7% | +12.76% | [+11.67%, +13.89%] |
| wf_full | 0.05 | 2625 | 51.2% | +14.7% | +14.14% | [+12.92%, +15.28%] |
| wf_full | 0.08 | 2103 | 51.7% | +17.3% | +16.36% | [+15.02%, +17.79%] |
| wf_nodraft | 0.03 | 2997 | 49.7% | +11.2% | +12.27% | [+11.20%, +13.31%] |
| wf_nodraft | 0.05 | 2657 | 50.1% | +13.1% | +13.77% | [+12.65%, +15.00%] |
| wf_nodraft | 0.08 | 2072 | 51.3% | +18.2% | +17.26% | [+15.84%, +18.70%] |
| ship_full | 0.03 | 2846 | 52.5% | +14.8% | +13.75% | [+12.69%, +14.83%] |
| ship_full | 0.05 | 2493 | 52.4% | +15.7% | +15.41% | [+14.21%, +16.69%] |
| ship_full | 0.08 | 1913 | 53.1% | +19.9% | +17.95% | [+16.55%, +19.35%] |
