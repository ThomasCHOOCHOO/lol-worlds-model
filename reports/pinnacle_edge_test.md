# Edge against Pinnacle (and Thomas's books)

## Verdict (hand-written 2026-12-09; tables below are generated)

- **The model adds nothing to Pinnacle.** EDGE gate fails at every time (open, T-48h, T-24h, T-6h, close), all leagues and tier-1. Best case: no-draft walk-forward + Pinnacle open, +0.0012 [-0.0026, +0.0048]. Near start the blend is significantly worse than Pinnacle alone.
- **The shipped app blend (marketBlend.ts) is slightly worse than raw Pinnacle**: series log-loss 0.5871 vs 0.5863 at open, 0.5684 vs 0.5649 at close. Its weights were fit on Polymarket/Kalshi, which are much softer than Pinnacle.
- **The +13-18% Polymarket-open ROI does not replicate.** App rule priced at Pinnacle's open: 287 bets, ROI -0.4% [-11.9%, +11.3%], CLV -0.8%. At Thomas's funded books, no strategy has an ROI CI clear of 0 except a few among ~60 cuts (expected by chance), and none pair that with a clean CLV.
- **Pinnacle opens late**: median first quote 19 h before start (p10 8 h, p90 49 h). Only 35% of series have a Pinnacle price at T-24h, so the 24-48 h alert window mostly prices against the median of soft books, not Pinnacle.
- **Soft books vs Pinnacle no-vig** ("pin_fair" rows): funded-book quotes 5%+ better than Pinnacle's fair price exist (CLV +9% at T-6h, +15% at close), but ROI CIs straddle 0 and ~40% of those quotes were last updated 6+ h before start, so many are probably stale or suspended lines that could not really be bet. Only live checks (the app's CLV ledger) can tell.
- **Betway history is unreliable near start** (added after the first draft): ~3.5% of its pre-start quotes are 0.2+ away from Pinnacle's and look in-play. Without guards these create absurd "edges" (mean +40-70%) in every funded-book row below, so ignore unguarded funded rows.
- **The new app rule (pin_fair+guards: funded quote changed within 6 h, edge 5-20% vs Pinnacle no-vig)**: 63-124 bets per time, CLV vs Pinnacle close +1.5% (open) to +10% (close), ROI CIs straddle 0 (small n, mostly underdogs). Positive CLV is the right sign; it is not proof of profit. The CLV ledger in January is the real test.
- **Season-start slice (added 2026-12-12, roadmap item 1)**: series where either team is in its first 10 games of the year (n=315, tier-1 64). EDGE gate fails here too: best is shipped model + Pinnacle open +0.0090 [-0.0005, +0.0195], and near start the blend is worse than Pinnacle. The model stays a sanity filter at season start. Features now include the early-season K (K=36 for each team's first 10 games, reports/early_season_k_test.md), which moves the whole-year rows slightly.
- **Where the alert edges live (section 5, roadmap item 4)**: the guarded rule fired only ~63 times in 2026 at T-6h, at most ~5 per league per half-year, so leagues cannot be ranked. The CLV-at-close table is near-tautological (priced at close vs close). bet365 history barely exists before July 2026 (about 5% of Pinnacle-priced series vs ~95% after), so H1 vs H2 is not a clean holdout. What the data does support: about a third of fixtures are in tournaments that Pinnacle plus a funded book rarely price; the alert script now skips those.

Generated 2026-12-12 15:43 UTC by src/pinnacle_edge_test.py.

OddsPapi: 3324 finished 2026 fixtures, 2630 with any book history, 2340 with Pinnacle. Book coverage: pinnacle 2340, bet365 934, betrivers 1775, betway 1914
Matched to an OE series with Pinnacle prices: 2034; unmatched fixtures: 184.
Most common unmatched names: Nongshim Redforce Challengers (35), We Love Gaming (9), Leo (8), The Ruddy Sack (6), Gtz Bulls (6), Ole Miss eSports (5), 4 Swines And A Bum (5), 9Z Team (4), Edward Gaming Youth Team (4), Hle Challengers (4), Esuba Academy (3), Brod & Friends (2), KC Blue Stars (2), Team Spain (1), Team France (1), Universitat de Barcelona (1), Fraggerz (1), Stallions (1), F4TALITY (1), Solid (1)
Series: 2034 (Bo1 474, Bo3 1131, Bo5 429); tier-1 823. Pinnacle line first seen, hours before start (p10/p50/p90): [7.7, 19.1, 49.2]
By league: LPL 193, EM 174, LCK 164, LFL 160, LEC 147, PRM 134, LCKC 118, CBLOL 97, LCS 94, EWC 80, NACL 76, LCP 66, CD 65, ROL 55, RL 52
- bet365: priced 777 of these series
- betrivers: priced 1460 of these series
- betway: priced 1540 of these series

## 1. Series log-loss on the same series (Pinnacle fair = de-vigged)

| Source | open | T-48h | T-24h | T-6h | close |
|---|---|---|---|---|---|
| pin | 0.5863 (n=2034) | 0.5574 (n=207) | 0.5759 (n=704) | 0.5709 (n=1870) | 0.5649 (n=1823) |
| wf_nodraft | 0.6226 (n=2034) | 0.6085 (n=207) | 0.6098 (n=704) | 0.6185 (n=1870) | 0.6259 (n=1823) |
| ship_nodraft | 0.6158 (n=2034) | 0.6064 (n=207) | 0.6056 (n=704) | 0.6102 (n=1870) | 0.6188 (n=1823) |
| app_blend | 0.5872 (n=2034) | 0.5581 (n=207) | 0.5783 (n=704) | 0.5726 (n=1870) | 0.5685 (n=1823) |

## 2. EDGE gate: does the model add anything to Pinnacle at that time?

Blend [logit model map p, logit Pinnacle map p] cross-fit by quarter, scored out of sample, vs Pinnacle alone. Gate: gain >= 0.002 and 95% CI (series resampled) excludes 0.

| Test | n | Pinnacle ll | Blend ll | Gain | 95% CI | Gate |
|---|---|---|---|---|---|---|

Season-start series (either team in its first 10 games of the year): 315, tier-1 64
| wf_nodraft + Pinnacle open (all) | 2034 | 0.5863 | 0.5859 | +0.0003 | [-0.0036, +0.0040] | fail |
| wf_nodraft + Pinnacle open (tier-1) | 823 | 0.5968 | 0.5985 | -0.0017 | [-0.0072, +0.0037] | fail |
| wf_nodraft + Pinnacle open (Bo3/Bo5) | 1560 | 0.5721 | 0.5728 | -0.0007 | [-0.0049, +0.0035] | fail |
| wf_nodraft + Pinnacle open (season-start) | 315 | 0.6297 | 0.6238 | +0.0059 | [-0.0023, +0.0150] | fail |
| wf_nodraft + Pinnacle open (season-start tier-1) | 64 | 0.6875 | 0.6860 | +0.0015 | [-0.0106, +0.0145] | fail |
| wf_nodraft + Pinnacle t48 (all) | 207 | 0.5574 | 0.5749 | -0.0175 | [-0.0380, +0.0028] | fail |
| wf_nodraft + Pinnacle t48 (tier-1) | 123 | 0.5555 | 0.5764 | -0.0209 | [-0.0494, +0.0052] | fail |
| wf_nodraft + Pinnacle t48 (Bo3/Bo5) | 176 | 0.5401 | 0.5551 | -0.0151 | [-0.0369, +0.0044] | fail |
| wf_nodraft + Pinnacle t48 (season-start) | 32 | 0.6850 | 0.7383 | -0.0533 | [-0.1200, +0.0075] | fail |
| wf_nodraft + Pinnacle t24 (all) | 704 | 0.5759 | 0.5878 | -0.0119 | [-0.0194, -0.0048] | fail |
| wf_nodraft + Pinnacle t24 (tier-1) | 315 | 0.5774 | 0.5958 | -0.0184 | [-0.0305, -0.0074] | fail |
| wf_nodraft + Pinnacle t24 (Bo3/Bo5) | 576 | 0.5591 | 0.5734 | -0.0143 | [-0.0229, -0.0059] | fail |
| wf_nodraft + Pinnacle t24 (season-start) | 109 | 0.6916 | 0.7029 | -0.0113 | [-0.0300, +0.0072] | fail |
| wf_nodraft + Pinnacle t24 (season-start tier-1) | 30 | 0.7825 | 0.8249 | -0.0424 | [-0.0819, -0.0082] | fail |
| wf_nodraft + Pinnacle t6 (all) | 1870 | 0.5709 | 0.5754 | -0.0045 | [-0.0078, -0.0013] | fail |
| wf_nodraft + Pinnacle t6 (tier-1) | 788 | 0.5871 | 0.5939 | -0.0068 | [-0.0115, -0.0023] | fail |
| wf_nodraft + Pinnacle t6 (Bo3/Bo5) | 1438 | 0.5581 | 0.5623 | -0.0042 | [-0.0074, -0.0010] | fail |
| wf_nodraft + Pinnacle t6 (season-start) | 276 | 0.5991 | 0.6011 | -0.0019 | [-0.0078, +0.0038] | fail |
| wf_nodraft + Pinnacle t6 (season-start tier-1) | 57 | 0.6514 | 0.6619 | -0.0106 | [-0.0229, +0.0011] | fail |
| wf_nodraft + Pinnacle close (all) | 1823 | 0.5649 | 0.5718 | -0.0069 | [-0.0098, -0.0041] | fail |
| wf_nodraft + Pinnacle close (tier-1) | 786 | 0.5826 | 0.5882 | -0.0056 | [-0.0096, -0.0018] | fail |
| wf_nodraft + Pinnacle close (Bo3/Bo5) | 1401 | 0.5549 | 0.5607 | -0.0058 | [-0.0088, -0.0028] | fail |
| wf_nodraft + Pinnacle close (season-start) | 276 | 0.5919 | 0.5979 | -0.0060 | [-0.0123, +0.0001] | fail |
| wf_nodraft + Pinnacle close (season-start tier-1) | 63 | 0.6589 | 0.6710 | -0.0121 | [-0.0269, +0.0011] | fail |
| ship_nodraft + Pinnacle open (all) | 2034 | 0.5863 | 0.5840 | +0.0022 | [-0.0017, +0.0063] | fail |
| ship_nodraft + Pinnacle open (tier-1) | 823 | 0.5968 | 0.5956 | +0.0013 | [-0.0047, +0.0074] | fail |
| ship_nodraft + Pinnacle open (Bo3/Bo5) | 1560 | 0.5721 | 0.5721 | +0.0000 | [-0.0045, +0.0047] | fail |
| ship_nodraft + Pinnacle open (season-start) | 315 | 0.6297 | 0.6207 | +0.0090 | [-0.0005, +0.0195] | fail |
| ship_nodraft + Pinnacle open (season-start tier-1) | 64 | 0.6875 | 0.6792 | +0.0083 | [-0.0104, +0.0292] | fail |
| ship_nodraft + Pinnacle t48 (all) | 207 | 0.5574 | 0.5748 | -0.0174 | [-0.0388, +0.0019] | fail |
| ship_nodraft + Pinnacle t48 (tier-1) | 123 | 0.5555 | 0.5737 | -0.0182 | [-0.0472, +0.0073] | fail |
| ship_nodraft + Pinnacle t48 (Bo3/Bo5) | 176 | 0.5401 | 0.5534 | -0.0133 | [-0.0359, +0.0072] | fail |
| ship_nodraft + Pinnacle t48 (season-start) | 32 | 0.6850 | 0.7479 | -0.0630 | [-0.1365, +0.0050] | fail |
| ship_nodraft + Pinnacle t24 (all) | 704 | 0.5759 | 0.5865 | -0.0106 | [-0.0178, -0.0034] | fail |
| ship_nodraft + Pinnacle t24 (tier-1) | 315 | 0.5774 | 0.5936 | -0.0162 | [-0.0276, -0.0054] | fail |
| ship_nodraft + Pinnacle t24 (Bo3/Bo5) | 576 | 0.5591 | 0.5719 | -0.0128 | [-0.0212, -0.0046] | fail |
| ship_nodraft + Pinnacle t24 (season-start) | 109 | 0.6916 | 0.7007 | -0.0091 | [-0.0266, +0.0075] | fail |
| ship_nodraft + Pinnacle t24 (season-start tier-1) | 30 | 0.7825 | 0.8243 | -0.0419 | [-0.0788, -0.0085] | fail |
| ship_nodraft + Pinnacle t6 (all) | 1870 | 0.5709 | 0.5732 | -0.0023 | [-0.0052, +0.0007] | fail |
| ship_nodraft + Pinnacle t6 (tier-1) | 788 | 0.5871 | 0.5920 | -0.0050 | [-0.0098, -0.0003] | fail |
| ship_nodraft + Pinnacle t6 (Bo3/Bo5) | 1438 | 0.5581 | 0.5611 | -0.0030 | [-0.0064, +0.0006] | fail |
| ship_nodraft + Pinnacle t6 (season-start) | 276 | 0.5991 | 0.5993 | -0.0002 | [-0.0058, +0.0056] | fail |
| ship_nodraft + Pinnacle t6 (season-start tier-1) | 57 | 0.6514 | 0.6598 | -0.0084 | [-0.0205, +0.0026] | fail |
| ship_nodraft + Pinnacle close (all) | 1823 | 0.5649 | 0.5688 | -0.0039 | [-0.0061, -0.0017] | fail |
| ship_nodraft + Pinnacle close (tier-1) | 786 | 0.5826 | 0.5863 | -0.0037 | [-0.0071, -0.0004] | fail |
| ship_nodraft + Pinnacle close (Bo3/Bo5) | 1401 | 0.5549 | 0.5587 | -0.0038 | [-0.0064, -0.0013] | fail |
| ship_nodraft + Pinnacle close (season-start) | 276 | 0.5919 | 0.5966 | -0.0048 | [-0.0106, +0.0007] | fail |
| ship_nodraft + Pinnacle close (season-start tier-1) | 63 | 0.6589 | 0.6700 | -0.0111 | [-0.0238, +0.0006] | fail |

## 3. Betting simulation (the app's rule, flat 1 unit, real prices with margin)

Rule: Bo3/Bo5 only; edge = p x decimal - 1 >= 5%; underdog edge <= 20%. "Funded best" = best price among bet365, BetRivers, Betway at that time. CLV = taken decimal x Pinnacle fair close - 1. ROI CI resamples bets.

| Predictor | Priced at | Where | Bets | Win% | ROI | ROI 95% CI | Mean edge | CLV | CLV 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| app_blend | open | pinnacle | 288 | 56.9% | +2.1% | [-9.0%, +13.4%] | +9.6% | -0.44% | [-2.40%, +1.68%] |
| app_blend (tier-1) | open | pinnacle | 145 | 61.4% | +8.2% | [-7.4%, +23.4%] | +9.4% | -1.02% | [-3.32%, +1.27%] |
| app_blend | open | funded | 392 | 54.8% | +19.5% | [+5.4%, +34.1%] | +39.1% | +22.23% | [+14.76%, +31.27%] |
| app_blend (tier-1) | open | funded | 215 | 55.8% | +15.7% | [-0.5%, +32.8%] | +35.5% | +20.20% | [+11.94%, +29.84%] |
| app_blend | t24 | pinnacle | 134 | 56.7% | -2.2% | [-17.2%, +13.5%] | +10.6% | -4.47% | [-6.71%, -2.24%] |
| app_blend (tier-1) | t24 | pinnacle | 68 | 55.9% | -2.8% | [-25.4%, +19.3%] | +11.2% | -4.55% | [-7.26%, -1.92%] |
| app_blend | t24 | funded | 134 | 63.4% | +28.8% | [+3.4%, +59.7%] | +25.5% | +10.00% | [+2.07%, +19.35%] |
| app_blend (tier-1) | t24 | funded | 78 | 66.7% | +34.5% | [+0.5%, +78.9%] | +15.9% | +3.05% | [-2.74%, +11.80%] |
| app_blend | t6 | pinnacle | 214 | 51.9% | -6.8% | [-20.1%, +6.1%] | +8.1% | -3.88% | [-5.71%, -1.74%] |
| app_blend (tier-1) | t6 | pinnacle | 107 | 53.3% | -6.5% | [-23.8%, +10.9%] | +7.9% | -4.07% | [-5.42%, -2.63%] |
| app_blend | t6 | funded | 262 | 55.0% | +28.9% | [+10.2%, +48.7%] | +47.7% | +34.17% | [+22.07%, +47.74%] |
| app_blend (tier-1) | t6 | funded | 127 | 56.7% | +27.3% | [+3.0%, +51.5%] | +47.7% | +35.07% | [+20.52%, +52.11%] |
| app_blend | close | pinnacle | 189 | 49.2% | -0.3% | [-17.0%, +17.6%] | +8.2% | -5.23% | [-5.38%, -5.09%] |
| app_blend (tier-1) | close | pinnacle | 96 | 54.2% | +4.5% | [-17.6%, +28.7%] | +7.6% | -5.08% | [-5.26%, -4.90%] |
| app_blend | close | funded | 278 | 62.6% | +34.6% | [+17.4%, +53.1%] | +43.4% | +33.85% | [+23.57%, +45.93%] |
| app_blend (tier-1) | close | funded | 140 | 60.7% | +32.5% | [+9.2%, +57.3%] | +43.0% | +32.39% | [+20.18%, +47.08%] |
| wf_nodraft | open | pinnacle | 664 | 45.5% | +4.1% | [-6.1%, +13.9%] | +44.5% | -1.66% | [-3.98%, +1.39%] |
| wf_nodraft (tier-1) | open | pinnacle | 322 | 46.0% | +3.0% | [-11.2%, +17.4%] | +35.6% | -0.06% | [-3.45%, +5.13%] |
| wf_nodraft | open | funded | 642 | 46.3% | +14.3% | [+2.8%, +25.6%] | +54.1% | +10.86% | [+6.01%, +16.59%] |
| wf_nodraft (tier-1) | open | funded | 330 | 48.2% | +14.7% | [-0.4%, +29.9%] | +44.2% | +11.27% | [+5.50%, +17.76%] |
| wf_nodraft | t24 | pinnacle | 229 | 41.0% | -4.1% | [-20.9%, +12.5%] | +34.5% | -5.08% | [-7.69%, -2.48%] |
| wf_nodraft (tier-1) | t24 | pinnacle | 117 | 39.3% | -7.2% | [-31.3%, +17.2%] | +33.3% | -4.71% | [-7.33%, -1.87%] |
| wf_nodraft | t24 | funded | 202 | 45.5% | +9.5% | [-8.9%, +30.1%] | +39.8% | +2.49% | [-3.40%, +9.58%] |
| wf_nodraft (tier-1) | t24 | funded | 114 | 46.5% | +12.0% | [-12.8%, +37.7%] | +35.1% | -0.82% | [-5.71%, +5.86%] |
| wf_nodraft | t6 | pinnacle | 605 | 42.8% | -0.2% | [-10.5%, +10.1%] | +40.3% | -6.13% | [-7.42%, -4.82%] |
| wf_nodraft (tier-1) | t6 | pinnacle | 308 | 42.2% | -0.4% | [-15.1%, +15.1%] | +33.4% | -4.94% | [-6.18%, -3.63%] |
| wf_nodraft | t6 | funded | 558 | 45.5% | +19.1% | [+6.1%, +32.5%] | +51.4% | +11.01% | [+5.15%, +17.82%] |
| wf_nodraft (tier-1) | t6 | funded | 311 | 46.6% | +21.0% | [+4.5%, +38.2%] | +43.3% | +10.23% | [+3.76%, +17.87%] |
| wf_nodraft | close | pinnacle | 577 | 37.8% | -10.7% | [-20.8%, +0.3%] | +48.1% | -5.68% | [-5.80%, -5.56%] |
| wf_nodraft (tier-1) | close | pinnacle | 300 | 38.0% | -10.9% | [-25.1%, +3.7%] | +35.4% | -5.27% | [-5.39%, -5.16%] |
| wf_nodraft | close | funded | 588 | 41.0% | +5.1% | [-6.6%, +17.1%] | +55.1% | +10.72% | [+5.09%, +17.05%] |
| wf_nodraft (tier-1) | close | funded | 316 | 41.5% | +4.1% | [-11.8%, +19.9%] | +45.4% | +10.03% | [+3.81%, +17.24%] |
| ship_nodraft | open | pinnacle | 701 | 49.4% | +5.2% | [-3.9%, +15.0%] | +40.5% | -0.06% | [-2.27%, +2.83%] |
| ship_nodraft (tier-1) | open | pinnacle | 338 | 51.5% | +6.8% | [-6.9%, +21.0%] | +33.3% | +1.46% | [-1.91%, +6.59%] |
| ship_nodraft | open | funded | 656 | 48.2% | +12.4% | [+1.5%, +23.5%] | +52.7% | +12.16% | [+7.42%, +17.64%] |
| ship_nodraft (tier-1) | open | funded | 342 | 50.3% | +11.9% | [-2.6%, +26.7%] | +42.9% | +12.21% | [+6.45%, +18.58%] |
| ship_nodraft | t24 | pinnacle | 247 | 45.3% | -4.9% | [-20.7%, +10.9%] | +31.1% | -4.31% | [-6.99%, -1.50%] |
| ship_nodraft (tier-1) | t24 | pinnacle | 133 | 42.9% | -8.4% | [-29.8%, +15.3%] | +29.3% | -3.15% | [-6.41%, +0.88%] |
| ship_nodraft | t24 | funded | 223 | 49.8% | +14.6% | [-4.3%, +35.3%] | +36.4% | +3.30% | [-2.24%, +9.83%] |
| ship_nodraft (tier-1) | t24 | funded | 126 | 50.0% | +10.2% | [-13.2%, +35.7%] | +32.7% | +0.43% | [-4.61%, +7.08%] |
| ship_nodraft | t6 | pinnacle | 637 | 46.0% | -2.9% | [-12.3%, +6.8%] | +37.1% | -5.27% | [-6.46%, -4.05%] |
| ship_nodraft (tier-1) | t6 | pinnacle | 332 | 45.2% | -6.2% | [-19.1%, +7.4%] | +31.0% | -4.42% | [-5.52%, -3.32%] |
| ship_nodraft | t6 | funded | 560 | 47.1% | +11.8% | [-0.5%, +24.1%] | +52.1% | +11.55% | [+5.61%, +18.29%] |
| ship_nodraft (tier-1) | t6 | funded | 309 | 46.9% | +6.6% | [-8.1%, +22.0%] | +44.1% | +10.63% | [+4.28%, +17.99%] |
| ship_nodraft | close | pinnacle | 576 | 41.7% | -8.2% | [-18.4%, +2.2%] | +44.7% | -5.60% | [-5.72%, -5.49%] |
| ship_nodraft (tier-1) | close | pinnacle | 303 | 41.9% | -9.4% | [-23.4%, +5.5%] | +33.4% | -5.24% | [-5.35%, -5.14%] |
| ship_nodraft | close | funded | 608 | 43.1% | +1.0% | [-9.7%, +13.0%] | +53.6% | +10.60% | [+4.99%, +16.95%] |
| ship_nodraft (tier-1) | close | funded | 328 | 44.5% | +1.3% | [-12.9%, +16.6%] | +43.8% | +9.37% | [+3.17%, +16.56%] |
| pin_fair | open | funded | 245 | 36.7% | +21.4% | [-1.1%, +45.7%] | +52.5% | +36.24% | [+24.47%, +49.72%] |
| pin_fair (tier-1) | open | funded | 129 | 40.3% | +15.9% | [-11.1%, +44.5%] | +47.1% | +35.56% | [+22.47%, +51.31%] |
| pin_fair | t24 | funded | 50 | 36.0% | +37.6% | [-19.7%, +98.4%] | +45.2% | +31.22% | [+11.83%, +55.40%] |
| pin_fair (tier-1) | t24 | funded | 18 | 38.9% | +34.2% | [-43.9%, +126.4%] | +25.6% | +22.71% | [+1.17%, +57.38%] |
| pin_fair | t6 | funded | 151 | 44.4% | +79.6% | [+43.8%, +116.7%] | +71.4% | +63.98% | [+45.14%, +85.03%] |
| pin_fair (tier-1) | t6 | funded | 77 | 45.5% | +67.2% | [+23.5%, +114.2%] | +66.5% | +62.10% | [+39.94%, +88.20%] |
| pin_fair | close | funded | 200 | 47.0% | +50.4% | [+21.1%, +82.8%] | +53.2% | +53.16% | [+39.55%, +68.36%] |
| pin_fair (tier-1) | close | funded | 102 | 45.1% | +63.2% | [+19.2%, +114.1%] | +51.7% | +51.75% | [+35.61%, +70.33%] |
| pin_fair+guards | open | funded | 124 | 25.8% | -22.0% | [-46.9%, +5.6%] | +10.6% | +1.48% | [-2.59%, +5.73%] |
| pin_fair+guards (tier-1) | open | funded | 56 | 28.6% | -26.3% | [-59.2%, +9.5%] | +9.9% | +5.16% | [+0.69%, +9.68%] |
| pin_fair+guards | t24 | funded | 16 | 31.2% | -14.8% | [-77.1%, +65.9%] | +9.5% | -4.02% | [-14.33%, +4.33%] |
| pin_fair+guards (tier-1) | t24 | funded | 4 | 50.0% | +32.5% | [-100.0%, +165.0%] | +6.5% | +5.64% | [+2.10%, +9.19%] |
| pin_fair+guards | t6 | funded | 63 | 25.4% | -10.2% | [-50.2%, +33.1%] | +9.6% | +5.31% | [+1.09%, +9.48%] |
| pin_fair+guards (tier-1) | t6 | funded | 33 | 21.2% | -13.7% | [-66.3%, +47.7%] | +9.7% | +6.30% | [+0.41%, +12.15%] |
| pin_fair+guards | close | funded | 91 | 36.3% | +23.5% | [-22.0%, +76.0%] | +10.2% | +10.19% | [+9.41%, +11.01%] |
| pin_fair+guards (tier-1) | close | funded | 49 | 32.7% | +52.0% | [-21.6%, +139.3%] | +10.0% | +9.97% | [+9.06%, +10.90%] |

## 4. Season-start slice: betting sim (either team in its first 10 games of the year)

| Predictor | Priced at | Where | Bets | Win% | ROI | ROI 95% CI | CLV | CLV 95% CI |
|---|---|---|---|---|---|---|---|---|
| wf_nodraft | open | pinnacle | 59 | 37.3% | +14.5% | [-26.2%, +58.3%] | -4.02% | [-8.15%, +0.40%] |
| wf_nodraft | open | funded | 47 | 38.3% | +29.5% | [-20.8%, +85.1%] | +4.23% | [-6.26%, +18.26%] |
| wf_nodraft | t24 | pinnacle | 24 | 37.5% | +21.6% | [-45.0%, +96.7%] | -6.02% | [-11.37%, -0.38%] |
| wf_nodraft | t24 | funded | 16 | 43.8% | +65.2% | [-33.9%, +174.3%] | +19.12% | [-2.47%, +51.07%] |
| wf_nodraft | t6 | pinnacle | 48 | 37.5% | +17.9% | [-27.7%, +65.4%] | -8.88% | [-12.34%, -5.20%] |
| wf_nodraft | t6 | funded | 34 | 44.1% | +63.1% | [-6.4%, +141.5%] | +2.09% | [-9.15%, +19.19%] |
| wf_nodraft | close | pinnacle | 58 | 29.3% | -9.6% | [-47.1%, +34.1%] | -6.78% | [-7.24%, -6.33%] |
| wf_nodraft | close | funded | 43 | 32.6% | +2.7% | [-44.6%, +56.7%] | +1.85% | [-8.94%, +16.12%] |
| ship_nodraft | open | pinnacle | 63 | 36.5% | +16.7% | [-24.6%, +62.6%] | -2.47% | [-7.60%, +3.34%] |
| ship_nodraft | open | funded | 44 | 38.6% | +33.2% | [-21.0%, +91.6%] | +6.71% | [-5.10%, +22.47%] |
| ship_nodraft | t24 | pinnacle | 22 | 36.4% | +13.9% | [-54.5%, +95.8%] | -9.92% | [-15.06%, -5.19%] |
| ship_nodraft | t24 | funded | 12 | 41.7% | +72.8% | [-43.1%, +206.3%] | +16.81% | [-8.04%, +58.61%] |
| ship_nodraft | t6 | pinnacle | 49 | 36.7% | +8.8% | [-34.6%, +55.6%] | -6.54% | [-11.09%, -1.04%] |
| ship_nodraft | t6 | funded | 30 | 40.0% | +53.2% | [-22.4%, +135.3%] | +3.62% | [-10.05%, +23.30%] |
| ship_nodraft | close | pinnacle | 51 | 29.4% | -7.9% | [-50.7%, +40.8%] | -6.73% | [-7.18%, -6.30%] |
| ship_nodraft | close | funded | 38 | 28.9% | -8.4% | [-56.3%, +49.5%] | +4.94% | [-7.58%, +22.39%] |
| pin_fair+guards | open | funded | 6 | 16.7% | -72.8% | [-100.0%, -18.5%] | -1.45% | [-16.89%, +16.59%] |
| pin_fair+guards | t6 | funded | 3 | 0.0% | -100.0% | [-100.0%, -100.0%] | -7.85% | [-11.92%, -3.78%] |
| pin_fair+guards | close | funded | 3 | 66.7% | +26.0% | [-100.0%, +115.0%] | +9.61% | [+5.94%, +15.32%] |

## 5. Where do the alert edges live? Guarded rule (pin_fair+guards) by league and by book

Roadmap item 4: the alert budget (~150 OddsPapi calls a month) should go where edges hold up. Same guarded rule as the app, split Jan-Jun (H1) vs Jul-Dec (H2) 2026 so a league picked on H1 can be checked on H2. Priced at T-6h (alerts price 1-6 h out) and close. CLV vs Pinnacle no-vig close.

### Priced at t6

| Group | H1 bets | H1 CLV [95% CI] | H2 bets | H2 CLV [95% CI] | H2 ROI |
|---|---|---|---|---|---|
| league LPL | 4 | +5.34% [-0.65%, +13.67%] | 4 | +11.94% [+6.40%, +18.49%] | +89.6% |
| league LCK | 1 | +6.09% [+6.09%, +6.09%] | 5 | +2.27% [-5.26%, +8.85%] | +43.0% |
| league EM | 3 | +18.97% [+3.48%, +28.45%] | 0 | n/a | n/a |
| league LCKC | 0 | n/a | 2 | +8.62% [+3.62%, +13.62%] | +0.0% |
| league LEC | 3 | +6.99% [-25.65%, +27.00%] | 3 | +11.24% [+2.88%, +18.11%] | -100.0% |
| league LCS | 0 | n/a | 3 | +9.32% [-0.07%, +14.98%] | +8.3% |
| league CBLOL | 1 | -40.68% [-40.68%, -40.68%] | 3 | +4.96% [-6.30%, +11.65%] | -100.0% |
| league NACL | 3 | +12.61% [+12.61%, +12.61%] | 3 | +7.01% [+0.46%, +15.66%] | +25.0% |
| league EWC | 0 | n/a | 1 | +5.17% [+5.17%, +5.17%] | +400.0% |
| league LCP | 2 | -9.58% [-9.78%, -9.38%] | 0 | n/a | n/a |
| league ROL | 3 | -0.68% [-11.83%, +5.92%] | 0 | n/a | n/a |
| league PRM | 0 | n/a | 0 | n/a | n/a |
| league RL | 1 | +4.58% [+4.58%, +4.58%] | 0 | n/a | n/a |
| league LFL | 0 | n/a | 1 | +5.54% [+5.54%, +5.54%] | -100.0% |
| league TCL | 2 | -18.11% [-24.30%, -11.92%] | 0 | n/a | n/a |
| league WLDs | 0 | n/a | 2 | +39.89% [+21.27%, +58.51%] | +175.0% |
| book bet365 | 4 | +4.17% [+2.94%, +6.09%] | 33 | +9.22% [+4.11%, +14.11%] | +23.8% |
| book betrivers | 16 | +1.26% [-11.17%, +12.94%] | 3 | -8.67% [-25.24%, +5.54%] | +46.7% |
| book betway | 10 | +1.07% [-4.32%, +6.34%] | 3 | +1.08% [-10.84%, +17.86%] | -100.0% |
| all | 27 | +0.93% [-6.69%, +7.85%] | 36 | +8.27% [+3.52%, +13.07%] | +13.5% |

### Priced at close

| Group | H1 bets | H1 CLV [95% CI] | H2 bets | H2 CLV [95% CI] | H2 ROI |
|---|---|---|---|---|---|
| league LPL | 6 | +10.20% [+9.04%, +11.27%] | 7 | +11.60% [+9.02%, +13.91%] | +65.5% |
| league LCK | 4 | +8.85% [+6.78%, +10.98%] | 2 | +12.23% [+8.67%, +15.79%] | +175.0% |
| league EM | 5 | +8.05% [+6.29%, +10.00%] | 3 | +13.70% [+5.62%, +19.15%] | +111.0% |
| league LCKC | 1 | +10.74% [+10.74%, +10.74%] | 1 | +9.96% [+9.96%, +9.96%] | -100.0% |
| league LEC | 3 | +10.10% [+6.63%, +16.80%] | 7 | +12.13% [+9.29%, +15.02%] | +66.4% |
| league LCS | 2 | +7.29% [+7.00%, +7.59%] | 4 | +9.14% [+5.77%, +12.82%] | -34.2% |
| league CBLOL | 3 | +8.09% [+5.66%, +10.36%] | 2 | +7.90% [+5.97%, +9.84%] | -100.0% |
| league NACL | 3 | +11.20% [+5.94%, +15.32%] | 3 | +7.96% [+5.10%, +13.65%] | -40.0% |
| league EWC | 0 | n/a | 1 | +12.59% [+12.59%, +12.59%] | +350.0% |
| league LCP | 4 | +7.79% [+6.46%, +8.64%] | 1 | +11.20% [+11.20%, +11.20%] | +40.0% |
| league ROL | 1 | +18.14% [+18.14%, +18.14%] | 0 | n/a | n/a |
| league PRM | 0 | n/a | 1 | +5.87% [+5.87%, +5.87%] | -100.0% |
| league RL | 1 | +5.34% [+5.34%, +5.34%] | 0 | n/a | n/a |
| league LFL | 0 | n/a | 2 | +5.82% [+5.09%, +6.56%] | -42.9% |
| league TCL | 0 | n/a | 2 | +10.36% [+8.56%, +12.15%] | -27.8% |
| league WLDs | 0 | n/a | 4 | +7.86% [+6.23%, +9.49%] | -1.2% |
| book bet365 | 8 | +8.54% [+6.97%, +10.21%] | 48 | +11.16% [+9.99%, +12.31%] | +38.0% |
| book betrivers | 20 | +9.15% [+7.87%, +10.55%] | 10 | +10.01% [+8.01%, +12.26%] | +26.1% |
| book betway | 11 | +9.13% [+7.17%, +11.49%] | 6 | +9.78% [+6.69%, +13.07%] | -37.8% |
| all | 38 | +9.10% [+8.11%, +10.14%] | 53 | +10.97% [+9.84%, +12.11%] | +44.0% |
