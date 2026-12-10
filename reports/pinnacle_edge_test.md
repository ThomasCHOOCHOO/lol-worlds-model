# Edge against Pinnacle (and Thomas's books)


## Verdict (hand-written 2026-12-09; tables below are generated)

- **The model adds nothing to Pinnacle.** EDGE gate fails at every time (open, T-48h, T-24h, T-6h, close), all leagues and tier-1. Best case: no-draft walk-forward + Pinnacle open, +0.0012 [-0.0026, +0.0048]. Near start the blend is significantly worse than Pinnacle alone.
- **The shipped app blend (marketBlend.ts) is slightly worse than raw Pinnacle**: series log-loss 0.5871 vs 0.5863 at open, 0.5684 vs 0.5649 at close. Its weights were fit on Polymarket/Kalshi, which are much softer than Pinnacle.
- **The +13-18% Polymarket-open ROI does not replicate.** App rule priced at Pinnacle's open: 287 bets, ROI -0.4% [-11.9%, +11.3%], CLV -0.8%. At Thomas's funded books, no strategy has an ROI CI clear of 0 except a few among ~60 cuts (expected by chance), and none pair that with a clean CLV.
- **Pinnacle opens late**: median first quote 19 h before start (p10 8 h, p90 49 h). Only 35% of series have a Pinnacle price at T-24h, so the 24-48 h alert window mostly prices against the median of soft books, not Pinnacle.
- **Soft books vs Pinnacle no-vig** ("pin_fair" rows): funded-book quotes 5%+ better than Pinnacle's fair price exist (CLV +9% at T-6h, +15% at close), but ROI CIs straddle 0 and ~40% of those quotes were last updated 6+ h before start, so many are probably stale or suspended lines that could not really be bet. Only live checks (the app's CLV ledger) can tell.


Generated 2026-12-09 07:01 UTC by src/pinnacle_edge_test.py.

OddsPapi: 3324 finished 2026 fixtures, 2551 with any book history, 2340 with Pinnacle. Book coverage: pinnacle 2340, bet365 934, betrivers 1775, betway 231
Matched to an OE series with Pinnacle prices: 2034; unmatched fixtures: 184.
Most common unmatched names: Nongshim Redforce Challengers (35), We Love Gaming (9), Leo (8), The Ruddy Sack (6), Gtz Bulls (6), Ole Miss eSports (5), 4 Swines And A Bum (5), 9Z Team (4), Edward Gaming Youth Team (4), Hle Challengers (4), Esuba Academy (3), Brod & Friends (2), KC Blue Stars (2), Team Spain (1), Team France (1), Team Paradox (1), Bitfix Rich Gang (1), Universitat de Barcelona (1), Fraggerz (1), Stallions (1)
- **Betway history is unreliable near start** (added after the first draft): ~3.5% of its pre-start quotes are 0.2+ away from Pinnacle's and look in-play. Without guards these create absurd "edges" (mean +40-70%) in every funded-book row below, so ignore unguarded funded rows.
- **The new app rule (pin_fair+guards: funded quote changed within 6 h, edge 5-20% vs Pinnacle no-vig)**: 63-124 bets per time, CLV vs Pinnacle close +1.5% (open) to +10% (close), ROI CIs straddle 0 (small n, mostly underdogs). Positive CLV is the right sign; it is not proof of profit. The CLV ledger in January is the real test.

Generated 2026-12-10 01:32 UTC by src/pinnacle_edge_test.py.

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
| wf_nodraft | 0.6212 (n=2034) | 0.6141 (n=207) | 0.6094 (n=704) | 0.6174 (n=1870) | 0.6237 (n=1823) |
| ship_nodraft | 0.6160 (n=2034) | 0.6065 (n=207) | 0.6051 (n=704) | 0.6108 (n=1870) | 0.6189 (n=1823) |
| app_blend | 0.5871 (n=2034) | 0.5572 (n=207) | 0.5777 (n=704) | 0.5726 (n=1870) | 0.5684 (n=1823) |

## 2. EDGE gate: does the model add anything to Pinnacle at that time?

Blend [logit model map p, logit Pinnacle map p] cross-fit by quarter, scored out of sample, vs Pinnacle alone. Gate: gain >= 0.002 and 95% CI (series resampled) excludes 0.

| Test | n | Pinnacle ll | Blend ll | Gain | 95% CI | Gate |
|---|---|---|---|---|---|---|
| wf_nodraft + Pinnacle open (all) | 2034 | 0.5863 | 0.5850 | +0.0012 | [-0.0026, +0.0048] | fail |
| wf_nodraft + Pinnacle open (tier-1) | 823 | 0.5968 | 0.5986 | -0.0018 | [-0.0078, +0.0041] | fail |
| wf_nodraft + Pinnacle open (Bo3/Bo5) | 1560 | 0.5721 | 0.5728 | -0.0007 | [-0.0052, +0.0040] | fail |
| wf_nodraft + Pinnacle t48 (all) | 207 | 0.5574 | 0.5759 | -0.0185 | [-0.0384, +0.0009] | fail |
| wf_nodraft + Pinnacle t48 (tier-1) | 123 | 0.5555 | 0.5765 | -0.0210 | [-0.0496, +0.0058] | fail |
| wf_nodraft + Pinnacle t48 (Bo3/Bo5) | 176 | 0.5401 | 0.5559 | -0.0158 | [-0.0370, +0.0043] | fail |
| wf_nodraft + Pinnacle t24 (all) | 704 | 0.5759 | 0.5869 | -0.0110 | [-0.0187, -0.0033] | fail |
| wf_nodraft + Pinnacle t24 (tier-1) | 315 | 0.5774 | 0.5957 | -0.0184 | [-0.0309, -0.0070] | fail |
| wf_nodraft + Pinnacle t24 (Bo3/Bo5) | 576 | 0.5591 | 0.5724 | -0.0133 | [-0.0221, -0.0045] | fail |
| wf_nodraft + Pinnacle t6 (all) | 1870 | 0.5709 | 0.5742 | -0.0033 | [-0.0063, -0.0005] | fail |
| wf_nodraft + Pinnacle t6 (tier-1) | 788 | 0.5871 | 0.5942 | -0.0071 | [-0.0123, -0.0022] | fail |
| wf_nodraft + Pinnacle t6 (Bo3/Bo5) | 1438 | 0.5581 | 0.5620 | -0.0038 | [-0.0073, -0.0004] | fail |
| wf_nodraft + Pinnacle close (all) | 1823 | 0.5649 | 0.5698 | -0.0049 | [-0.0073, -0.0025] | fail |
| wf_nodraft + Pinnacle close (tier-1) | 786 | 0.5826 | 0.5880 | -0.0054 | [-0.0092, -0.0016] | fail |
| wf_nodraft + Pinnacle close (Bo3/Bo5) | 1401 | 0.5549 | 0.5596 | -0.0047 | [-0.0076, -0.0019] | fail |
| ship_nodraft + Pinnacle open (all) | 2034 | 0.5863 | 0.5844 | +0.0018 | [-0.0020, +0.0056] | fail |
| ship_nodraft + Pinnacle open (tier-1) | 823 | 0.5968 | 0.5962 | +0.0006 | [-0.0055, +0.0067] | fail |
| ship_nodraft + Pinnacle open (Bo3/Bo5) | 1560 | 0.5721 | 0.5724 | -0.0003 | [-0.0048, +0.0043] | fail |
| ship_nodraft + Pinnacle t48 (all) | 207 | 0.5574 | 0.5762 | -0.0188 | [-0.0411, +0.0018] | fail |
| ship_nodraft + Pinnacle t48 (tier-1) | 123 | 0.5555 | 0.5743 | -0.0187 | [-0.0469, +0.0072] | fail |
| ship_nodraft + Pinnacle t48 (Bo3/Bo5) | 176 | 0.5401 | 0.5557 | -0.0156 | [-0.0388, +0.0058] | fail |
| ship_nodraft + Pinnacle t24 (all) | 704 | 0.5759 | 0.5871 | -0.0112 | [-0.0191, -0.0039] | fail |
| ship_nodraft + Pinnacle t24 (tier-1) | 315 | 0.5774 | 0.5944 | -0.0171 | [-0.0288, -0.0058] | fail |
| ship_nodraft + Pinnacle t24 (Bo3/Bo5) | 576 | 0.5591 | 0.5725 | -0.0134 | [-0.0222, -0.0049] | fail |
| ship_nodraft + Pinnacle t6 (all) | 1870 | 0.5709 | 0.5738 | -0.0029 | [-0.0057, -0.0000] | fail |
| ship_nodraft + Pinnacle t6 (tier-1) | 788 | 0.5871 | 0.5925 | -0.0054 | [-0.0104, -0.0009] | fail |
| ship_nodraft + Pinnacle t6 (Bo3/Bo5) | 1438 | 0.5581 | 0.5615 | -0.0034 | [-0.0069, -0.0001] | fail |
| ship_nodraft + Pinnacle close (all) | 1823 | 0.5649 | 0.5691 | -0.0042 | [-0.0065, -0.0019] | fail |
| ship_nodraft + Pinnacle close (tier-1) | 786 | 0.5826 | 0.5865 | -0.0039 | [-0.0074, -0.0006] | fail |
| ship_nodraft + Pinnacle close (Bo3/Bo5) | 1401 | 0.5549 | 0.5588 | -0.0039 | [-0.0066, -0.0014] | fail |

## 3. Betting simulation (the app's rule, flat 1 unit, real prices with margin)

Rule: Bo3/Bo5 only; edge = p x decimal - 1 >= 5%; underdog edge <= 20%. "Funded best" = best price among bet365, BetRivers, Betway at that time. CLV = taken decimal x Pinnacle fair close - 1. ROI CI resamples bets.

| Predictor | Priced at | Where | Bets | Win% | ROI | ROI 95% CI | Mean edge | CLV | CLV 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| app_blend | open | pinnacle | 287 | 54.7% | -0.4% | [-12.0%, +10.8%] | +9.2% | -0.80% | [-2.82%, +1.34%] |
| app_blend (tier-1) | open | pinnacle | 141 | 59.6% | +6.9% | [-9.7%, +22.7%] | +9.2% | -0.74% | [-3.00%, +1.71%] |
| app_blend | open | funded | 389 | 54.0% | +18.5% | [+4.1%, +33.2%] | +39.2% | +22.55% | [+14.93%, +31.09%] |
| app_blend (tier-1) | open | funded | 215 | 55.8% | +15.4% | [-1.0%, +32.3%] | +35.3% | +20.45% | [+12.22%, +29.80%] |
| app_blend | t24 | pinnacle | 131 | 55.0% | -4.7% | [-21.4%, +10.7%] | +10.0% | -4.95% | [-7.30%, -2.59%] |
| app_blend (tier-1) | t24 | pinnacle | 66 | 54.5% | -3.9% | [-25.7%, +18.6%] | +10.8% | -4.59% | [-7.33%, -2.04%] |
| app_blend | t24 | funded | 129 | 63.6% | +29.3% | [+2.4%, +60.8%] | +25.8% | +11.01% | [+2.79%, +21.24%] |
| app_blend (tier-1) | t24 | funded | 74 | 67.6% | +36.0% | [+0.5%, +82.5%] | +16.1% | +3.88% | [-2.13%, +12.88%] |
| app_blend | t6 | pinnacle | 206 | 51.0% | -7.5% | [-21.2%, +6.3%] | +8.0% | -4.00% | [-5.92%, -1.88%] |
| app_blend (tier-1) | t6 | pinnacle | 102 | 52.0% | -8.1% | [-26.6%, +10.5%] | +7.8% | -4.07% | [-5.52%, -2.58%] |
| app_blend | t6 | funded | 258 | 55.0% | +30.2% | [+11.7%, +49.7%] | +48.2% | +34.65% | [+22.33%, +48.61%] |
| app_blend (tier-1) | t6 | funded | 124 | 55.6% | +25.9% | [+1.0%, +53.1%] | +48.8% | +36.06% | [+20.54%, +53.74%] |
| app_blend | close | pinnacle | 181 | 48.6% | -1.9% | [-18.8%, +15.8%] | +8.0% | -5.21% | [-5.37%, -5.07%] |
| app_blend (tier-1) | close | pinnacle | 95 | 53.7% | +4.4% | [-18.7%, +29.1%] | +7.5% | -5.07% | [-5.25%, -4.90%] |
| app_blend | close | funded | 280 | 62.9% | +35.1% | [+18.0%, +52.7%] | +43.0% | +33.80% | [+23.20%, +45.45%] |
| app_blend (tier-1) | close | funded | 141 | 61.7% | +33.8% | [+11.6%, +57.3%] | +42.7% | +32.18% | [+19.83%, +46.61%] |
| wf_nodraft | open | pinnacle | 656 | 46.0% | +8.0% | [-2.6%, +18.7%] | +42.1% | -0.89% | [-3.17%, +1.97%] |
| wf_nodraft (tier-1) | open | pinnacle | 308 | 47.1% | +11.9% | [-4.2%, +27.6%] | +35.2% | +1.20% | [-2.44%, +6.88%] |
| wf_nodraft | open | funded | 618 | 46.6% | +15.1% | [+3.6%, +27.0%] | +53.3% | +11.53% | [+6.39%, +17.32%] |
| wf_nodraft (tier-1) | open | funded | 311 | 50.2% | +20.0% | [+4.2%, +36.2%] | +45.6% | +12.50% | [+6.43%, +19.39%] |
| wf_nodraft | t24 | pinnacle | 223 | 40.8% | -9.4% | [-25.0%, +7.1%] | +32.5% | -4.60% | [-7.25%, -1.91%] |
| wf_nodraft (tier-1) | t24 | pinnacle | 114 | 38.6% | -13.9% | [-36.3%, +10.4%] | +32.1% | -4.44% | [-7.20%, -1.47%] |
| wf_nodraft | t24 | funded | 203 | 45.3% | +8.9% | [-9.8%, +28.8%] | +37.1% | +2.67% | [-3.22%, +9.63%] |
| wf_nodraft (tier-1) | t24 | funded | 116 | 48.3% | +16.6% | [-7.0%, +43.5%] | +33.4% | -0.89% | [-5.73%, +5.94%] |
| wf_nodraft | t6 | pinnacle | 585 | 42.6% | -2.2% | [-12.1%, +8.5%] | +38.7% | -5.61% | [-6.94%, -4.21%] |
| wf_nodraft (tier-1) | t6 | pinnacle | 299 | 41.1% | -6.0% | [-19.6%, +8.9%] | +33.0% | -4.56% | [-5.86%, -3.12%] |
| wf_nodraft | t6 | funded | 544 | 45.8% | +17.5% | [+4.9%, +30.7%] | +51.2% | +11.91% | [+5.79%, +18.93%] |
| wf_nodraft (tier-1) | t6 | funded | 300 | 47.3% | +19.5% | [+2.6%, +36.2%] | +44.3% | +11.19% | [+4.41%, +19.35%] |
| wf_nodraft | close | pinnacle | 577 | 37.6% | -11.3% | [-21.7%, -0.8%] | +44.3% | -5.66% | [-5.77%, -5.54%] |
| wf_nodraft (tier-1) | close | pinnacle | 306 | 36.9% | -14.5% | [-28.3%, +0.3%] | +33.0% | -5.25% | [-5.36%, -5.15%] |
| wf_nodraft | close | funded | 570 | 42.1% | +7.6% | [-4.4%, +19.9%] | +54.4% | +11.63% | [+5.82%, +18.29%] |
| wf_nodraft (tier-1) | close | funded | 308 | 42.9% | +6.1% | [-9.2%, +22.9%] | +45.4% | +10.49% | [+3.85%, +17.97%] |
| ship_nodraft | open | pinnacle | 665 | 49.2% | +4.8% | [-5.0%, +14.3%] | +41.2% | -0.38% | [-2.70%, +2.47%] |
| ship_nodraft (tier-1) | open | pinnacle | 321 | 51.4% | +7.3% | [-6.6%, +21.9%] | +33.7% | +1.03% | [-2.52%, +6.37%] |
| ship_nodraft | open | funded | 641 | 48.0% | +13.0% | [+2.1%, +24.6%] | +52.0% | +12.10% | [+7.26%, +17.57%] |
| ship_nodraft (tier-1) | open | funded | 340 | 49.4% | +10.9% | [-3.5%, +26.2%] | +42.8% | +12.33% | [+6.77%, +18.72%] |
| ship_nodraft | t24 | pinnacle | 254 | 44.5% | -4.5% | [-19.9%, +11.8%] | +29.8% | -4.76% | [-7.36%, -1.84%] |
| ship_nodraft (tier-1) | t24 | pinnacle | 133 | 42.9% | -6.1% | [-27.6%, +18.5%] | +29.0% | -3.64% | [-6.96%, +0.29%] |
| ship_nodraft | t24 | funded | 213 | 50.2% | +13.6% | [-5.1%, +33.9%] | +36.2% | +3.79% | [-1.82%, +10.70%] |
| ship_nodraft (tier-1) | t24 | funded | 123 | 48.8% | +5.6% | [-17.6%, +30.6%] | +32.9% | +0.09% | [-5.04%, +6.92%] |
| ship_nodraft | t6 | pinnacle | 629 | 45.2% | -2.8% | [-12.1%, +7.4%] | +36.6% | -5.48% | [-6.64%, -4.26%] |
| ship_nodraft (tier-1) | t6 | pinnacle | 325 | 44.0% | -6.8% | [-19.7%, +6.4%] | +30.9% | -4.52% | [-5.67%, -3.30%] |
| ship_nodraft | t6 | funded | 564 | 46.8% | +12.7% | [+0.5%, +25.9%] | +50.6% | +11.74% | [+5.80%, +18.70%] |
| ship_nodraft (tier-1) | t6 | funded | 315 | 45.7% | +5.8% | [-8.9%, +21.5%] | +43.2% | +10.02% | [+3.52%, +17.17%] |
| ship_nodraft | close | pinnacle | 559 | 41.5% | -6.4% | [-17.1%, +4.5%] | +44.7% | -5.62% | [-5.73%, -5.50%] |
| ship_nodraft (tier-1) | close | pinnacle | 299 | 41.8% | -8.4% | [-22.4%, +6.1%] | +33.2% | -5.26% | [-5.37%, -5.15%] |
| ship_nodraft | close | funded | 608 | 42.9% | +2.7% | [-8.8%, +14.1%] | +51.9% | +10.11% | [+4.78%, +16.40%] |
| ship_nodraft (tier-1) | close | funded | 330 | 43.3% | -0.2% | [-14.7%, +14.6%] | +43.3% | +9.28% | [+3.08%, +16.07%] |
| pin_fair | open | funded | 245 | 36.7% | +21.4% | [-1.3%, +45.5%] | +52.5% | +36.24% | [+23.86%, +49.61%] |
| pin_fair (tier-1) | open | funded | 129 | 40.3% | +15.9% | [-10.7%, +42.9%] | +47.1% | +35.56% | [+22.36%, +51.07%] |
| pin_fair | t24 | funded | 50 | 36.0% | +37.6% | [-17.2%, +98.4%] | +45.2% | +31.22% | [+11.93%, +56.09%] |
| pin_fair (tier-1) | t24 | funded | 18 | 38.9% | +34.2% | [-47.5%, +123.1%] | +25.6% | +22.71% | [+1.42%, +58.07%] |
| pin_fair | t6 | funded | 151 | 44.4% | +79.6% | [+44.0%, +117.4%] | +71.4% | +63.98% | [+44.65%, +86.01%] |
| pin_fair (tier-1) | t6 | funded | 77 | 45.5% | +67.2% | [+22.3%, +112.5%] | +66.5% | +62.10% | [+39.28%, +88.28%] |
| pin_fair | close | funded | 200 | 47.0% | +50.4% | [+20.7%, +82.0%] | +53.2% | +53.16% | [+39.60%, +68.30%] |
| pin_fair (tier-1) | close | funded | 102 | 45.1% | +63.2% | [+18.4%, +114.4%] | +51.7% | +51.75% | [+36.69%, +70.24%] |
| pin_fair+guards | open | funded | 124 | 25.8% | -22.0% | [-47.8%, +6.7%] | +10.6% | +1.48% | [-2.61%, +5.85%] |
| pin_fair+guards (tier-1) | open | funded | 56 | 28.6% | -26.3% | [-59.4%, +11.3%] | +9.9% | +5.16% | [+0.65%, +9.84%] |
| pin_fair+guards | t24 | funded | 16 | 31.2% | -14.8% | [-79.2%, +62.7%] | +9.5% | -4.02% | [-14.42%, +4.53%] |
| pin_fair+guards (tier-1) | t24 | funded | 4 | 50.0% | +32.5% | [-100.0%, +165.0%] | +6.5% | +5.64% | [+2.10%, +9.19%] |
| pin_fair+guards | t6 | funded | 63 | 25.4% | -10.2% | [-49.1%, +33.9%] | +9.6% | +5.31% | [+1.12%, +9.53%] |
| pin_fair+guards (tier-1) | t6 | funded | 33 | 21.2% | -13.7% | [-67.4%, +47.2%] | +9.7% | +6.30% | [+0.50%, +12.30%] |
| pin_fair+guards | close | funded | 91 | 36.3% | +23.5% | [-22.7%, +75.6%] | +10.2% | +10.19% | [+9.39%, +11.00%] |
| pin_fair+guards (tier-1) | close | funded | 49 | 32.7% | +52.0% | [-24.5%, +141.5%] | +10.0% | +9.97% | [+9.03%, +10.91%] |
