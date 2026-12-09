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
Series: 2034 (Bo1 474, Bo3 1131, Bo5 429); tier-1 823. Pinnacle line first seen, hours before start (p10/p50/p90): [7.7, 19.1, 49.2]
By league: LPL 193, EM 174, LCK 164, LFL 160, LEC 147, PRM 134, LCKC 118, CBLOL 97, LCS 94, EWC 80, NACL 76, LCP 66, CD 65, ROL 55, RL 52
- bet365: priced 777 of these series
- betrivers: priced 1460 of these series
- betway: priced 193 of these series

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
| app_blend | open | pinnacle | 287 | 54.7% | -0.4% | [-11.9%, +11.3%] | +9.2% | -0.80% | [-2.82%, +1.39%] |
| app_blend (tier-1) | open | pinnacle | 141 | 59.6% | +6.9% | [-9.2%, +22.5%] | +9.2% | -0.74% | [-2.97%, +1.70%] |
| app_blend | open | funded | 293 | 53.2% | -2.4% | [-14.3%, +10.3%] | +14.8% | +0.64% | [-1.15%, +2.49%] |
| app_blend (tier-1) | open | funded | 157 | 56.7% | +1.3% | [-14.2%, +17.9%] | +15.0% | +1.40% | [-0.36%, +3.29%] |
| app_blend | t24 | pinnacle | 131 | 55.0% | -4.7% | [-20.3%, +11.3%] | +10.0% | -4.95% | [-7.27%, -2.70%] |
| app_blend (tier-1) | t24 | pinnacle | 66 | 54.5% | -3.9% | [-26.3%, +18.9%] | +10.8% | -4.59% | [-7.32%, -2.10%] |
| app_blend | t24 | funded | 99 | 62.6% | +18.9% | [-8.4%, +54.4%] | +11.4% | +0.30% | [-2.54%, +3.31%] |
| app_blend (tier-1) | t24 | funded | 63 | 65.1% | +29.8% | [-8.2%, +87.3%] | +11.3% | -0.50% | [-3.22%, +1.99%] |
| app_blend | t6 | pinnacle | 206 | 51.0% | -7.5% | [-20.8%, +6.2%] | +8.0% | -4.00% | [-5.88%, -1.78%] |
| app_blend (tier-1) | t6 | pinnacle | 102 | 52.0% | -8.1% | [-26.1%, +9.5%] | +7.8% | -4.07% | [-5.53%, -2.52%] |
| app_blend | t6 | funded | 170 | 55.9% | -1.0% | [-16.7%, +15.8%] | +9.3% | +0.35% | [-1.72%, +2.82%] |
| app_blend (tier-1) | t6 | funded | 73 | 57.5% | -2.0% | [-22.0%, +19.3%] | +9.1% | -0.99% | [-2.68%, +0.86%] |
| app_blend | close | pinnacle | 181 | 48.6% | -1.9% | [-18.8%, +16.2%] | +8.0% | -5.21% | [-5.37%, -5.07%] |
| app_blend (tier-1) | close | pinnacle | 95 | 53.7% | +4.4% | [-18.2%, +29.1%] | +7.5% | -5.07% | [-5.25%, -4.90%] |
| app_blend | close | funded | 189 | 64.6% | +17.1% | [+1.5%, +33.1%] | +13.6% | +5.47% | [+3.05%, +8.21%] |
| app_blend (tier-1) | close | funded | 89 | 61.8% | +13.8% | [-8.8%, +39.9%] | +11.7% | +2.93% | [+0.38%, +5.81%] |
| wf_nodraft | open | pinnacle | 656 | 46.0% | +8.0% | [-2.5%, +18.4%] | +42.1% | -0.89% | [-3.28%, +2.14%] |
| wf_nodraft (tier-1) | open | pinnacle | 308 | 47.1% | +11.9% | [-4.1%, +28.3%] | +35.2% | +1.20% | [-2.35%, +6.53%] |
| wf_nodraft | open | funded | 478 | 47.5% | +6.8% | [-4.5%, +18.4%] | +43.0% | -1.90% | [-3.70%, -0.00%] |
| wf_nodraft (tier-1) | open | funded | 237 | 52.3% | +16.4% | [+0.3%, +33.7%] | +33.7% | -1.24% | [-3.18%, +0.77%] |
| wf_nodraft | t24 | pinnacle | 223 | 40.8% | -9.4% | [-25.2%, +7.1%] | +32.5% | -4.60% | [-7.19%, -2.02%] |
| wf_nodraft (tier-1) | t24 | pinnacle | 114 | 38.6% | -13.9% | [-36.4%, +9.1%] | +32.1% | -4.44% | [-7.19%, -1.48%] |
| wf_nodraft | t24 | funded | 140 | 48.6% | +10.1% | [-10.8%, +32.6%] | +33.4% | -3.09% | [-6.76%, +0.80%] |
| wf_nodraft (tier-1) | t24 | funded | 83 | 51.8% | +24.6% | [-5.8%, +55.9%] | +34.4% | -2.19% | [-5.69%, +1.54%] |
| wf_nodraft | t6 | pinnacle | 585 | 42.6% | -2.2% | [-12.4%, +8.4%] | +38.7% | -5.61% | [-6.90%, -4.29%] |
| wf_nodraft (tier-1) | t6 | pinnacle | 299 | 41.1% | -6.0% | [-20.1%, +8.7%] | +33.0% | -4.56% | [-5.85%, -3.23%] |
| wf_nodraft | t6 | funded | 404 | 46.0% | +7.1% | [-5.5%, +20.5%] | +40.9% | -4.48% | [-6.35%, -2.52%] |
| wf_nodraft (tier-1) | t6 | funded | 216 | 48.1% | +14.1% | [-4.3%, +32.5%] | +32.7% | -4.43% | [-6.16%, -2.70%] |
| wf_nodraft | close | pinnacle | 577 | 37.6% | -11.3% | [-21.8%, -0.6%] | +44.3% | -5.66% | [-5.77%, -5.54%] |
| wf_nodraft (tier-1) | close | pinnacle | 306 | 36.9% | -14.5% | [-28.2%, +0.2%] | +33.0% | -5.25% | [-5.36%, -5.15%] |
| wf_nodraft | close | funded | 432 | 41.7% | -2.1% | [-14.6%, +11.0%] | +45.3% | -4.87% | [-6.30%, -3.36%] |
| wf_nodraft (tier-1) | close | funded | 229 | 41.9% | -3.6% | [-20.5%, +13.3%] | +33.4% | -4.41% | [-5.77%, -2.88%] |
| ship_nodraft | open | pinnacle | 665 | 49.2% | +4.8% | [-4.8%, +14.9%] | +41.2% | -0.38% | [-2.64%, +2.68%] |
| ship_nodraft (tier-1) | open | pinnacle | 321 | 51.4% | +7.3% | [-6.1%, +21.1%] | +33.7% | +1.03% | [-2.44%, +6.24%] |
| ship_nodraft | open | funded | 505 | 48.9% | +2.9% | [-8.6%, +14.1%] | +41.1% | -0.25% | [-2.11%, +1.70%] |
| ship_nodraft (tier-1) | open | funded | 256 | 51.6% | +5.9% | [-9.4%, +22.6%] | +31.4% | +0.77% | [-1.53%, +3.46%] |
| ship_nodraft | t24 | pinnacle | 254 | 44.5% | -4.5% | [-19.7%, +11.8%] | +29.8% | -4.76% | [-7.30%, -2.01%] |
| ship_nodraft (tier-1) | t24 | pinnacle | 133 | 42.9% | -6.1% | [-28.6%, +17.7%] | +29.0% | -3.64% | [-6.78%, +0.32%] |
| ship_nodraft | t24 | funded | 156 | 53.8% | +20.8% | [-0.9%, +43.6%] | +31.1% | -0.42% | [-3.99%, +3.86%] |
| ship_nodraft (tier-1) | t24 | funded | 95 | 53.7% | +20.3% | [-8.9%, +50.8%] | +33.2% | -0.13% | [-4.34%, +5.22%] |
| ship_nodraft | t6 | pinnacle | 629 | 45.2% | -2.8% | [-12.0%, +7.3%] | +36.6% | -5.48% | [-6.65%, -4.25%] |
| ship_nodraft (tier-1) | t6 | pinnacle | 325 | 44.0% | -6.8% | [-19.8%, +6.8%] | +30.9% | -4.52% | [-5.66%, -3.34%] |
| ship_nodraft | t6 | funded | 432 | 47.2% | +1.0% | [-10.5%, +13.4%] | +38.6% | -3.78% | [-5.49%, -2.03%] |
| ship_nodraft (tier-1) | t6 | funded | 226 | 46.9% | -3.0% | [-18.6%, +13.3%] | +31.2% | -4.28% | [-5.88%, -2.60%] |
| ship_nodraft | close | pinnacle | 559 | 41.5% | -6.4% | [-17.3%, +4.4%] | +44.7% | -5.62% | [-5.73%, -5.51%] |
| ship_nodraft (tier-1) | close | pinnacle | 299 | 41.8% | -8.4% | [-22.2%, +6.2%] | +33.2% | -5.26% | [-5.38%, -5.15%] |
| ship_nodraft | close | funded | 471 | 42.3% | -7.2% | [-18.6%, +4.4%] | +42.1% | -5.05% | [-6.39%, -3.64%] |
| ship_nodraft (tier-1) | close | funded | 247 | 42.9% | -8.3% | [-23.7%, +7.0%] | +31.3% | -4.41% | [-5.67%, -3.05%] |
| pin_fair | open | funded | 164 | 26.8% | -22.1% | [-44.2%, +1.4%] | +18.0% | +1.57% | [-1.99%, +4.94%] |
| pin_fair (tier-1) | open | funded | 84 | 31.0% | -22.9% | [-49.2%, +5.7%] | +17.9% | +3.23% | [-0.39%, +7.01%] |
| pin_fair | t24 | funded | 34 | 29.4% | +0.5% | [-54.2%, +65.2%] | +10.1% | +5.12% | [-3.18%, +14.76%] |
| pin_fair (tier-1) | t24 | funded | 14 | 21.4% | -34.6% | [-100.0%, +35.7%] | +8.4% | +4.91% | [-4.11%, +15.34%] |
| pin_fair | t6 | funded | 91 | 34.1% | +33.3% | [-8.0%, +75.2%] | +10.0% | +8.65% | [+4.72%, +12.71%] |
| pin_fair (tier-1) | t6 | funded | 40 | 32.5% | +30.7% | [-27.1%, +89.3%] | +9.1% | +5.91% | [+1.11%, +10.70%] |
| pin_fair | close | funded | 137 | 41.6% | +22.3% | [-11.0%, +59.5%] | +15.3% | +15.30% | [+12.66%, +18.58%] |
| pin_fair (tier-1) | close | funded | 69 | 34.8% | +36.1% | [-21.2%, +101.6%] | +13.6% | +13.65% | [+11.25%, +16.49%] |
