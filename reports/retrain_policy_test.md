# Retrain before the 2027 season? Rolling-origin gate (2026-12-09)

Question: refit the pre-game coefficients on data through 2026-12-06 before the Jan 14 2027 season start?
The direct gate (shipped v1.4.2 coefs vs a retrain, scored on games after the shipped windows) has too few offseason games:
Oct 1 to Dec 6, n=635: nodraft +0.0035 [-0.0010, +0.0080], full +0.0037 [-0.0008, +0.0082]. FAIL.

So `src/retrain_policy_test.py` replays the same decision at past dates. At each anchor T:
fresh = retrain with windows ending T, stale = windows ending T - 66 days (Oct 1 -> Dec 6), both scored on [T, T+120d).
Same code for both arms (pipeline.fit_candidate), offsets fit before each arm's own cutoff. Data: 30,214 games to 2026-12-06.

## Season-start replay (the actual decision: ship Dec 6, bet Jan to Apr)
| ship date | scored | n | nodraft gain | full gain |
|---|---|---|---|---|
| 2024-12-06 | 2025-01-01..04-30 | 3,901 | -0.0023 | -0.0054 |
| 2025-12-06 | 2026-01-01..04-30 | 3,893 | -0.0060 | -0.0038 |
| pooled | | 7,794 | **-0.0042 [-0.0067, -0.0018]** | **-0.0046 [-0.0081, -0.0011]** |

Tier-1 + intl only (n=2,005): nodraft -0.0011 [-0.0054, +0.0032], full -0.0012 [-0.0068, +0.0056].
A December retrain made Jan-Apr predictions worse in both past years, with the CI excluding 0. Likely cause: the calibration
window (Sep to Dec) is Worlds plus offseason events, which do not look like spring splits.

## Rolling anchors (all seasons)
Anchors 2025-01/05/09, 2026-01/05/09, n=19,779: pooled nodraft +0.0207, full +0.0177 (CI > 0), but all of it is the
2026-05-01 anchor (+0.0996): its stale arm calibrates on Nov 24 to Feb 24 (offseason), and isotonic then outputs 0.001/0.999.
Without that anchor (n=15,578): nodraft -0.0006 [-0.0030, +0.0018], full -0.0018 [-0.0046, +0.0010]. No gain.

## Verdict
FAIL. Coefficients stay as shipped (v1.4.2). Ratings are already current through Dec 6, which is what matters for January.
Two lessons for the pipeline:
- Never promote coefficients whose calibration window is mostly offseason (roughly Nov to Feb ends). Best time to retrain: after spring splits, about May to July.
- `fit_candidate` isotonic maps can hit the 0.001/0.999 clip on thin windows; the gate catches it, but a promotion should also reject any map that saturates.
