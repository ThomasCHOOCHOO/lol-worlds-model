# Live win probability v2 (any minute, full game state)

Games: 26,302 (22,991 train < 2026-07-01, 3,311 test). State rows: 695,533. Gold: last. Excluded 705 chronobreak/bad-join games.

## Gate

| test | rows | v1 log-loss | v2 log-loss | gain | 95% CI | pass |
|---|---|---|---|---|---|---|
| primary: t=10/15/20/25 | 12,665 | 0.4520 | 0.4372 | +0.0149 | [+0.0084, +0.0224] | PASS |
| secondary: every minute >= 10 | 68,833 | 0.4598 | 0.4291 | +0.0307 | [+0.0226, +0.0403] | PASS |

Shipping verdict: **PASS** (both rows must pass).

## By game phase (test, every minute)

| minutes | rows | pre-game ll | v1 ll | v2 ll | v2 acc | v2 ECE |
|---|---|---|---|---|---|---|
| 5-10 | 16,555 | 0.6229 | pre-game | 0.5826 | 0.686 | 0.017 |
| 10-15 | 16,555 | 0.6229 | 0.5335 | 0.5120 | 0.736 | 0.019 |
| 15-20 | 16,524 | 0.6236 | 0.4560 | 0.4361 | 0.790 | 0.017 |
| 20-25 | 15,764 | 0.6338 | 0.4007 | 0.3803 | 0.820 | 0.017 |
| 25-30 | 11,639 | 0.6680 | 0.4003 | 0.3621 | 0.833 | 0.018 |
| 30-35 | 5,799 | 0.6976 | 0.4808 | 0.4141 | 0.809 | 0.019 |
| 35-end | 2,552 | 0.7160 | 0.5957 | 0.4866 | 0.777 | 0.037 |

## What each thing is worth (logit change, blue minus red)

| feature | 15 min | 25 min | 35 min |
|---|---|---|---|
| pre_logit | +0.798 | +0.544 | +0.354 |
| gold_k | +0.562 | +0.373 | +0.239 |
| towers | -0.066 | -0.015 | -0.034 |
| inhibs_down | +0.162 | +0.204 | +0.269 |
| drakes | +0.309 | +0.257 | +0.146 |
| soul_point | +0.234 | +0.179 | +0.082 |
| soul | +0.416 | +0.719 | +0.738 |
| elder_buff | +0.125 | +0.312 | +0.678 |
| baron_buff | +0.250 | +0.378 | +0.527 |
| barons | +0.114 | +0.030 | -0.088 |

Logit +0.4 is about 50% -> 60%. gold_k is per 1,000 gold.

## Reading this

- v2 replaces the four 10/15/20/25 buckets with one model whose weights slide
  with game time, so it gives a number at every minute from 5:00 (v1 showed
  pre-game until 10:00 and froze on the 25-min bucket after that). The biggest
  gains are late (30+ min), where v1 had no objective information.
- Draft and team strength enter through the pre-game prob; its weight fades
  from ~0.8 at 15 min to ~0.35 at 35 min as the game state takes over.
- Towers carry ~0 or slightly negative weight once gold is known: tower gold is
  already in the gold diff. Net effect of a tower is still positive.
- Kills are not a feature (gold already holds them; v1 weight was ~0.02).
- Grubs, heralds and Atakhan are in the timelines but not in the lolesports
  live feed, so they are left out on purpose (the app could never fill them).
- Gold uses the last known value at each minute (no look-ahead). Interpolating
  between anchors scored slightly better but peeks at the next anchor.
- v1's test numbers are flattering to v1: its isotonic maps were fit on
  2026-07..10, the same window as this test.

## Data and gotchas

- Timelines: data/processed/objective_timers.csv on the PC (27,008 games,
  2024-01 to 2026-10-16, no LPL). 705 chronobreak/bad-join games dropped.
- Pre-game prob: features.csv from the 2026-12-07 pipeline run, scored with
  the shipped 1.4.2 coefficients (draft model when picks_ok, else no-draft).
- The feed's `inhibitors`/`barons`/`dragons` are running counts; the app times
  buffs by when a count first goes up (ObjectiveTracker). Objectives taken
  before the app starts watching a game count as expired buffs.
- ASSUMPTION to check on the first live game (Jan 2027): the feed lists elder
  as a `dragons` entry containing "elder". If it does not, elder buff reads 0.

## In-play odds

v2 is the model side of a live edge: compare its P against the de-vigged
in-play price (live edge CLI, model PR 1, src/live_edge.py). The pre-match market blend
(app PR 14) does not apply in-game: in-play books move on the same state the
model sees, so blending would just copy the book. Recommendation: no blend
live; only flag edges above a threshold, and log them, until ~100 live bets
show whether v2 beats the in-play closing price.

## Re-run

    py -3.13 src\train_live_v2.py --data-dir C:\path\to\folder
    (folder holds features.csv, 2024.csv, 2025.csv, 2026.csv,
     objective_timers.csv, objective_firsts.csv)
    py -3.13 src\live_v2_predict.py --pre 0.6 --min 24 --gold-k 2.5 --baron-buff 1

## Soul and elder (2026-12-09)

Asked: train the live model on souls and how they affect wins, before
shipping the app's elder rule (app PR 17).

- v2 already learns soul, soul point and elder buff from 26k historical
  games (features `soul`, `soul_point`, `elder_buff`). Nothing hard-coded.
- The app's rule "any dragon after a soul is an elder" matches the
  timelines exactly: 115,445 / 115,445 dragon kills, 0 exceptions.
- Raw history (10,531 games with a soul): soul team wins 90.4%. By soul
  time: <=25 min 95.4%, 25-30 92.8%, 30-35 87.4%, 35+ 77.1%. By element:
  Air 94.4%, Hextech 91.6%, Earth 91.4%, Water 89.2%, Fire 88.3%, Chemtech 87.9%.
  2,068 games had an elder: first elder taker won 83.4%; when the non-soul
  team took it, the soul team won only 42.7% (n=644).
- These raw rates include the gold lead that comes with a soul. With gold
  and everything else held even, v2 says (50/50 pre-game):

  | state | 25 min | 30 min |
  |---|---|---|
  | 3 v 2 drakes (soul point) | 62.0% | 59.5% |
  | soul, 4 v 2 | 78.4% | 77.2% |
  | soul + own elder buff | 83.2% | 84.5% |
  | soul, other team has elder buff | 72.6% | 67.9% |

- Extra features tested against v2 (same train/test split, test >= 2026-07-01):

  | variant | gain, every minute >= 10 | gain, after a soul |
  |---|---|---|
  | + elders taken (count) | -0.0000 [-0.0002, +0.0002] | -0.0000 [-0.0002, +0.0002] |
  | soul split by element | +0.0003 [-0.0003, +0.0009] | +0.0008 [-0.0009, +0.0027] |
  | both | +0.0002 [-0.0004, +0.0008] | +0.0007 [-0.0010, +0.0027] |
  | drop soul, soul point, elder | -0.0001 [-0.0006, +0.0004] | -0.0003 [-0.0019, +0.0012] |

  None passes the gate, so v2 is unchanged. Element coefficients look big
  (Air +1.3 logit, Chemtech +0.2) but do not hold up out of sample yet.
  Gold already carries most of what a soul is worth.

## Grubs, herald, Atakhan (2026-12-09)

Added each to v2 as blue-minus-red counts (time-varying weight like the rest),
same split, gain vs v2 with 95% game-bootstrap CI:

| added | t = 10/15/20/25 | every minute >= 10 |
|---|---|---|
| grubs | +0.0005 [-0.0000, +0.0010] | +0.0005 [+0.0002, +0.0008] |
| heralds | +0.0001 [-0.0000, +0.0002] | +0.0002 [+0.0001, +0.0004] |
| Atakhan (2025+ only) | +0.0000 [-0.0002, +0.0003] | -0.0001 [-0.0004, +0.0002] |
| all three | +0.0006 [+0.0000, +0.0013] | +0.0006 [+0.0002, +0.0011] |

All FAIL the gate (gain < 0.002). Their value is already in the gold diff
(grubs ~0 weight; herald +0.11 logit at 15 min then ~0; Atakhan +1.0 at 15
min but rare that early and ~+0.2 by 35 min). Not added, so no OCR or
feed work is needed for them.
## Does Pinnacle overreact to herald / grubs? (2026-12-10)

`src/herald_grub_pinnacle_test.py`: Pinnacle series-winner in-play history
(research/oddspapi) lined up with game-1 timelines. Clock alignment from the
game-1 end price jump, kept only when that jump moves toward game 1's winner:
174 of 1,150 matched series (the rest had no clean jump). Price 60 s before
vs 120 s after each take; "won - price" < 0 means the market overreacted.
Placebo = random moments in the same games.

| take | which | n | price move (pts) | price after | taker won series | won - price |
|---|---|---|---|---|---|---|
| herald | all | 165 | +0.5 | 51.5% | 50.9% | -0.6 [-6.3, +5.0] |
| herald | big move (>=5) | 36 | +10.4 | 57.8% | 44.4% | -13.4 [-26.5, -1.0] |
| grub | all | 208 | +0.6 | 50.6% | 53.4% | +2.8 [-1.3, +7.4] |
| grub | big move (>=3) | 52 | +6.8 | 57.0% | 50.0% | -7.0 [-17.5, +3.2] |
| placebo | all | 494 | +0.1 | 50.4% | 44.7% | -5.7 [-11.0, -0.3] |
| placebo | big move (>=5) | 81 | +10.9 | 56.0% | 43.2% | -12.8 [-23.0, -3.3] |

Read: no herald- or grub-specific overreaction. Big herald moves look
overpriced, but big moves at RANDOM moments look the same (-12.8), so it
is not about herald. Small sample (174 series) and the placebo "all" row is
itself off by -5.7, so alignment noise is likely: treat the "big swings
revert" hint as unproven. Same answer as the Polymarket test: don't fade
herald/grubs.
