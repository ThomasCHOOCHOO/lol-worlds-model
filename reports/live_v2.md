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
