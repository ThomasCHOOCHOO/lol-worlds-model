# Season-start prior: 2024 -> 2025 replication

Run 2026-12-07. Script: `src/season_start_prior_replication.py --year 2025`.
Results: `reports/season_start_prior_replication_2024_2025.json`.
Reproduction check: `--year 2026` -> `reports/season_start_prior_replication_2025_2026.json`.

## Verdict

- **Primary gate PASSES on the 2024 -> 2025 boundary at every w.** Keep `SEASON_START_PRIOR_W = 1.0`. No code change.
- **But the gain is all minors.** Tier-1 + intl reverses sign vs 2026 and is worse with the prior on calibrated probabilities (CI excludes 0 at w >= 0.5).
- Confidence: ~85% the prior helps overall early-season log-loss (passes on 2 of 2 boundaries). ~50% it helps tier-1 + intl (one boundary +0.030, one -0.013 raw / -0.022 cal).

## Design (same as `src/season_start_prior_test.py`)

- Boundary 2024 -> 2025. Starting Elo at each team's first 2025 game = (1-w) * 40%-regressed team Elo + w * mean of the 5 pre-game player ratings of that game's actual lineup. Then team Elo only, K=24, no further player input.
- w in {0, 0.25, 0.5, 0.75, 1.0}; w=0 is the baseline. Paired bootstrap (20,000 resamples, seed 7) on per-game log-loss diff vs w=0. Positive = prior better.
- Probabilities: nodraft model on [elo_diff_adj, eg_gold_diff, blue_edge], raw LR and isotonic-calibrated.
- Gate: diff >= 0.002 AND 95% CI excludes 0.
- 2025: 10,044 games, 444 teams, 65 high-turnover teams (>= 2 of 5 changed vs modal 2024 lineup).

## Primary window: both teams within first 10 games of 2025

| w | n | raw diff [95% CI] | cal diff [95% CI] | gate |
|---|---|---|---|---|
| 0.25 | 1,540 | +0.0038 [+0.0022, +0.0055] | +0.0049 [+0.0023, +0.0078] | PASS |
| 0.5 | 1,540 | +0.0066 [+0.0034, +0.0099] | +0.0078 [+0.0038, +0.0120] | PASS |
| 0.75 | 1,540 | +0.0084 [+0.0035, +0.0133] | +0.0083 [+0.0030, +0.0137] | PASS |
| 1.0 | 1,540 | +0.0091 [+0.0026, +0.0156] | +0.0082 [+0.0013, +0.0152] | PASS |

2026 (shipping test) for comparison, w=1.0: raw +0.0143 [+0.0072, +0.0215], cal +0.0157 [+0.0081, +0.0234]. 2025 effect is ~60% the size, and it plateaus by w=0.75 instead of still rising.

## By tier, w=1.0 (raw / cal)

| window | tier | n | 2025 raw [CI] | 2025 cal [CI] | 2026 raw |
|---|---|---|---|---|---|
| first 10 | minors | 1,258 | +0.0141 [+0.0069, +0.0215] | +0.0149 [+0.0071, +0.0231] | +0.0111 |
| first 10 | tier-1 + intl | 282 | -0.0131 [-0.0271, +0.0011] | **-0.0220 [-0.0355, -0.0083]** | +0.0304 |
| Jan-Mar | overall | 2,275 | +0.0051 [+0.0002, +0.0102] | +0.0026 [-0.0027, +0.0079] | +0.0089 |
| Jan-Mar | minors | 1,712 | +0.0081 [+0.0024, +0.0141] | +0.0063 [-0.0001, +0.0129] | +0.0072 |
| Jan-Mar | tier-1 + intl | 563 | -0.0040 [-0.0126, +0.0047] | -0.0088 [-0.0180, +0.0004] | +0.0137 |
| all 2025 | overall | 10,044 | +0.0024 [+0.0009, +0.0039] | +0.0013 [-0.0004, +0.0030] | +0.0033 |
| all 2025 | tier-1 + intl | 2,644 | -0.0015 [-0.0038, +0.0008] | **-0.0033 [-0.0059, -0.0006]** | +0.0032 |

- Tier-1 + intl first-10 cal: w=0.25 -0.0038 (CI includes 0), w=0.5 -0.0108, w=0.75 -0.0134, w=1.0 -0.0220 (all three CIs exclude 0). Monotone harm with w.
- Jan-Mar overall passes raw at w=0.5/0.75/1.0 but no calibrated cell passes.

## Turnover split (first 10, w=0.5)

- High turnover (either team): n=433, raw +0.0098 [+0.0030, +0.0169], cal +0.0104 [+0.0026, +0.0184]. PASS.
- Low turnover (both): n=1,107, raw +0.0054 [+0.0017, +0.0091], cal +0.0068 [+0.0021, +0.0118]. PASS.

## Validation

- `--year 2026` reproduces the shipping test: first-10 w=1.0 raw +0.0143 [+0.0072, +0.0215], every window/tier/w cell matches `reports/season_start_prior_test.json` to 4 dp (cal within 0.0002 from bootstrap order).
- Turnover-split n differs on the 2026 rerun (389/1,045 vs 187/1,247): the original counted modal lineups over 2024+2025, this script uses the prior year only. For 2025 the two definitions are identical (no data before 2024).
- w=0 replay reproduces replay team Elo exactly (max diff 0.000000); features.csv elo_diff matches the replay (max diff 0.0000).

## Caveats

- **Model.** The committed `model/model.joblib` (and the copy on the PC) is the initial-commit bundle (features elo_diff, form_diff, blue_edge), not the shipped one. I rebuilt it with `src/train.py` in a scratch copy: nodraft coefs [0.5694, 0.2598, 0.0128], identical to the shipped test. Repo `model/` untouched.
- **In-sample.** That model is fit through 2026-07-01, so 2025 is in its fit window. Paired diffs are the valid quantity; absolute log-loss is optimistic.
- **Thin 2024 history.** Data starts 2024-01-01, so end-of-2024 team and player ratings have one year of history each. 2026 priors had two.
- **Tier-1 reversal, hypothesis only (not tested):** 2025 restructured tier-1 (LTA replaced LCS + CBLOL, LCP replaced PCS/VCS/LJL), so first-2025 games mix team histories across leagues. The region correction in elo_diff_adj may already cover what the player aggregate re-adds.

## Recommendation

- Do NOT set `SEASON_START_PRIOR_W = 0.0`: the pre-registered gate passes on both boundaries.
- Treat early-2027 tier-1 + intl probabilities with extra caution (Jan 14-15 onward, first ~10 games per team), since that is where most bets go and the evidence there is split.
- Optional follow-up before Jan 14: pool both boundaries for tier-1 + intl first-10 (n=522) to decide whether a tier-split prior (w=1.0 minors, lower w tier-1) is warranted. That would be a new, post-hoc test and should clear the gate on its own.
