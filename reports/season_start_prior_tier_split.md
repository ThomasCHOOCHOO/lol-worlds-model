# Season-start prior: tier-split test, pooled 2025 + 2026

Run 2026-12-07. Script: `src/season_start_prior_tier_split.py --model <train.py rebuild>`.
Results: `reports/season_start_prior_tier_split.json`. Post-hoc follow-up to
`reports/season_start_prior_replication_2024_2025.md`, so it must clear the gate on its own.

## Verdict

- **FAIL. No lower tier-1 weight beats shipped w=1.0.** Keep `SEASON_START_PRIOR_W = 1.0` for every team. No code change.
- The two boundaries point opposite ways and cancel: 2025 says lower tier-1 w, 2026 says higher.
- Confidence that a tier-1-specific w would help in 2027: ~45%. Pooled diffs are within +/-0.002 of zero.

## Design

- Arms: minors keep w=1.0 (shipped). Tier-1 teams (league of their first game of the year in LCK, LPL, LEC, LCS, LTA, LTA N, LTA S, LCP) get w_t in {0, 0.25, 0.5, 0.75}.
- Comparator: shipped (w=1.0 for all teams). Positive = tier-split arm better.
- Same replay, K=24, nodraft model, paired bootstrap (20,000, seed 7) as the replication. Pooled = per-game diffs from 2025 and 2026 concatenated.
- Tier-1 teams: 64 of 444 (2025), 48 of 415 (2026).

## Primary: tier-1 + intl games, both teams within first 10 (pooled n=522)

| w_t | raw pooled [95% CI] | cal pooled [95% CI] | raw 2025 | raw 2026 | gate |
|---|---|---|---|---|---|
| 0 | -0.0048 [-0.0179, +0.0079] | -0.0004 [-0.0133, +0.0123] | +0.0131 | -0.0259 | FAIL |
| 0.25 | -0.0017 [-0.0113, +0.0077] | +0.0020 [-0.0080, +0.0119] | +0.0112 | -0.0168 | FAIL |
| 0.5 | +0.0002 [-0.0061, +0.0063] | +0.0006 [-0.0070, +0.0079] | +0.0084 | -0.0094 | FAIL |
| 0.75 | +0.0007 [-0.0023, +0.0038] | +0.0016 [-0.0029, +0.0060] | +0.0046 | -0.0039 | FAIL |

## Secondary (pooled, vs shipped)

- All first-10 games (n=2,974): every w_t within +/-0.0008 raw, all CIs include 0.
- All tier-1 + intl games (n=5,099): every w_t within +/-0.0011, all CIs include 0.
- All games (n=19,738): every w_t within +/-0.0003.

## Context: pooled tier-1 first-10, prior vs no prior (w=0 for all)

- Shipped (w=1.0): raw +0.0069 [-0.0062, +0.0204], cal +0.0028 [-0.0102, +0.0161]. Positive but not significant.
- So on tier-1 alone, two years of data can't tell w=1.0 from no prior. The prior's proven gain is in minors.

## Caveats

- n=522 tier-1 early-season games is small; CIs are +/-0.01.
- Model fit through 2026-07-01, so both years are in-sample; paired diffs are the valid quantity.
- Post-hoc split chosen after seeing the 2025 reversal.
