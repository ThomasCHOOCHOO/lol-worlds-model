# Full retrain on complete 2026 Oracle's Elixir data (2026-12-07)

Data: OE 2026 CSV downloaded 2026-12-07 (80.0 MB, 9,966 games, Jan 1 to Dec 6 2026, incl. all Worlds). Combined with 2024/2025: 30,214 games (+272 vs the Oct 16 file).
Pipeline: build_features -> region_offsets -> train, in a scratch copy. Nothing in model/ changed in this branch.

## Results
- Holdout (fixed Jul 1 to Oct 1 tail, n=3,368): unchanged. nodraft ll 0.6260 (was 0.6259), full 0.6257 (was 0.6248). Backtests identical (Worlds 2025 0.6251, MSI 2026 0.6060).
- Region offsets refit on 643 cross-region games (was 560): LCK +174.6, LPL +122.4 (was +108.8), EMEA +13.2, NA +10.7, Taiwan -24.4, Vietnam -142.1 (was -127.6), LATAM -154.4.
- Gate test (src/retrain_window_test.py): shipped windows vs windows shifted to Oct 17, scored on the 272 games after Oct 16:
  - nodraft: +0.0029 log-loss gain, 95% CI [-0.0027, +0.0086]. FAIL (CI includes 0).
  - full: +0.0019, CI [-0.0114, +0.0150]. FAIL.
- Rebuilt Elo vs v1.3.8 hand-patched Elo: median diff -1.3, mean abs 13.7 over 883 teams. Worlds teams run higher in the rebuild: BLG 1835.9 (v1.3.8 1816.7), GEN 1831.4 (1807.2).

## Verdict
Coefficients stay as shipped. The value of the new file is the data snapshot (Elo/form/champ power through Dec 6, refit offsets) for the Jan 2027 season start; that is a ratings update, not a model change, and needs Thomas's OK before export/promotion.

Caveat: region offsets were fit on all data incl. the test window; this affects both arms equally.

## v1.3.9 ratings-only patch (Thomas: "export ratings", 2026-12-07)
- model/phone_artifacts.json: team elo_raw/form/eg_gold from the Dec 6 rebuild snapshot; elo = elo_raw + existing roster_delta (v1.3.8 precedent). 883 teams updated, 8 new teams added. snapshot_date 2026-12-06.
- Unchanged: models (coefs, scalers, calibration), live models, champion power/comfort, blue_edge.
- Script: src/ratings_patch.py. Sample pre-draft (nodraft, GEN blue): GEN vs BLG 0.466 -> 0.548; T1 vs KC 0.407 unchanged; GEN vs T1 0.753 unchanged.
- Not copied to the app. App promotion needs Thomas's separate OK.
