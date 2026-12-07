# Pipeline run 2026-12-07 22:05 UTC
shipped artifact: v1.4.1, ratings as of 2026-12-06

## 1. Pull data
  --no-download: using the CSV already in data/raw
  data/raw/2026.csv has games through 2026-12-06

## 2. Build features: reusing /home/user/lol-worlds-model/data/work/20261207-215734
  30214 games, 2024-01-01 to 2026-12-06; ratings as of 2026-12-06

## 3. Shipping gate (shipped coefficients vs retrain on newest data)
  only 0 games on/after 2026-12-07 (need 200): gate not run, shipped coefficients kept.

## 4. Export
  ratings: 891 teams updated, 0 new, 8 region fixes; current patch 16.20

## 5. Check (CLI vs app math)
  Gen.G vs Bilibili Gaming: 0.6247
  T1 vs Karmine Corp: 0.6286
  Hanwha Life Esports vs G2 Esports: 0.6286
  FURIA vs LØS: 0.3563
  T1 vs Bilibili Gaming +draft: 0.4288
  Cloud9 vs Karmine Corp +draft: 0.3053
  max |CLI - app| = 0.0e+00; teams without a region: 0
  wrote model/phone_artifacts.json v1.4.2 (ratings as of 2026-12-06) and model/snapshots.joblib

## 6. App
  copied to /home/user/lol-predictor-app/src/data/phone_artifacts.json. Not live until it is committed and pushed to the app's main.

## Gate result (json)
```json
{
 "gate_from": "2026-12-07",
 "n": 0,
 "passed": false,
 "status": "skipped"
}
```
