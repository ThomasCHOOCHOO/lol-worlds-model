# LoL Worlds 2026 Match Predictor

Statistical model that predicts the winner of individual League of Legends
pro matches — built for **Worlds 2026** (Oct 16 – Nov 14), with **draft
(champion picks/bans) as model inputs**.

## How it works

1. **Data**: ~29,800 pro games (2024–2026) from Oracle's Elixir public CSVs.
2. **Features** — all walk-forward (a game at time *t* only ever sees games
   before *t*):
   - `elo_diff` — team Elo diff (init 1500, K=24, 40% offseason regression)
   - `eg_gold_diff` — trailing-20 mean own-side gold diff at 15 min, shrunk
     toward 0 (replaced win-rate `form_diff` in v1.3.0; strictly more
     informative than binary W/L)
   - `blue_edge` — trailing-90-day global blue-side win rate (~54%)
   - `d_power` — draft power edge: trailing-90d global champion win% (min 10
     games, empirical-Bayes shrunk), summed over each side's 5 picks
   - `d_comfort` — team-champion comfort edge: team's trailing-365d win% on
     each picked champion (min 3 games, shrunk toward team form)
   - `ban_edge` — champion-power sum of your bans minus theirs
3. **Model**: logistic regression (beat gradient boosting on validation
   log-loss), isotonic-calibrated. Two variants: `full` (with draft) and
   `nodraft` (pre-draft predictions).

## Honest accuracy expectations

| Evaluation | Accuracy | Log-loss | ROC-AUC |
|---|---|---|---|
| 2026 holdout tail (n=3,368) | 65.1% | 0.627 | 0.70 |
| Worlds 2025 backtest, out-of-sample (n=96) | 55.2% | 0.680 | 0.60 |
| MSI 2026 backtest, out-of-sample (n=71) | 62.0% | 0.621 | 0.68 |

Game-level accuracy of ~60–68% is the realistic band for pro LoL. International
events are the hardest setting (sparse cross-region data). Full calibration
table, backtests, and limitations: [`reports/backtest.md`](reports/backtest.md).

## Setup (Windows PowerShell)

```powershell
cd C:\Users\thoma\lol-worlds-model
py -3.13 -m pip install -r requirements.txt
```

macOS/Linux:

```bash
cd ~/workspace/lol-worlds-model
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## App (interactive)

```powershell
streamlit run app.py
```

Opens a dashboard in your browser with four tabs: **Match predictor**
(team dropdowns, best-of selector, optional draft entry with champion
dropdowns + bans), **Team ratings**, **Play-In simulator** (pick the CBLOL
seed, price every pairing), and **Backtest** (metrics, calibration,
limitations).

## Usage (CLI)

Scripts live in `src/`. Run them from the project root.

**1. Download data** (2024/2025 CSVs; 2026 ships with the project):

```powershell
python src/download_data.py
```

**2. Build features** (~30–60 s):

```powershell
python src/build_features.py
```

**3. Train** (~10 s):

```powershell
python src/train.py
```

**4. Predict.**

Pre-draft single game:

```powershell
python src/predict.py --blue T1 --red BLG
```

Pre-draft Bo5 series:

```powershell
python src/predict.py --blue T1 --red BLG --best-of 5
```

Draft-adjusted (comma-separated champion names; bans optional):

```powershell
python src/predict.py --blue T1 --red BLG `
  --blue-picks "Azir,Vi,Ahri,Kai'Sa,Rakan" `
  --red-picks "Renekton,Sejuani,Orianna,Ziggs,Nautilus" `
  --blue-bans "Kalista,Yone" --red-bans "Vi,Neeko"
```

Batch from CSV (columns: `blue,red,best_of,label`):

```powershell
python src/predict.py --schedule data/worlds2026_schedule_example.csv
```

Team tags are case-insensitive: `T1 BLG GEN HLE DK AL TES IG G2 MKOI KC TL TLAW
LYON C9 TSW CFO MVK LOS FUR` etc. — see `python src/predict.py --list-teams`.

## Updating the model: one command

```powershell
cd C:\Users\thoma\lol-worlds-model
py -3.13 src\pipeline.py --to-app
```

`src/pipeline.py` pulls the Oracle's Elixir 2026 CSV, rebuilds features in a
scratch copy (`data/work/`), runs the shipping gate (shipped coefficients vs a
retrain on the newest data, log-loss gain >= 0.002 with the 95% CI above 0),
exports new ratings into `model/phone_artifacts.json` with the shipped
coefficients unchanged, checks the CLI and the app's math agree, and copies the
file into `..\lol-predictor-app\src\data\`. It never changes coefficients
unless the gate passes AND you add `--promote-model`. Report:
`reports/pipeline_last_run.md`.

- Drive "quota exceeded": download the CSV in your browser, then
  `py -3.13 src\pipeline.py --csv "$HOME\Downloads\<file>.csv" --to-app`.
- 2027 games: only the 2026 file downloads by itself, so pass the 2027 file with
  `--csv`. It is saved as `data/raw/2027.csv`, beside the older seasons.
- `--dry-run` builds and gates without touching `model/`.

`model/phone_artifacts.json` is the single source of truth: the CLI
(`src/predict.py`) loads its coefficients from it, so CLI and app always agree.
There is no `model.joblib` in git any more (`train.py` still writes one for
research scripts).

## Project layout

```
lol-worlds-model/
├── app.py                 # Streamlit app: predictor, ratings, play-in sim, backtest
├── src/
│   ├── download_data.py   # fetch Oracle's Elixir CSVs → data/raw/
│   ├── build_features.py  # walk-forward features → data/processed/features.csv
│   ├── train.py           # tune, compare, calibrate, backtest → model/
│   ├── pipeline.py        # one command: pull, build, gate, export, app copy
│   ├── shipped_model.py   # loads coefficients from phone_artifacts.json
│   ├── predict.py         # CLI: pre-draft, draft-adjusted, batch
│   └── model_utils.py     # shared calibrated-model wrapper
├── data/
│   ├── raw/               # 2024.csv, 2025.csv, 2026.csv (Oracle's Elixir)
│   ├── processed/         # features.csv
│   └── worlds2026_schedule_example.csv
├── model/
│   ├── phone_artifacts.json # THE shipped model (app + CLI read it)
│   ├── snapshots.joblib  # Elo / form / champ-power / comfort as of latest game
│   └── metrics.json      # all evaluation numbers
├── reports/
│   ├── ratings.md            # ranked power ratings, all 19 Worlds teams
│   ├── playin_predictions.md # all 6 pairwise Bo5s (both CBLOL#2 variants)
│   └── backtest.md           # honest backtests + limitations
└── requirements.txt
```

## Data credit

Match data © Oracle's Elixir (Tim Sevenhuysen), free for analysts/fans,
updated daily: <https://oracleselixir.com/tools/downloads>
