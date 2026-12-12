# Live edge: in-play odds + live win % (v0.1, 2026-12-07)

Branch `claude/project-thread-erg169`. Read-only tool. Never places bets, never logs in.

## Run it (PC, PowerShell, no installs)

```powershell
cd C:\Users\thoma\lol-worlds-model
git fetch origin
git checkout claude/project-thread-erg169
py -3.13 src\live_edge.py --probe          # 1 call per free source, shows what came back
py -3.13 src\live_edge.py --list           # live LoL matches right now
py -3.13 src\live_edge.py --match GEN      # watch it (Ctrl+C to stop)
```

Optional, for Ontario book prices (uses OddsPapi quota):

```powershell
$env:ODDSPAPI_KEY = "<your key>"
py -3.13 src\live_edge.py --match GEN
```

Tests: `py -3.13 -m unittest tests.test_live_edge -v` (offline; the app-parity test skips unless the app repo sits next to this one).

## What each poll shows

- Score, game number, sides, clock, gold and kill diff (LoL Esports live feed, every 12 s, same feed as the app).
- Model % for the series and the current map, the fair American price, and the
  worst American price that still clears a 5% edge. Hold that number against the
  live price in your book app. No typing needed.
- Every matched live price: source, market, side, American odds, ROI edge, price age,
  verdict (BET / no edge / STALE / SKIP Bo1 / SKIP dog >20% / ref only), and the stake
  in $ on a $100 bankroll.
- Each poll is appended to `data/live_edge/<date>_<A>_<B>.jsonl` (not in git), for CLV work later.

## Odds sources (researched 2026-12-07)

| Source | Cost | In-play LoL | Your books? | Used as |
|---|---|---|---|---|
| Kalshi public API (KXLOLGAME, KXLOLMAP) | Free, no key | Yes, exchange trades live | No, sports contracts not offered in Ontario | Live sharp reference, every 15 s |
| Polymarket Gamma API (`lol-*` events) | Free, no key | Yes | No, Polymarket blocks Ontario | Live reference, every 15 s |
| OddsPapi REST | Free ~250 req/month | Free REST includes live; WebSocket is Pro only (price not public) | Yes: Pinnacle, bet365, Betway, BetRivers, DraftKings | Your actual book prices, budgeted: 1 call per 10 min per match, hard cap 200/month |
| odds-api.io | From GBP 49/month, WebSocket extra | Yes, ~1 s updates | bet365, Betway only listed (no Pinnacle, DK, BetRivers) | Not used |
| The Odds API | Free 500/month | No LoL at all | | Not used |
| Pinnacle direct | Public API closed to the public; guest pages | | | Not used (no scraping that breaks book terms) |

Bottom line: free, real-time in-play prices exist only on exchanges you cannot bet on.
Your Ontario books' live prices come only through OddsPapi, and the free quota allows
roughly one snapshot every 10 minutes for 6 to 8 series a month. In-play prices move
in seconds, so those snapshots are marked STALE after 60 s and never sized. Live
betting at your books needs either the "min price" column (free) or an OddsPapi paid
plan with WebSocket (quote by sales, unknown cost).

## How the numbers are made

- Pre-game per-map p: nodraft model from `model/phone_artifacts.json` (bans are not in the feed, same as the app).
- Live per-map p: live model bucket 10/15/20/25 min on [pre_logit, gold diff x2, kill diff], isotonic.
  Below 10 min it stays at the pre-game p.
- Series p: the app's stateful series model (Bayesian update per finished map, loser-takes-blue 62.2%, prev-win +0.14),
  with the live map p plugged in for the map in progress.
- Parity: Python port matches the app's TypeScript to 1e-12 on 12 reference values (`tests/fixtures/live_parity_app_v1.4.0.json`).
- Rule: handoff section 8. Favourite p >= 50% and ROI edge >= 5%; underdog edge 5 to 20%, quarter Kelly max; skip Bo1;
  sharp reference disagrees halves Kelly (floor quarter). Sharp reference order: Pinnacle (fresh), Kalshi, Polymarket.

## Guesses and open items (check on first live run)

1. Kalshi and Polymarket field names come from their docs; the build sandbox could not reach either API. `--probe` prints a sample row to confirm.
2. Polymarket filter `tag_slug=league-of-legends` is a guess. If `--probe` shows 0 `lol-*` events, the tag needs fixing.
3. OddsPapi map-winner markets 1847..1855 are assumed to be maps 1..5 in id order, unverified. Series market 181 is verified.
4. In-play Kelly is capped at half Kelly (my call: the adaptive rule's evidence is pre-game holdout data).
5. Game clock: start = first in_game frame of the window called without startingTime (that call returns the game's first frames); latest stats use startingTime = now minus 60 s (lag is a guess, same as the app fix on branch claude/project-thread-4ihdsb). Fallback if the start lookup fails: estimate from team gold (~1,650 gold/min per team, rough). `--minutes-offset 14` overrides.
6. The live model was trained with gold AND kills summed twice (team row + 5 player rows, `src/train_live.py`). The app (and this tool, for parity) doubles gold but not kills. Kill coefficients are tiny (0.02 to 0.03), so the effect is small, but it should be fixed in both places together.
7. Default artifacts are the model repo's v1.3.8 file (corrected Elo, no region offsets). The app serves v1.4.0 (region offsets, older Elo). Use `--artifacts <path>` to switch.
