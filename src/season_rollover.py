"""New-season ratings rollover for the shipped artifact (roadmap item 5).

Why: the 40% new-year regression and the season-start prior only run inside
build_features.py at a team's first game of the year. Until the pipeline is
re-run after real 2027 games, the app and CLI would price week 1 with
end-of-2026 team Elo, unregressed. reports/week1_lineup_test.md: on 2025+2026
first-10 games, regressing alone gains +0.0062 [+0.0023, +0.0102]; the
actual-lineup prior gains +0.0162 [+0.0090, +0.0235] (the last-seen five is
no better than plain regression, so the lineup itself is what matters).

What it does, for every team in model/phone_artifacts.json:
  - no roster given: elo_raw = 1500 + 0.6 * (elo_raw - 1500)  (the regression)
  - roster given (--rosters CSV: team,top,jng,mid,bot,sup with player names
    as Oracle's Elixir spells them): elo_raw = mean of the five players'
    regressed end-of-season player ratings (the shipped prior, w = 1.0).
    Unknown players take the mean of the known ones; if none is known, the
    regression is used instead. A team name not in the artifact is added.
    Re-running with --rosters after the regression only updates the listed
    teams (no second regression), so rosters can be added as they firm up.
  - roster_delta = 0 (the 2025->2026 roster adjustment is stale), elo = elo_raw.
  - form, eg_gold, champion data unchanged.
Also writes the same Elo into model/snapshots.joblib (the CLI's ratings) and
bumps the patch version. After the first 2027 games, the normal pipeline
replays everything from raw data (regression + actual-lineup prior + early
K) and replaces these numbers.

    py -3.13 src\\season_rollover.py --year 2027 [--rosters rosters_2027.csv] [--dry-run]
"""
import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone

import joblib

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
from player_elo import ELO_INIT, KEEP, load_player_rows, replay, split_key  # noqa: E402

ART = os.path.join(BASE, "model", "phone_artifacts.json")
SNAP = os.path.join(BASE, "model", "snapshots.joblib")
ROLES = ["top", "jng", "mid", "bot", "sup"]


def regress(x):
    return ELO_INIT + KEEP * (float(x) - ELO_INIT)


def player_index(snapshot):
    """(lower name, role) -> regressed rating of the most recently seen key."""
    idx = {}
    for key, p in snapshot["players"].items():
        _, role = split_key(key)
        k = (p["name"].strip().lower(), role)
        if k not in idx or p["last_seen"] > idx[k][1]:
            idx[k] = (regress(p["rating"]), p["last_seen"])
    return {k: v[0] for k, v in idx.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--rosters", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    art = json.load(open(ART, encoding="utf-8"))
    done = art.get("season_rollover", {})
    again = done.get("year") == a.year  # already regressed: only apply rosters now
    if again and not a.rosters:
        print(f"already rolled over to {a.year} on {done.get('date')}; nothing to do")
        return 0
    if str(art.get("snapshot_date", ""))[:4] >= str(a.year):
        print(f"snapshot_date {art.get('snapshot_date')} is already in {a.year}: run the pipeline instead")
        return 1

    rosters = {}
    if a.rosters:
        with open(a.rosters, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rosters[r["team"].strip()] = [(r[x].strip(), x) for x in ROLES]
    pidx = {}
    if rosters:
        _, snapshot, _ = replay(load_player_rows())
        pidx = player_index(snapshot)

    teams = art["teams"]
    log = {"regressed": 0, "roster": 0, "roster_unknown_players": [], "added": []}
    for t, rec in teams.items():
        if t in rosters or again:
            continue
        rec["elo_raw"] = round(regress(rec["elo_raw"]), 2)
        rec["roster_delta"] = 0.0
        rec["elo"] = rec["elo_raw"]
        log["regressed"] += 1
    for t, five in rosters.items():
        known = [pidx[(n.lower(), role)] for n, role in five if (n.lower(), role) in pidx]
        log["roster_unknown_players"] += [f"{t}: {n} ({role})" for n, role in five
                                          if (n.lower(), role) not in pidx]
        rec = teams.get(t)
        if rec is None:
            rec = teams[t] = {"elo": ELO_INIT, "elo_raw": ELO_INIT, "roster_delta": 0.0, "form": 0.5,
                              "eg_gold": 0.0, "region": None, "turnover_2025_2026": None,
                              "roster_2025": [], "roster_2026": []}
            log["added"].append(t)
            base = ELO_INIT
        else:
            base = rec["elo_raw"] if again else regress(rec["elo_raw"])
        rec["elo_raw"] = round(sum(known) / len(known), 2) if known else round(base, 2)
        rec["roster_delta"] = 0.0
        rec["elo"] = rec["elo_raw"]
        rec[f"roster_{a.year}"] = [n for n, _ in five]
        log["roster"] += 1

    maj, mnr, pat = map(int, art["model_version"].split("."))
    art["model_version"] = f"{maj}.{mnr}.{pat + 1}"
    now = datetime.now(timezone.utc)
    art["generated_at"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    art["season_rollover"] = {"year": a.year, "date": now.strftime("%Y-%m-%d"),
                              "regressed": log["regressed"] or done.get("regressed", 0),
                              "from_roster": log["roster"] + (done.get("from_roster", 0) if again else 0),
                              "note": "Pre-season ratings: 40% regression, or the roster's regressed player "
                                      "ratings where a roster was given. The pipeline replaces them after "
                                      "real games."}
    print(json.dumps({k: (v if not isinstance(v, list) else v[:40]) for k, v in log.items()}, indent=1))
    for t in ("Gen.G", "Bilibili Gaming", "T1", "G2 Esports", "Hanwha Life Esports"):
        if t in teams:
            print(f"  {t}: elo {teams[t]['elo']}")
    if a.dry_run:
        return 0
    with open(ART, "w", encoding="utf-8") as f:
        json.dump(art, f, separators=(",", ":"), ensure_ascii=False)
    s = joblib.load(SNAP)
    for t, rec in teams.items():
        s["elo"][t] = float(rec["elo_raw"])
    joblib.dump(s, SNAP)
    print(f"wrote {ART} (v{art['model_version']}) and {SNAP}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
