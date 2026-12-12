"""Pre-season roadmap item 5: what does the app price week 1 of a new season
with, and how much does it cost?

Finding (code read, 2026-12-12): the season-start prior and the 40% new-year
regression run only inside build_features.py / player_elo.py, at a team's
first game, using that game's actual lineup. Neither the app nor predict.py
applies them before that game. Until the pipeline is re-run after games,
the app prices 2027 matches with end-of-2026 team Elo, unregressed.

Test: each team's first games of 2025 and 2026, starting Elo from four arms,
then team Elo updates as shipped (K = build_features EARLY_K for the first
EARLY_GAMES, then 24) so only the starting point differs:
  stale      end-of-previous-year team Elo, no regression (what the app has)
  regressed  40% regression toward 1500, no prior
  projected  prior from the team's LAST-SEEN five of the previous year
             (mean of their regressed player ratings): computable before
             the season, no lineup news needed
  actual     shipped prior: mean of the first game's actual five (needs the
             lineup, which is only known at game time)
Scored with the shipped no-draft model (phone_artifacts.json), cal and raw.
Windows: games where both teams are in their first 3 games of the year
(week 1) and first 10. Pass for "projected" as the pre-season export: beats
stale by the usual gate, and loses at most 0.002 to "actual" (95% CI upper
bound of actual-minus-projected gain < 0.002 is not required; reported).

    py -3.13 src\\week1_lineup_test.py
Writes reports/week1_lineup_test.md and .json.
"""
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
from build_features import EARLY_GAMES, EARLY_K  # noqa: E402
from player_elo import ELO_INIT, KEEP, K, POSITION_ORDER, elo_exp, load_player_rows, player_key  # noqa: E402

TIER1 = {"LCK", "LPL", "LEC", "LCS", "LTA", "LTA N", "LTA S", "LCP", "MSI", "WLDs", "EWC", "FST"}
YEARS = (2025, 2026)
ARMS = ("stale", "regressed", "projected", "actual")


def ll(p, y):
    p = min(max(float(p), 0.001), 0.999)
    return -(math.log(p) if y == 1 else math.log(1 - p))


def boot(d, seed=7, n=20000):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def start_points():
    """Replay team + player Elo exactly as player_elo.replay (w=0 path), and at
    each team's first game of 2025/2026 record the four starting Elos."""
    df = load_player_rows()
    gdate = df.groupby("gameid")["date"].first()
    by_game = {g: grp for g, grp in df.groupby("gameid")}
    order = {p: i for i, p in enumerate(POSITION_ORDER)}
    team_elo = defaultdict(lambda: ELO_INIT)
    rating = {}
    last_lineup, prev_last, prev_raw = {}, {}, {}
    cur, seen, out = None, set(), {}
    for gid in sorted(gdate.index, key=lambda g: (gdate[g], g)):
        grp = by_game[gid]
        t = grp["date"].iloc[0]
        if cur is None:
            cur = t.year
        elif t.year != cur:
            prev_raw = dict(team_elo)
            prev_last = dict(last_lineup)
            for tm in list(team_elo):
                team_elo[tm] = ELO_INIT + KEEP * (team_elo[tm] - ELO_INIT)
            for k in list(rating):
                rating[k] = ELO_INIT + KEEP * (rating[k] - ELO_INIT)
            cur, seen = t.year, set()
        b, r = grp[grp.side == "Blue"], grp[grp.side == "Red"]
        if len(b) != 5 or len(r) != 5 or pd.isna(b.result.iloc[0]):
            continue
        y = 1 if b.result.iloc[0] == 1 else 0
        sides = []
        for rows in (b, r):
            keys = sorted(((player_key(x.playerid, x.playername), str(x.position)) for x in rows.itertuples()),
                          key=lambda kr: order.get(kr[1], 99))
            rated = [rating[k] for k in keys if k in rating]
            pri = sum(rated) / len(rated) if rated else ELO_INIT
            pre = [rating.get(k, pri) for k in keys]
            sides.append((rows.teamname.iloc[0], keys, pre, sum(pre) / 5.0))
        if t.year in YEARS:
            for team, keys, pre, agg in sides:
                if team in seen:
                    continue
                seen.add(team)
                proj_keys = prev_last.get(team)
                if proj_keys:
                    pr = [rating[k] for k in proj_keys if k in rating]
                    proj = sum(pr) / len(pr) if pr else team_elo[team]
                    overlap = len({k[0] for k in keys} & {k[0] for k in proj_keys})
                else:
                    proj, overlap = team_elo[team], None
                out[(t.year, team)] = {"stale": prev_raw.get(team, ELO_INIT), "regressed": team_elo[team],
                                       "projected": proj, "actual": agg, "overlap": overlap}
                team_elo[team] = agg  # shipped prior keeps the replay identical to player_elo w=1
        (bt, bk, bp, ba), (rt, rk, rp, ra) = sides
        eb, er = team_elo[bt], team_elo[rt]
        e_t, e_p = elo_exp(eb - er), elo_exp(ba - ra)
        team_elo[bt] = eb + K * (y - e_t)
        team_elo[rt] = er + K * ((1 - y) - (1 - e_t))
        for k, p in zip(bk, bp):
            rating[k] = p + K * (y - e_p)
        for k, p in zip(rk, rp):
            rating[k] = p + K * ((1 - y) - (1 - e_p))
        last_lineup[bt], last_lineup[rt] = bk, rk
    return out


def main():
    from shipped_model import load_shipped_bundle
    b, _ = load_shipped_bundle()
    model, scaler = b["model_nodraft"], b["scaler_nodraft"]
    sp = start_points()
    feat = pd.read_csv(os.path.join(BASE, "data", "processed", "features.csv"), low_memory=False)
    feat["date"] = pd.to_datetime(feat["date"])
    feat["region_corr"] = feat["elo_diff_adj"] - feat["elo_diff"]
    feat = feat.sort_values(["date", "gameid"]).reset_index(drop=True)
    res, rows = {}, []
    for Y in YEARS:
        g = feat[(feat.date >= f"{Y}-01-01") & (feat.date < f"{Y + 1}-01-01")]
        state = {a: {} for a in ARMS}
        cnt = defaultdict(int)
        for r in g.itertuples(index=False):
            if (Y, r.blue) not in sp or (Y, r.red) not in sp:
                continue
            rec = {"year": Y, "y": int(r.y), "cmax": max(cnt[r.blue], cnt[r.red]), "t1": r.league in TIER1,
                   "changed": any((sp[(Y, t)]["overlap"] or 5) < 4 for t in (r.blue, r.red))}
            for a in ARMS:
                st = state[a]
                for tm in (r.blue, r.red):
                    st.setdefault(tm, sp[(Y, tm)][a])
                diff = st[r.blue] - st[r.red]
                Xs = scaler.transform(np.array([[diff + r.region_corr, r.eg_gold_diff, r.blue_edge]], float))
                rec[f"cal_{a}"] = ll(model.predict_proba(Xs)[0, 1], r.y)
                rec[f"raw_{a}"] = ll(model.predict_raw(Xs)[0], r.y)
                e = elo_exp(diff)
                kb = EARLY_K if cnt[r.blue] < EARLY_GAMES else 24.0
                kr = EARLY_K if cnt[r.red] < EARLY_GAMES else 24.0
                st[r.blue] += kb * (r.y - e)
                st[r.red] += kr * ((1 - r.y) - (1 - e))
            cnt[r.blue] += 1
            cnt[r.red] += 1
            rows.append(rec)
    D = pd.DataFrame(rows)
    lines = ["# Week-1 pricing: what the app uses before a team's first game (roadmap item 5)", "",
             "Generated by src/week1_lineup_test.py. Log-loss by starting-Elo arm, 2025+2026 pooled; "
             "gains are paired, positive = row arm better, 95% bootstrap CI.", ""]
    comps = [("regressed", "stale"), ("projected", "stale"), ("actual", "stale"), ("projected", "regressed"),
             ("actual", "projected")]
    for wn, mask in (("week 1 (both teams in first 3 games)", D.cmax < 3), ("first 10", D.cmax < 10)):
        for tn, tm in (("all", D.y >= 0), ("tier-1+intl", D.t1), ("either team changed 2+ starters", D.changed)):
            S = D[mask & tm]
            if len(S) < 30:
                continue
            key = f"{wn}|{tn}"
            res[key] = {"n": int(len(S)), "ll": {a: float(S[f"cal_{a}"].mean()) for a in ARMS}, "gain": {}}
            lines += [f"## {wn}, {tn} (n={len(S)})", "",
                      "Cal log-loss: " + ", ".join(f"{a} {S[f'cal_{a}'].mean():.4f}" for a in ARMS), "",
                      "| Arm vs base | cal gain [95% CI] | raw gain |", "|---|---|---|"]
            for a, base in comps:
                d = (S[f"cal_{base}"] - S[f"cal_{a}"]).to_numpy()
                dr = (S[f"raw_{base}"] - S[f"raw_{a}"]).to_numpy()
                ci = boot(d)
                res[key]["gain"][f"{a}_vs_{base}"] = {"cal": float(d.mean()), "ci": ci, "raw": float(dr.mean())}
                lines.append(f"| {a} vs {base} | {d.mean():+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | {dr.mean():+.4f} |")
            lines.append("")
    with open(os.path.join(BASE, "reports", "week1_lineup_test.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(BASE, "reports", "week1_lineup_test.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
