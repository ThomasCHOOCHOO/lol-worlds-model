"""Tier-split season-start prior test, pooled over the 2025 and 2026 boundaries.

Question: should tier-1 teams get a lower season-start prior weight than
minors? Post-hoc follow-up to reports/season_start_prior_replication_2024_2025.md
(tier-1 + intl reversed sign on 2025), so it must clear the gate on its own.

Design (same machinery as src/season_start_prior_replication.py):
- Team tier = league of the team's FIRST game of the year (TIER1 set below).
- Starting Elo at a team's first game = (1-w) * regressed team Elo +
  w * player aggregate, with w = W_MINOR (1.0, shipped) for minor teams and
  w = w_t for tier-1 teams, w_t in {0, 0.25, 0.5, 0.75, 1.0}.
- Then team Elo only, K=24. Same nodraft model, raw + isotonic cal.
- Comparator = SHIPPED (w=1.0 for everyone, i.e. w_t=1.0). Positive diff =
  the tier-split arm beats shipped.
- Also reports plain pooled w vs w=0 on tier-1 + intl first-10 games.
- Windows: first10_both (primary), all-year; tiers: tier1_intl games, all.
- Pooled = per-game diffs from both years concatenated; paired bootstrap,
  20,000 resamples, seed 7.

Needs data/processed/features.csv built with --season-start-prior-w 0 and a
model bundle with model_nodraft on [elo_diff_adj, eg_gold_diff, blue_edge]
(see season_start_prior_replication.py --model).
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
K = 24.0
W_MINOR = 1.0
WT = [0.0, 0.25, 0.5, 0.75, 1.0]
TIER1 = {"LCK", "LPL", "LEC", "LCS", "LTA", "LTA N", "LTA S", "LCP"}
INTL = {"MSI", "WLDs", "EWC"}
N_BOOT = 20000


def ll(p, y):
    p = min(max(float(p), 0.001), 0.999)
    return -(math.log(p) if y == 1 else math.log(1 - p))


def boot(d, seed=7):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    m = d[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def run_year(m, Y, w_of_team_tier, model, scaler):
    g = m[(m["date"] >= f"{Y}-01-01") & (m["date"] < f"{Y + 1}-01-01")].reset_index(drop=True)
    elo, tier, cnt, out = {}, {}, {}, []
    for r in g.itertuples(index=False):
        for team, side in ((r.blue, "blue"), (r.red, "red")):
            if team not in elo:
                t1 = r.league in TIER1
                tier[team] = t1
                w = w_of_team_tier(t1)
                elo[team] = ((1 - w) * getattr(r, f"team_elo_{side}")
                             + w * getattr(r, f"player_elo_{side}"))
                cnt[team] = 0
        diff = elo[r.blue] - elo[r.red]
        X = np.array([[diff + r.region_corr, r.eg_gold_diff, r.blue_edge]], float)
        Xs = scaler.transform(X)
        p_raw = float(model.base_model.predict_proba(Xs)[0, 1])
        p_cal = float(model.predict_proba(Xs)[0, 1])
        y = int(r.y)
        out.append({"y": y, "ll_raw": ll(p_raw, y), "ll_cal": ll(p_cal, y),
                    "first10": cnt[r.blue] < 10 and cnt[r.red] < 10,
                    "t1g": r.league in (TIER1 | INTL)})
        e = 1.0 / (1.0 + 10.0 ** (-diff / 400.0))
        elo[r.blue] += K * (y - e)
        elo[r.red] += K * ((1 - y) - (1 - e))
        cnt[r.blue] += 1
        cnt[r.red] += 1
    return pd.DataFrame(out), sum(tier.values()), len(tier)


def main():
    import joblib
    from player_elo import load_player_rows, replay
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    b = joblib.load(args.model)
    assert b["features_nodraft"] == ["elo_diff_adj", "eg_gold_diff", "blue_edge"]
    model, scaler = b["model_nodraft"], b["scaler_nodraft"]

    pf, _, _ = replay(load_player_rows(), season_start_prior_w=0.0)
    feat = pd.read_csv(os.path.join(BASE, "data", "processed", "features.csv"), low_memory=False)
    m = pf.merge(feat[["gameid", "elo_diff", "elo_diff_adj", "eg_gold_diff", "blue_edge"]],
                 on="gameid", how="left")
    assert m["elo_diff_adj"].notna().all()
    assert (m["team_elo_blue"] - m["team_elo_red"] - m["elo_diff"]).abs().max() < 1e-6
    m["region_corr"] = m["elo_diff_adj"] - m["elo_diff"]
    m["date"] = pd.to_datetime(m["date"])
    m = m.sort_values(["date", "gameid"]).reset_index(drop=True)

    arms = {}
    meta = {}
    for Y in (2025, 2026):
        arms[(Y, "w0")], *_ = run_year(m, Y, lambda t1: 0.0, model, scaler)
        for wt in WT:
            df, n_t1, n_all = run_year(m, Y, lambda t1, wt=wt: wt if t1 else W_MINOR, model, scaler)
            arms[(Y, wt)] = df
            meta[Y] = {"tier1_teams": n_t1, "teams": n_all, "games": len(df)}
        # sanity: global w=1 tier-split arm == shipped; w0 check vs replication JSON
        for wt in WT:
            assert (arms[(Y, wt)]["y"] == arms[(Y, 1.0)]["y"]).all()

    def cell(sel, a, bkey, col):
        d = []
        for Y in (2025, 2026):
            A, B = arms[(Y, a)], arms[(Y, bkey)]
            mask = sel(A)
            d.append((B.loc[mask, col] - A.loc[mask, col]).to_numpy())  # positive = A better
        res = {}
        for lab, dd in (("2025", d[0]), ("2026", d[1]), ("pooled", np.concatenate(d))):
            res[lab] = {"n": int(len(dd)), "diff": float(dd.mean()), "ci": boot(dd)}
        return res

    sels = {
        "first10_tier1_intl": lambda D: D["first10"] & D["t1g"],
        "first10_all": lambda D: D["first10"],
        "all_tier1_intl": lambda D: D["t1g"],
        "all_games": lambda D: D["first10"] | ~D["first10"],
    }
    out = {"meta": meta, "vs_shipped": {}, "global_w_vs_w0": {}}
    for sname, sel in sels.items():
        out["vs_shipped"][sname] = {}
        for wt in WT[:-1]:
            out["vs_shipped"][sname][str(wt)] = {
                c: cell(sel, wt, 1.0, c) for c in ("ll_raw", "ll_cal")}
    # plain pooled question: tier-split arm w_t vs everyone-w=0, on tier-1 first10
    for wt in WT:
        out["global_w_vs_w0"][str(wt)] = {
            c: cell(sels["first10_tier1_intl"], wt, "w0", c) for c in ("ll_raw", "ll_cal")}
    path = os.path.join(BASE, "reports", "season_start_prior_tier_split.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(meta))
    for sname in sels:
        for wt in WT[:-1]:
            e = out["vs_shipped"][sname][str(wt)]
            print(f"{sname:20s} wt={wt:<4} " + " | ".join(
                f"{c[3:]} {k}: {e[c][k]['diff']:+.4f} [{e[c][k]['ci'][0]:+.4f},{e[c][k]['ci'][1]:+.4f}] n={e[c][k]['n']}"
                for c in ("ll_raw", "ll_cal") for k in ("2025", "2026", "pooled")))
    for wt in WT:
        e = out["global_w_vs_w0"][str(wt)]
        print(f"t1 first10 vs w0, wt={wt}: " + " | ".join(
            f"{c[3:]} {k}: {e[c][k]['diff']:+.4f} [{e[c][k]['ci'][0]:+.4f},{e[c][k]['ci'][1]:+.4f}]"
            for c in ("ll_raw", "ll_cal") for k in ("2025", "2026", "pooled")))


if __name__ == "__main__":
    main()
