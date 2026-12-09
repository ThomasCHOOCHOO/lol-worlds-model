"""Rolling-origin test of the retrain question: does refitting the
coefficients on the newest ~2 months of data beat keeping a fit that is
~2 months staler?

The direct gate (shipped coefs vs a retrain, scored on games after the
shipped snapshot) has only ~270-630 test games in the offseason, too few to
separate a ~0.003 gain from noise. This test replays the same decision at
many past dates, so the gate is scored on ~19k unseen games.

At each anchor T:
  fresh = retrain with windows ending at T        (what we would ship now)
  stale = retrain with windows ending at T - LAG   (what is shipped now)
  both scored on games in [T, T + HORIZON).
LAG = 66 days = Oct 1 (shipped cal_end) -> Dec 6 (newest data).
Both arms use pipeline.fit_candidate: same code, region offsets fit only on
games before their own cutoff, recency t_now = their own cutoff.

Usage: python src/retrain_policy_test.py <work_dir> [--lag 66] [--horizon 120]
Gate: pooled log-loss gain >= 0.002 and 95% bootstrap CI > 0 for both models.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P  # noqa: E402
from region_offsets import load_team_year  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("work")
ap.add_argument("--lag", type=int, default=66)
ap.add_argument("--horizon", type=int, default=120)
ap.add_argument("--anchors", default="2025-01-01,2025-05-01,2025-09-01,"
                                    "2026-01-01,2026-05-01,2026-09-01")
ap.add_argument("--season-anchors", default="2024-12-06,2025-12-06",
                help="Dec 6 replays of this exact ship date, scored Jan 1..Apr 30")
ap.add_argument("--out", default=None)
a = ap.parse_args()

df, snaps, offsets_file = P.load_work(a.work)
team_year = load_team_year(os.path.join(a.work, "model", "region_offsets.json"))
y = df.y.to_numpy(int)
tier1 = df.league.isin(["LCK", "LPL", "LEC", "LTA", "LTA N", "LTA S", "LCS", "LCP",
                        "WLDs", "MSI", "FST"]).to_numpy() if "league" in df else None


def ll(p, yy):
    return -(yy * np.log(p) + (1 - yy) * np.log(1 - p))


def boot(d, n=P.N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return np.percentile(b, [2.5, 97.5])


cache = {}


def preds(cal_end):
    k = str(pd.Timestamp(cal_end).date())
    if k not in cache:
        cache[k] = P.fit_candidate(df, team_year, k)[0]
    return cache[k]


def run(anchors, test_window):
    rows, pooled = [], {"nodraft": [], "full": []}
    pooled_t1 = {"nodraft": [], "full": []}
    for T in anchors:
        T = pd.Timestamp(T)
        lo, hi = test_window(T)
        test = ((df.date >= lo) & (df.date < hi)).to_numpy()
        if test.sum() == 0:
            continue
        fresh, stale = preds(T), preds(T - pd.Timedelta(days=a.lag))
        r = {"anchor": str(T.date()), "test": f"{lo.date()}..{(hi - pd.Timedelta(days=1)).date()}",
             "n": int(test.sum())}
        for key in ("nodraft", "full"):
            d = ll(stale[key][test], y[test]) - ll(fresh[key][test], y[test])
            pooled[key].append(d)
            if tier1 is not None:
                pooled_t1[key].append(d[tier1[test]])
            r[key] = round(float(d.mean()), 4)
        rows.append(r)
    out = {"rows": rows}
    for name, pool in (("all", pooled), ("tier1", pooled_t1)):
        out[name] = {}
        for key in ("nodraft", "full"):
            if not pool[key]:
                continue
            d = np.concatenate(pool[key])
            lo_, hi_ = boot(d)
            out[name][key] = {"n": int(len(d)), "gain": float(d.mean()),
                              "ci": [float(lo_), float(hi_)],
                              "pass": bool(d.mean() >= P.GATE_MIN_GAIN and lo_ > 0)}
    return out


res = {"lag_days": a.lag, "horizon_days": a.horizon}
res["rolling"] = run(a.anchors.split(","),
                     lambda T: (T, T + pd.Timedelta(days=a.horizon)))
res["season_start"] = run(a.season_anchors.split(","),
                          lambda T: (pd.Timestamp(f"{T.year + 1}-01-01"),
                                     pd.Timestamp(f"{T.year + 1}-05-01")))


def show(title, block):
    print(f"\n== {title}")
    for r in block["rows"]:
        print(f"  {r['anchor']} test {r['test']} n={r['n']:5d}  "
              f"nodraft {r['nodraft']:+.4f}  full {r['full']:+.4f}")
    for name in ("all", "tier1"):
        for key, v in block.get(name, {}).items():
            print(f"  pooled {name:5s} {key:7s} n={v['n']:5d} gain {v['gain']:+.4f} "
                  f"CI [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] -> {'PASS' if v['pass'] else 'FAIL'}")


show(f"rolling anchors, lag {a.lag}d, horizon {a.horizon}d", res["rolling"])
show("season-start replays (ship Dec 6, score Jan 1..Apr 30)", res["season_start"])
if a.out:
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
