"""Pre-season roadmap item 3: are Thomas's books beatable on map handicaps,
total maps and map winners, measured against Pinnacle?

Idea: with Bo3 everywhere in 2027, map handicap (-1.5/+1.5), total maps (2.5)
and map-winner markets get volume. Soft books may derive them from the match
line with crude map-correlation assumptions, while Pinnacle prices them on
their own. If so, funded-book quotes that beat Pinnacle's no-vig price should
show positive closing line value (CLV) against Pinnacle's own close.

Data: research/oddspapi_all (OddsPapi /v4/historical-odds, 2,340 2026 fixtures
Pinnacle priced; markets 181 winner, 183-189 total maps, 1817-1845 map
handicap, 1847-1855 map 1-5 winner; outcome ids oid and oid+1).

Rule (same as the app's match-winner alerts, src of truth app betBoard.ts):
  at time T before start, Pinnacle no-vig p for each side (proportional de-vig);
  a funded book (bet365, BetRivers, Betway) quote that changed within 6 h,
  edge = p * decimal - 1 between 5% and 20%; best edge per fixture and market.
  Betway guard: skip quotes whose implied p is 0.2+ away from Pinnacle's (they
  look in-play). Rows after min(startTime, trueStartTime) are cut.
CLV = taken decimal * Pinnacle no-vig close - 1 (close = last quote before start).
Times: T-6h and T-1h (alerts price 1-6 h out). Results (map scores) are not
used: CLV is the measure (pass = CLV 95% CI above 0 on 100+ bets), and the
match-winner test showed ROI CIs are too wide to read at these sample sizes.

    py -3.13 src\\derivative_markets_test.py [--odds research/oddspapi_all]
Writes reports/derivative_markets_test.md and .json.
"""
import argparse
import glob
import gzip
import json
import os
from datetime import datetime

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FUNDED = ["bet365", "betrivers", "betway"]
MARKETS = {  # id -> label
    "181": "Match winner (reference)",
    "183": "Total maps O/U 2.5",
    "185": "Total maps O/U 3.5",
    "187": "Total maps O/U 4.5",
    "1825": "Map handicap -1.5 (p1)",
    "1837": "Map handicap +1.5 (p1)",
    "1821": "Map handicap -2.5 (p1)",
    "1841": "Map handicap +2.5 (p1)",
    "1847": "Map 1 winner",
    "1849": "Map 2 winner",
    "1851": "Map 3 winner",
}
TIMES = {"t6": 6, "t1": 1}


def ts(s):
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def read(p):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                pass


def series(rows, cut):
    out = []
    for c, pr, act in rows or []:
        t = ts(c)
        if t is None or t >= cut:
            continue
        ok = act is not False and isinstance(pr, (int, float)) and pr > 1
        out.append((t, float(pr) if ok else None))
    out.sort(key=lambda x: x[0])
    return out


def at(pts, t):
    last, last_t = None, None
    for tt, p in pts:
        if tt > t:
            break
        last, last_t = p, tt
    return last, last_t


def two_way(mk, mid, t):
    """(price side A, price side B, age h of the newer quote) at time t."""
    a = mk.get(mid)
    b = mk.get(str(int(mid) + 1))
    if not a or not b:
        return None
    pa, ta = at(a, t)
    pb, tb = at(b, t)
    if not pa or not pb:
        return None
    return pa, pb, (t - max(ta, tb)) / 3600


def boot(x, rng, n=4000):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--odds", default=os.path.join(BASE, "research", "oddspapi_all"))
    a = ap.parse_args()
    fx = {f["fixtureId"]: f for f in read(os.path.join(a.odds, "fixtures.jsonl.gz"))}
    books = {}
    for p in sorted(glob.glob(os.path.join(a.odds, "hist_*.jsonl.gz"))):
        for r in read(p):
            for slug, mk in (r.get("books") or {}).items():
                key = "pinnacle" if slug.startswith("pinnacle") else slug.split("+")[0]
                books.setdefault(r["fixtureId"], {})[key] = mk
    rng = np.random.default_rng(0)
    bets, cover = [], {m: {"pinnacle": 0, **{b: 0 for b in FUNDED}} for m in MARKETS}
    for fid, bk in books.items():
        f = fx.get(fid)
        if not f or "pinnacle" not in bk:
            continue
        start = min(x for x in (ts(f.get("startTime")), ts(f.get("trueStartTime")), 9e12) if x)
        if start >= 9e12:
            continue
        S = {}  # book -> outcome id -> [(t, price)]
        for b, mk in bk.items():
            S[b] = {}
            for mid, outs in mk.items():
                for oid, rows in outs.items():
                    S[b][oid] = series(rows, start)
        for mid in MARKETS:
            pin_close = two_way(S["pinnacle"], mid, start - 1)
            if not pin_close:
                continue
            cover[mid]["pinnacle"] += 1
            for b in FUNDED:
                if b in S and S[b].get(mid) and S[b].get(str(int(mid) + 1)):
                    cover[mid][b] += 1
            fa, fb = 1 / pin_close[0], 1 / pin_close[1]
            close_p = (fa / (fa + fb), fb / (fa + fb))
            for tn, h in TIMES.items():
                t = start - h * 3600
                pin = two_way(S["pinnacle"], mid, t)
                if not pin:
                    continue
                ia, ib = 1 / pin[0], 1 / pin[1]
                p = (ia / (ia + ib), ib / (ia + ib))
                best = None
                for b in FUNDED:
                    q = two_way(S.get(b, {}), mid, t)
                    if not q or q[2] > 6:
                        continue
                    for side in (0, 1):
                        d = q[side]
                        if abs(1 / d - p[side]) >= 0.2:  # in-play-looking quote
                            continue
                        edge = p[side] * d - 1
                        if 0.05 <= edge <= 0.20 and (best is None or edge > best["edge"]):
                            best = {"book": b, "side": side, "d": d, "edge": edge}
                if best:
                    best.update(market=mid, time=tn, fid=fid,
                                clv=best["d"] * close_p[best["side"]] - 1,
                                half="H1" if start < ts("2026-07-01T00:00:00Z") else "H2")
                    bets.append(best)

    res = {"coverage": cover, "cells": {}}
    L = ["# Map handicap, total maps and map winners: funded books vs Pinnacle (roadmap item 3)", "",
         f"Generated by src/derivative_markets_test.py from {os.path.relpath(a.odds, BASE)}. "
         "Rule: funded quote changed within 6 h, edge 5-20% vs Pinnacle no-vig at that time, best per fixture "
         "and market. CLV = taken decimal x Pinnacle no-vig close - 1. Pass = CLV 95% CI above 0 on 100+ bets.", "",
         "## Coverage (fixtures with a Pinnacle close in the market, and funded books quoting it)", "",
         "| Market | Pinnacle | bet365 | BetRivers | Betway |", "|---|---|---|---|---|"]
    for mid, lab in MARKETS.items():
        c = cover[mid]
        L.append(f"| {lab} | {c['pinnacle']} | {c['bet365']} | {c['betrivers']} | {c['betway']} |")
    L += ["", "## Rule hits and CLV", "",
          "| Market | Priced at | Bets | Mean edge | CLV [95% CI] | Beat close | by book (bets, CLV) | Pass |",
          "|---|---|---|---|---|---|---|---|"]
    for mid, lab in MARKETS.items():
        for tn in TIMES:
            B = [x for x in bets if x["market"] == mid and x["time"] == tn]
            if not B:
                L.append(f"| {lab} | {tn} | 0 | | | | | |")
                continue
            clv = [x["clv"] for x in B]
            ci = boot(clv, rng)
            byb = []
            for b in FUNDED:
                bb = [x["clv"] for x in B if x["book"] == b]
                if bb:
                    byb.append(f"{b} {len(bb)}, {np.mean(bb):+.1%}")
            ok = len(B) >= 100 and ci[0] > 0
            res["cells"][f"{mid}|{tn}"] = {"bets": len(B), "clv": float(np.mean(clv)), "ci": ci,
                                           "edge": float(np.mean([x['edge'] for x in B])),
                                           "beat": float(np.mean([c > 0 for c in clv])), "pass": ok,
                                           "h1": sum(x["half"] == "H1" for x in B)}
            L.append(f"| {lab} | {tn} | {len(B)} | {np.mean([x['edge'] for x in B]):+.1%} | "
                     f"{np.mean(clv):+.2%} [{ci[0]:+.2%}, {ci[1]:+.2%}] | {np.mean([c > 0 for c in clv]):.0%} | "
                     f"{'; '.join(byb)} | {'PASS' if ok else 'fail'} |")
    with open(os.path.join(BASE, "reports", "derivative_markets_test.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(BASE, "reports", "derivative_markets_test.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
