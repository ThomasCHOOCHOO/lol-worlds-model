"""Does the model beat Pinnacle, and can Thomas's books be beaten with it?

    py -3.13 src\\pinnacle_edge_test.py --odds <dir with OddsPapi history> [--features ...]

Follow-up to reports/market_feature_test.md, whose +13-18% simulated ROI was
against thin Polymarket opening prices. Here the market is Pinnacle (the
sharpest book; reference price only, Thomas has no account) and the bets are
priced at the books he funds (bet365, BetRivers, Betway), with their margin.

Inputs
  --odds dir: fixtures.jsonl.gz + hist_*.jsonl.gz from lol-predictor-app
    scripts/oddspapi_history_collect.py (OddsPapi /v4/historical-odds, market
    181 = match winner; outcome 181 = participant1, 182 = participant2).
  features.csv from build_features.py.

Method
  1. Each OddsPapi fixture -> an OE series (team names + start within 36 h).
  2. Prices per book at: open (first two-sided quote), T-48h, T-24h, T-6h,
     close (last quote before the scheduled start). Pinnacle fair p =
     proportional de-vig.
  3. Model: v1.4.2 shipped no-draft map model (coefs fit < 2026-07-01, so
     H1 2026 is partly in-sample) and an honest walk-forward refit with cutoff
     2026-01-01. Side-neutral map p (average of team on blue / on red, like the
     app), turned into a series p with the series length OE recorded.
     App blend = marketBlend.ts BLEND_SCHEDULE with Pinnacle at that time.
  4. Gates (shipping rule: gain >= 0.002 and 95% CI excludes 0, CI resamples
     series): EDGE = blend of [logit model, logit Pinnacle] (cross-fit by
     quarter) vs Pinnacle alone at the same time.
  5. Betting sim: the app's rule (Bo3/Bo5 only, edge p*decimal-1 >= 5%,
     underdog edge <= 20%), flat 1 unit, at (a) Pinnacle's own price and
     (b) the best of bet365/BetRivers/Betway. CLV vs Pinnacle's fair close.
"""
import argparse
import glob
import gzip
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import market_feature_test as M  # noqa: E402

BASE = M.BASE
REPORT_MD = os.path.join(BASE, "reports", "pinnacle_edge_test.md")
REPORT_JSON = os.path.join(BASE, "reports", "pinnacle_edge_test.json")
SNAPS = ["open", "t48", "t24", "t6", "close"]
FUNDED = ["bet365", "betrivers", "betway"]
BLEND_SCHEDULE = [  # lol-predictor-app src/model/marketBlend.ts (shipped 2026-12-08)
    (24, 0.046, 0.3856, 0.9048), (6, 0.0814, 0.2306, 0.9867),
    (1, 0.0759, 0.2277, 0.992), (-1e9, 0.0734, 0.2265, 1.0058)]
TIER1 = {"LCK", "LPL", "LEC", "LCS", "LTA", "LTA N", "LTA S", "LCP", "WLDs", "MSI", "EWC", "FST"}
NAME_FIXES = {"furia esports": "FURIA", "bnk fearx": "BNK FEARX", "team we": "Team WE", "ok brion": "HANJIN BRION",
             "fearx": "BNK FEARX", "fearx youth": "BNK FEARX Youth", "brion": "HANJIN BRION",
             "brion challengers": "HANJIN BRION Challengers", "soopers": "DN SOOPers",
             "soopers challengers": "DN SOOPers Challengers",
             "dplus challengers": "Dplus Kia Challengers", "keyd stars": "Vivo Keyd Stars",
             "keyd stars academy": "Vivo Keyd Stars Academy", "centaurs": "ROSSMANN Centaurs",
             "matty lodis": "LODIS", "gamespace mce": "Gamespace Mediterranean College Esports",
             "shenzhen ninjas in pyjamas": "Ninjas in Pyjamas", "team brute": "BRUTE"}
say = M.say


# ------------------------------------------------------------------ odds
def load_odds(d):
    fx = {f["fixtureId"]: f for f in M_read(os.path.join(d, "fixtures.jsonl.gz"))}
    books = {}
    for p in sorted(glob.glob(os.path.join(d, "hist_*.jsonl.gz"))):
        for r in M_read(p):
            for slug, outs in (r.get("books") or {}).items():
                key = "pinnacle" if slug.startswith("pinnacle") else slug.split("+")[0]
                books.setdefault(r["fixtureId"], {})[key] = outs
    return fx, books


def M_read(p):
    out = []
    if not os.path.exists(p):
        return out
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def series_of(rows):
    """[[createdAt, price, active]] -> sorted [(t, price or None)]."""
    pts = []
    for c, pr, act in rows or []:
        t = M.ts(c)
        if t is None:
            continue
        ok = act is not False and isinstance(pr, (int, float)) and pr > 1
        pts.append((t, float(pr) if ok else None))
    pts.sort(key=lambda x: x[0])
    return pts


def at(pts, t):
    last = None
    for tt, p in pts:
        if tt > t:
            break
        last = p
    return last


def book_snaps(outs, start, t_open=None):
    """Two-sided decimal prices (p1, p2) per snapshot, or None. t_open: use this
    as the "open" time (Pinnacle's first quote) instead of the book's own."""
    a, b = series_of(outs.get("181")), series_of(outs.get("182"))
    if not a or not b:
        return None
    times = sorted({t for t, _ in a + b if t < start})
    two = [t for t in times if at(a, t) and at(b, t)]
    if not two:
        return None
    own_open = two[0]
    t_open = own_open if t_open is None else max(t_open, own_open)
    want = {"open": t_open, "t48": start - 48 * 3600, "t24": start - 24 * 3600,
            "t6": start - 6 * 3600, "close": start - 1}
    out = {}
    for k, t in want.items():
        if t < t_open:
            out[k] = None
            continue
        pa, pb = at(a, t), at(b, t)
        out[k] = (pa, pb) if pa and pb else None
        last = max([tt for tt, _ in a + b if tt <= t], default=None)
        out[k + "_age_h"] = (t - last) / 3600 if last is not None else None
    out["open_hours"] = (start - t_open) / 3600
    return out


def fair(pair):
    if not pair:
        return np.nan
    a, b = pair
    return (1 / a) / (1 / a + 1 / b)


# ------------------------------------------------------------------ model
def neutral_predictions(df):
    """Shipped + walk-forward no-draft map p for the blue team, side-neutral."""
    sw = df.copy()
    sw["blue"], sw["red"] = df["red"], df["blue"]
    for c in ("elo_diff", "elo_diff_adj", "eg_gold_diff", "d_power", "d_comfort", "ban_edge"):
        if c in sw:
            sw[c] = -df[c]
    sw["y"] = 1 - df["y"]
    # swapped rows only get predictions: fit_candidate trains on dates before its
    # cutoff, and every test row here is 2026 (after the 2026-01-01 cutoff), so
    # appending 2026 copies changes no training row. Older swapped rows are dropped.
    sw = sw[df.date >= "2026-01-01"]
    both = pd.concat([df, sw], ignore_index=True)
    n = len(df)
    pr = M.model_predictions(both)
    out = {}
    for k in ("ship_nodraft", "wf_nodraft"):
        v = np.asarray(pr[k], float)
        p = v[:n].copy()
        idx = np.where((df.date >= "2026-01-01").to_numpy())[0]
        p[idx] = (v[idx] + 1 - v[n:]) / 2
        out[k] = p
    return out


def blend(p_model_map, p_mkt_series, bo, hours):
    c = next(c for c in BLEND_SCHEDULE if hours >= c[0])
    m_map = M.game_p(p_mkt_series, bo)
    z = c[1] + c[2] * M.logit(np.array([p_model_map]))[0] + c[3] * M.logit(np.array([m_map]))[0]
    return M.series_p(1 / (1 + np.exp(-z)), bo)


# ------------------------------------------------------------------ betting
def sim(rows, pcol, snap, where, rng, tier1_only=False, guards=False, season_start_only=False,
        books=None, keep=None):
    """guards=True adds the app's 2026-12-10 rule: funded quote changed within
    6 h, and no edge over 20% on either side."""
    """Flat 1u bets by the app's rule. rows: list of dicts per series."""
    bets = []
    for r in rows:
        if r["bo"] < 3 or (tier1_only and not r["tier1"]) or (season_start_only and not r["season_start"]):
            continue
        if keep is not None and not keep(r):
            continue
        p = r.get(f"{pcol}|{snap}")
        if p is None or not np.isfinite(p):
            continue
        best = None
        for side, ps in ((0, p), (1, 1 - p)):
            prices = []
            if where == "pinnacle":
                pr = r["px"].get("pinnacle", {}).get(snap)
                if pr:
                    prices.append(pr[side])
            else:
                for b in (books or FUNDED):
                    pr = r["px"].get(b, {}).get(snap)
                    age = r["px"].get(b, {}).get(snap + "_age_h")
                    if pr and (not guards or (age is not None and age <= 6)):
                        prices.append(pr[side])
            if not prices:
                continue
            d = max(prices)
            edge = ps * d - 1
            if edge < 0.05 or (ps < 0.5 and edge > 0.20) or (guards and edge > 0.20):
                continue
            if best is None or edge > best[2]:
                best = (side, d, edge, ps)
        if best is None:
            continue
        side, d, edge, ps = best
        won = (r["winner1"] == 1) if side == 0 else (r["winner1"] == 0)
        pc = r["pin_close"]
        clv = (d * (pc if side == 0 else 1 - pc) - 1) if np.isfinite(pc) else np.nan
        bets.append({"sid": r["sid"], "pnl": d - 1 if won else -1.0, "clv": clv, "edge": edge, "won": won})
    if not bets:
        return None
    b = pd.DataFrame(bets)
    pnl = b.pnl.to_numpy()
    bs = [pnl[rng.integers(0, len(pnl), len(pnl))].mean() for _ in range(4000)]
    cl = b.clv.dropna().to_numpy()
    cbs = [cl[rng.integers(0, len(cl), len(cl))].mean() for _ in range(4000)] if len(cl) else [np.nan]
    return {"bets": len(b), "win": float(b.won.mean()), "roi": float(pnl.mean()),
            "roi_ci": [float(x) for x in np.percentile(bs, [2.5, 97.5])],
            "mean_edge": float(b.edge.mean()), "clv": float(np.nanmean(cl)) if len(cl) else np.nan,
            "clv_ci": [float(x) for x in np.percentile(cbs, [2.5, 97.5])]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--odds", required=True)
    ap.add_argument("--features", default=os.path.join(BASE, "data", "processed", "features.csv"))
    a = ap.parse_args()
    df = pd.read_csv(a.features, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    art = json.load(open(M.ARTIFACT, encoding="utf-8"))
    say("# Edge against Pinnacle (and Thomas's books)")
    say("")
    say(f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by src/pinnacle_edge_test.py.")

    preds = neutral_predictions(df)
    for k, v in preds.items():
        df[k] = v
    games, agg = M.build_series(df)
    g1 = games[games.game_no == 1].set_index("series_id")

    # season-start slice (roadmap item 1, 2026-12-12): games each team had
    # played in the calendar year before a given time
    team_dates = {}
    for col in ("blue", "red"):
        for t, d in zip(df[col], df["date"]):
            team_dates.setdefault(t, []).append(d.timestamp())
    for t in team_dates:
        team_dates[t] = np.sort(np.array(team_dates[t]))

    def n_before(team, ts):
        v = team_dates.get(team)
        if v is None:
            return 0
        y0 = datetime.fromtimestamp(ts, timezone.utc).replace(month=1, day=1, hour=0, minute=0, second=0).timestamp()
        return int(np.searchsorted(v, ts) - np.searchsorted(v, y0))

    fx, books = load_odds(a.odds)
    with_pin = sum(1 for b in books.values() if "pinnacle" in b)
    say(f"\nOddsPapi: {len(fx)} finished 2026 fixtures, {len(books)} with any book history, "
        f"{with_pin} with Pinnacle. Book coverage: " + ", ".join(
            f"{s} {sum(1 for b in books.values() if s in b)}" for s in ["pinnacle"] + FUNDED))

    idx = M.build_name_index(set(df.blue) | set(df.red), art.get("team_aliases", {}))
    aggr = agg.reset_index()
    aggr["t"] = aggr.start.map(lambda d: d.timestamp())
    by_pair = {p: g for p, g in aggr.groupby("pair")}
    rows, miss, miss_names = [], 0, {}
    for fid, bk in books.items():
        f = fx.get(fid)
        if not f or "pinnacle" not in bk:
            continue
        n1 = NAME_FIXES.get(f["participant1Name"].strip().lower(), f["participant1Name"])
        n2 = NAME_FIXES.get(f["participant2Name"].strip().lower(), f["participant2Name"])
        t1, t2 = M.resolve(n1, idx), M.resolve(n2, idx)
        # rows after the start are in-play: cut at the earlier of scheduled and true start
        start = min(x for x in (M.ts(f.get("startTime")), M.ts(f.get("trueStartTime")), 9e12) if x)
        start = None if start >= 9e12 else start
        cand = by_pair.get(tuple(sorted((t1, t2)))) if t1 and t2 and t1 != t2 else None
        if cand is None or start is None:
            miss += 1
            for n, t in ((n1, t1), (n2, t2)):
                if not t:
                    miss_names[n] = miss_names.get(n, 0) + 1
            continue
        dt = (cand.t - start).abs()
        j = dt.idxmin()
        if dt[j] > 36 * 3600:
            miss += 1
            continue
        sid = int(cand.loc[j, "series_id"])
        sr = agg.loc[sid]
        if sr.bo == 0 or sid not in g1.index:
            continue
        gr = g1.loc[sid]
        # every book is priced at the same clock times, set by Pinnacle's first quote
        pin = book_snaps(bk["pinnacle"], start)
        if not pin:
            continue
        t_pin_open = start - pin["open_hours"] * 3600
        px = {"pinnacle": pin}
        for s, outs in bk.items():
            if s != "pinnacle":
                sn = book_snaps(outs, start, t_pin_open)
                if sn:
                    px[s] = sn
        flip_model = gr.blue != t1  # model p is for OE game-1 blue; we want participant1
        r = {"sid": sid, "fid": fid, "league": sr.league, "tier1": sr.league in TIER1, "bo": int(sr.bo),
             "date": sr.start, "winner1": int(sr.series_winner == t1), "px": px,
             "open_hours": px["pinnacle"]["open_hours"],
             "pin_close": fair(px["pinnacle"].get("close")),
             "season_start": min(n_before(t1, start), n_before(t2, start)) < 10}
        for mk in ("ship_nodraft", "wf_nodraft"):
            pm = float(gr[mk])
            pm = 1 - pm if flip_model else pm
            r[f"{mk}_map"] = pm
            sp = M.series_p(pm, r["bo"])
            for s in SNAPS:
                r[f"{mk}|{s}"] = sp
        for s in SNAPS:
            pf = fair(px["pinnacle"].get(s))
            r[f"pin|{s}"] = pf
            r[f"pin_fair|{s}"] = pf  # predictor = Pinnacle's own no-vig price (soft-book value betting)
            hours = {"open": r["open_hours"], "t48": 48, "t24": 24, "t6": 6, "close": 0}[s]
            r[f"app_blend|{s}"] = blend(r["ship_nodraft_map"], pf, r["bo"], hours) if np.isfinite(pf) else np.nan
        rows.append(r)
    say(f"Matched to an OE series with Pinnacle prices: {len(rows)}; unmatched fixtures: {miss}.")
    say("Most common unmatched names: " + ", ".join(
        f"{n} ({c})" for n, c in sorted(miss_names.items(), key=lambda x: -x[1])[:20]))
    R = pd.DataFrame([{k: v for k, v in r.items() if k != "px"} for r in rows])
    if R.empty:
        say("Nothing matched.")
        return 1
    say(f"Series: {len(R)} (Bo1 {int((R.bo == 1).sum())}, Bo3 {int((R.bo == 3).sum())}, Bo5 {int((R.bo == 5).sum())}); "
        f"tier-1 {int(R.tier1.sum())}. Pinnacle line first seen, hours before start (p10/p50/p90): "
        f"{R.open_hours.quantile([.1, .5, .9]).round(1).tolist()}")
    say("By league: " + ", ".join(f"{l} {n}" for l, n in R.league.value_counts().head(15).items()))
    for s in FUNDED:
        say(f"- {s}: priced {sum(1 for r in rows if s in r['px'])} of these series")

    y = R.winner1.to_numpy(int)
    grp = R.sid.to_numpy()
    q = (R.date.dt.year.astype(str) + "Q" + R.date.dt.quarter.astype(str)).to_numpy()
    rng = np.random.default_rng(0)
    res = {"n_series": int(len(R))}

    say("\n## 1. Series log-loss on the same series (Pinnacle fair = de-vigged)")
    say("\n| Source | open | T-48h | T-24h | T-6h | close |\n|---|---|---|---|---|---|")
    res["ll"] = {}
    for src in ("pin", "wf_nodraft", "ship_nodraft", "app_blend"):
        cells = []
        for s in SNAPS:
            v = R[f"{src}|{s}"].to_numpy(float)
            ok = np.isfinite(v) & np.isfinite(R[f"pin|{s}"].to_numpy(float))
            l = M.ll(y[ok], v[ok]).mean() if ok.any() else np.nan
            cells.append(f"{l:.4f} (n={ok.sum()})")
            res["ll"][f"{src}|{s}"] = float(l)
        say(f"| {src} | " + " | ".join(cells) + " |")

    say("\n## 2. EDGE gate: does the model add anything to Pinnacle at that time?")
    say("\nBlend [logit model map p, logit Pinnacle map p] cross-fit by quarter, scored out of sample, "
        "vs Pinnacle alone. Gate: gain >= 0.002 and 95% CI (series resampled) excludes 0.")
    say("\n| Test | n | Pinnacle ll | Blend ll | Gain | 95% CI | Gate |\n|---|---|---|---|---|---|---|")
    res["edge"] = {}
    bo = R.bo.to_numpy(int)
    t1m = R.tier1.to_numpy(bool)
    ss = R.season_start.to_numpy(bool)
    say(f"\nSeason-start series (either team in its first 10 games of the year): {int(ss.sum())}, "
        f"tier-1 {int((ss & t1m).sum())}")
    for mk in ("wf_nodraft", "ship_nodraft"):
        for s in SNAPS:
            pin = R[f"pin|{s}"].to_numpy(float)
            ok = np.isfinite(pin)
            pin_map = np.array([M.game_p(p, b) if np.isfinite(p) else np.nan for p, b in zip(pin, bo)])
            X = np.column_stack([M.logit(R[f"{mk}_map"].to_numpy(float)), M.logit(np.nan_to_num(pin_map, nan=.5))])
            # fit on map scale, score on series scale: p_series = series_p(sigmoid(.), bo)
            pb = np.full(len(R), np.nan)
            for qq in np.unique(q[ok]):
                tr, te = ok & (q != qq), ok & (q == qq)
                if tr.sum() < 100:
                    continue
                m = fit_series_blend(X[tr], y[tr], bo[tr])
                pb[te] = [M.series_p(p, b) for p, b in zip(sig(X[te] @ m[1:] + m[0]), bo[te])]
            ok2 = ok & np.isfinite(pb)
            for lab, mm in (("all", ok2), ("tier-1", ok2 & t1m), ("Bo3/Bo5", ok2 & (bo >= 3)),
                            ("season-start", ok2 & ss), ("season-start tier-1", ok2 & ss & t1m)):
                if mm.sum() < 30:
                    continue
                res["edge"][f"{mk}|{s}|{lab}"] = M.compare(f"{mk} + Pinnacle {s} ({lab})", y[mm], pin[mm], pb[mm], grp[mm], rng)

    say("\n## 3. Betting simulation (the app's rule, flat 1 unit, real prices with margin)")
    say("\nRule: Bo3/Bo5 only; edge = p x decimal - 1 >= 5%; underdog edge <= 20%. "
        "\"Funded best\" = best price among bet365, BetRivers, Betway at that time. "
        "CLV = taken decimal x Pinnacle fair close - 1. ROI CI resamples bets.")
    say("\n| Predictor | Priced at | Where | Bets | Win% | ROI | ROI 95% CI | Mean edge | CLV | CLV 95% CI |"
        "\n|---|---|---|---|---|---|---|---|---|---|")
    res["sim"] = {}
    for pcol in ("app_blend", "wf_nodraft", "ship_nodraft", "pin_fair", "pin_fair+guards"):
        for s in ("open", "t24", "t6", "close"):
            for where in (("funded",) if pcol.startswith("pin_fair") else ("pinnacle", "funded")):
                for t1o in (False, True):
                    o = sim(rows, pcol.split("+")[0], s, where, rng, tier1_only=t1o, guards=pcol.endswith("guards"))
                    if not o:
                        continue
                    lab = f"{pcol}{' (tier-1)' if t1o else ''}"
                    res["sim"][f"{lab}|{s}|{where}"] = o
                    say(f"| {lab} | {s} | {where} | {o['bets']} | {o['win']:.1%} | {o['roi']:+.1%} | "
                        f"[{o['roi_ci'][0]:+.1%}, {o['roi_ci'][1]:+.1%}] | {o['mean_edge']:+.1%} | "
                        f"{o['clv']:+.2%} | [{o['clv_ci'][0]:+.2%}, {o['clv_ci'][1]:+.2%}] |")

    say("\n## 4. Season-start slice: betting sim (either team in its first 10 games of the year)")
    say("\n| Predictor | Priced at | Where | Bets | Win% | ROI | ROI 95% CI | CLV | CLV 95% CI |"
        "\n|---|---|---|---|---|---|---|---|---|")
    for pcol in ("wf_nodraft", "ship_nodraft", "pin_fair+guards"):
        for s_ in ("open", "t24", "t6", "close"):
            for where in (("funded",) if pcol.startswith("pin_fair") else ("pinnacle", "funded")):
                o = sim(rows, pcol.split("+")[0], s_, where, rng, guards=pcol.endswith("guards"),
                        season_start_only=True)
                if not o:
                    continue
                res["sim"][f"{pcol} (season-start)|{s_}|{where}"] = o
                say(f"| {pcol} | {s_} | {where} | {o['bets']} | {o['win']:.1%} | {o['roi']:+.1%} | "
                    f"[{o['roi_ci'][0]:+.1%}, {o['roi_ci'][1]:+.1%}] | "
                    f"{o['clv']:+.2%} | [{o['clv_ci'][0]:+.2%}, {o['clv_ci'][1]:+.2%}] |")

    say("\n## 5. Where do the alert edges live? Guarded rule (pin_fair+guards) by league and by book")
    say("\nRoadmap item 4: the alert budget (~150 OddsPapi calls a month) should go where edges hold up. "
        "Same guarded rule as the app, split Jan-Jun (H1) vs Jul-Dec (H2) 2026 so a league picked on H1 "
        "can be checked on H2. Priced at T-6h (alerts price 1-6 h out) and close. CLV vs Pinnacle no-vig close.")
    h1 = lambda r: r["date"] < pd.Timestamp("2026-07-01")
    h2 = lambda r: r["date"] >= pd.Timestamp("2026-07-01")
    leagues = [l for l, n in R[R.bo >= 3].league.value_counts().items() if n >= 25]
    groups = [(f"league {l}", (lambda l: (lambda r: r["league"] == l))(l), None) for l in leagues]
    groups += [(f"book {b}", None, [b]) for b in FUNDED] + [("all", None, None)]
    res["where"] = {}
    for s_ in ("t6", "close"):
        say(f"\n### Priced at {s_}\n\n| Group | H1 bets | H1 CLV [95% CI] | H2 bets | H2 CLV [95% CI] | H2 ROI |"
            "\n|---|---|---|---|---|---|")
        for lab, f, bk in groups:
            cells, rec = [], {}
            for hn, hf in (("H1", h1), ("H2", h2)):
                o = sim(rows, "pin_fair", s_, "funded", rng, guards=True, books=bk,
                        keep=(lambda r, f=f, hf=hf: hf(r) and (f is None or f(r))))
                rec[hn] = o
                cells.append("0 | n/a" if not o else
                             f"{o['bets']} | {o['clv']:+.2%} [{o['clv_ci'][0]:+.2%}, {o['clv_ci'][1]:+.2%}]")
            res["where"][f"{lab}|{s_}"] = rec
            h2o = rec["H2"]
            say(f"| {lab} | {cells[0]} | {cells[1]} | {'n/a' if not h2o else format(h2o['roi'], '+.1%')} |")

    os.makedirs(os.path.dirname(REPORT_MD), exist_ok=True)
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(M.out_lines) + "\n")
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)
    return 0


def sig(z):
    return 1 / (1 + np.exp(-z))


def fit_series_blend(X, y, bo):
    """Logistic blend on map logits, fit by maximising the SERIES likelihood
    (outcome = series winner, p_series = series_p(map p, bo))."""
    from scipy.optimize import minimize

    def nll(w):
        p = np.array([M.series_p(v, b) for v, b in zip(sig(X @ w[1:] + w[0]), bo)])
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p)).sum()
    return minimize(nll, np.array([0.0, 0.3, 0.9]), method="Nelder-Mead",
                    options={"maxiter": 4000, "xatol": 1e-5, "fatol": 1e-6}).x


if __name__ == "__main__":
    sys.exit(main())
