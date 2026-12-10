"""Does Pinnacle's in-play price overreact to herald / grubs? (2026-12-10)

Pinnacle series-winner history (research/oddspapi, OddsPapi /v4/historical-odds)
lined up with Leaguepedia timelines (data/live_v2/objective_timers.csv) for
GAME 1 of each series. Clock alignment: game-1 end = the biggest de-vigged
price jump between trueStart+15 min and trueStart+90 min; game start = that
minus game-1 length. Fixtures where the jump is small (<0.15) are dropped.

For every herald / grub take in game 1: series P(taker) 60 s before, 120 s
after, and whether the taker's team won the series. Overreaction would show
as takers winning LESS often than the after-price says.
"""
import gzip
import json
import re
import sys
from datetime import datetime

import numpy as np
import pandas as pd

OP = "research/oddspapi"
TL = "data/live_v2/objective_timers.csv"


def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def norm(s):
    s = re.sub(r"[^a-z0-9]", "", str(s).lower())
    for w in ("esports", "esport", "gaming", "team", "academy"):
        s = s.replace(w, "")
    return s


def same(a, b):
    a, b = norm(a), norm(b)
    return bool(a) and bool(b) and (a == b or (len(a) >= 3 and a in b) or (len(b) >= 3 and b in a))


def series_prob(book):
    """{outcomeId: rows} -> (times, P(outcome 1)) de-vigged, on the union of change times."""
    oids = sorted(book)
    if len(oids) != 2:
        return None
    rows = {o: sorted((ts(r[0]), float(r[1])) for r in book[o] if r[1] and r[2] is not False) for o in oids}
    if not rows[oids[0]] or not rows[oids[1]]:
        return None
    times = sorted({t for o in oids for t, _ in rows[o]})
    out = []
    for o in oids:
        tt = np.array([t for t, _ in rows[o]]); pp = np.array([p for _, p in rows[o]])
        i = np.searchsorted(tt, times, side="right") - 1
        out.append(np.where(i >= 0, pp[np.clip(i, 0, None)], np.nan))
    a, b = 1 / out[0], 1 / out[1]
    return np.array(times), a / (a + b), oids


def main():
    fx = {}
    for l in gzip.open(f"{OP}/fixtures.jsonl.gz", "rt"):
        d = json.loads(l); fx[d["fixtureId"]] = d
    hist = {}
    for l in gzip.open(f"{OP}/hist_pinnacle_bet365_betrivers.jsonl.gz", "rt"):
        d = json.loads(l)
        if "pinnacle" in d["books"]:
            hist[d["fixtureId"]] = d["books"]["pinnacle"]
    ev = pd.read_csv(TL, low_memory=False, usecols=["oe_gameid", "date", "game_in_series", "event_type",
                                                     "team", "side", "game_time_s", "winner"])
    ev["date"] = pd.to_datetime(ev["date"])
    games = ev.groupby("oe_gameid").agg(date=("date", "first"), g=("game_in_series", "first"),
                                        winner=("winner", "first"), end=("game_time_s", "max")).reset_index()
    teams = ev.groupby(["oe_gameid", "side"])["team"].first().unstack()
    games = games.join(teams, on="oe_gameid")

    rows, stats = [], dict(fixtures=0, matched=0, aligned=0)
    rng0 = np.random.default_rng(11)
    for fid, book in hist.items():
        f = fx.get(fid)
        if not f or not f.get("trueStartTime"):
            continue
        stats["fixtures"] += 1
        sp = series_prob(book)
        if sp is None:
            continue
        times, p1, oids = sp
        t0 = ts(f["trueStartTime"])
        day = pd.Timestamp(datetime.fromtimestamp(t0, tz=__import__("datetime").timezone.utc).date())
        cand = games[(games["date"] - day).abs() <= pd.Timedelta(days=1)]
        n1, n2 = f.get("participant1Name"), f.get("participant2Name")
        m = cand[(cand.apply(lambda r: (same(r.blue, n1) and same(r.red, n2)) or (same(r.blue, n2) and same(r.red, n1)), axis=1))]
        if m.empty:
            continue
        stats["matched"] += 1
        g1 = m.sort_values("g").iloc[0]
        last = m.sort_values("g").iloc[-1]
        series_winner = last["winner"]
        p1_team_is_blue = same(g1.blue, n1)
        # align: biggest jump in game-1 window
        w = (times > t0 + 15 * 60) & (times < t0 + 90 * 60)
        if w.sum() < 5:
            continue
        idx = np.where(w)[0]
        jumps = np.abs(np.diff(p1[idx[0] - 1: idx[-1] + 1])) if idx[0] > 0 else np.abs(np.diff(p1[idx]))
        if not len(jumps) or np.nanmax(jumps) < 0.15:
            continue
        j = idx[0] + int(np.nanargmax(jumps)) if idx[0] > 0 else idx[0] + int(np.nanargmax(jumps)) + 1
        start = times[j] - g1["end"]
        # sanity: at the jump, the price must move TOWARD game 1's winner
        g1_winner_is_p1 = (g1.winner == g1.blue) == p1_team_is_blue
        move = p1[j] - p1[j - 1]
        if (move > 0) != g1_winner_is_p1:
            stats["wrong_dir"] = stats.get("wrong_dir", 0) + 1
            continue
        stats["aligned"] += 1
        g_ev = ev[(ev.oe_gameid == g1.oe_gameid) & ev.event_type.isin(["HERALD", "GRUB"])]
        # one row per take moment (grubs come in clusters: keep first of a burst per side)
        g_ev = g_ev.sort_values("game_time_s")
        g_ev = g_ev[~((g_ev.event_type == "GRUB") & (g_ev.side == g_ev.side.shift()) &
                      (g_ev.event_type.shift() == "GRUB") & (g_ev.game_time_s - g_ev.game_time_s.shift() < 90))]

        def p_at(t):
            i = np.searchsorted(times, t, side="right") - 1
            return p1[i] if i >= 0 else np.nan
        # placebo: random moments in game 1 (5-25 min), same window, any side
        for tg in rng0.uniform(300, 1500, 3):
            te = start + tg
            rows.append(dict(fid=fid, kind="PLACEBO", before=p_at(te - 60), after=p_at(te + 120),
                             won=int((g1.blue if p1_team_is_blue else g1.red) == series_winner)))
        for _, e in g_ev.iterrows():
            te = start + e.game_time_s
            taker_is_p1 = (e.side == "blue") == p1_team_is_blue
            sgn = (lambda p: p) if taker_is_p1 else (lambda p: 1 - p)
            b, a = sgn(p_at(te - 60)), sgn(p_at(te + 120))
            won = int(e.team == series_winner)
            rows.append(dict(fid=fid, kind=e.event_type, before=b, after=a, won=won))
    d = pd.DataFrame(rows).dropna()
    print(stats, "events", len(d))
    rng = np.random.default_rng(5)
    lines = []
    for kind in ("HERALD", "GRUB", "PLACEBO"):
        for lab, sub in (("all", d[d.kind == kind]),
                         ("big move", d[(d.kind == kind) & (d.after - d.before >= (0.03 if kind == "GRUB" else 0.05))])):
            if len(sub) < 20:
                continue
            gap = sub.won - sub.after
            fids = sub.fid.unique()
            bs = [gap[sub.fid.isin(rng.choice(fids, len(fids)))].mean() for _ in range(1000)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            lines.append(f"| {kind.lower()} | {lab} | {len(sub)} | {100*(sub.after-sub.before).mean():+.1f} | "
                         f"{100*sub.after.mean():.1f}% | {100*sub.won.mean():.1f}% | {100*gap.mean():+.1f} [{100*lo:+.1f}, {100*hi:+.1f}] |")
    print("| take | which | n | price move (pts) | price after | taker won series | won - price |")
    print("|---|---|---|---|---|---|---|")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
