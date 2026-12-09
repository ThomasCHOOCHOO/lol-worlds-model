"""Do in-game market prices overreact to herald / grubs?

    py -3.13 src\\herald_grub_market_test.py --fetch   # 1-min Polymarket history (cached, resumable)
    py -3.13 src\\herald_grub_market_test.py           # analysis -> reports/herald_grub_market_test.md

Joins Polymarket "Game N Winner" price history (1-minute) to Leaguepedia
objective timelines (data/processed/objective_timers.csv) via OE game start
time (raw csv `date`, UTC) + event game time. For each herald / grub take
(team T at game time te):
  pre  = T's price just before the take, post = T's price 2 and 5 min after.
If the market overreacts, T wins less often than `post` says, and buying the
other side at 1-post makes money (post - y per contract, before fees/spread).
"""
import argparse
import gzip
import json
import os
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import market_feature_test as mft  # noqa: E402  reuse market parsing + team-name matching

BASE = mft.BASE
CACHE = os.path.join(BASE, "data", "market", "poly_history_1m.jsonl.gz")
REPORT = os.path.join(BASE, "reports", "herald_grub_market_test.md")
CLOB = "https://clob.polymarket.com/prices-history"
rng = np.random.default_rng(7)
out = []


def say(s=""):
    print(s, flush=True)
    out.append(s)


def load_games():
    """One row per OE game: start ts, teams, winner, length. Only games with timelines."""
    ev = pd.read_csv(os.path.join(BASE, "data", "processed", "objective_timers.csv"),
                     usecols=["oe_gameid", "event_type", "team", "game_time_s"])
    ev = ev[ev.event_type.isin(["HERALD", "GRUB"])]
    raws = []
    for y in (2025, 2026):
        p = os.path.join(BASE, "data", "raw", f"{y}.csv")
        if os.path.exists(p):
            r = pd.read_csv(p, usecols=["gameid", "date", "league", "teamname", "side", "result",
                                        "gamelength", "position"], low_memory=False)
            raws.append(r[r.position == "team"])
    r = pd.concat(raws)
    r = r[r.gameid.isin(set(ev.oe_gameid))]
    b, rd = r[r.side == "Blue"].set_index("gameid"), r[r.side == "Red"].set_index("gameid")
    g = b[["date", "league", "teamname", "result", "gamelength"]].rename(columns={"teamname": "blue"})
    g["red"] = rd.teamname
    g = g.dropna(subset=["red"])
    g["start"] = pd.to_datetime(g.date, utc=True).map(lambda d: d.timestamp())
    g["winner"] = np.where(g.result == 1, g.blue, g.red)
    return g.reset_index(), ev


def match(g):
    mk = mft.parse_polymarket()
    mk = mk[mk.game_no > 0]
    art = json.load(open(mft.ARTIFACT, encoding="utf-8"))
    idx = mft.build_name_index(set(g.blue) | set(g.red), art.get("team_aliases", {}))
    g["pair"] = [tuple(sorted(x)) for x in zip(g.blue, g.red)]
    by_pair = {p: d.sort_values("start") for p, d in g.groupby("pair")}
    rows = []
    for m in mk.itertuples():
        a, b = mft.resolve(m.team1, idx), mft.resolve(m.team2, idx)
        c = by_pair.get(tuple(sorted((a or "", b or ""))))
        if not a or not b or c is None:
            continue
        c = c[(c.start >= m.start - 3 * 3600) & (c.start <= m.start + 10 * 3600)]
        if len(c) < m.game_no:
            continue
        hit = c.iloc[m.game_no - 1]
        last = m.pts[-1][1]  # settled price of team1: sanity check the join
        if (last > 0.5) != (hit.winner == a):
            continue
        rows.append({"token": m.market_id, "gameid": hit.gameid, "team1": a, "start": hit.start,
                     "end": hit.start + hit.gamelength, "volume": m.volume})
    return pd.DataFrame(rows).drop_duplicates("gameid")


def fetch(mm):
    done = set()
    if os.path.exists(CACHE):
        with gzip.open(CACHE, "rt") as f:
            done = {json.loads(line)["token"] for line in f}
    todo = mm[~mm.token.isin(done)]
    print(f"fetch: {len(todo)} to go ({len(done)} cached)", flush=True)
    with gzip.open(CACHE, "at") as f:
        for i, r in enumerate(todo.itertuples()):
            q = f"?market={r.token}&startTs={int(r.start - 900)}&endTs={int(r.end + 1800)}&fidelity=1"
            h = None
            for k in range(4):
                try:
                    req = urllib.request.Request(CLOB + q, headers=mft.UA if hasattr(mft, "UA") else
                                                 {"User-Agent": "Mozilla/5.0 lol-model-research/1.0"})
                    h = json.loads(urllib.request.urlopen(req, timeout=30).read()).get("history", [])
                    break
                except Exception as e:  # noqa: BLE001
                    time.sleep(2 ** k)
                    err = str(e)
            f.write(json.dumps({"token": r.token, "history": h, "error": None if h is not None else err}) + "\n")
            if i % 100 == 0:
                f.flush()
                print(f"  {i}/{len(todo)}", flush=True)
            time.sleep(0.17)


def load_cache():
    d = {}
    with gzip.open(CACHE, "rt") as f:
        for line in f:
            x = json.loads(line)
            if x.get("history"):
                h = sorted((p["t"], p["p"]) for p in x["history"])
                d[x["token"]] = (np.array([t for t, _ in h], float), np.array([p for _, p in h], float))
    return d


def price_at(t, p, w, max_age=300):
    i = np.searchsorted(t, w, side="right") - 1
    return p[i] if i >= 0 and w - t[i] <= max_age else np.nan


def end_offset(t, p, end):
    """Seconds from OE end to the last time the price was still between 0.1 and 0.9."""
    live = np.where((p > 0.1) & (p < 0.9))[0]
    return t[live[-1]] - end if len(live) else np.nan


def takes(ev):
    """Collapse grub kills into one take per team per cluster (kills within 120 s)."""
    rows = []
    for (gid, typ), d in ev.sort_values("game_time_s").groupby(["oe_gameid", "event_type"]):
        if typ == "HERALD":
            rows += [(gid, typ, r.team, r.game_time_s, 1) for r in d.itertuples()]
            continue
        cur = None
        for r in d.itertuples():
            if cur and cur[0] == r.team and r.game_time_s - cur[1] <= 120:
                cur = (r.team, r.game_time_s, cur[2] + 1)
            else:
                if cur:
                    rows.append((gid, typ, *cur))
                cur = (r.team, r.game_time_s, 1)
        rows.append((gid, typ, *cur))
    return pd.DataFrame(rows, columns=["gameid", "type", "team", "te", "n"])


def boot(df, col, n=4000):
    gids = df.gameid.unique()
    by = {k: v[col].to_numpy() for k, v in df.groupby("gameid")}
    s = []
    for _ in range(n):
        pick = rng.choice(gids, len(gids))
        s.append(np.concatenate([by[k] for k in pick]).mean())
    return np.percentile(s, [2.5, 97.5])


def table(df, label):
    if len(df) < 30:
        say(f"| {label} | {len(df)} | too few | | | | |")
        return
    lo, hi = boot(df, "edge")
    say(f"| {label} | {len(df)} | {df.dpost2.mean() * 100:+.1f} | {df.post2.mean():.3f} | {df.y.mean():.3f} "
        f"| {df.edge.mean() * 100:+.1f} | [{lo * 100:+.1f}, {hi * 100:+.1f}] |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    a = ap.parse_args()
    g, ev = load_games()
    mm = match(g)
    print(f"games with timelines: {len(g)}; matched to a Polymarket game market: {len(mm)}", flush=True)
    if a.fetch:
        fetch(mm)
        return 0
    hist = load_cache()
    mm = mm[mm.token.isin(hist)]
    offs = pd.Series({r.gameid: end_offset(*hist[r.token], r.end) for r in mm.itertuples()})
    off = float(offs.median())
    ok = offs[(offs - off).abs() <= 300].index  # drop games whose clock doesn't line up
    say("# Do in-game odds overreact to herald / grubs?\n")
    say(f"Generated by src/herald_grub_market_test.py. Polymarket 'Game N Winner' 1-minute prices "
        f"joined to Leaguepedia timelines (2025-01 to 2026-10-16, no LPL).\n")
    say(f"- Games matched: {len(mm)}; clock check (price settles vs OE game end): median offset "
        f"{off:+.0f} s, p10/p90 {offs.quantile(.1):+.0f}/{offs.quantile(.9):+.0f} s")
    say(f"- Kept {len(ok)} games within 5 min of the median offset; times shifted by the median.\n")
    tk = takes(ev[ev.oe_gameid.isin(ok)])
    meta = mm.set_index("gameid")
    gw = g.set_index("gameid").winner
    rows = []
    for r in tk.itertuples():
        m = meta.loc[r.gameid]
        t, p = hist[m.token]
        if r.team != m.team1:
            p = 1 - p
        w = m.start + r.te + off
        rec = {"gameid": r.gameid, "type": r.type, "n": r.n, "te": r.te,
               "pre": price_at(t, p, w - 30), "post2": price_at(t, p, w + 120),
               "post5": price_at(t, p, w + 300), "pre3": price_at(t, p, w - 180),
               "y": float(gw[r.gameid] == r.team), "vol": m.volume}
        rows.append(rec)
    d = pd.DataFrame(rows).dropna(subset=["pre", "post2", "post5", "pre3"])
    d["dpost2"] = d.post2 - d.pre
    d["edge"] = d.post2 - d.y  # profit per $1-payout contract from buying the other side at 1 - post2
    say("## Price move after the take, and who actually won\n")
    say("Edge = price of the taking team 2 min after, minus how often it won. Positive = market "
        "overrated the taker (fading would have paid, before fees and spread). CI resamples whole games.\n")
    say("| takes | n | move (pts) | price after | won | edge (pts) | 95% CI |")
    say("|---|---|---|---|---|---|---|")
    for typ in ("HERALD", "GRUB"):
        x = d[d.type == typ]
        table(x, f"{typ.lower()} all")
        if typ == "GRUB":
            table(x[x.n >= 3], "grubs, 3+ in one take")
        q = x.dpost2.quantile(2 / 3)
        table(x[x.dpost2 >= max(q, 0.02)], f"{typ.lower()}, biggest third of moves (>= {max(q, .02) * 100:.0f} pts)")
        table(x[x.dpost2 <= 0.005], f"{typ.lower()}, price did not go up")
    # placebo: same game, 3 min before the take, using the pre-take price
    pl = d.assign(edge=d.pre3 - d.y, dpost2=0.0, post2=d.pre3)
    table(pl, "placebo: 3 min before any take")
    say("\n## Does the move stick?\n")
    for typ in ("HERALD", "GRUB"):
        x = d[d.type == typ]
        say(f"- {typ.lower()}: median move +{x.dpost2.median() * 100:.1f} pts at 2 min, "
            f"{(x.post5 - x.pre).median() * 100:+.1f} pts at 5 min (n={len(x)})")
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    open(REPORT, "w", encoding="utf-8").write("\n".join(out) + "\n")
    return 0


# self-checks
_t = pd.DataFrame({"oe_gameid": ["g"] * 4, "event_type": ["GRUB", "GRUB", "GRUB", "HERALD"],
                   "team": ["A", "A", "B", "A"], "game_time_s": [400, 450, 700, 900]})
assert takes(_t).values.tolist() == [["g", "GRUB", "A", 450, 2], ["g", "GRUB", "B", 700, 1],
                                     ["g", "HERALD", "A", 900, 1]]
assert price_at(np.array([0., 60.]), np.array([.4, .6]), 59) == .4
assert np.isnan(price_at(np.array([0.]), np.array([.4]), 400))

if __name__ == "__main__":
    sys.exit(main())
