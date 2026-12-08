"""Does the market's price, used as a model input, improve the model?

    py -3.13 src\\market_feature_test.py [--features data\\processed\\features.csv]

Inputs: data/market/*.jsonl.gz from src/market_odds_collect.py (Polymarket +
Kalshi match-winner price history) and a features.csv from build_features.py.
Writes reports/market_feature_test.md and .json.

Method
  1. Market side. Each match-winner market -> the team-1 price at fixed times
     before the scheduled start: open (first price at least 1h after listing),
     T-24h, T-6h, T-1h, close (last price before start). Polymarket and
     Kalshi prices are exchange mids: no bookmaker margin to remove; the two
     sides are renormalised to sum to 1.
  2. Series -> game. A Bo3/Bo5 series price is turned into the per-game
     probability that gives that series price under independent games
     (the app's series math, inverted). Bo1 prices are used as is.
  3. Model side. Two predictions per game: the shipped artifact
     (coefficients fit < 2026-07-01, so 2025 and H1 2026 are in-sample for
     ~9 coefficients) and an honest walk-forward refit per calendar year
     (pipeline.fit_candidate with cutoff Jan 1 of the test year).
  4. Blend = logistic regression on [logit(model), logit(market)] with an
     intercept, fit on one year and scored on the other (2025 <-> 2026),
     so every blend prediction is out of sample.
  5. Gate (same rule as shipping): log-loss gain >= 0.002 and 95% bootstrap
     CI (resampling whole series) excludes 0.
     a. FEATURE gate: blend vs model alone (does the market help the model?)
     b. EDGE check: blend vs market alone at the SAME price you would bet
        (does the model add anything the market lacks?). If (b) fails, a
        market-fed model has no edge against that market, whatever (a) says.
"""
import argparse
import glob
import gzip
import json
import math
import os
import re
import sys
import unicodedata
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MKT = os.path.join(BASE, "data", "market")
REPORT_MD = os.path.join(BASE, "reports", "market_feature_test.md")
REPORT_JSON = os.path.join(BASE, "reports", "market_feature_test.json")
ARTIFACT = os.path.join(BASE, "model", "phone_artifacts.json")
SNAPS = ["open", "t24", "t6", "t1", "close"]
GATE = 0.002
N_BOOT = 4000
EPS = 1e-4

out_lines = []


def say(s=""):
    print(s, flush=True)
    out_lines.append(s)


# ------------------------------------------------------------------ helpers
def ts(s):
    if s is None or s == "":
        return None
    if isinstance(s, (int, float)):
        return float(s)
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def jl(x):
    if isinstance(x, list):
        return x
    try:
        return json.loads(x)
    except Exception:
        return []


def read_jsonl(name):
    p = os.path.join(MKT, name)
    if not os.path.exists(p):
        return []
    rows = []
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    # " academy" is NOT stripped: "LYON" and "LYON Academy" are different teams
    for suf in (" esports", " esport", " gaming", " team", " club", " e sports"):
        if s.endswith(suf) and len(s) > len(suf) + 1:
            s = s[: -len(suf)].strip()
    return s


# Vendor spelling -> OE name, for rebrands and spellings norm() can't bridge.
# shortcut: hand list from the 2025-26 unmatched names; extend when new misses show up.
EXTRA_ALIASES = {
    "Nongshim Red Force": "Nongshim RedForce", "OKSavingsBank BRION": "HANJIN BRION",
    "OKSavingsBank BRION Challengers": "HANJIN BRION Challengers", "DRX": "Kiwoom DRX",
    "DRX Challengers": "Kiwoom DRX Challengers", "DN Freecs": "DN SOOPers",
    "Team Orange Gaming": "TeamOrangeGaming", "The Otter Side": "Otter Side",
    "Orbit Anonymo": "Anonymo Esports", "Los Heretics": "Team Heretics Academy",
    "Los Heretics (OLD)": "Team Heretics Academy", "Orzel Barczaca Esports": "Orzeł Barcząca Esports",
    "CyberCore Esports": "SN CyberCore Esports", "Clocks": "RAYN Clocks",
    "T1 Academy": "T1 Esports Academy", "JDG": "JD Gaming",
}
SUB_TEAM = re.compile(r"\b(academy|challengers|youth|rookies)\b")


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def series_p(p, bo):
    if bo == 1:
        return p
    if bo == 3:
        return p * p * (3 - 2 * p)
    if bo == 5:
        return p ** 3 * (10 - 15 * p + 6 * p * p)
    return p


def game_p(P, bo):
    if bo == 1 or P is None or not np.isfinite(P):
        return P
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if series_p(mid, bo) < P:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def snapshots(points, start):
    """points: sorted [(t, p)] of team-1 price. Returns dict of SNAPS."""
    pts = [(t, p) for t, p in points if t is not None and p is not None and 0 < p < 1]
    if not pts or start is None:
        return None
    pre = [(t, p) for t, p in pts if t <= start]
    if not pre:
        return None
    t0 = pre[0][0]
    def at(tt):
        c = [p for t, p in pre if t <= tt]
        return c[-1] if c else None
    # Polymarket lists at a 0.50 placeholder and sits there until liquidity
    # arrives (37% of opens were ~0.50 vs ~5% at T-24h). Open = first price at
    # least 1h after listing that has moved off the listing price.
    p0 = pre[0][1]
    opened = ([p for t, p in pre if t >= t0 + 3600 and abs(p - p0) > 0.005]
              or [p for t, p in pre if t >= t0 + 3600] or [pre[-1][1]])
    return {"open": opened[0], "t24": at(start - 86400), "t6": at(start - 6 * 3600),
            "t1": at(start - 3600), "close": pre[-1][1], "n_points": len(pre),
            "listed_hours_before": (start - t0) / 3600}


BO_RE = re.compile(r"\bbo\s*([135])\b", re.I)


# ------------------------------------------------------------------ market parse
def parse_polymarket():
    events = {str(e.get("id")): e for e in read_jsonl("poly_events.jsonl.gz")}
    rows = []
    for h in read_jsonl("poly_history.jsonl.gz"):
        outs = h.get("outcomes") or []
        q = (h.get("question") or "")
        if len(outs) != 2 or not h.get("history"):
            continue
        m = re.search(r"game\s*(\d)\s*winner", q, re.I)
        # props ("Series: Most drakes?") and futures also have team outcomes: keep
        # only "LoL: A vs B ..." match markets and "Game N Winner" markets
        if not m and (not q.startswith("LoL:") or re.search(r"game\s*\d", q, re.I)):
            continue
        game_no = int(m.group(1)) if m else 0  # 0 = match winner
        ev = events.get(str(h.get("event_id")), {})
        title = " ".join(str(x) for x in (ev.get("title"), q, h.get("slug")) if x)
        bm = BO_RE.search(title)
        start = ts(h.get("game_start")) or ts(ev.get("startDate"))
        pts = sorted((ts(x.get("t")), float(x.get("p"))) for x in h["history"] if x.get("p") is not None)
        if not pts or start is None:
            continue
        rows.append({"source": "polymarket", "market_id": h.get("token"), "event": h.get("slug"),
                     "title": ev.get("title") or q, "start": start, "start_exact": True,
                     "team1": outs[0], "team2": outs[1],
                     "game_no": game_no, "bo_hint": int(bm.group(1)) if bm else None,
                     "volume": float(h.get("volume") or 0), "pts": pts})
    return pd.DataFrame(rows)


def parse_kalshi():
    mk = {m.get("ticker"): m for m in read_jsonl("kalshi_markets.jsonl.gz")}
    by_event = {}
    for m in mk.values():
        by_event.setdefault(m.get("event_ticker"), []).append(m)
    rows = []
    for c in read_jsonl("kalshi_candles.jsonl.gz"):
        m = mk.get(c.get("ticker"))
        cs = c.get("candles") or []
        if not m or not cs:
            continue
        sibs = [x for x in by_event.get(m.get("event_ticker"), []) if x.get("ticker") != m.get("ticker")]
        team1 = m.get("yes_sub_title") or m.get("subtitle") or m.get("ticker").rsplit("-", 1)[-1]
        team2 = (sibs[0].get("yes_sub_title") or sibs[0].get("ticker").rsplit("-", 1)[-1]) if sibs else None
        if not team2:
            continue
        pts = []
        for k in cs:
            t = ts(k.get("end_period_ts"))
            bid, ask, pr = (kalshi_close(k.get(f)) for f in ("yes_bid", "yes_ask", "price"))
            p = None
            if bid is not None and ask is not None and 0 < ask - bid <= 0.15:
                p = (bid + ask) / 2
            elif pr is not None:
                p = pr
            if p is not None:
                pts.append((t, p))
        # Scheduled start is in the event ticker, US Eastern (…-26DEC061100…).
        # expected_expiration_time is ~start+4h, so "expiry - 3h" let in-play prices in.
        st, exact = kalshi_start(m.get("event_ticker"))
        if st is None:
            continue
        if not pts:
            continue
        title = m.get("title") or ""
        bm = BO_RE.search(title + " " + (m.get("rules_primary") or ""))
        rows.append({"source": "kalshi", "market_id": m.get("ticker"), "event": m.get("event_ticker"),
                     "title": title, "start": st, "start_exact": exact, "team1": team1, "team2": team2, "game_no": 0,
                     "bo_hint": int(bm.group(1)) if bm else None,
                     "volume": float(m.get("volume_fp") or m.get("volume") or 0), "pts": sorted(pts)})
    return pd.DataFrame(rows)


def kalshi_close(d):
    """Candle close in dollars. New API: close_dollars. Legacy close is dollars in
    this data (0.01..0.99); treat values > 1 as cents in case older rows differ."""
    d = d or {}
    v = d.get("close_dollars", d.get("close"))
    if v is None:
        return None
    v = float(v)
    return v / 100 if v > 1 else v


MONTHS = {m: i for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split(), 1)}


def kalshi_start(event_ticker):
    from zoneinfo import ZoneInfo
    """(start ts, exact). Older tickers carry only the date (-26APR02...): noon ET,
    exact=False, good for matching only; the price cutoff then uses the OE time."""
    m = re.search(r"-(\d{2})([A-Z]{3})(\d{2})(\d{4})?", event_ticker or "")
    if not m or m.group(2) not in MONTHS:
        return None, False
    yy, mon, dd, hm = m.groups()
    hh, mi = (int(hm[:2]), int(hm[2:])) if hm else (12, 0)
    return datetime(2000 + int(yy), MONTHS[mon], int(dd), hh, mi,
                    tzinfo=ZoneInfo("America/New_York")).timestamp(), bool(hm)


assert kalshi_start("KXLOLGAME-26DEC061100SKARB") == (datetime(2026, 12, 6, 16, tzinfo=timezone.utc).timestamp(), True)
assert kalshi_start("KXLOLGAME-26APR02BIGTOG") == (datetime(2026, 4, 2, 16, tzinfo=timezone.utc).timestamp(), False)
assert kalshi_close({"close": 55}) == 0.55 and kalshi_close({"close": 0.55}) == 0.55
assert kalshi_close({"close_dollars": "0.4"}) == 0.4 and kalshi_close({}) is None


# ------------------------------------------------------------------ games -> series
def build_series(df):
    """Group consecutive games of the same pair (same league, <= 30h apart)."""
    df = df.sort_values("date").reset_index(drop=True)
    df["pair"] = [tuple(sorted((b, r))) for b, r in zip(df.blue, df.red)]
    sid, last = [], {}
    n = 0
    for i, r in df.iterrows():
        k = (r.pair, r.league)
        prev = last.get(k)
        if prev is not None and (r.date - prev[1]).total_seconds() <= 30 * 3600:
            sid.append(prev[0])
            last[k] = (prev[0], r.date)
        else:
            n += 1
            sid.append(n)
            last[k] = (n, r.date)
    df["series_id"] = sid
    df["game_no"] = df.groupby("series_id").cumcount() + 1
    df["winner"] = np.where(df.y == 1, df.blue, df.red)
    agg = df.groupby("series_id").agg(n_games=("gameid", "size"), start=("date", "min"),
                                      league=("league", "first"), pair=("pair", "first"))
    wins = df.groupby(["series_id", "winner"]).size().unstack(fill_value=0)
    mx = wins.max(axis=1)
    agg["bo"] = np.select([agg.n_games == 1, mx == 2, mx == 3], [1, 3, 5], 0)
    agg["series_winner"] = wins.idxmax(axis=1)
    df = df.merge(agg[["bo", "series_winner"]], left_on="series_id", right_index=True)
    return df, agg


def build_name_index(teams, aliases):
    idx = {}
    for a, t in EXTRA_ALIASES.items():  # explicit aliases win over norm collisions
        if t in teams:
            idx[norm(a)] = t
    for t in sorted(teams, key=lambda x: (len(x), x)):  # sorted: deterministic collisions
        idx.setdefault(norm(t), t)
    for a, t in aliases.items():
        if t in teams:
            idx.setdefault(norm(a), t)
    return idx


def resolve(name, idx):
    n = norm(name)
    if n in idx:
        return idx[n]
    # unique prefix / containment fallback, never across main <-> academy-type teams
    sub = bool(SUB_TEAM.search(n))
    hits = {t for k, t in idx.items() if len(n) >= 4 and len(k) >= 4 and bool(SUB_TEAM.search(k)) == sub
            and (k.startswith(n) or n.startswith(k))}
    return hits.pop() if len(hits) == 1 else None


def match_markets(mk, games, agg, idx):
    """Attach each market row to a series (team pair, start within 36h)."""
    out = []
    agg = agg.reset_index()
    agg["t"] = agg.start.map(lambda d: d.timestamp())
    by_pair = {p: g for p, g in agg.groupby("pair")}
    miss = 0
    for r in mk.itertuples():
        a, b = resolve(r.team1, idx), resolve(r.team2, idx)
        if not a or not b or a == b:
            miss += 1
            continue
        cand = by_pair.get(tuple(sorted((a, b))))
        if cand is None:
            miss += 1
            continue
        dt = (cand.t - r.start).abs()
        j = dt.idxmin()
        if dt[j] > 36 * 3600:
            miss += 1
            continue
        oe_start = float(cand.loc[j, "t"])
        # game-N markets: start of that game is later, but the price must be
        # pre-series to stay clean; use the earlier of vendor and OE start.
        start = min(oe_start, r.start) if r.start_exact else oe_start
        snap = snapshots(r.pts, start - 300)
        if not snap:
            miss += 1
            continue
        d = {k: v for k, v in r._asdict().items() if k not in ("pts", "Index")}
        out.append({**d, **snap, "series_id": int(cand.loc[j, "series_id"]), "t1_model": a, "t2_model": b,
                    "vendor_minus_oe_h": (r.start - oe_start) / 3600 if r.start_exact else np.nan})
    return pd.DataFrame(out), miss


# ------------------------------------------------------------------ model preds
def model_predictions(df):
    """Shipped artifact predictions + honest per-year walk-forward refits."""
    from region_offsets import apply_offsets, load_team_year
    import pipeline as P
    art = json.load(open(ARTIFACT, encoding="utf-8"))
    team_year = load_team_year()
    adj = np.asarray(apply_offsets(df, art["region_offsets"]["offsets_elo"], team_year), dtype=float)
    out = {}
    for key in ("nodraft", "full"):
        out[f"ship_{key}"] = np.clip(P.json_predict(df, art["models"][key], adj), 1e-6, 1 - 1e-6)
    for key in ("nodraft", "full"):
        out[f"wf_{key}"] = np.full(len(df), np.nan)
    years = sorted(df.date.dt.year.unique())
    for yr in years:
        if yr < 2025:
            continue
        cutoff = pd.Timestamp(f"{yr}-01-01")
        if (df.date < cutoff - pd.Timedelta(days=200)).sum() < 2000:
            continue
        try:
            cand, _, _ = P.fit_candidate(df, team_year, cutoff)
        except Exception as e:
            say(f"walk-forward refit for {yr} FAILED: {e!r}")
            continue
        m = (df.date.dt.year == yr).to_numpy()
        for key in ("nodraft", "full"):
            out[f"wf_{key}"][m] = cand[key][m]
    return out


# ------------------------------------------------------------------ stats
def boot_ci(d, groups, rng):
    ug, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=d)
    cnt = np.bincount(inv)
    G = len(ug)
    bs = np.empty(N_BOOT)
    for i in range(N_BOOT):
        k = rng.integers(0, G, G)
        bs[i] = sums[k].sum() / cnt[k].sum()
    return np.percentile(bs, [2.5, 97.5])


def fit_lr(X, y):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=1e6, max_iter=2000).fit(X, y)


def cross_year_blend(X, y, year):
    """Cross-fit over calendar quarters: each quarter is scored by a blend
    fit on all other quarters (market coverage before Q4 2025 is thin, so
    a plain 2025 <-> 2026 split would fit 2026 on a few hundred games)."""
    p = np.full(len(y), np.nan)
    coefs = {}
    for yr in np.unique(year):
        tr, te = year != yr, year == yr
        if tr.sum() < 100 or te.sum() == 0:
            continue
        m = fit_lr(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
        coefs[str(yr)] = [float(m.intercept_[0])] + [float(c) for c in m.coef_[0]]
    return p, coefs


def compare(name, y, p_base, p_new, groups, rng):
    d = ll(y, p_base) - ll(y, p_new)
    lo, hi = boot_ci(d, groups, rng)
    ok = d.mean() >= GATE and lo > 0
    say(f"| {name} | {len(y)} | {ll(y, p_base).mean():.4f} | {ll(y, p_new).mean():.4f} | "
        f"{d.mean():+.4f} | [{lo:+.4f}, {hi:+.4f}] | {'PASS' if ok else 'fail'} |")
    return {"n": int(len(y)), "base_ll": float(ll(y, p_base).mean()), "new_ll": float(ll(y, p_new).mean()),
            "gain": float(d.mean()), "ci": [float(lo), float(hi)], "pass": bool(ok)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=None)
    ap.add_argument("--since", default="2025-01-01")
    ap.add_argument("--market-dir", default=None)
    a = ap.parse_args()
    global MKT
    if a.market_dir:
        MKT = a.market_dir
    fpath = a.features or os.path.join(BASE, "data", "processed", "features.csv")
    df = pd.read_csv(fpath, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    art = json.load(open(ARTIFACT, encoding="utf-8"))
    say("# Market price as a model feature")
    say("")
    say(f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by src/market_feature_test.py. "
        f"Features: {len(df)} games, {df.date.min().date()} to {df.date.max().date()}.")

    preds = model_predictions(df)
    for k, v in preds.items():
        df[k] = v
    games, agg = build_series(df)

    mk = pd.concat([parse_polymarket(), parse_kalshi()], ignore_index=True)
    say(f"\nMarket rows parsed: {len(mk)} "
        f"({', '.join(f'{s}: {n}' for s, n in mk.source.value_counts().items()) if len(mk) else 'none'})")
    if mk.empty:
        say("No market data. Run src/market_odds_collect.py first.")
        return 1
    idx = build_name_index(set(df.blue) | set(df.red), art.get("team_aliases", {}))
    mm, miss = match_markets(mk, games, agg, idx)
    say(f"Matched to a series: {len(mm)}; unmatched: {miss}")
    for src in ("polymarket", "kalshi"):
        tot = mk[(mk.source == src) & (mk.game_no == 0)].event.nunique()
        got = mm[(mm.source == src) & (mm.game_no == 0)].event.nunique() if len(mm) else 0
        say(f"  {src}: series-winner markets matched {got} of {tot} ({got / max(tot, 1):.0%})")
    for src, gsrc in mm.groupby("source"):
        q = gsrc.vendor_minus_oe_h.quantile([0.1, 0.5, 0.9]).round(2).tolist()
        say(f"  {src}: vendor start minus OE first-game time, hours (p10/p50/p90): {q}")
    unmatched = mk[~mk.market_id.isin(mm.market_id)] if len(mm) else mk
    names = pd.Series(list(unmatched.team1) + list(unmatched.team2)).value_counts()
    say("Most common unmatched names: " + ", ".join(f"{n} ({c})" for n, c in names.head(25).items()))

    # ---------------- per-game table: one market price per series (match winner),
    # Polymarket preferred, Kalshi otherwise; plus Polymarket game-N markets.
    mw = mm[mm.game_no == 0].sort_values(["series_id", "source"], ascending=[True, False])
    mw = mw.sort_values("volume", ascending=False).drop_duplicates("series_id").set_index("series_id")
    gm = mm[mm.game_no > 0].set_index(["series_id", "game_no"])
    g = games[games.series_id.isin(mw.index) & (games.date >= a.since)].copy()
    rows = []
    for r in g.itertuples():
        m = mw.loc[r.series_id]
        flip = m.t1_model != r.blue
        rec = {"idx": r.Index}
        for s in SNAPS:
            P = m[s]
            if P is None or not np.isfinite(P):
                rec[f"mkt_{s}"] = np.nan
                continue
            P = 1 - P if flip else P
            rec[f"mkt_{s}"] = game_p(P, r.bo)
        rec["mkt_source"] = m.source
        if (r.series_id, r.game_no) in gm.index:
            gr = gm.loc[(r.series_id, r.game_no)]
            gr = gr.iloc[0] if isinstance(gr, pd.DataFrame) else gr
            pc = gr["close"]
            rec["mkt_game_close"] = (1 - pc) if gr.t1_model != r.blue else pc
        rows.append(rec)
    mg = pd.DataFrame(rows).set_index("idx")
    g = g.join(mg)
    g = g[np.isfinite(g.mkt_open) & np.isfinite(g.mkt_close) & (g.bo > 0)]
    g["year"] = g.date.dt.year
    say(f"Games with a market price: {len(g)} in {g.series_id.nunique()} series "
        f"({', '.join(f'{y}: {n}' for y, n in g.year.value_counts().sort_index().items())}); "
        f"game 1s: {(g.game_no == 1).sum()}")
    say("By league (games): " + ", ".join(f"{l} {n}" for l, n in g.league.value_counts().head(15).items()))

    y = g.y.to_numpy(int)
    grp = g.series_id.to_numpy()
    year = (g.date.dt.year.astype(str) + "Q" + g.date.dt.quarter.astype(str)).to_numpy()
    TIER1 = {"LCK", "LPL", "LEC", "LCS", "LTA", "LTA N", "LTA S", "LCP", "WLDs", "MSI", "EWC", "FST"}
    g["tier1"] = g.league.isin(TIER1)
    rng = np.random.default_rng(0)
    res = {"n_games": int(len(g)), "n_series": int(g.series_id.nunique())}

    say("\n## 1. Log-loss of each source on the same games")
    say("\n| Source | All games | Game 1s |\n|---|---|---|")
    g1 = (g.game_no == 1).to_numpy()
    srcs = ["ship_nodraft", "ship_full", "wf_nodraft", "wf_full"] + [f"mkt_{s}" for s in SNAPS]
    for c in srcs:
        v = g[c].to_numpy(float)
        ok = np.isfinite(v)
        say(f"| {c} | {ll(y[ok], v[ok]).mean():.4f} (n={ok.sum()}) | "
            f"{ll(y[ok & g1], v[ok & g1]).mean():.4f} (n={(ok & g1).sum()}) |")
        res[f"ll_{c}"] = float(ll(y[ok], v[ok]).mean())

    say("\n## 2. Gate tests (blend cross-fit by quarter, scored out of sample)")
    say("\nBase -> new. Gain = base log-loss minus new. CI resamples whole series.")
    say("\n| Test | n | Base ll | New ll | Gain | 95% CI | Gate |\n|---|---|---|---|---|---|---|")
    res["tests"] = {}
    for model in ("wf_nodraft", "wf_full", "ship_nodraft", "ship_full"):
        for snap in ("open", "close"):
            mp = g[model].to_numpy(float)
            kp = g[f"mkt_{snap}"].to_numpy(float)
            ok = np.isfinite(mp) & np.isfinite(kp)
            X = np.column_stack([logit(mp[ok]), logit(kp[ok])])
            pb, coefs = cross_year_blend(X, y[ok], year[ok])
            ok2 = np.isfinite(pb)
            yy, gg = y[ok][ok2], grp[ok][ok2]
            t_a = compare(f"FEATURE {model} -> +{snap}", yy, mp[ok][ok2], pb[ok2], gg, rng)
            t_b = compare(f"EDGE mkt_{snap} -> +{model}", yy, kp[ok][ok2], pb[ok2], gg, rng)
            t1m = g.tier1.to_numpy()[ok][ok2]
            t_c = compare(f"  tier-1 only: FEATURE {model} +{snap}", yy[t1m], mp[ok][ok2][t1m], pb[ok2][t1m], gg[t1m], rng)
            t_d = compare(f"  tier-1 only: EDGE mkt_{snap} +{model}", yy[t1m], kp[ok][ok2][t1m], pb[ok2][t1m], gg[t1m], rng)
            res["tests"][f"{model}|{snap}"] = {"feature": t_a, "edge": t_b, "feature_tier1": t_c,
                                               "edge_tier1": t_d, "blend_coefs": coefs}

    say("\nBlend coefficients [intercept, model logit, market logit], mean (min..max) over held-out quarters:")
    for k, v in res["tests"].items():
        cs = np.array(list(v["blend_coefs"].values()))
        if len(cs):
            say(f"- {k}: " + ", ".join(f"{cs[:, i].mean():+.3f} ({cs[:, i].min():+.3f}..{cs[:, i].max():+.3f})" for i in range(cs.shape[1])))

    say("\n## 3. Betting simulation vs the opening price (no margin; exchange mids)")
    say("\nBet the side where the predictor's game-1 probability beats the series-implied open "
        "by an edge threshold. Flat 1 unit at the open price. CLV = beats the close.")
    say("\n| Predictor | Edge >= | Bets | Win% | ROI | Mean CLV | CLV 95% CI |\n|---|---|---|---|---|---|---|")
    g1d = g[g1].copy()
    res["betting"] = {}
    for model in ("wf_full", "wf_nodraft", "ship_full"):
        for thr in (0.03, 0.05, 0.08):
            mp = g1d[model].to_numpy(float)
            po = g1d.mkt_open.to_numpy(float)
            pcl = g1d.mkt_close.to_numpy(float)
            yy = g1d.y.to_numpy(int)
            side_blue = mp - po >= thr
            side_red = po - mp >= thr
            bet = (side_blue | side_red) & np.isfinite(mp)
            if bet.sum() == 0:
                continue
            price = np.where(side_blue, po, 1 - po)[bet]
            win = np.where(side_blue, yy == 1, yy == 0)[bet]
            close = np.where(side_blue, pcl, 1 - pcl)[bet]
            pnl = np.where(win, 1 / price - 1, -1)
            clv = close / price - 1
            lo, hi = np.percentile([clv[rng.integers(0, len(clv), len(clv))].mean() for _ in range(2000)], [2.5, 97.5])
            say(f"| {model} | {thr:.2f} | {bet.sum()} | {win.mean():.1%} | {pnl.mean():+.1%} | "
                f"{clv.mean():+.2%} | [{lo:+.2%}, {hi:+.2%}] |")
            res["betting"][f"{model}|{thr}"] = {"bets": int(bet.sum()), "win": float(win.mean()),
                                                "roi": float(pnl.mean()), "clv": float(clv.mean()),
                                                "clv_ci": [float(lo), float(hi)]}

    os.makedirs(os.path.dirname(REPORT_MD), exist_ok=True)
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    # always under this checkout, never into --market-dir (may be another repo)
    os.makedirs(os.path.join(BASE, "data", "market"), exist_ok=True)
    g.to_csv(os.path.join(BASE, "data", "market", "matched_games.csv"), index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
