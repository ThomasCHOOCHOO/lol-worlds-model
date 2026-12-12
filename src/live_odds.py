"""Live (in-play) LoL odds sources for the live edge tool. Stdlib only.

Sources (see reports/live_odds_sources.md for the research):

  kalshi      FREE, no key. Public market data, US-regulated exchange.
              Series KXLOLGAME (match winner) and KXLOLMAP (map winner).
              Trades in-play. Reference price only: sports contracts are not
              open to Ontario residents, so Thomas cannot bet here.
  polymarket  FREE, no key. Gamma API events with slug 'lol-...'; match
              moneyline plus 'Game N Winner' markets. Reference price only
              (Polymarket blocks Ontario).
  oddspapi    The ONLY source of Thomas's actual Ontario book prices
              (Pinnacle, bet365, Betway, BetRivers, DraftKings). Free tier
              is ~250 requests/month, so it is BUDGETED here (default one
              odds call per 10 minutes per match, hard monthly cap). Needs
              ODDSPAPI_KEY in the environment.

Every parser is pure (dict in, quotes out) so it can be tested offline. The
field names come from each vendor's public docs; none of them could be
called from the build sandbox, so the first live run on the PC is the real
check (run `py src\\live_edge.py --probe`).
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from live_engine import ONTARIO_BOOKS, Model, Quote, devig_two_way

UA = {"User-Agent": "lol-live-edge/0.1 (personal research tool)", "Accept": "application/json"}

KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
KALSHI_SERIES = {"series": "KXLOLGAME", "map": "KXLOLMAP"}
POLY_BASE = "https://gamma-api.polymarket.com"
ODDSPAPI_BASE = "https://api.oddspapi.io/v4"


def http_json(url: str, headers: dict | None = None, timeout: float = 15.0):
    req = urllib.request.Request(url, headers={**UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _f(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None


def _parse_ts(s) -> float | None:
    if not isinstance(s, str) or not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


@dataclass
class MatchKey:
    """The live match we want prices for (model team names)."""
    team_a: str
    team_b: str
    game_number: int | None  # map in progress / next map; None = unknown

    def other(self, team: str) -> str:
        return self.team_b if team == self.team_a else self.team_a


def _pair_matches(model: Model, names: list[str], key: MatchKey) -> dict[str, str] | None:
    """Map vendor outcome names -> model teams; None unless it's our pair."""
    out = {}
    for n in names:
        t = model.resolve_team(n)
        if t not in (key.team_a, key.team_b):
            return None
        out[n] = t
    return out if len(set(out.values())) == 2 else None


# --------------------------------------------------------------------------
# Kalshi
# --------------------------------------------------------------------------

_MAP_RE = re.compile(r"(?:game|map)\s*(\d)", re.I)


def parse_kalshi(markets: list[dict], model: Model, key: MatchKey, kind: str,
                 now: float | None = None) -> list[Quote]:
    """Kalshi /markets rows -> quotes. One market per team per event; YES on a
    team = that team wins. Price you pay = yes_ask; fair = bid/ask mid,
    de-vigged across the two teams."""
    now = now or time.time()
    by_event: dict[str, list[dict]] = {}
    for m in markets:
        if m.get("status") not in (None, "active", "open"):
            continue
        by_event.setdefault(m.get("event_ticker", ""), []).append(m)
    quotes: list[Quote] = []
    for ev, ms in by_event.items():
        if kind == "map":
            # map number is the ticker suffix, e.g. KXLOLMAP-26OCT291600T1MKOI-1
            num = ev.rsplit("-", 1)[-1] if ev else ""
            mnum = int(num) if num.isdigit() else None
            if mnum is None:
                hit = _MAP_RE.search(" ".join(str(m.get("title", "")) for m in ms))
                mnum = int(hit.group(1)) if hit else None
            if key.game_number is not None and mnum != key.game_number:
                continue
            market = f"map{mnum}"
        else:
            market = "series"
        names = [m.get("yes_sub_title") or m.get("subtitle") or "" for m in ms]
        if len(ms) != 2:
            continue
        teams = _pair_matches(model, names, key)
        if not teams:
            continue
        mids, asks = [], []
        for m, n in zip(ms, names):
            bid, ask = _f(m.get("yes_bid_dollars")), _f(m.get("yes_ask_dollars"))
            mid = (bid + ask) / 2 if bid and ask else _f(m.get("last_price_dollars"))
            mids.append(mid)
            asks.append(ask)
        if None in mids:
            continue
        fair = devig_two_way(mids[0], mids[1])
        for i, (m, n) in enumerate(zip(ms, names)):
            ask = asks[i]
            if not ask or ask <= 0 or ask >= 1:
                continue
            upd = _parse_ts(m.get("updated_time") or m.get("last_updated_time"))
            quotes.append(Quote("kalshi", market, teams[n], 1 / ask, fair[i],
                                None if upd is None else max(0.0, now - upd), False))
    return quotes


def fetch_kalshi(model: Model, key: MatchKey) -> list[Quote]:
    out: list[Quote] = []
    for kind, series in KALSHI_SERIES.items():
        url = f"{KALSHI_BASE}/markets?series_ticker={series}&status=open&limit=1000"
        j = http_json(url)
        out += parse_kalshi(j.get("markets", []), model, key, kind)
    return out


# --------------------------------------------------------------------------
# Polymarket
# --------------------------------------------------------------------------

def _jl(x):
    if isinstance(x, list):
        return x
    try:
        return json.loads(x) if isinstance(x, str) else []
    except json.JSONDecodeError:
        return []


def parse_polymarket(events: list[dict], model: Model, key: MatchKey) -> list[Quote]:
    """Gamma /events rows -> quotes. A LoL event (slug 'lol-...') holds a
    match moneyline market (outcomes = the two teams) and 'Game N Winner'
    markets. Price you pay for outcome 0 = bestAsk; for outcome 1 =
    1 - bestBid. Fair = outcomePrices (mid), de-vigged."""
    quotes: list[Quote] = []
    for ev in events:
        if not str(ev.get("slug", "")).startswith("lol-"):
            continue
        for m in ev.get("markets", []) or []:
            if m.get("closed") or m.get("active") is False:
                continue
            outcomes = _jl(m.get("outcomes"))
            prices = [_f(p) for p in _jl(m.get("outcomePrices"))]
            if len(outcomes) != 2 or len(prices) != 2 or None in prices:
                continue
            # settled-but-not-closed markets linger at 1/0 (seen on the first
            # PC probe 2026-12-07: an Aug 1 match still listed as open)
            if max(prices) >= 0.99 or ev.get("ended") is True:
                continue
            teams = _pair_matches(model, outcomes, key)
            if not teams:
                continue
            text = f"{m.get('question', '')} {m.get('groupItemTitle', '')} {m.get('slug', '')}"
            hit = _MAP_RE.search(text)
            if hit:
                mnum = int(hit.group(1))
                if key.game_number is not None and mnum != key.game_number:
                    continue
                market = f"map{mnum}"
            else:
                market = "series"
            fair = devig_two_way(prices[0], prices[1])
            bid, ask = _f(m.get("bestBid")), _f(m.get("bestAsk"))
            pay = [ask if ask else prices[0], (1 - bid) if bid else prices[1]]
            for i, n in enumerate(outcomes):
                if not pay[i] or pay[i] <= 0 or pay[i] >= 1:
                    continue
                quotes.append(Quote("polymarket", market, teams[n], 1 / pay[i], fair[i], None, False))
    return quotes


def fetch_polymarket(model: Model, key: MatchKey) -> list[Quote]:
    q = urllib.parse.urlencode({"tag_slug": "league-of-legends", "active": "true",
                                "closed": "false", "limit": "200"})
    events = http_json(f"{POLY_BASE}/events?{q}")
    return parse_polymarket(events if isinstance(events, list) else [], model, key)


# --------------------------------------------------------------------------
# OddsPapi (budgeted)
# --------------------------------------------------------------------------

# Market ids verified 2026-10-15 (see app src/model/oddspapi.ts): 181 = match
# moneyline, outcome 181 = participant1, 182 = participant2. Map-winner
# market ids 1847/1849/1851/1853/1855 are map 1..5 by ascending id (GUESS:
# order assumed, not verified per map; outcome ids not verified either).
ODDSPAPI_SERIES = "181"
ODDSPAPI_MAPS = {"1847": 1, "1849": 2, "1851": 3, "1853": 4, "1855": 5}


class Budget:
    """Monthly request counter persisted on disk, so restarts can't overspend."""

    def __init__(self, path: Path, monthly_cap: int):
        self.path, self.cap = path, monthly_cap
        self.month = datetime.now(timezone.utc).strftime("%Y-%m")
        self.used = 0
        try:
            d = json.loads(path.read_text())
            if d.get("month") == self.month:
                self.used = int(d.get("used", 0))
        except (OSError, ValueError):
            pass

    def take(self) -> bool:
        if self.used >= self.cap:
            return False
        self.used += 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"month": self.month, "used": self.used}))
        return True


def parse_oddspapi(fixture: dict, odds: dict, model: Model, key: MatchKey,
                   now: float | None = None) -> list[Quote]:
    now = now or time.time()
    p1 = model.resolve_team(fixture.get("participant1Name", ""))
    p2 = model.resolve_team(fixture.get("participant2Name", ""))
    if {p1, p2} != {key.team_a, key.team_b}:
        return []
    quotes: list[Quote] = []
    for slug, entry in (odds.get("bookmakerOdds") or {}).items():
        if not isinstance(entry, dict) or entry.get("suspended"):
            continue
        mkts = entry.get("markets") or {}
        wanted = {ODDSPAPI_SERIES: "series"}
        for mid, n in ODDSPAPI_MAPS.items():
            if key.game_number is None or n == key.game_number:
                wanted[mid] = f"map{n}"
        for mid, market in wanted.items():
            m = mkts.get(mid)
            if not m or m.get("marketActive") is False:
                continue
            outs = m.get("outcomes") or {}
            # outcome ids: first id = participant1, second = participant2
            oids = sorted(outs.keys(), key=lambda s: int(s) if s.isdigit() else 0)
            if len(oids) != 2:
                continue
            for oid, team in zip(oids, (p1, p2)):
                pl = (outs[oid].get("players") or {}).get("0") or {}
                price = _f(pl.get("price"))
                if pl.get("active") is False or not price or price <= 1:
                    continue
                ts = _parse_ts(pl.get("changedAt"))
                quotes.append(Quote(f"oddspapi:{slug}", market, team, price, None,
                                    None if ts is None else max(0.0, now - ts),
                                    slug in ONTARIO_BOOKS))
    # de-vig per book/market so Pinnacle can act as the sharp reference
    groups: dict[tuple, list[Quote]] = {}
    for q in quotes:
        groups.setdefault((q.source, q.market), []).append(q)
    for g in groups.values():
        if len(g) == 2:
            f0, f1 = devig_two_way(1 / g[0].decimal, 1 / g[1].decimal)
            g[0].fair_p, g[1].fair_p = f0, f1
    return quotes


class OddsPapiSource:
    def __init__(self, api_key: str, budget: Budget, min_interval_s: float = 600):
        self.key, self.budget, self.min_interval = api_key, budget, min_interval_s
        self.fixture: dict | None = None
        self.last_call = 0.0
        self.cached: list[Quote] = []
        self.cached_at = 0.0
        self.status = "idle"

    def _get(self, path: str, **params):
        if not self.budget.take():
            raise RuntimeError(f"OddsPapi monthly budget used ({self.budget.cap})")
        params["apiKey"] = self.key
        return http_json(f"{ODDSPAPI_BASE}/{path}?{urllib.parse.urlencode(params)}")

    def poll(self, model: Model, key: MatchKey, force: bool = False) -> list[Quote]:
        now = time.time()
        if not force and now - self.last_call < self.min_interval:
            # return cached quotes, aged since they were read
            for q in self.cached:
                if q.age_s is not None:
                    q.age_s += now - self.cached_at
            self.cached_at = now
            return self.cached
        self.last_call = now
        if self.fixture is None:
            today = datetime.now(timezone.utc).date()
            fx = self._get("fixtures", sportId=18, **{"from": str(today),
                           "to": str(today.fromordinal(today.toordinal() + 1))})
            for f in fx if isinstance(fx, list) else []:
                pair = {model.resolve_team(f.get("participant1Name", "")),
                        model.resolve_team(f.get("participant2Name", ""))}
                if pair == {key.team_a, key.team_b}:
                    self.fixture = f
                    break
            if self.fixture is None:
                self.status = "fixture not found"
                return []
        odds = self._get("odds", fixtureId=self.fixture["fixtureId"])
        self.cached = parse_oddspapi(self.fixture, odds, model, key)
        self.cached_at = time.time()
        self.status = f"{len(self.cached)} prices, {self.budget.used}/{self.budget.cap} req this month"
        return self.cached
