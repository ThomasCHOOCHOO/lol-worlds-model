"""Live edge: in-game win % + live odds + Kelly stakes, refreshed every poll.

Runs on the PC with plain Python 3.13, no installs (stdlib only):

    py src\\live_edge.py --list                 # live LoL matches right now
    py src\\live_edge.py --match T1             # watch the live match with T1
    py src\\live_edge.py --probe                # one call per odds source, prints what came back

What it does each poll (default 12 s, same as the app's Live tab):
  1. LoL Esports live feed (getLive / getEventDetails / livestats window):
     score, sides, game clock, gold and kill diff, picks.
  2. Model: pre-game per-map p -> live per-map p (live model, 10/15/20/25 min
     buckets) -> live SERIES p (stateful series model).
  3. Odds: Kalshi + Polymarket every --odds-every s (free, in-play, reference
     only); OddsPapi book prices at most every --oddspapi-every s (budgeted).
  4. Per side, per market: ROI edge, verdict under the alert rule, Kelly stake
     in $ on --bankroll, American odds. Prints the worst American price that
     still clears a 5% edge, to hold against the live price in your book app.

It NEVER places bets and never logs in anywhere. Read-only HTTP GETs.
Each poll is appended to data/live_edge/<date>_<teams>.jsonl for CLV work.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from live_engine import (Model, Quote, Series, evaluate, fmt_american,  # noqa: E402
                         min_american_for_edge, prob_to_american)
import live_odds  # noqa: E402
from live_odds import Budget, MatchKey, OddsPapiSource, http_json  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GW = "https://esports-api.lolesports.com/persisted/gw/"
FEED = "https://feed.lolesports.com/livestats/v1/window/"
# The window endpoint WITHOUT startingTime returns the game's first frames, not
# the latest (found 2026-12-07, app branch claude/project-thread-4ihdsb).
# Lag behind real time is a GUESS (community trackers use 45-60 s).
FEED_LAG_S = 60


def lolesports_key() -> str:
    """Never hand-typed: env var, else read from reports/live_ingame.md."""
    k = os.environ.get("LOLESPORTS_API_KEY")
    if k:
        return k.strip()
    txt = (ROOT / "reports" / "live_ingame.md").read_text(encoding="utf-8")
    for line in txt.splitlines():
        if "x-api-key:" in line:
            return line.split("x-api-key:", 1)[1].strip().strip("`").strip()
    raise SystemExit("lolesports x-api-key not found in reports/live_ingame.md")


class Feed:
    def __init__(self):
        self.h = {"x-api-key": lolesports_key()}

    def gw(self, path: str):
        sep = "&" if "?" in path else "?"
        return http_json(f"{GW}{path}{sep}hl=en-US", self.h)

    def live_matches(self) -> list[dict]:
        out = []
        for e in self.gw("getLive").get("data", {}).get("schedule", {}).get("events", []) or []:
            if e.get("state") != "inProgress" or e.get("type", "match") != "match":
                continue
            teams = (e.get("match") or {}).get("teams") or []
            if len(teams) < 2:
                continue
            out.append({
                "matchId": str(e["match"]["id"]),
                "league": (e.get("league") or {}).get("name", ""),
                "teams": teams,
                "bestOf": ((e["match"].get("strategy") or {}).get("count")) or 1,
            })
        return out

    def event(self, match_id: str) -> dict:
        return self.gw(f"getEventDetails?id={match_id}").get("data", {}).get("event", {}) or {}

    def window(self, game_id: str, latest: bool = True) -> dict:
        """latest=True: frames from FEED_LAG_S ago (startingTime, RFC 3339,
        whole 10 s). latest=False: no startingTime, which returns the game's
        FIRST frames (used once per game to find the start time)."""
        url = f"{FEED}{game_id}"
        if latest:
            t = int(time.time() - FEED_LAG_S) // 10 * 10
            url += "?startingTime=" + datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            return http_json(url)
        except (urllib.error.URLError, ValueError, TimeoutError):
            return {}

    def game_start(self, game_id: str) -> float | None:
        first = [f for f in self.window(game_id, latest=False).get("frames", []) or []
                 if f.get("gameState") == "in_game"]
        return live_odds._parse_ts(first[0].get("rfc460Timestamp")) if first else None


def game_sides(match: dict) -> list[dict]:
    """Per-game {number, id, state, blue, red} with team codes."""
    code = {str(t.get("id")): t.get("code", "") for t in match.get("teams", [])}
    out = []
    for g in match.get("games", []) or []:
        side = {t.get("side"): code.get(str(t.get("id")), "") for t in g.get("teams", []) or []}
        out.append({"number": g.get("number", 0), "id": str(g.get("id")), "state": g.get("state", ""),
                    "blue": side.get("blue", ""), "red": side.get("red", "")})
    return out


def snapshot(window: dict) -> dict | None:
    """Latest in-game frame where both teams have gold (empty-frame guard,
    same as the app), plus elapsed minutes from frame timestamps."""
    frames = [f for f in window.get("frames", []) or [] if f.get("gameState") == "in_game"]
    if not frames:
        return None
    good = None
    for f in reversed(frames):
        if (f.get("blueTeam") or {}).get("totalGold", 0) > 0 and (f.get("redTeam") or {}).get("totalGold", 0) > 0:
            good = f
            break
    if good is None:
        return None
    ts = [live_odds._parse_ts(f.get("rfc460Timestamp")) for f in frames]
    ts = [t for t in ts if t is not None]
    # the window is only ~10 s wide, so elapsed time needs the game start: we
    # keep the first in_game timestamp ever seen per game (see Watcher)
    b, r = good["blueTeam"], good["redTeam"]
    return {
        "ts": ts[-1] if ts else time.time(),
        "first_ts": ts[0] if ts else None,
        "gold_k": (b.get("totalGold", 0) - r.get("totalGold", 0)) / 1000,
        "kills": b.get("totalKills", 0) - r.get("totalKills", 0),
        "blue": {k: b.get(k) for k in ("totalGold", "totalKills", "towers", "barons", "dragons")},
        "red": {k: r.get(k) for k in ("totalGold", "totalKills", "towers", "barons", "dragons")},
    }


GOLD_START_TEAM = 2500.0   # 5 x 500 starting gold
GOLD_PER_MIN_TEAM = 1650.0  # GUESS: rough pro-game team gold per minute, both sides averaged


def gold_minutes(snap: dict) -> float:
    """Rough game clock from average team gold. Only used when the tool joins
    a game already in progress (the feed window carries no game clock)."""
    avg = (snap["blue"]["totalGold"] + snap["red"]["totalGold"]) / 2
    return max(0.0, (avg - GOLD_START_TEAM) / GOLD_PER_MIN_TEAM)


def picks(window: dict) -> tuple[list[str], list[str]]:
    meta = window.get("gameMetadata") or {}
    def side(s):
        parts = (meta.get(f"{s}TeamMetadata") or {}).get("participantMetadata") or []
        return [str(p.get("championId", "")) for p in parts if p.get("championId")]
    return side("blue"), side("red")


class Watcher:
    def __init__(self, args, model: Model, feed: Feed, live: dict):
        self.args, self.model, self.feed = args, model, feed
        self.match_id = live["matchId"]
        t0, t1 = live["teams"][0], live["teams"][1]
        self.code_a, self.code_b = t0.get("code", ""), t1.get("code", "")
        self.team_a = model.resolve_team(t0.get("code", ""), t0.get("name", ""))
        self.team_b = model.resolve_team(t1.get("code", ""), t1.get("name", ""))
        if not self.team_a or not self.team_b:
            raise SystemExit(f"Team not in model: {t0.get('name')} / {t1.get('name')} "
                             "(add an alias to team_aliases, or the team has no Elo)")
        self.best_of = int(live["bestOf"])
        wins = lambda t: ((t.get("result") or {}).get("gameWins")) or 0
        self.series = Series.start(model, self.team_a, self.team_b, self.best_of, wins(t0), wins(t1))
        self.score = (wins(t0), wins(t1))
        self.game_start: dict[str, float] = {}
        self.clock_note: dict[str, str] = {}
        self.last_p_a: float | None = None
        self.last_game: dict | None = None
        self.quotes: list[Quote] = []
        self.odds_at = 0.0
        self.src_status: dict[str, str] = {}
        okey = os.environ.get("ODDSPAPI_KEY", "").strip()
        self.oddspapi = None
        if okey and not args.no_oddspapi:
            budget = Budget(ROOT / "data" / "live_edge" / "oddspapi_budget.json", args.oddspapi_cap)
            self.oddspapi = OddsPapiSource(okey, budget, args.oddspapi_every)
        else:
            self.src_status["oddspapi"] = "off (set ODDSPAPI_KEY to get Ontario book prices)"
        stamp = datetime.now().strftime("%Y-%m-%d")
        self.log = ROOT / "data" / "live_edge" / f"{stamp}_{self.code_a}_{self.code_b}.jsonl"
        self.log.parent.mkdir(parents=True, exist_ok=True)

    # ---- odds ------------------------------------------------------------
    def refresh_odds(self, key: MatchKey):
        now = time.time()
        if now - self.odds_at >= self.args.odds_every:
            self.odds_at = now
            fresh: list[Quote] = []
            for name, fn in (("kalshi", live_odds.fetch_kalshi), ("polymarket", live_odds.fetch_polymarket)):
                try:
                    q = fn(self.model, key)
                    for x in q:
                        if x.age_s is None:
                            x.age_s = 0.0
                    fresh += q
                    self.src_status[name] = f"{len(q)} prices" if q else "no market for this match"
                except Exception as e:  # network / schema: keep going, say so
                    self.src_status[name] = f"error: {type(e).__name__}: {e}"[:120]
            self.quotes = [q for q in self.quotes if q.source.startswith("oddspapi")] + fresh
        if self.oddspapi:
            try:
                op = self.oddspapi.poll(self.model, key)
                self.src_status["oddspapi"] = self.oddspapi.status
            except Exception as e:
                op = []
                self.src_status["oddspapi"] = f"error: {type(e).__name__}: {e}"[:120]
            self.quotes = [q for q in self.quotes if not q.source.startswith("oddspapi")] + op

    # ---- one poll --------------------------------------------------------
    def poll(self) -> dict:
        ev = self.feed.event(self.match_id)
        match = ev.get("match") or {}
        games = game_sides(match)
        # score from event teams (gameWins); attribute newly finished maps
        score = self.score
        try:
            for e in self.feed.live_matches():
                if e["matchId"] == self.match_id:
                    w = [((t.get("result") or {}).get("gameWins")) or 0 for t in e["teams"]]
                    score = (w[0], w[1])
        except Exception:
            pass
        if score != self.score and self.last_game:
            winner_a = score[0] > self.score[0]
            closing = self.last_p_a if self.last_p_a is not None else 0.5
            self.series = self.series.record(self.last_game["number"], winner_a,
                                             self.last_game["blue"] == self.code_a, closing)
            self.series.a, self.series.b = score  # trust the feed's score
        self.score = score
        cur = next((g for g in games if g["state"] == "inProgress"), None)
        nxt = next((g for g in games if g["state"] == "unstarted"), None)
        g = cur or nxt
        state = {"t": datetime.now(timezone.utc).isoformat(), "score": score, "game": None}
        p_map_a = None
        if g:
            self.series.next_blue_a = (g["blue"] == self.code_a) if g["blue"] else None
            blue_team = self.team_a if g["blue"] == self.code_a else self.team_b
            red_team = self.team_b if blue_team == self.team_a else self.team_a
            pre_blue = self.model.pregame_blue(blue_team, red_team)
            state["game"] = {"number": g["number"], "state": g["state"], "blue": g["blue"], "red": g["red"],
                             "pre_p_blue": pre_blue}
            if cur:
                self.last_game = cur
                w = self.feed.window(cur["id"])
                bp, rp = picks(w)
                state["game"]["picks"] = {"blue": bp, "red": rp}
                snap = snapshot(w)
                if snap:
                    if cur["id"] not in self.game_start:
                        # first sight of this game: start = first in_game frame
                        # of the no-startingTime window; fallback estimate from gold
                        first = snap["first_ts"] or snap["ts"]
                        est = gold_minutes(snap)
                        start = None if self.args.minutes_offset is not None else self.feed.game_start(cur["id"])
                        if self.args.minutes_offset is not None:
                            first -= self.args.minutes_offset * 60
                        elif start is not None and start <= first:
                            first = start
                        elif est >= 3:
                            first -= est * 60
                            self.clock_note[cur["id"]] = f"joined mid-game, clock estimated from gold (~{est:.0f} min)"
                        self.game_start[cur["id"]] = first
                    minutes = max(0.0, (snap["ts"] - self.game_start[cur["id"]]) / 60)
                    if cur["id"] in self.clock_note:
                        state["game"]["clock_note"] = self.clock_note[cur["id"]]
                    p_blue = self.model.live_blue(pre_blue, snap["gold_k"], snap["kills"], minutes)
                    p_map_a = p_blue if blue_team == self.team_a else 1 - p_blue
                    state["game"].update(minutes=round(minutes, 1), gold_k=snap["gold_k"],
                                         kills=snap["kills"], live_p_blue=p_blue,
                                         bucket=self.model.bucket_for(minutes),
                                         blue_stats=snap["blue"], red_stats=snap["red"])
                    self.last_p_a = p_map_a
                else:
                    state["game"]["feed"] = "no usable frame (draft / pause / feed gap)"
                    p_map_a = pre_blue if blue_team == self.team_a else 1 - pre_blue
        series_p_a = self.series.series_p(p_map_a)
        next_map_a = p_map_a if p_map_a is not None else self.series.next_map_p()
        state.update(series_p_a=series_p_a, map_p_a=next_map_a)
        key = MatchKey(self.team_a, self.team_b, g["number"] if g else None)
        self.refresh_odds(key)
        state["verdicts"] = self.verdicts(series_p_a, next_map_a, key)
        with self.log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(state, default=str) + "\n")
        return state

    def verdicts(self, series_p_a: float, map_p_a: float, key: MatchKey) -> list:
        def p_for(q: Quote) -> float:
            p = series_p_a if q.market == "series" else map_p_a
            return p if q.team == self.team_a else 1 - p

        def sharp(q: Quote) -> float | None:
            for src in ("oddspapi:pinnacle", "kalshi", "polymarket"):
                for r in self.quotes:
                    if (r.source == src and r.market == q.market and r.team == q.team
                            and r.fair_p is not None and (r.age_s or 0) <= self.args.max_age):
                        return r.fair_p
            return None

        out = []
        for q in self.quotes:
            if q.market not in ("series", f"map{key.game_number}"):
                continue
            ref = None if q.source == "oddspapi:pinnacle" or not q.bettable else sharp(q)
            v = evaluate(q, p_for(q), best_of=self.best_of if q.market == "series" else 3,
                         model=self.model, bankroll=self.args.bankroll, sharp_fair_p=ref,
                         max_age_s=self.args.max_age)
            out.append(v)
        out.sort(key=lambda v: (-v.stake, -v.roi_edge))
        return out

    # ---- display ---------------------------------------------------------
    def render(self, s: dict) -> str:
        A, B = self.team_a, self.team_b
        L = []
        L.append(f"{A} vs {B}  Bo{self.best_of}  score {s['score'][0]}-{s['score'][1]}  "
                 f"model v{self.model.version}  {datetime.now().strftime('%H:%M:%S')}")
        g = s.get("game")
        if g:
            line = f"Game {g['number']} ({g['state']})  blue {g['blue']} / red {g['red']}"
            if "minutes" in g:
                line += (f"  {g['minutes']:.1f} min  gold {g['gold_k']:+.1f}k  kills {g['kills']:+d} (blue-red)"
                         f"  bucket {g['bucket'] or 'pre-10'}")
            if g.get("feed"):
                line += f"  [{g['feed']}]"
            if g.get("clock_note"):
                line += f"  [{g['clock_note']}; --minutes-offset overrides]"
            L.append(line)
        sp, mp = s["series_p_a"], s["map_p_a"]
        L.append("")
        L.append(f"{'':22}{'model %':>9}{'fair':>8}{'min price 5% edge':>19}")
        for label, p in (("Series", sp), (f"Map {g['number'] if g else '?'}", mp)):
            for team, pt in ((A, p), (B, 1 - p)):
                L.append(f"{(label + ' ' + team)[:22]:22}{pt:>8.1%} {fmt_american(prob_to_american(pt)):>7}"
                         f"{fmt_american(min_american_for_edge(pt)):>19}")
        L.append("")
        vs = s["verdicts"]
        if vs:
            L.append(f"{'source':20}{'mkt':7}{'side':18}{'price':>7}{'model':>7}{'edge':>7}{'age':>6}  verdict")
            for v in vs:
                q = v.quote
                age = "" if q.age_s is None else f"{q.age_s:.0f}s"
                stake = f"  ${v.stake:.2f} ({v.frac:g}K)" if v.stake > 0 else ""
                L.append(f"{q.source[:20]:20}{q.market:7}{q.team[:18]:18}{fmt_american(q.american):>7}"
                         f"{v.p:>7.1%}{v.roi_edge:>+7.1%}{age:>6}  {v.label}{stake}"
                         + (f"  ({v.note})" if v.note else ""))
        else:
            L.append("No live prices matched this match yet.")
        L.append("")
        for k, v in sorted(self.src_status.items()):
            L.append(f"  {k}: {v}")
        L.append(f"  bankroll ${self.args.bankroll:.0f}. You place bets yourself: APPROVE/SKIP each one. Ctrl+C to stop.")
        return "\n".join(L)


def choose(feed: Feed, want: str | None) -> dict | None:
    ms = feed.live_matches()
    if not want:
        return ms[0] if len(ms) == 1 else None
    w = want.casefold()
    for m in ms:
        if any(w in (t.get("code", "") + " " + t.get("name", "")).casefold() for t in m["teams"]):
            return m
    return None


def probe(model: Model):
    """One call per source, printing counts and a sample so field names can be checked."""
    key = MatchKey("", "", None)
    try:
        j = http_json(f"{live_odds.KALSHI_BASE}/markets?series_ticker=KXLOLGAME&status=open&limit=5")
        ms = j.get("markets", [])
        print(f"kalshi KXLOLGAME open markets: {len(ms)}")
        if ms:
            print("  sample:", {k: ms[0].get(k) for k in ("ticker", "event_ticker", "yes_sub_title",
                                                         "yes_bid_dollars", "yes_ask_dollars", "last_price_dollars",
                                                         "status", "updated_time")})
    except Exception as e:
        print("kalshi error:", e)
    try:
        evs = http_json(f"{live_odds.POLY_BASE}/events?tag_slug=league-of-legends&active=true&closed=false&limit=20")
        lol = [e for e in evs if str(e.get("slug", "")).startswith("lol-")]
        print(f"polymarket events: {len(evs)}, lol-*: {len(lol)}")
        if lol:
            m = (lol[0].get("markets") or [{}])[0]
            print("  sample:", lol[0].get("slug"), {k: m.get(k) for k in ("question", "groupItemTitle", "outcomes",
                                                                       "outcomePrices", "bestBid", "bestAsk",
                                                                       "sportsMarketType")})
    except Exception as e:
        print("polymarket error:", e)
    try:
        ms = Feed().live_matches()
        print(f"lolesports live matches: {len(ms)}")
    except Exception as e:
        print("lolesports error:", e)
    print("oddspapi: not probed (costs quota). Set ODDSPAPI_KEY and watch a match to use it.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match", help="team code or name in the live match to watch (e.g. T1)")
    ap.add_argument("--list", action="store_true", help="list live matches and exit")
    ap.add_argument("--probe", action="store_true", help="check each odds source once and exit")
    ap.add_argument("--once", action="store_true", help="one poll, then exit")
    ap.add_argument("--artifacts", default=str(ROOT / "model" / "phone_artifacts.json"))
    ap.add_argument("--bankroll", type=float, default=100.0)
    ap.add_argument("--interval", type=float, default=12.0, help="feed poll seconds (app uses 12)")
    ap.add_argument("--odds-every", type=float, default=15.0, help="Kalshi/Polymarket poll seconds")
    ap.add_argument("--oddspapi-every", type=float, default=600.0, help="min seconds between OddsPapi odds calls")
    ap.add_argument("--oddspapi-cap", type=int, default=200, help="hard monthly OddsPapi request cap")
    ap.add_argument("--no-oddspapi", action="store_true")
    ap.add_argument("--max-age", type=float, default=60.0, help="older prices are STALE: shown, never staked")
    ap.add_argument("--minutes-offset", type=float, default=None,
                    help="game minutes already played when you start watching mid-game")
    ap.add_argument("--no-clear", action="store_true")
    args = ap.parse_args(argv)

    model = Model.load(args.artifacts)
    if args.probe:
        return probe(model)
    feed = Feed()
    if args.list:
        ms = feed.live_matches()
        if not ms:
            print("No live LoL matches right now.")
        for m in ms:
            t = m["teams"]
            print(f"{m['league']}: {t[0].get('code')} vs {t[1].get('code')}  Bo{m['bestOf']}  (--match {t[0].get('code')})")
        return
    live = choose(feed, args.match)
    if not live:
        raise SystemExit("No matching live match. Run with --list to see what is live.")
    w = Watcher(args, model, feed, live)
    while True:
        try:
            s = w.poll()
            out = w.render(s)
        except (urllib.error.URLError, TimeoutError) as e:
            out = f"feed error, retrying: {e}"
        if not args.no_clear and not args.once:
            sys.stdout.write("\033[2J\033[H")
        print(out, flush=True)
        if args.once:
            return
        if w.series.a >= w.series.need or w.series.b >= w.series.need:
            print("Series over.")
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
