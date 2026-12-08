"""Collect historical LoL match prices from free public markets, for the
market-price feature test (reports/market_feature_test.md).

    py -3.13 src\\market_odds_collect.py              # Polymarket + Kalshi, 2025-01-01 on
    py -3.13 src\\market_odds_collect.py --since 2026-01-01 --no-kalshi
    py -3.13 src\\market_odds_collect.py --probe      # 1 page each, prints shapes, no history

Sources (both free, no key, public market data; neither is bettable from
Ontario, they are used only as the "market price" reference):
  polymarket  gamma /events (tag league-of-legends, closed) -> match moneyline
              and "Game N Winner" markets; clob /prices-history per token.
  kalshi      KXLOLGAME (match) markets, settled; candlesticks per market.
              Older settled markets live under /historical, tried as fallback.

Pinnacle history is NOT pulled here: OddsPapi's free plan is 250 calls a
month, far short of ~2,500 series. See the report.

Writes raw JSON lines (gzip) to data/market/ so parsing can be redone
without re-downloading. Re-running resumes: tokens/markets already fetched
are skipped. Stdlib only. Polite pacing (~6 req/s max).
"""
import argparse
import gzip
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "data", "market")
GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) lol-model-research/1.0",
      "Accept": "application/json", "Accept-Encoding": "gzip"}  # gamma /events needs gzip for limit>50
PAUSE = 0.17

log_f = None


def log(msg):
    line = f"{datetime.now(timezone.utc).strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if log_f:
        log_f.write(line + "\n")
        log_f.flush()


def get(url, tries=5):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
                if r.headers.get("Content-Encoding") == "gzip" or raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                body = raw.decode("utf-8")
            time.sleep(PAUSE)
            return json.loads(body)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and i < tries - 1:
                time.sleep(2 ** i * 2)
                continue
            return {"__error__": e.code, "__url__": url,
                    "__body__": e.read()[:300].decode("utf-8", "replace")}
        except Exception as e:  # network blip
            if i < tries - 1:
                time.sleep(2 ** i * 2)
                continue
            return {"__error__": str(e), "__url__": url}


def jl(x):
    if isinstance(x, list):
        return x
    try:
        return json.loads(x)
    except Exception:
        return []


def ts(s):
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def done_keys(path, key):
    seen = set()
    if os.path.exists(path):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                try:
                    seen.add(json.loads(line)[key])
                except Exception:
                    pass
    return seen


# --------------------------------------------------------------------------
# Polymarket
# --------------------------------------------------------------------------

def poly_events(since, probe):
    # /events caps offset at ~2100; /events/keyset pages with after_cursor
    events, cursor = [], ""
    while True:
        params = {"tag_slug": "league-of-legends", "closed": "true", "limit": 100,
                  "order": "startDate", "ascending": "false"}
        if cursor:
            params["after_cursor"] = cursor
        j = get(f"{GAMMA}/events/keyset?{urllib.parse.urlencode(params)}")
        page = j.get("events") if isinstance(j, dict) else None
        if page is None:
            log(f"polymarket events page error after {len(events)}: {j}")
            break
        if not page:
            break
        events += page
        dates = [ts(e.get("startDate")) or 9e9 for e in page]
        log(f"polymarket events: {len(events)} (oldest on page {datetime.fromtimestamp(min(min(dates), 4e9), timezone.utc):%Y-%m-%d})")
        cursor = j.get("next_cursor") or ""
        # stop once a whole page predates since (order is only roughly by startDate)
        if probe or not cursor or max(dates) < since or len(events) > 50000:
            break
    uniq = {e.get("id"): e for e in events}
    return [e for e in uniq.values() if (ts(e.get("startDate")) or 9e9) >= since or probe]


def is_match_market(m):
    outs = jl(m.get("outcomes"))
    if len(outs) != 2 or {o.lower() for o in outs} <= {"yes", "no", "over", "under"}:
        return False
    q = (m.get("question") or m.get("groupItemTitle") or "").lower()
    bad = ("handicap", "total", "kill", "over", "under", "dragon", "baron", "tower",
           "first blood", "odd", "even", "spread")
    return not any(b in q for b in bad)


def poly_history(token, start, end):
    """Minute-level-ish history of outcome-0 price. Tries a bounded window
    first (closed markets often return nothing for interval=max)."""
    tries = []
    if start and end:
        tries.append({"market": token, "startTs": int(start), "endTs": int(end), "fidelity": 10})
    tries.append({"market": token, "interval": "max", "fidelity": 10})
    tries.append({"market": token, "interval": "max", "fidelity": 60})
    last = None
    for p in tries:
        j = get(f"{CLOB}/prices-history?{urllib.parse.urlencode(p)}")
        last = j
        h = j.get("history") if isinstance(j, dict) else None
        if h:
            return h, p
    return [], {"error": last}


def run_polymarket(since, probe):
    ev_path = os.path.join(OUT, "poly_events.jsonl.gz")
    hist_path = os.path.join(OUT, "poly_history.jsonl.gz")
    events = poly_events(since, probe)
    with gzip.open(ev_path, "wt", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")
    log(f"polymarket: {len(events)} events saved")
    if probe:
        e = events[0] if events else {}
        log("event keys: " + ", ".join(sorted(e.keys())))
        for m in (e.get("markets") or [])[:8]:
            log(f"  market: q={m.get('question')!r} outs={m.get('outcomes')} "
                f"gameStart={m.get('gameStartTime')} tokens={str(m.get('clobTokenIds'))[:60]}")
        ms = [m for m in (e.get("markets") or []) if is_match_market(m)]
        if ms:
            m = ms[0]
            tok = jl(m.get("clobTokenIds"))[0]
            st = ts(m.get("createdAt")) or ts(e.get("createdAt"))
            en = (ts(m.get("gameStartTime")) or ts(e.get("startDate")) or time.time()) + 6 * 3600
            h, p = poly_history(tok, st, en)
            log(f"  history for {m.get('question')!r}: {len(h)} points via {p}; first {h[:2]} last {h[-2:]}")
        return
    seen = done_keys(hist_path, "token")
    todo = []
    for e in events:
        for m in e.get("markets") or []:
            if not is_match_market(m):
                continue
            toks = jl(m.get("clobTokenIds"))
            if not toks or toks[0] in seen:
                continue
            todo.append((e, m, toks[0]))
    log(f"polymarket: {len(todo)} markets need history ({len(seen)} already saved)")
    with gzip.open(hist_path, "at", encoding="utf-8") as f:
        for i, (e, m, tok) in enumerate(todo):
            st = ts(m.get("createdAt")) or ts(e.get("createdAt"))
            start_game = ts(m.get("gameStartTime")) or ts(e.get("startDate")) or ts(m.get("endDate"))
            en = (start_game or time.time()) + 8 * 3600
            if st and en and en - st > 40 * 86400:
                st = en - 40 * 86400
            h, p = poly_history(tok, st, en)
            f.write(json.dumps({"token": tok, "event_id": e.get("id"), "slug": e.get("slug"),
                                "question": m.get("question"), "outcomes": jl(m.get("outcomes")),
                                "outcome_prices": jl(m.get("outcomePrices")),
                                "game_start": m.get("gameStartTime") or e.get("startDate"),
                                "created": m.get("createdAt"), "volume": m.get("volume"),
                                "params": p, "history": h}) + "\n")
            if i % 100 == 0:
                f.flush()
                log(f"polymarket history {i}/{len(todo)}")


# --------------------------------------------------------------------------
# Kalshi
# --------------------------------------------------------------------------

def kalshi_markets(since, probe):
    rows = []
    for base in (f"{KALSHI}/markets", f"{KALSHI}/historical/markets"):
        cursor = ""
        while True:
            q = {"series_ticker": "KXLOLGAME", "limit": 1000}
            if base.endswith("/markets") and "historical" not in base:
                q["status"] = "settled"
            if cursor:
                q["cursor"] = cursor
            j = get(f"{base}?{urllib.parse.urlencode(q)}")
            if not isinstance(j, dict) or "__error__" in j:
                log(f"kalshi {base}: {j}")
                break
            ms = j.get("markets") or []
            for m in ms:
                m["__source__"] = "historical" if "historical" in base else "live"
            rows += ms
            cursor = j.get("cursor") or ""
            log(f"kalshi {base.rsplit('/', 2)[-2]}: {len(rows)} markets")
            if probe or not cursor or not ms:
                break
    uniq = {}
    for m in rows:
        uniq.setdefault(m.get("ticker"), m)
    return list(uniq.values())


def run_kalshi(since, probe):
    mk_path = os.path.join(OUT, "kalshi_markets.jsonl.gz")
    c_path = os.path.join(OUT, "kalshi_candles.jsonl.gz")
    ms = kalshi_markets(since, probe)
    with gzip.open(mk_path, "wt", encoding="utf-8") as f:
        for m in ms:
            f.write(json.dumps(m) + "\n")
    log(f"kalshi: {len(ms)} markets saved")
    if probe and ms:
        m = ms[0]
        log("kalshi market keys: " + ", ".join(sorted(m.keys())))
    seen = done_keys(c_path, "ticker")
    # one market per event is enough (the other side is its complement)
    by_event = {}
    for m in ms:
        t_close = ts(m.get("close_time")) or ts(m.get("expiration_time")) or 0
        if t_close and t_close < since:
            continue
        by_event.setdefault(m.get("event_ticker"), m)
    todo = [m for m in by_event.values() if m.get("ticker") not in seen]
    if probe:
        todo = todo[:1]
    log(f"kalshi: {len(todo)} events need candles")
    with gzip.open(c_path, "at", encoding="utf-8") as f:
        for i, m in enumerate(todo):
            tk = m["ticker"]
            st = ts(m.get("open_time")) or (time.time() - 30 * 86400)
            en = ts(m.get("close_time")) or time.time()
            en = min(en, st + 40 * 86400)
            q = urllib.parse.urlencode({"start_ts": int(st), "end_ts": int(en), "period_interval": 60})
            j = get(f"{KALSHI}/series/KXLOLGAME/markets/{tk}/candlesticks?{q}")
            if not isinstance(j, dict) or "__error__" in j or not j.get("candlesticks"):
                j2 = get(f"{KALSHI}/historical/markets/{tk}/candlesticks?{q}")
                if isinstance(j2, dict) and j2.get("candlesticks"):
                    j = j2
            f.write(json.dumps({"ticker": tk, "event_ticker": m.get("event_ticker"),
                                "candles": (j or {}).get("candlesticks") if isinstance(j, dict) else None,
                                "error": j.get("__error__") if isinstance(j, dict) else str(j)}) + "\n")
            if probe:
                c = (j or {}).get("candlesticks") or []
                log(f"  candles for {tk}: {len(c)}; first {json.dumps(c[:1])[:300]}")
            if i % 100 == 0:
                f.flush()
                log(f"kalshi candles {i}/{len(todo)}")


def main():
    global log_f
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2025-01-01")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--no-kalshi", action="store_true")
    ap.add_argument("--no-polymarket", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    log_f = open(os.path.join(OUT, "collect_log.txt"), "a", encoding="utf-8")
    since = datetime.fromisoformat(a.since).replace(tzinfo=timezone.utc).timestamp()
    log(f"start since={a.since} probe={a.probe}")
    if not a.no_polymarket:
        try:
            run_polymarket(since, a.probe)
        except Exception as e:
            log(f"polymarket FAILED: {e!r}")
    if not a.no_kalshi:
        try:
            run_kalshi(since, a.probe)
        except Exception as e:
            log(f"kalshi FAILED: {e!r}")
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
