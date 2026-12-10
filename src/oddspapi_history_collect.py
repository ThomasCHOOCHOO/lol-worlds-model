"""Collect historical LoL match-winner odds (Pinnacle + Thomas's books) from
OddsPapi, for the model repo's Pinnacle edge backtest.

Runs in GitHub Actions (.github/workflows/oddspapi-history.yml), where the
ODDSPAPI_KEY secret lives. Stdlib only. Resumable: re-running skips fixtures
already in the output file.

Quota (per OddsPapi docs, checked 2026-12-09):
  /v4/fixtures         1 request each, >= 2 s apart, sportId + from/to < 10 days
  /v4/historical-odds  FREE (never counts), >= 5 s apart, max 3 bookmakers,
                       finished fixtures only on the free plan, Jan 2026 onwards
So the whole year costs ~38 fixtures requests of the monthly quota.

Output (gzip JSON lines, in --out):
  fixtures.jsonl.gz    one fixtures-list entry per line
  hist_<books>.jsonl.gz  {"fixtureId", "books": {slug: {outcomeId: [[createdAt, price, active], ...]}}}
                       market 181 (match winner) only, to stay small.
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
from datetime import datetime, timedelta, timezone

API = "https://api.oddspapi.io/v4"
KEY = os.environ.get("ODDSPAPI_KEY", "")
UA = {"User-Agent": "lol-model-research/1.0", "Accept": "application/json"}


def log(*a):
    print(datetime.now(timezone.utc).strftime("%H:%M:%S"), *a, flush=True)


_last = {}


def get(path, params, gap, tries=6):
    q = dict(params, apiKey=KEY)
    url = f"{API}/{path}?{urllib.parse.urlencode(q)}"
    for i in range(tries):
        wait = _last.get(path, 0) + gap - time.time()
        if wait > 0:
            time.sleep(wait)
        _last[path] = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read()[:300].decode("utf-8", "replace")
            if e.code == 429:
                log(f"429 on {path}, backing off: {body}")
                time.sleep(gap * (i + 2))
                continue
            if e.code in (500, 502, 503, 504):
                time.sleep(10 * (i + 1))
                continue
            log(f"HTTP {e.code} on {path} {params}: {body}")
            return {"_error": e.code, "_body": body}
        except Exception as e:  # network blip
            log(f"error on {path}: {e!r}")
            time.sleep(10 * (i + 1))
    return {"_error": "gave_up"}


def read_lines(p):
    if not os.path.exists(p):
        return []
    out = []
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except Exception:
                pass  # a line cut off by a killed job
    return out


def append(p, rows):
    with gzip.open(p, "at", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def collect_fixtures(out, since, until):
    p = os.path.join(out, "fixtures.jsonl.gz")
    have = read_lines(p)
    if have:
        log(f"fixtures: {len(have)} already saved, skipping list calls")
        return have
    rows, seen = [], set()
    d = since
    while d < until:
        e = min(d + timedelta(days=9), until)
        js = get("fixtures", {"sportId": 18, "from": d.strftime("%Y-%m-%dT00:00:00Z"),
                              "to": e.strftime("%Y-%m-%dT00:00:00Z"), "statusId": 2}, gap=2.2)
        lst = js if isinstance(js, list) else (js.get("data") or js.get("fixtures") or []) if isinstance(js, dict) else []
        if isinstance(js, dict) and "_error" in js:
            log(f"fixtures {d:%Y-%m-%d}: error {js}")
        new = [f for f in lst if f.get("fixtureId") not in seen]
        seen.update(f.get("fixtureId") for f in new)
        rows += new
        log(f"fixtures {d:%Y-%m-%d}..{e:%Y-%m-%d}: {len(lst)} ({sum(1 for f in lst if f.get('hasOdds'))} with odds)")
        d = e
    append(p, rows)
    return rows


def slim(js):
    """Keep market 181 only: {slug: {outcomeId: [[createdAt, price, active], ...]}}."""
    books = {}
    for slug, b in ((js or {}).get("bookmakers") or {}).items():
        m = ((b or {}).get("markets") or {}).get("181")
        if not m:
            continue
        outs = {}
        for oid, o in (m.get("outcomes") or {}).items():
            pts = []
            for _pid, rows in (o.get("players") or {}).items():
                for r in rows or []:
                    pts.append([r.get("createdAt"), r.get("price"), r.get("active")])
            pts.sort(key=lambda x: x[0] or "")
            outs[oid] = pts
        books[slug] = outs
    return books


def collect_hist(out, fixtures, books, deadline):
    tag = books.replace(",", "_")
    p = os.path.join(out, f"hist_{tag}.jsonl.gz")
    done = {r.get("fixtureId") for r in read_lines(p)}
    todo = [f for f in fixtures if f.get("fixtureId") not in done]
    log(f"hist {books}: {len(done)} done, {len(todo)} to go")
    buf, n_pin = [], 0
    for i, f in enumerate(todo):
        if time.time() > deadline:
            log("time budget reached, stopping (next job resumes)")
            break
        js = get("historical-odds", {"fixtureId": f["fixtureId"], "bookmakers": books}, gap=5.3)
        if isinstance(js, dict) and js.get("_error") == 402:
            log("quota exhausted (historical-odds refuses once quota is spent); stopping")
            break
        rec = {"fixtureId": f["fixtureId"], "books": slim(js) if "_error" not in js else {},
               "error": js.get("_error") if isinstance(js, dict) else None}
        n_pin += bool(rec["books"])
        buf.append(rec)
        if len(buf) >= 25:
            append(p, buf)
            buf = []
            log(f"  {i + 1}/{len(todo)} ({n_pin} with any book price)")
    if buf:
        append(p, buf)
    return len(read_lines(p)) >= len(fixtures)


def show_quota(label):
    """Log request counters only: the account payload also holds personal fields
    and this repo's Actions logs are public."""
    acct = get("account", {}, gap=2.2)
    found = {}

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, (dict, list)):
                    walk(v)
                elif "request" in k.lower() and isinstance(v, (int, float)):
                    found[k] = v
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(acct)
    log(label, found)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="oddspapi_history")
    ap.add_argument("--since", default="2026-01-01")
    ap.add_argument("--until", default=None)
    ap.add_argument("--passes", default="pinnacle,bet365,betrivers;betway")
    ap.add_argument("--minutes", type=float, default=330)
    a = ap.parse_args()
    if not KEY:
        log("ODDSPAPI_KEY not set")
        return 1
    os.makedirs(a.out, exist_ok=True)
    deadline = time.time() + a.minutes * 60
    show_quota("account before")
    since = datetime.fromisoformat(a.since).replace(tzinfo=timezone.utc)
    until = (datetime.fromisoformat(a.until).replace(tzinfo=timezone.utc) if a.until
             else datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0))
    fx = collect_fixtures(a.out, since, until)
    # hasOdds is False on every finished fixture (it tracks current prices), so
    # it can't filter. Most recent first: newest seasons matter most if cut short.
    fx.sort(key=lambda f: f.get("startTime") or "", reverse=True)
    log(f"{len(fx)} finished fixtures")
    for books in a.passes.split(";"):
        if not collect_hist(a.out, fx, books, deadline):
            break
    show_quota("account after")
    return 0


if __name__ == "__main__":
    sys.exit(main())
