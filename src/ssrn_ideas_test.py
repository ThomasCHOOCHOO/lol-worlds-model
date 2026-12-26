"""Two offline tests from the SSRN reading (Dec 26, 2026). Nothing in model/ or
the app is touched; writes reports/ssrn_ideas_test.{md,json} only.

Put this file in lol-worlds-model/src/ and run from the repo root, after
build_features.py and region_offsets.py (the same data the Pinnacle edge test
and the blend test use):

    py -3.13 src\\ssrn_ideas_test.py --odds research\\oddspapi

TEST 1  Margin removal (Seslija, SSRN 7804442: convergence estimates move by up
        to 0.35 with the devig method). The app de-vigs Pinnacle proportionally
        (clv.ts fairProb, marketBlend.ts marketRef). Here four methods are scored
        on the same series by log loss at open / T-24h / T-6h / close:
          proportional  p_i = q_i / sum(q)
          additive      p_i = q_i - (sum(q) - 1) / 2         (equal margin)
          power         p_i = q_i ^ k, sum(p) = 1
          shin          Shin (1993) z solved for two outcomes
        Then the app's guarded alert rule (funded book, quote age <= 6 h, edge
        5-20% vs Pinnacle fair, Bo3/Bo5) is rerun under each method: bets, ROI
        and CLV (CLV graded with the SAME method's fair close, and also with
        proportional so the methods share a yardstick).

TEST 2  Information vs pricedness (Rudd, SSRN 7113721). For each snapshot s in
        open / T-24h / T-6h:
          lean   x = logit(model series p) - logit(Pinnacle fair p at s)
          drift  d = logit(Pinnacle fair close) - logit(Pinnacle fair p at s)
        (a) slope of d on x (OLS with intercept), 95% CI by series bootstrap.
            > 0 means the model knows something Pinnacle prices in later.
        (b) error to close: squared error of Pinnacle-at-s vs the close, minus
            that of Pinnacle-at-s nudged by the cross-fit (by quarter) slope,
            in probability units. Gain > 0 with CI clear of 0 = information.
        (c) the old instruments on the same rows for comparison: bets at
            Pinnacle's own price at s when model edge >= 5% (ROI vs outcome =
            profit gate; CLV vs Pinnacle close), and outcome log-loss gain.
        Signal-to-noise = mean / bootstrap SE, per instrument.
        Models: wf_nodraft (honest walk-forward, cutoff 2026-01-01) and
        ship_nodraft (shipped coefs, H1 2026 partly in-sample).
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import market_feature_test as M  # noqa: E402
import pinnacle_edge_test as P  # noqa: E402

BASE = M.BASE
OUT_MD = os.path.join(BASE, "reports", "ssrn_ideas_test.md")
OUT_JSON = os.path.join(BASE, "reports", "ssrn_ideas_test.json")
SNAPS = ["open", "t24", "t6", "close"]
METHODS = ["proportional", "additive", "power", "shin"]
N_BOOT = 4000
LINES = []


def say(s=""):
    print(s)
    LINES.append(s)


# ----------------------------------------------------------------- devig
def devig(pair, method):
    """Fair probability of outcome 1 from a two-way decimal pair."""
    if not pair:
        return np.nan
    a, b = pair
    if not (a and b and a > 1 and b > 1):
        return np.nan
    q1, q2 = 1 / a, 1 / b
    s = q1 + q2
    if method == "proportional":
        return q1 / s
    if method == "additive":
        return min(max(q1 - (s - 1) / 2, 1e-4), 1 - 1e-4)
    if method == "power":
        if s <= 1:
            return q1 / s
        lo, hi = 1.0, 10.0
        for _ in range(80):
            k = (lo + hi) / 2
            if q1 ** k + q2 ** k > 1:
                lo = k
            else:
                hi = k
        k = (lo + hi) / 2
        p1, p2 = q1 ** k, q2 ** k
        return p1 / (p1 + p2)
    if method == "shin":
        if s <= 1:
            return q1 / s

        def ps(z):
            return [(np.sqrt(z * z + 4 * (1 - z) * q * q / s) - z) / (2 * (1 - z)) for q in (q1, q2)]
        lo, hi = 0.0, 0.5
        for _ in range(80):
            z = (lo + hi) / 2
            if sum(ps(z)) > 1:
                lo = z
            else:
                hi = z
        p1, p2 = ps((lo + hi) / 2)
        return p1 / (p1 + p2)
    raise ValueError(method)


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def llv(y, p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot_mean(v, groups, rng, n=N_BOOT):
    """Mean of v with a CI that resamples whole series (groups)."""
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    v, g = v[ok], np.asarray(groups)[ok]
    if len(v) == 0:
        return np.nan, [np.nan, np.nan], np.nan
    ug, inv = np.unique(g, return_inverse=True)
    sums = np.bincount(inv, weights=v)
    cnts = np.bincount(inv)
    bs = []
    for _ in range(n):
        idx = rng.integers(0, len(ug), len(ug))
        bs.append(sums[idx].sum() / cnts[idx].sum())
    bs = np.array(bs)
    return float(v.mean()), [float(x) for x in np.percentile(bs, [2.5, 97.5])], float(bs.std(ddof=1))


# ----------------------------------------------------------------- rows
def build_rows(df, odds_dir):
    """Same matching as pinnacle_edge_test.main(), returning raw price pairs."""
    art = json.load(open(M.ARTIFACT, encoding="utf-8"))
    preds = P.neutral_predictions(df)
    for k, v in preds.items():
        df[k] = v
    games, agg = M.build_series(df)
    g1 = games[games.game_no == 1].set_index("series_id")
    fx, books = P.load_odds(odds_dir)
    idx = M.build_name_index(set(df.blue) | set(df.red), art.get("team_aliases", {}))
    aggr = agg.reset_index()
    aggr["t"] = aggr.start.map(lambda d: d.timestamp())
    by_pair = {p: g for p, g in aggr.groupby("pair")}
    rows = []
    for fid, bk in books.items():
        f = fx.get(fid)
        if not f or "pinnacle" not in bk:
            continue
        n1 = P.NAME_FIXES.get(f["participant1Name"].strip().lower(), f["participant1Name"])
        n2 = P.NAME_FIXES.get(f["participant2Name"].strip().lower(), f["participant2Name"])
        t1, t2 = M.resolve(n1, idx), M.resolve(n2, idx)
        start = min(x for x in (M.ts(f.get("startTime")), M.ts(f.get("trueStartTime")), 9e12) if x)
        if start >= 9e12:
            continue
        cand = by_pair.get(tuple(sorted((t1, t2)))) if t1 and t2 and t1 != t2 else None
        if cand is None:
            continue
        dt = (cand.t - start).abs()
        j = dt.idxmin()
        if dt[j] > 36 * 3600:
            continue
        sid = int(cand.loc[j, "series_id"])
        sr = agg.loc[sid]
        if sr.bo == 0 or sid not in g1.index:
            continue
        gr = g1.loc[sid]
        pin = P.book_snaps(bk["pinnacle"], start)
        if not pin:
            continue
        t_pin_open = start - pin["open_hours"] * 3600
        px = {"pinnacle": pin}
        for s, outs in bk.items():
            if s != "pinnacle":
                sn = P.book_snaps(outs, start, t_pin_open)
                if sn:
                    px[s] = sn
        flip = gr.blue != t1
        r = {"sid": sid, "bo": int(sr.bo), "date": sr.start, "tier1": sr.league in P.TIER1,
             "winner1": int(sr.series_winner == t1), "px": px}
        for mk in ("ship_nodraft", "wf_nodraft"):
            pm = float(gr[mk])
            pm = 1 - pm if flip else pm
            r[mk] = M.series_p(pm, r["bo"])
        rows.append(r)
    return rows


# ----------------------------------------------------------------- test 1
def guarded_bets(rows, snap, method, close_method):
    out = []
    for r in rows:
        if r["bo"] < 3:
            continue
        pf = devig(r["px"]["pinnacle"].get(snap), method)
        if not np.isfinite(pf):
            continue
        best = None
        for side, ps in ((0, pf), (1, 1 - pf)):
            prices = []
            for b in P.FUNDED:
                pr = r["px"].get(b, {}).get(snap)
                age = r["px"].get(b, {}).get(snap + "_age_h")
                if pr and age is not None and age <= 6:
                    prices.append(pr[side])
            if not prices:
                continue
            d = max(prices)
            e = ps * d - 1
            if e < 0.05 or e > 0.20:
                continue
            if best is None or e > best[2]:
                best = (side, d, e)
        if best is None:
            continue
        side, d, e = best
        won = (r["winner1"] == 1) if side == 0 else (r["winner1"] == 0)
        pc = devig(r["px"]["pinnacle"].get("close"), close_method)
        clv = d * (pc if side == 0 else 1 - pc) - 1 if np.isfinite(pc) else np.nan
        out.append({"sid": r["sid"], "pnl": d - 1 if won else -1.0, "clv": clv, "dog": (pc if side == 0 else 1 - pc) < 0.5})
    return pd.DataFrame(out)


def test1(rows, rng, res):
    y = np.array([r["winner1"] for r in rows])
    g = np.array([r["sid"] for r in rows])
    say("\n## Test 1. Margin removal method")
    margins = [1 / r["px"]["pinnacle"]["close"][0] + 1 / r["px"]["pinnacle"]["close"][1] - 1
               for r in rows if r["px"]["pinnacle"].get("close")]
    if margins:
        say(f"\nPinnacle margin at close: median {np.median(margins):.2%} (p10 {np.percentile(margins, 10):.2%}, "
            f"p90 {np.percentile(margins, 90):.2%}), n={len(margins)}.")
    say("\nLog loss on the series outcome (lower is better). Gain = proportional minus method; CI resamples series.")
    say("\n| Snapshot | n | proportional | additive | power | shin | best vs proportional: gain [95% CI] |")
    say("|---|---|---|---|---|---|---|")
    res["t1_ll"] = {}
    for s in SNAPS:
        P_ = {m: np.array([devig(r["px"]["pinnacle"].get(s), m) for r in rows]) for m in METHODS}
        ok = np.all([np.isfinite(P_[m]) for m in METHODS], axis=0)
        lls = {m: llv(y[ok], P_[m][ok]) for m in METHODS}
        means = {m: float(lls[m].mean()) for m in METHODS}
        best = min((m for m in METHODS if m != "proportional"), key=lambda m: means[m])
        gain, ci, se = boot_mean(lls["proportional"] - lls[best], g[ok], rng)
        res["t1_ll"][s] = {"n": int(ok.sum()), **means, "best": best, "gain": gain, "ci": ci}
        say(f"| {s} | {ok.sum()} | " + " | ".join(f"{means[m]:.4f}" for m in METHODS)
            + f" | {best}: {gain:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] |")
    # favourite-longshot check at close: realised win rate by proportional fair band
    say("\nCalibration of Pinnacle's proportional fair close, by band (does it under-price favourites or underdogs?):")
    say("\n| Band (fair p of the side) | Sides | Mean fair p | Won | Won minus fair |")
    say("|---|---|---|---|---|")
    pc = np.array([devig(r["px"]["pinnacle"].get("close"), "proportional") for r in rows])
    ok = np.isfinite(pc)
    sp = np.concatenate([pc[ok], 1 - pc[ok]])
    sw = np.concatenate([y[ok], 1 - y[ok]])
    res["t1_bands"] = []
    for lo, hi in ((0, .2), (.2, .35), (.35, .5), (.5, .65), (.65, .8), (.8, 1.01)):
        m = (sp >= lo) & (sp < hi)
        if m.sum() < 20:
            continue
        res["t1_bands"].append({"lo": lo, "hi": hi, "n": int(m.sum()), "fair": float(sp[m].mean()), "won": float(sw[m].mean())})
        say(f"| {lo:.2f}-{min(hi, 1):.2f} | {m.sum()} | {sp[m].mean():.3f} | {sw[m].mean():.3f} | {sw[m].mean() - sp[m].mean():+.3f} |")
    say("\nThe app's guarded alert rule under each method (funded best price, quote age <= 6 h, edge 5-20%, Bo3/Bo5, flat 1 unit):")
    say("\n| Snapshot | Method | Bets | Underdog share | ROI [95% CI] | CLV, same method [95% CI] | CLV, proportional close |")
    say("|---|---|---|---|---|---|---|")
    res["t1_rule"] = {}
    for s in ("open", "t24", "t6"):
        for m in METHODS:
            b = guarded_bets(rows, s, m, m)
            if b.empty:
                continue
            bp = guarded_bets(rows, s, m, "proportional")
            roi, rci, _ = boot_mean(b.pnl, b.sid, rng)
            clv, cci, _ = boot_mean(b.clv, b.sid, rng)
            clvp = float(np.nanmean(bp.clv))
            res["t1_rule"][f"{s}|{m}"] = {"bets": len(b), "dog": float(b.dog.mean()), "roi": roi, "roi_ci": rci,
                                         "clv": clv, "clv_ci": cci, "clv_prop": clvp}
            say(f"| {s} | {m} | {len(b)} | {b.dog.mean():.0%} | {roi:+.1%} [{rci[0]:+.1%}, {rci[1]:+.1%}] | "
                f"{clv:+.1%} [{cci[0]:+.1%}, {cci[1]:+.1%}] | {clvp:+.1%} |")


# ----------------------------------------------------------------- test 2
def test2(rows, rng, res, method):
    say("\n## Test 2. Does the model know something Pinnacle prices in later?")
    say(f"\nPinnacle fair prices use the {method} method (the winner of test 1, or proportional on a tie).")
    say("\n| Model | From | n | Slope of drift on lean [95% CI] | Error-to-close gain x1e4 [95% CI] (S/N) | "
        "Profit gate: ROI at Pinnacle price [95% CI] (S/N) | CLV of those bets (S/N) | Outcome log-loss gain (S/N) |")
    say("|---|---|---|---|---|---|---|---|")
    res["t2"] = {}
    y_all = np.array([r["winner1"] for r in rows])
    q_all = np.array([f"{r['date'].year}Q{(r['date'].month - 1) // 3 + 1}" for r in rows])
    g_all = np.array([r["sid"] for r in rows])
    pc_all = np.array([devig(r["px"]["pinnacle"].get("close"), method) for r in rows])
    for mk in ("wf_nodraft", "ship_nodraft"):
        pm_all = np.array([r[mk] for r in rows])
        for s in ("open", "t24", "t6"):
            ps_all = np.array([devig(r["px"]["pinnacle"].get(s), method) for r in rows])
            ok = np.isfinite(ps_all) & np.isfinite(pc_all) & np.isfinite(pm_all)
            if ok.sum() < 50:
                continue
            ps, pc, pm, y, q, g = ps_all[ok], pc_all[ok], pm_all[ok], y_all[ok], q_all[ok], g_all[ok]
            x = logit(pm) - logit(ps)
            d = logit(pc) - logit(ps)
            # (a) slope with series-bootstrap CI
            X = np.column_stack([np.ones_like(x), x])
            beta = np.linalg.lstsq(X, d, rcond=None)[0][1]
            ug, inv = np.unique(g, return_inverse=True)
            bs = []
            for _ in range(N_BOOT):
                pick = rng.integers(0, len(ug), len(ug))
                w = np.bincount(pick, minlength=len(ug))[inv].astype(float)
                if w.sum() < 10:
                    continue
                Xw = X * np.sqrt(w)[:, None]
                bs.append(np.linalg.lstsq(Xw, d * np.sqrt(w), rcond=None)[0][1])
            bci = [float(v) for v in np.percentile(bs, [2.5, 97.5])]
            # (b) error to close, slope cross-fit by quarter
            nudged = np.full(len(x), np.nan)
            for qq in np.unique(q):
                tr, te = q != qq, q == qq
                if tr.sum() < 50:
                    continue
                c = np.linalg.lstsq(X[tr], d[tr], rcond=None)[0]
                nudged[te] = 1 / (1 + np.exp(-(logit(ps[te]) + c[0] + c[1] * x[te])))
            se_gain = (ps - pc) ** 2 - (nudged - pc) ** 2
            eg, eci, ese = boot_mean(se_gain * 1e4, g, rng)
            # (c) profit gate at Pinnacle's own price at s, model edge >= 5%
            pairs = [rows[i]["px"]["pinnacle"].get(s) for i in np.where(ok)[0]]
            pnl, clv, bg = [], [], []
            for k, pr in enumerate(pairs):
                best = None
                for side, pp in ((0, pm[k]), (1, 1 - pm[k])):
                    dd = pr[side]
                    e = pp * dd - 1
                    if e >= 0.05 and (best is None or e > best[2]):
                        best = (side, dd, e)
                if best is None:
                    continue
                side, dd, _ = best
                won = y[k] == 1 if side == 0 else y[k] == 0
                pnl.append(dd - 1 if won else -1.0)
                clv.append(dd * (pc[k] if side == 0 else 1 - pc[k]) - 1)
                bg.append(g[k])
            roi, rci, rse = boot_mean(pnl, bg, rng) if pnl else (np.nan, [np.nan, np.nan], np.nan)
            cl, _, cse = boot_mean(clv, bg, rng) if clv else (np.nan, None, np.nan)
            # outcome log-loss gain of the nudged price over Pinnacle at s
            okn = np.isfinite(nudged)
            lg, _, lse = boot_mean(llv(y[okn], ps[okn]) - llv(y[okn], nudged[okn]), g[okn], rng)
            sn = lambda m_, se_: m_ / se_ if se_ and np.isfinite(se_) and se_ > 0 else np.nan  # noqa: E731
            res["t2"][f"{mk}|{s}"] = {"n": int(ok.sum()), "slope": float(beta), "slope_ci": bci,
                                      "err_gain_1e4": eg, "err_ci": eci, "err_sn": sn(eg, ese),
                                      "bets": len(pnl), "roi": roi, "roi_ci": rci, "roi_sn": sn(roi, rse),
                                      "clv": cl, "clv_sn": sn(cl, cse), "ll_gain": lg, "ll_sn": sn(lg, lse)}
            say(f"| {mk} | {s} | {ok.sum()} | {beta:+.3f} [{bci[0]:+.3f}, {bci[1]:+.3f}] | "
                f"{eg:+.2f} [{eci[0]:+.2f}, {eci[1]:+.2f}] ({sn(eg, ese):+.1f}) | "
                f"{roi:+.1%} [{rci[0]:+.1%}, {rci[1]:+.1%}] ({sn(roi, rse):+.1f}), {len(pnl)} bets | "
                f"{cl:+.1%} ({sn(cl, cse):+.1f}) | {lg:+.4f} ({sn(lg, lse):+.1f}) |")
    say("\nReading: slope > 0 with a CI clear of 0, and an error-to-close gain clear of 0, mean the model "
        "carries information Pinnacle only prices in later (worth betting early at soft books). Both "
        "near 0 mean the model adds nothing to Pinnacle at any time, so more model features will not "
        "help the betting side. S/N = mean / bootstrap SE; Rudd reports error-to-close at ~10x the profit gate.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--odds", required=True)
    ap.add_argument("--features", default=os.path.join(BASE, "data", "processed", "features.csv"))
    a = ap.parse_args()
    df = pd.read_csv(a.features, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    rows = build_rows(df, a.odds)
    rng = np.random.default_rng(11)
    res = {"n_series": len(rows)}
    say("# SSRN ideas: margin removal and information-vs-pricedness tests")
    say(f"\nGenerated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by src/ssrn_ideas_test.py. "
        f"Series matched with Pinnacle prices: {len(rows)}.")
    test1(rows, rng, res)
    ll = res["t1_ll"].get("close", {})
    method = ll["best"] if ll and ll["ci"][0] > 0 else "proportional"
    res["t2_method"] = method
    test2(rows, rng, res, method)
    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    open(OUT_MD, "w", encoding="utf-8").write("\n".join(LINES) + "\n")
    json.dump(res, open(OUT_JSON, "w", encoding="utf-8"), indent=1, default=str)
    print(f"\nWrote {OUT_MD} and {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
