"""Live win probability v2: one model for ANY minute of the game, using the
full game state the live feed reports (gold, towers, inhibitors,
dragons/soul/elder, baron) on top of the pre-game prob (which already carries the draft).

Data
  * Leaguepedia timelines (data/processed/objective_timers.csv, built by
    src/objective_timers/leaguepedia.py): every objective with its game-clock
    second, plus team gold from the latest 60 s frame at each event.
  * Oracle's Elixir team rows: exact team gold and kills at 10/15/20/25 min.
  * features.csv + the shipped artifact: pre-game P(blue) per game (draft model
    when picks are known, else the no-draft model), as the app computes it.

State at minute t (sampled every minute from 5 min to the end of each game):
  gold diff  last known gold anchor at or before t (OE minutes + timeline
             frames), so it is exact at 10/15/20/25 and never looks ahead.
             (--gold interp interpolates between anchors: slightly better
             scores but it peeks at the next anchor, so it is not the default.)
  objective  counts of events with game_time <= t; buffs from event recency
             (baron 180 s, elder 150 s, inhibitor respawn 300 s).
Kills are NOT a feature: they are only known at 10-25 min in this data, and
the v1 live model gave them ~0 weight once gold is known.

Model: logistic regression where each feature's weight changes smoothly with
time (feature x [1, tau, tau^2], tau = (min(t,45) - 20) / 10). No buckets.

Gate (project rule): log-loss gain >= 0.002 and 95% game-cluster bootstrap CI
excluding 0, vs the shipped v1 live model, on games >= 2026-07-01.
  primary   t = 10/15/20/25 (v1 gets exact OE gold and kills, as trained)
  secondary every minute >= 10 (v1 as the app serves it: latest bucket)

Run:  py -3.13 src\\train_live_v2.py [--data-dir DIR]
Writes model/live_v2.json (app-ready) and reports/live_v2.md.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shipped_model import calibrate, load_artifact  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIT_END = "2026-07-01"
OE_MIN = (10, 15, 20, 25)
BARON_BUFF_S, ELDER_BUFF_S, INHIB_RESPAWN_S = 180, 150, 300
T_CLIP = (5.0, 45.0)
GOLD_MODE = "last"  # "last" (default, no look-ahead) or "interp"
# Only what the lolesports live feed reports. Grubs, heralds and Atakhan are
# in the timelines but NOT in the feed frames, so the app could never fill them.
STATE = ["gold_k", "towers", "inhibs_down", "drakes", "soul_point", "soul",
         "elder_buff", "baron_buff", "barons"]
SOUL_TYPES = ("AIR", "CHEMTECH", "EARTH", "FIRE", "HEXTECH", "WATER")
# Tested 2026-12-09 and NOT shipped unless --soul-detail: elders taken (count)
# and soul element split (replaces the single soul flag).
SOUL_DETAIL = ["elders"] + ["soul_" + t.lower() for t in SOUL_TYPES]
FEATS = ["pre_logit"] + STATE
BASIS = ("", "_t", "_t2")


def tau(t_min):
    return (np.clip(t_min, *T_CLIP) - 20.0) / 10.0


def design(df):
    """Feature x time basis matrix; columns named feat, feat_t, feat_t2."""
    ta = tau(df["t_min"].to_numpy(float))
    cols, names = [ta, ta ** 2], ["_t", "_t2"]
    for f in FEATS:
        x = df[f].to_numpy(float)
        cols += [x, x * ta, x * ta ** 2]
        names += [f, f + "_t", f + "_t2"]
    return np.column_stack(cols), names


# ----------------------------------------------------------------- loading
def load_prior(data_dir, art):
    f = pd.read_csv(os.path.join(data_dir, "features.csv"), parse_dates=["date"])
    p = np.empty(len(f))
    for key in ("full", "nodraft"):
        m = art["models"][key]
        rows = (f["picks_ok"] == 1).to_numpy() if key == "full" else (f["picks_ok"] != 1).to_numpy()
        X = f.loc[rows, m["features"]].to_numpy(float)
        Xs = (X - np.asarray(m["scaler_mean"])) / np.asarray(m["scaler_scale"])
        z = Xs @ np.asarray(m["coef"]) + m["intercept"]
        p[rows] = calibrate(1 / (1 + np.exp(-z)), m["calibration"])
    f["pre_p"] = np.clip(p, 1e-6, 1 - 1e-6)
    f["pre_logit"] = np.log(f["pre_p"] / (1 - f["pre_p"]))
    return f[["gameid", "date", "league", "y", "pre_p", "pre_logit"]]


def load_oe(data_dir):
    cols = ["gameid", "side", "position", "gamelength"] + [
        f"{s}at{t}" for t in OE_MIN for s in ("gold", "kills")]
    out = []
    for yr in ("2024", "2025", "2026"):
        d = pd.read_csv(os.path.join(data_dir, f"{yr}.csv"), usecols=cols, low_memory=False)
        out.append(d[d["position"] == "team"])  # team row only (v1 summed team+players = 2x)
    d = pd.concat(out, ignore_index=True)
    w = d.pivot_table(index=["gameid", "gamelength"], columns="side",
                      values=[c for c in cols if "at" in c], aggfunc="first")
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    return w.reset_index().drop_duplicates("gameid")


def load_timelines(data_dir):
    ev = pd.read_csv(os.path.join(data_dir, "objective_timers.csv"), low_memory=False,
                     usecols=["oe_gameid", "event_type", "event_subtype", "side",
                              "game_time_s", "blue_gold_k", "red_gold_k"])
    firsts = pd.read_csv(os.path.join(data_dir, "objective_firsts.csv"),
                         usecols=["oe_gameid", "validation"])
    bad = firsts.loc[firsts["validation"].fillna("").str.contains("chronobreak|replayed"),
                     "oe_gameid"]
    bad = set(bad) | {"LOLTMNT05_176711"}  # known wrong-game join
    ev = ev[~ev["oe_gameid"].isin(bad) & ev["side"].isin(["blue", "red"])]
    return ev.sort_values(["oe_gameid", "game_time_s"]), len(bad)


# ----------------------------------------------------------------- state
def game_states(g_ev, oe_row, length_s, minutes):
    """State rows (blue minus red) at each minute in `minutes`."""
    # gold anchors: (minute, diff_k)
    anc = {0.0: 0.0}
    fr = g_ev.dropna(subset=["blue_gold_k", "red_gold_k"])
    for ts, b, r in zip(fr["game_time_s"], fr["blue_gold_k"], fr["red_gold_k"]):
        anc[float(np.floor(ts / 60.0))] = b - r
    for t in OE_MIN:
        b, r = oe_row.get(f"goldat{t}_Blue"), oe_row.get(f"goldat{t}_Red")
        if pd.notna(b) and pd.notna(r) and length_s > t * 60:
            anc[float(t)] = (b - r) / 1000.0
    ax = np.array(sorted(anc))
    ay = np.array([anc[k] for k in ax])
    if GOLD_MODE == "last":  # last known value only: no look-ahead
        gold = ay[np.searchsorted(ax, minutes, side="right") - 1]
    else:
        gold = np.interp(minutes, ax, ay)

    typ = g_ev["event_type"].to_numpy()
    sub = g_ev["event_subtype"].fillna("").to_numpy()
    sgn = np.where(g_ev["side"].to_numpy() == "blue", 1, -1)
    ts = g_ev["game_time_s"].to_numpy(float)
    rows = []
    for i, m in enumerate(minutes):
        s = m * 60.0
        k = ts <= s
        st = {"gold_k": gold[i]}

        def cnt(tp, window=None):
            mask = k & (typ == tp)
            if window is not None:
                mask &= ts > s - window
            return int(sgn[mask].sum())

        st["towers"] = cnt("TOWER")
        st["inhibs_down"] = cnt("INHIBITOR", INHIB_RESPAWN_S)
        el = k & (typ == "DRAGON")
        nb, nr = int((el & (sgn > 0)).sum()), int((el & (sgn < 0)).sum())
        st["drakes"] = nb - nr
        st["soul"] = int(nb >= 4) - int(nr >= 4)
        st["soul_point"] = int(nb == 3 and nr < 4) - int(nr == 3 and nb < 4)
        # soul element = subtype of the soul team's 4th elemental drake
        for ty in SOUL_TYPES:
            st["soul_" + ty.lower()] = 0
        for side_sgn, n_side in ((1, nb), (-1, nr)):
            if n_side >= 4:
                fourth = sub[np.where(el & (sgn == side_sgn))[0][3]]
                if fourth.upper() in SOUL_TYPES:
                    st["soul_" + fourth.lower()] += side_sgn
        st["elders"] = cnt("ELDER")
        st["elder_buff"] = cnt("ELDER", ELDER_BUFF_S)
        st["baron_buff"] = cnt("BARON", BARON_BUFF_S)
        st["barons"] = cnt("BARON")
        st["grubs"] = cnt("GRUB")
        st["heralds"] = cnt("HERALD")
        st["atakhan"] = cnt("ATAKHAN")
        rows.append(st)
    return rows


def build(data_dir, art):
    prior = load_prior(data_dir, art)
    oe = load_oe(data_dir)
    ev, n_bad = load_timelines(data_dir)
    games = prior.merge(oe, on="gameid", how="inner")
    games = games[games["gameid"].isin(set(ev["oe_gameid"]))].set_index("gameid")
    out = []
    for gid, g_ev in ev.groupby("oe_gameid", sort=False):
        if gid not in games.index:
            continue
        row = games.loc[gid]
        L = float(row["gamelength"])
        minutes = np.arange(5.0, np.floor(L / 60.0 - 0.5) + 1.0)
        if len(minutes) == 0:
            continue
        for m, st in zip(minutes, game_states(g_ev, row, L, minutes)):
            st.update(gameid=gid, t_min=m, date=row["date"], league=row["league"],
                      y=int(row["y"]), pre_p=row["pre_p"], pre_logit=row["pre_logit"])
            if m in OE_MIN:
                for side in ("Blue", "Red"):
                    st[f"kills_{side}"] = row.get(f"killsat{int(m)}_{side}")
            out.append(st)
    df = pd.DataFrame(out)
    df["date"] = pd.to_datetime(df["date"])
    return df, n_bad


# ----------------------------------------------------------------- baseline
def v1_proba(df, art, bucket_of):
    """Shipped v1 live model as trained (gold 2x, kills 2x) and served (bucket)."""
    p = np.full(len(df), np.nan)
    for t in OE_MIN:
        m = art["live_models"][str(t)]
        rows = (bucket_of == t)
        if not rows.any():
            continue
        x = np.column_stack([df.loc[rows, "pre_logit"], df.loc[rows, "gold_k"] * 2,
                             df.loc[rows, "killdiff2"]])
        z = x @ np.asarray(m["coef"]) + m["intercept"]
        p[rows] = calibrate(1 / (1 + np.exp(-z)), m["calibration"])
    return np.clip(p, 1e-6, 1 - 1e-6)


def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot_ci(df, a, b, n=1000, seed=7):
    """Gain = mean ll(a) - mean ll(b); CI by resampling games."""
    d = pd.DataFrame({"g": df["gameid"].to_numpy(), "a": ll(df["y"], a), "b": ll(df["y"], b)})
    s = d.groupby("g").agg(a=("a", "sum"), b=("b", "sum"), n=("a", "size"))
    A, B, N = s["a"].to_numpy(), s["b"].to_numpy(), s["n"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n, len(s)))
    gains = (A[idx].sum(1) - B[idx].sum(1)) / N[idx].sum(1)
    return float((A.sum() - B.sum()) / N.sum()), np.percentile(gains, [2.5, 97.5])


def ece(y, p, bins=10):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(BASE, "data", "live_v2"),
                    help="folder with features.csv, 2024-2026.csv, objective_timers.csv, objective_firsts.csv")
    ap.add_argument("--artifact", default=os.path.join(BASE, "model", "phone_artifacts.json"))
    ap.add_argument("--gold", choices=["last", "interp"], default="last")
    a = ap.parse_args()
    global GOLD_MODE
    GOLD_MODE = a.gold
    art = load_artifact(a.artifact)

    df, n_bad = build(a.data_dir, art)
    kb, kr = df.get("kills_Blue"), df.get("kills_Red")
    df["killdiff2"] = 2 * (kb - kr) if kb is not None else np.nan  # v1 was trained on 2x kills
    tr = (df["date"] < FIT_END).to_numpy()
    te = ~tr
    X, names = design(df)
    y = df["y"].to_numpy(int)
    lr = LogisticRegression(C=1.0, max_iter=5000).fit(X[tr], y[tr])
    p_new = np.clip(lr.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)

    t = df["t_min"].to_numpy()
    lines = ["# Live win probability v2 (any minute, full game state)", "",
             f"Games: {df['gameid'].nunique():,} ({df.loc[tr,'gameid'].nunique():,} train < {FIT_END}, "
             f"{df.loc[te,'gameid'].nunique():,} test). State rows: {len(df):,}. Gold: {GOLD_MODE}. "
             f"Excluded {n_bad} chronobreak/bad-join games.", ""]
    res = {}

    # primary: exact OE minutes, v1 with exact kills
    m1 = te & np.isin(t, OE_MIN) & df["killdiff2"].notna().to_numpy()
    sub = df[m1]
    base = v1_proba(sub, art, sub["t_min"].to_numpy())
    g, ci = boot_ci(sub, base, p_new[m1])
    res["primary"] = (g, ci)
    lines += ["## Gate", "",
              "| test | rows | v1 log-loss | v2 log-loss | gain | 95% CI | pass |", "|---|---|---|---|---|---|---|"]

    def row(name, m, base, g, ci):
        ok = g >= 0.002 and ci[0] > 0
        lines.append(f"| {name} | {m.sum():,} | {ll(y[m], base).mean():.4f} | "
                     f"{ll(y[m], p_new[m]).mean():.4f} | {g:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
                     f"{'PASS' if ok else 'fail'} |")
        return ok

    ok1 = row("primary: t=10/15/20/25", m1, base, g, ci)

    # secondary: every minute >= 10, v1 as served (latest bucket, kills from that bucket)
    m2 = te & (t >= 10)
    sub2 = df[m2].copy()
    bk = np.select([sub2.t_min >= 25, sub2.t_min >= 20, sub2.t_min >= 15], [25, 20, 15], 10)
    kd = df[np.isin(t, OE_MIN)].set_index(["gameid", "t_min"])["killdiff2"]
    sub2["killdiff2"] = [kd.get((gg, float(b)), 0.0) for gg, b in zip(sub2["gameid"], bk)]
    sub2["killdiff2"] = sub2["killdiff2"].fillna(0.0)
    base2 = v1_proba(sub2, art, bk)
    g2, ci2 = boot_ci(sub2, base2, p_new[m2])
    ok2 = row("secondary: every minute >= 10", m2, base2, g2, ci2)
    lines += ["", f"Shipping verdict: **{'PASS' if ok1 and ok2 else 'FAIL'}** "
              "(both rows must pass).", ""]

    # by phase
    lines += ["## By game phase (test, every minute)", "",
              "| minutes | rows | pre-game ll | v1 ll | v2 ll | v2 acc | v2 ECE |", "|---|---|---|---|---|---|---|"]
    for lo, hi in ((5, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 35), (35, 99)):
        m = te & (t >= lo) & (t < hi)
        if not m.any():
            continue
        if lo >= 10:
            mm = (sub2["t_min"] >= lo).to_numpy() & (sub2["t_min"] < hi).to_numpy()
            v1s = f"{ll(y[m], base2[mm]).mean():.4f}"
        else:
            v1s = "pre-game"
        pp = df.loc[m, "pre_p"].to_numpy()
        lines.append(f"| {lo}-{hi if hi < 99 else 'end'} | {m.sum():,} | {ll(y[m], pp).mean():.4f} | {v1s} | "
                     f"{ll(y[m], p_new[m]).mean():.4f} | {((p_new[m] > .5) == y[m]).mean():.3f} | "
                     f"{ece(y[m], p_new[m]):.3f} |")

    # coefficients at 15 / 25 / 35 min, in logit units per unit of state
    lines += ["", "## What each thing is worth (logit change, blue minus red)", "",
              "| feature | 15 min | 25 min | 35 min |", "|---|---|---|---|"]
    coef = dict(zip(names, lr.coef_[0]))
    for f in FEATS:
        vals = []
        for mn in (15, 25, 35):
            ta = tau(mn)
            vals.append(coef[f] + coef[f + "_t"] * ta + coef[f + "_t2"] * ta ** 2)
        lines.append(f"| {f} | " + " | ".join(f"{v:+.3f}" for v in vals) + " |")
    lines += ["", "Logit +0.4 is about 50% -> 60%. gold_k is per 1,000 gold.", ""]

    os.makedirs(os.path.join(BASE, "model"), exist_ok=True)
    out = {"version": "live-v2.0", "fit_end": FIT_END, "features": FEATS, "names": names,
           "coef": [float(c) for c in lr.coef_[0]], "intercept": float(lr.intercept_[0]),
           "tau": {"clip_min": T_CLIP, "center": 20.0, "scale": 10.0},
           "buffs_s": {"baron": BARON_BUFF_S, "elder": ELDER_BUFF_S, "inhib_respawn": INHIB_RESPAWN_S},
           "min_minute": 5,
           "gate": {"primary": [res["primary"][0], list(res["primary"][1])],
                    "secondary": [g2, list(ci2)], "pass": bool(ok1 and ok2)}}
    # the app formula (live_v2_predict.py == liveV2.ts) must equal sklearn
    from live_v2_predict import predict as score
    idx = np.random.default_rng(1).choice(np.where(t >= 5)[0], 500, replace=False)
    for i in idx:
        r = df.iloc[i]
        q = score(out, r["pre_p"], r["t_min"], {k: r[k] for k in STATE})
        assert abs(q - p_new[i]) < 1e-6, (q, p_new[i])
    with open(os.path.join(BASE, "model", "live_v2.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(BASE, "reports", "live_v2.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
