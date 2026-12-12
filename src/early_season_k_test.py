"""Pre-season roadmap item 6: do teams take longer to settle at a new season,
so team Elo should move faster (or the model should be less confident) early?

Thomas (2026-12-12): each new year brings major changes that teams take time
to adjust to. With K=24 all year, Elo may trust last year's picture too long.

Design (same machinery as src/season_start_prior_tier_split.py, pooled over
the 2025 and 2026 boundaries):
- Shipped baseline: season-start prior w=1.0 (starting Elo = mean of the
  first-game lineup's regressed player ratings), then team Elo, K=24.
- Arms (prior unchanged, only K differs early in the year):
    PRIMARY (pre-registered): K=36 for each team's first 10 games of the
      year, then 24.
    secondary: K in {32, 40, 48} for the first 10; K=36 for the first 20;
      linear taper 48 -> 24 over the first 20 games.
- Shrink arm: early-season temperature. p' = sigmoid(a * logit p) on games
  where either team has < 10 games that year; a is fit on the other year
  (2025 fit -> 2026 test and vice versa), so it is out of sample.
- Scored with the SHIPPED no-draft model from model/phone_artifacts.json
  (src/shipped_model.py), raw and isotonic-calibrated. Region correction
  per game = features.csv elo_diff_adj - elo_diff (independent of K).
- Windows: games where both teams are within their first 20 games of the
  year (primary window), first 10 (both), all games. Tier-1+intl split.
- Gate: pooled per-game log-loss gain >= 0.002 with 95% CI excluding 0 on
  the primary window (cal), and the same sign raw. Paired bootstrap 20,000.

Caveat: the shipped coefficients were fit < 2026-07-01, so early-2026
absolute log-loss is in-sample; the paired diff between arms is what counts.

    py -3.13 src\\early_season_k_test.py
Needs data/raw/2024-2026.csv and data/processed/features.csv.
Writes reports/early_season_k_test.md and .json.
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
TIER1 = {"LCK", "LPL", "LEC", "LCS", "LTA", "LTA N", "LTA S", "LCP"}
INTL = {"MSI", "WLDs", "EWC", "FST"}
N_BOOT = 20000
YEARS = (2025, 2026)


def ll(p, y):
    p = min(max(float(p), 0.001), 0.999)
    return -(math.log(p) if y == 1 else math.log(1 - p))


def boot(d, seed=7):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    m = d[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def k_const(k, n):
    return lambda c: k if c < n else 24.0


def k_taper(k0, n):
    return lambda c: k0 + (24.0 - k0) * min(c, n) / n


ARMS = {
    "shipped K24": lambda c: 24.0,
    "K36 first10 (primary)": k_const(36.0, 10),
    "K32 first10": k_const(32.0, 10),
    "K40 first10": k_const(40.0, 10),
    "K48 first10": k_const(48.0, 10),
    "K36 first20": k_const(36.0, 20),
    "taper 48->24 over 20": k_taper(48.0, 20),
}
PRIMARY = "K36 first10 (primary)"


def run_year(m, Y, kfun, model, scaler):
    g = m[(m["date"] >= f"{Y}-01-01") & (m["date"] < f"{Y + 1}-01-01")].reset_index(drop=True)
    elo, cnt, out = {}, {}, []
    for r in g.itertuples(index=False):
        for team, side in ((r.blue, "blue"), (r.red, "red")):
            if team not in elo:  # shipped prior, w = 1.0
                elo[team] = getattr(r, f"player_elo_{side}")
                cnt[team] = 0
        diff = elo[r.blue] - elo[r.red]
        Xs = scaler.transform(np.array([[diff + r.region_corr, r.eg_gold_diff, r.blue_edge]], float))
        p_raw = float(model.predict_raw(Xs)[0])
        p_cal = float(model.predict_proba(Xs)[0, 1])
        y = int(r.y)
        cb, cr = cnt[r.blue], cnt[r.red]
        out.append({"gameid": r.gameid, "y": y, "p_raw": p_raw, "p_cal": p_cal,
                    "cmax": max(cb, cr), "cmin": min(cb, cr),
                    "t1g": r.league in (TIER1 | INTL)})
        e = 1.0 / (1.0 + 10.0 ** (-diff / 400.0))
        elo[r.blue] += kfun(cb) * (y - e)
        elo[r.red] += kfun(cr) * ((1 - y) - (1 - e))
        cnt[r.blue] += 1
        cnt[r.red] += 1
    df = pd.DataFrame(out)
    df["ll_raw"] = [ll(p, y) for p, y in zip(df.p_raw, df.y)]
    df["ll_cal"] = [ll(p, y) for p, y in zip(df.p_cal, df.y)]
    return df


def fit_temp(p, y):
    from scipy.optimize import minimize_scalar
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

    def nll(a):
        q = np.clip(1 / (1 + np.exp(-a * z)), 1e-3, 1 - 1e-3)
        return -(y * np.log(q) + (1 - y) * np.log(1 - q)).mean()
    return float(minimize_scalar(nll, bounds=(0.3, 1.5), method="bounded").x)


def main():
    from player_elo import load_player_rows, replay
    from shipped_model import load_shipped_bundle
    b, art = load_shipped_bundle()
    assert b["features_nodraft"] == ["elo_diff_adj", "eg_gold_diff", "blue_edge"], b["features_nodraft"]
    model, scaler = b["model_nodraft"], b["scaler_nodraft"]

    pf, _, _ = replay(load_player_rows(), season_start_prior_w=0.0)
    feat = pd.read_csv(os.path.join(BASE, "data", "processed", "features.csv"), low_memory=False)
    m = pf.merge(feat[["gameid", "elo_diff", "elo_diff_adj", "eg_gold_diff", "blue_edge"]],
                 on="gameid", how="inner")
    print(f"player replay games {len(pf)}, joined to features {len(m)}")
    m["region_corr"] = m["elo_diff_adj"] - m["elo_diff"]
    m["date"] = pd.to_datetime(m["date"])
    m = m.sort_values(["date", "gameid"]).reset_index(drop=True)

    arms = {(Y, a): run_year(m, Y, f, model, scaler) for Y in YEARS for a, f in ARMS.items()}
    # temperature arm on the shipped K24 predictions, cross-fit across years
    for Y in YEARS:
        other = arms[(YEARS[1] if Y == YEARS[0] else YEARS[0], "shipped K24")]
        early_o = other[other.cmax < 10]
        A = arms[(Y, "shipped K24")].copy()
        early = A.cmax < 10
        for col in ("raw", "cal"):
            a = fit_temp(early_o[f"p_{col}"].to_numpy(), early_o.y.to_numpy())
            z = np.log(np.clip(A[f"p_{col}"], 1e-6, 1 - 1e-6) / (1 - np.clip(A[f"p_{col}"], 1e-6, 1 - 1e-6)))
            q = np.where(early, 1 / (1 + np.exp(-a * z)), A[f"p_{col}"])
            A[f"p_{col}"] = q
            A[f"ll_{col}"] = [ll(p, y) for p, y in zip(q, A.y)]
            A[f"temp_{col}"] = a
        arms[(Y, "shrink early (temp)")] = A

    windows = {"first20_both": lambda D: D.cmax < 20, "first10_both": lambda D: D.cmax < 10,
               "all_games": lambda D: D.cmax >= 0}
    tiers = {"all": lambda D: D.cmax >= 0, "tier1_intl": lambda D: D.t1g, "minors": lambda D: ~D.t1g}
    names = list(ARMS)[1:] + ["shrink early (temp)"]
    res = {"arms": {}, "meta": {Y: int(len(arms[(Y, 'shipped K24')])) for Y in YEARS},
           "temps": {Y: {c: float(arms[(Y, 'shrink early (temp)')][f"temp_{c}"].iloc[0]) for c in ("raw", "cal")}
                     for Y in YEARS}}
    lines = []
    for a in names:
        res["arms"][a] = {}
        for wn, wf in windows.items():
            for tn, tf in tiers.items():
                cell = {}
                for col in ("ll_cal", "ll_raw"):
                    d = {}
                    for Y in YEARS:
                        B, A = arms[(Y, "shipped K24")], arms[(Y, a)]
                        assert (B.gameid.values == A.gameid.values).all()
                        mask = (wf(B) & tf(B)).to_numpy()
                        d[Y] = (B[col].to_numpy() - A[col].to_numpy())[mask]  # positive = arm better
                    pooled = np.concatenate([d[Y] for Y in YEARS])
                    cell[col] = {str(Y): {"n": int(len(d[Y])), "diff": float(d[Y].mean())} for Y in YEARS}
                    cell[col]["pooled"] = {"n": int(len(pooled)), "diff": float(pooled.mean()), "ci": boot(pooled)}
                res["arms"][a][f"{wn}|{tn}"] = cell
    # gate on the primary arm and every arm (secondary shown for context only)
    def gate(c):
        p = c["ll_cal"]["pooled"]
        return p["diff"] >= 0.002 and p["ci"][0] > 0 and c["ll_raw"]["pooled"]["diff"] > 0
    out = ["# Early-season Elo speed test (roadmap item 6)", "",
           "Generated by src/early_season_k_test.py. Baseline = shipped: season-start prior w=1.0, K=24. "
           "Positive diff = arm beats shipped (log-loss lower). Pooled over 2025 and 2026 seasons, "
           "paired bootstrap 95% CI. Gate: cal gain >= 0.002, CI excludes 0, raw same sign.", "",
           f"Games: {res['meta']}. Early-season temperature (fit on the other year): {res['temps']}.", ""]
    for wn in windows:
        out += [f"## Window: {wn}", "",
                "| Arm | tier | n | cal gain pooled [95% CI] | 2025 | 2026 | raw gain pooled [95% CI] | Gate |",
                "|---|---|---|---|---|---|---|---|"]
        for a in names:
            for tn in tiers:
                c = res["arms"][a][f"{wn}|{tn}"]
                pc, pr = c["ll_cal"]["pooled"], c["ll_raw"]["pooled"]
                out.append(f"| {a} | {tn} | {pc['n']} | {pc['diff']:+.4f} [{pc['ci'][0]:+.4f}, {pc['ci'][1]:+.4f}] | "
                           f"{c['ll_cal']['2025']['diff']:+.4f} | {c['ll_cal']['2026']['diff']:+.4f} | "
                           f"{pr['diff']:+.4f} [{pr['ci'][0]:+.4f}, {pr['ci'][1]:+.4f}] | "
                           f"{'PASS' if gate(c) else 'fail'} |")
        out.append("")
    prim = res["arms"][PRIMARY]["first20_both|all"]
    res["primary_gate"] = gate(prim)
    out.insert(5, f"**Primary ({PRIMARY}, first-20 window, all tiers): "
                  f"{'PASS' if res['primary_gate'] else 'FAIL'}** "
                  f"(cal {prim['ll_cal']['pooled']['diff']:+.4f} {prim['ll_cal']['pooled']['ci']}).")
    out.insert(6, "")
    with open(os.path.join(BASE, "reports", "early_season_k_test.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    with open(os.path.join(BASE, "reports", "early_season_k_test.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
