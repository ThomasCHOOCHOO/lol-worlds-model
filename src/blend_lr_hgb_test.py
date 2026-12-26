"""Offline test: does blending the shipped logistic regression with gradient
boosting beat the shipped LR? Nothing in model/ or the app is touched.

Put this file in lol-worlds-model/src/ and run from the repo root:

    py -3.13 src\\download_data.py          # 2024 + 2025 CSVs (2026 via pipeline/--csv)
    py -3.13 src\\build_features.py
    py -3.13 src\\region_offsets.py         # adds elo_diff_adj to features.csv
    py -3.13 src\\blend_lr_hgb_test.py

Protocol (mirrors src/train.py and src/train_blend.py):
- Fit set: date < FIT_END (2026-07-01). Tail: FIT_END..CAL_END (2026-10-01).
- 180-day recency weights anchored at the latest data date; scaler fit on
  the fit set. LR = shipped recipe (C tuned by 3-fold TimeSeriesSplit).
- HGB: small grid tuned by 3-fold TimeSeriesSplit on the fit set only.
- Blend weights fit on 5-fold TimeSeriesSplit out-of-fold predictions on the
  fit set only (never the tail).
- Candidates: lr, hgb, prob 0.5/0.5, prob 0.7 LR/0.3 HGB, logit 0.5/0.5,
  prob w* (CV), logit w* (CV).
- Scored two ways:
    RAW   on the whole tail (as train_blend.py does);
    HONEST isotonic map fit on [FIT_END, CAL_FIT_END), graded on the untouched
          [CAL_FIT_END, CAL_END) (as train.py's honest calibration does).
- Gate vs LR: paired bootstrap (20k) on per-game log-loss differences.
    promotion gate (pipeline.py): mean gain >= 0.002 AND 95% CI excludes 0
    non-inferiority (train_blend.py): CI upper bound < +0.002
- Walk-forward backtests: Worlds 2025, MSI 2026. Models, C, blend weight and
  region offsets refit on data before each event only (HGB hyperparameters
  reused from the main grid).

Writes reports/blend_lr_hgb_test.json and reports/blend_lr_hgb_test.md.
"""
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, brier_score_loss,  # noqa: E402
                             log_loss, roc_auc_score)
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from model_utils import PRED_MAX, PRED_MIN  # noqa: E402
from region_offsets import (appearances_from_features, apply_offsets,  # noqa: E402
                            fit_offsets, team_year_regions)
from train import (CAL_END, CAL_FIT_END, FIT_END, FULL_FEATURES,  # noqa: E402
                   HALF_LIFE_DAYS, NODRAFT_FEATURES, recency_weights, tune_c)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(BASE, "data", "processed")
REPORTS = os.path.join(BASE, "reports")
N_BOOT = 20000
RNG = np.random.default_rng(7)
EPS = 1e-6

HGB_GRID = [dict(learning_rate=lr, max_iter=it, max_leaf_nodes=lf,
                 min_samples_leaf=ms, l2_regularization=l2)
            for lr, it, lf, ms, l2 in itertools.product(
                [0.03, 0.1], [150, 400], [7, 31], [50, 200], [0.0, 1.0])]
W_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)


def clip(p):
    return np.clip(np.asarray(p, float), EPS, 1 - EPS)


def logit(p):
    p = clip(p)
    return np.log(p / (1 - p))


def sig(z):
    return 1 / (1 + np.exp(-z))


def per_game_ll(y, p):
    p = clip(p)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def mets(y, p):
    p = clip(p)
    return {"n": int(len(y)), "accuracy": float(accuracy_score(y, p > 0.5)),
            "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "brier": float(brier_score_loss(y, p)),
            "roc_auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else None}


def boot_gate(y, p_cand, p_base):
    d = per_game_ll(y, p_cand) - per_game_ll(y, p_base)
    n = len(d)
    idx = RNG.integers(0, n, size=(N_BOOT, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    mean = float(d.mean())
    return {"delta_ll": mean, "ci95": [float(lo), float(hi)],
            "promotion_pass": bool(-mean >= 0.002 and hi < 0),
            "noninferior": bool(hi < 0.002)}


def fit_lr(X, y, sw):
    c, _ = tune_c(X, y, sw)
    return LogisticRegression(C=c, max_iter=2000).fit(X, y, sample_weight=sw), c


def fit_hgb(X, y, sw, params):
    return HistGradientBoostingClassifier(random_state=7, **params).fit(
        X, y, sample_weight=sw)


def tune_hgb(X, y, sw):
    best, best_ll = None, np.inf
    for params in HGB_GRID:
        lls = []
        for tr, va in TimeSeriesSplit(n_splits=3).split(X):
            m = fit_hgb(X[tr], y[tr], None if sw is None else sw[tr], params)
            lls.append(log_loss(y[va], clip(m.predict_proba(X[va])[:, 1])))
        ll = float(np.mean(lls))
        if ll < best_ll:
            best, best_ll = params, ll
    return best, best_ll


def oof_preds(X, y, sw, hgb_params, n_splits=5):
    """Out-of-fold LR and HGB predictions on the fit set (time-ordered)."""
    p_lr = np.full(len(y), np.nan)
    p_hgb = np.full(len(y), np.nan)
    for tr, va in TimeSeriesSplit(n_splits=n_splits).split(X):
        s = None if sw is None else sw[tr]
        sc = StandardScaler().fit(X[tr], sample_weight=s)
        lr, _ = fit_lr(sc.transform(X[tr]), y[tr], s)
        hgb = fit_hgb(sc.transform(X[tr]), y[tr], s, hgb_params)
        p_lr[va] = lr.predict_proba(sc.transform(X[va]))[:, 1]
        p_hgb[va] = hgb.predict_proba(sc.transform(X[va]))[:, 1]
    m = ~np.isnan(p_lr)
    return p_lr[m], p_hgb[m], y[m]


def fit_weights(p_lr, p_hgb, y):
    """w = weight on LR; chosen by OOF log-loss for prob and logit averages."""
    best_p = min(W_GRID, key=lambda w: log_loss(y, clip(w * p_lr + (1 - w) * p_hgb)))
    best_l = min(W_GRID, key=lambda w: log_loss(
        y, clip(sig(w * logit(p_lr) + (1 - w) * logit(p_hgb)))))
    return float(best_p), float(best_l)


def candidates(p_lr, p_hgb, w_prob, w_logit):
    return {
        "lr": clip(p_lr),
        "hgb": clip(p_hgb),
        "prob_50_50": clip(0.5 * p_lr + 0.5 * p_hgb),
        "prob_70lr_30hgb": clip(0.7 * p_lr + 0.3 * p_hgb),
        "logit_50_50": clip(sig(0.5 * logit(p_lr) + 0.5 * logit(p_hgb))),
        f"prob_cv_w{w_prob:.2f}": clip(w_prob * p_lr + (1 - w_prob) * p_hgb),
        f"logit_cv_w{w_logit:.2f}": clip(sig(w_logit * logit(p_lr)
                                             + (1 - w_logit) * logit(p_hgb))),
    }


def iso_map(p_fit, y_fit, p_apply):
    ir = IsotonicRegression(y_min=PRED_MIN, y_max=PRED_MAX, out_of_bounds="clip")
    ir.fit(np.clip(p_fit, PRED_MIN, PRED_MAX), y_fit)
    return np.clip(ir.predict(np.clip(p_apply, PRED_MIN, PRED_MAX)), PRED_MIN, PRED_MAX)


def run_main(df, key, feats, out):
    X = df[feats].to_numpy(float)
    y = df["y"].to_numpy(int)
    d = df["date"]
    fit = (d < FIT_END).to_numpy()
    tail = ((d >= FIT_END) & (d < CAL_END)).to_numpy()
    cfit = ((d >= FIT_END) & (d < CAL_FIT_END)).to_numpy()
    ceval = ((d >= CAL_FIT_END) & (d < CAL_END)).to_numpy()
    sw = recency_weights(d, d.max(), HALF_LIFE_DAYS)
    sw_fit = None if sw is None else np.asarray(sw)[fit]

    sc = StandardScaler().fit(X[fit], sample_weight=sw_fit)
    Xs = sc.transform(X)
    lr, c = fit_lr(Xs[fit], y[fit], sw_fit)
    hgb_params, hgb_cv = tune_hgb(Xs[fit], y[fit], sw_fit)
    hgb = fit_hgb(Xs[fit], y[fit], sw_fit, hgb_params)
    o_lr, o_hgb, o_y = oof_preds(X[fit], y[fit], sw_fit, hgb_params)
    w_prob, w_logit = fit_weights(o_lr, o_hgb, o_y)
    print(f"[{key}] C={c} hgb={hgb_params} (cv ll {hgb_cv:.4f}) "
          f"w_prob={w_prob} w_logit={w_logit} "
          f"oof ll lr={log_loss(o_y, clip(o_lr)):.4f} hgb={log_loss(o_y, clip(o_hgb)):.4f}")

    p_lr = lr.predict_proba(Xs)[:, 1]
    p_hgb = hgb.predict_proba(Xs)[:, 1]
    cands = candidates(p_lr, p_hgb, w_prob, w_logit)
    res = {"C": c, "hgb_params": hgb_params, "hgb_cv_ll": hgb_cv,
           "w_prob_lr": w_prob, "w_logit_lr": w_logit,
           "n_fit": int(fit.sum()), "n_tail": int(tail.sum()),
           "n_cal_fit": int(cfit.sum()), "n_cal_eval": int(ceval.sum()),
           "oof": {"lr": float(log_loss(o_y, clip(o_lr))),
                   "hgb": float(log_loss(o_y, clip(o_hgb)))},
           "raw_tail": {}, "honest": {}}
    yt, ye = y[tail], y[ceval]
    base_raw = cands["lr"][tail]
    base_hon = iso_map(cands["lr"][cfit], y[cfit], cands["lr"][ceval])
    for name, p in cands.items():
        r = mets(yt, p[tail])
        r["gate_vs_lr"] = boot_gate(yt, p[tail], base_raw) if name != "lr" else None
        res["raw_tail"][name] = r
        ph = iso_map(p[cfit], y[cfit], p[ceval])
        h = mets(ye, ph)
        h["gate_vs_lr"] = boot_gate(ye, ph, base_hon) if name != "lr" else None
        res["honest"][name] = h
    out[key] = res
    return hgb_params


def run_backtests(df, key, feats, hgb_params, out):
    bts = {}
    y_all = df["y"].to_numpy(int)
    for label, league, year in (("worlds_2025", "WLDs", 2025), ("msi_2026", "MSI", 2026)):
        ev = df[(df["league"] == league) & (df["date"].dt.year == year)]
        if len(ev) == 0:
            continue
        cutoff = ev["date"].min()
        pre = (df["date"] < cutoff).to_numpy()
        team_year_cut = team_year_regions(appearances_from_features(df), cutoff=cutoff)
        off_cut = fit_offsets(df, team_year_cut, cutoff=cutoff)["offsets_elo"]
        dfo = df.copy()
        dfo["elo_diff_adj"] = apply_offsets(dfo, off_cut, team_year_cut)
        X = dfo[feats].to_numpy(float)
        sw = recency_weights(df["date"], cutoff, HALF_LIFE_DAYS)
        sw_pre = None if sw is None else np.asarray(sw)[pre]
        sc = StandardScaler().fit(X[pre], sample_weight=sw_pre)
        Xs = sc.transform(X)
        lr, _ = fit_lr(Xs[pre], y_all[pre], sw_pre)
        hgb = fit_hgb(Xs[pre], y_all[pre], sw_pre, hgb_params)
        o_lr, o_hgb, o_y = oof_preds(X[pre], y_all[pre], sw_pre, hgb_params)
        w_prob, w_logit = fit_weights(o_lr, o_hgb, o_y)
        idx = ev.index.to_numpy()
        cands = candidates(lr.predict_proba(Xs[idx])[:, 1],
                           hgb.predict_proba(Xs[idx])[:, 1], w_prob, w_logit)
        y = y_all[idx]
        r = {"cutoff": str(cutoff.date()), "n": int(len(idx)),
             "w_prob_lr": w_prob, "w_logit_lr": w_logit, "models": {}}
        for name, p in cands.items():
            m = mets(y, p)
            m["gate_vs_lr"] = boot_gate(y, p, cands["lr"]) if name != "lr" else None
            r["models"][name] = m
        bts[label] = r
        print(f"[{key}] backtest {label}: n={len(idx)} "
              + " ".join(f"{k}={v['log_loss']:.4f}" for k, v in r["models"].items()))
    out[key]["backtests"] = bts


def md_table(rows):
    lines = ["| model | n | acc | log-loss | Brier | Δ LL vs LR [95% CI] | promotion gate | non-inferior |",
             "|---|---|---|---|---|---|---|---|"]
    for name, r in rows.items():
        g = r.get("gate_vs_lr")
        gs = ("—", "—", "—") if g is None else (
            f"{g['delta_ll']:+.4f} [{g['ci95'][0]:+.4f}, {g['ci95'][1]:+.4f}]",
            "pass" if g["promotion_pass"] else "fail",
            "yes" if g["noninferior"] else "no")
        lines.append(f"| {name} | {r['n']} | {r['accuracy']:.3f} | {r['log_loss']:.4f} | "
                     f"{r['brier']:.4f} | {gs[0]} | {gs[1]} | {gs[2]} |")
    return "\n".join(lines)


def main():
    df = pd.read_csv(os.path.join(PROC, "features.csv"), parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    if "elo_diff_adj" not in df.columns:
        raise SystemExit("features.csv lacks elo_diff_adj: run src/region_offsets.py first")
    print(f"loaded {len(df)} games, {df['date'].min().date()} -> {df['date'].max().date()}")
    out = {"fit_end": FIT_END, "cal_fit_end": CAL_FIT_END, "cal_end": CAL_END,
           "half_life_days": HALF_LIFE_DAYS, "n_boot": N_BOOT}
    for key, feats in (("full", FULL_FEATURES), ("nodraft", NODRAFT_FEATURES)):
        params = run_main(df, key, feats, out)
        run_backtests(df, key, feats, params, out)
    os.makedirs(REPORTS, exist_ok=True)
    with open(os.path.join(REPORTS, "blend_lr_hgb_test.json"), "w") as f:
        json.dump(out, f, indent=2)
    md = ["# LR + gradient boosting blend test (offline)", "",
          f"Fit < {FIT_END}; raw tail {FIT_END}..{CAL_END}; honest = isotonic fit "
          f"{FIT_END}..{CAL_FIT_END}, graded {CAL_FIT_END}..{CAL_END}. "
          "Promotion gate = gain >= 0.002 and CI excludes 0.", ""]
    for key in ("full", "nodraft"):
        r = out[key]
        md += [f"## {key}", "",
               f"C={r['C']}, HGB={r['hgb_params']}, CV blend weight on LR: "
               f"prob {r['w_prob_lr']}, logit {r['w_logit_lr']}", "",
               "### Raw, whole tail", "", md_table(r["raw_tail"]), "",
               "### Honest calibrated (untouched September slice)", "",
               md_table(r["honest"]), ""]
        for label, bt in r.get("backtests", {}).items():
            md += [f"### Backtest {label} (cutoff {bt['cutoff']})", "",
                   md_table(bt["models"]), ""]
    with open(os.path.join(REPORTS, "blend_lr_hgb_test.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("wrote reports/blend_lr_hgb_test.json and reports/blend_lr_hgb_test.md")


if __name__ == "__main__":
    main()
