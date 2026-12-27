"""One command to update the model: pull data, build features, test a
retrain against the shipping gate, export, and hand the file to the app.

    py -3.13 src\\pipeline.py                 # the normal run
    py -3.13 src\\pipeline.py --to-app        # ...and copy the new file into the app repo
    py -3.13 src\\pipeline.py --csv C:\\Users\\thoma\\Downloads\\2026.csv
                                              # use a CSV you downloaded yourself (any season)
    py -3.13 src\\pipeline.py --promote-model # ship new coefficients IF the gate passes

What it does, in order:
  1. PULL     download the Oracle's Elixir 2026 CSV (Google Drive). If Drive
              says "quota exceeded", it keeps the CSV you already have and
              tells you; or pass --csv with a file you downloaded by hand.
  2. BUILD    build_features.py + region_offsets.py in a scratch copy
              (data/work/<time>/). Nothing in model/ is touched while building.
  3. GATE     shipped coefficients vs a retrain on the newest data, both
              scored on games the shipped artifact never saw (after its
              snapshot date). Pass = log-loss gain >= 0.002 AND the 95%
              bootstrap CI excludes 0, for BOTH the pre-draft and draft model.
  4. EXPORT   if there are new games: new ratings (Elo, form, early-game gold,
              champion power/comfort, blue edge, team regions) go into the
              shipped artifact; coefficients, calibration, region offsets and
              live models stay exactly as shipped. Patch version bump.
              With --promote-model AND a passing gate: new coefficients,
              calibration and region offsets too (minor version bump).
  5. CHECK    the CLI (src/predict.py) and the app's math must agree to 1e-9
              on sample matchups, or nothing is written.
  6. APP      --to-app copies model/phone_artifacts.json into
              ../lol-predictor-app/src/data/. Nothing goes live until that
              change is committed and pushed to the app's main branch.

Writes: model/phone_artifacts.json, model/snapshots.joblib (and, on a
promotion, model/region_offsets.json + model/metrics.json), reports/pipeline_last_run.md,
a line in reports/refresh_log.md. Exit code 0 = ok (including "nothing new"),
1 = failed (model/ unchanged).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from region_offsets import season_csvs  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "src")
MODEL_DIR = os.path.join(BASE, "model")
RAW_DIR = os.path.join(BASE, "data", "raw")
WORK_ROOT = os.path.join(BASE, "data", "work")
ARTIFACT = os.path.join(MODEL_DIR, "phone_artifacts.json")
SNAPSHOTS = os.path.join(MODEL_DIR, "snapshots.joblib")
REPORT = os.path.join(BASE, "reports", "pipeline_last_run.md")
RUN_LOG = os.path.join(BASE, "reports", "refresh_log.md")
DEFAULT_APP = os.path.join(os.path.dirname(BASE), "lol-predictor-app")

DRIVE_FILE_ID_2026 = "1hnpbrUpBMS1TZI7IovfpKeZfWJH1Aptm"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"}

GATE_MIN_GAIN = 0.002
GATE_MIN_GAMES = 200
CAL_DAYS = 92        # shipped: fit < Jul 1, calibrate Jul 1 .. Oct 1
HONEST_FIT_DAYS = 62  # shipped honest map: Jul 1 .. Aug 31
N_BOOT = 4000

lines = []  # report lines


def say(msg=""):
    print(msg, flush=True)
    lines.append(msg)


# ---------------------------------------------------------------- 1. pull
def max_game_date(csv_path):
    latest = None
    with open(csv_path, encoding="utf-8", errors="replace") as f:
        header = f.readline()
        if not header.startswith("gameid"):
            raise ValueError(f"{csv_path} is not an Oracle's Elixir CSV (bad header)")
        didx = header.rstrip("\n").split(",").index("date")
        for line in f:
            parts = line.split(",", didx + 1)
            if len(parts) > didx and parts[didx]:
                d = parts[didx].strip()[:10]
                if not latest or d > latest:
                    latest = d
    return latest


def download_2026(dest):
    """(ok, reason). Drive often answers 'quota exceeded' for this file."""
    import requests
    s = requests.Session()
    s.headers.update(UA)
    for base, params in (
            ("https://drive.usercontent.google.com/download",
             {"id": DRIVE_FILE_ID_2026, "export": "download", "confirm": "t"}),
            ("https://drive.google.com/uc",
             {"export": "download", "id": DRIVE_FILE_ID_2026, "confirm": "t"})):
        try:
            with s.get(base, params=params, timeout=300, stream=True) as r:
                if "text/html" in r.headers.get("content-type", ""):
                    body = r.text[:2000]
                    if "uota" in body or "can't view or download" in body:
                        return False, "Google Drive quota exceeded for the 2026 file"
                    continue
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        if chunk:
                            f.write(chunk)
            with open(dest, encoding="utf-8", errors="replace") as f:
                if f.read(6) == "gameid":
                    return True, "downloaded"
        except Exception as e:  # noqa: BLE001
            say(f"  download attempt failed ({base[:40]}...): {e}")
    return False, "download failed (network or Drive block)"


def install_csv(src_csv, reason):
    """Install as data/raw/<year>.csv, the year being that of its newest game."""
    year = max_game_date(src_csv)[:4]
    dest = os.path.join(RAW_DIR, f"{year}.csv")
    if os.path.exists(dest):
        backup = os.path.join(RAW_DIR, f"{year}_backup_{max_game_date(dest)}.csv")
        if not os.path.exists(backup):
            shutil.copy2(dest, backup)
            say(f"  backed up the old CSV to data/raw/{os.path.basename(backup)}")
    shutil.copy2(src_csv, dest)
    say(f"  installed new {year}.csv ({reason})")


def pull(args):
    say("## 1. Pull data")
    os.makedirs(RAW_DIR, exist_ok=True)
    for y in ("2024", "2025"):
        if not os.path.exists(os.path.join(RAW_DIR, f"{y}.csv")):
            say(f"  data/raw/{y}.csv missing: running download_data.py")
            run([sys.executable, os.path.join(SRC, "download_data.py")], BASE)
    cur = os.path.join(RAW_DIR, "2026.csv")
    have = max_game_date(cur) if os.path.exists(cur) else None
    if args.csv:
        latest = max_game_date(args.csv)
        install_csv(args.csv, f"--csv, games through {latest}")
    elif args.no_download:
        say("  --no-download: using the CSV already in data/raw")
    else:
        tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        tmp.close()
        ok, reason = download_2026(tmp.name)
        if ok:
            latest = max_game_date(tmp.name)
            if not have or latest > have:
                install_csv(tmp.name, f"games through {latest}")
            else:
                say(f"  downloaded file has nothing newer than {have}; kept yours")
        else:
            say(f"  could not download: {reason}.")
            say("  Fix: download it in your browser (oracleselixir.com/tools/downloads), then run")
            say("    py -3.13 src\\pipeline.py --csv \"$HOME\\Downloads\\<file>.csv\"")
            say("  Continuing with the CSV you already have.")
        os.remove(tmp.name)
    if not os.path.exists(cur):
        raise SystemExit("data/raw/2026.csv missing; pass --csv <path>")
    newest = season_csvs(RAW_DIR)[-1]
    latest = max_game_date(newest)
    say(f"  data/raw/{os.path.basename(newest)} has games through {latest}")
    if not args.csv and datetime.now().year > 2026:
        say("  Note: only the 2026 file downloads by itself. For newer games pass --csv <file>.")
    return latest


# ---------------------------------------------------------------- 2. build
def run(cmd, cwd, env_extra=None):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env.update(env_extra or {})
    t0 = time.time()
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if p.returncode != 0:
        print(p.stdout[-3000:], p.stderr[-3000:], sep="\n")
        raise RuntimeError(f"{os.path.basename(cmd[1])} failed (exit {p.returncode})")
    say(f"  {os.path.basename(cmd[1])} ok ({time.time() - t0:.0f}s)")
    return p.stdout


def make_work():
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    work = os.path.join(WORK_ROOT, stamp)
    shutil.copytree(SRC, os.path.join(work, "src"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(MODEL_DIR, os.path.join(work, "model"),
                    ignore=shutil.ignore_patterns("history", "phone_artifacts_*"))
    os.makedirs(os.path.join(work, "data", "processed"), exist_ok=True)
    # keep only the 3 newest work dirs
    old = sorted(d for d in os.listdir(WORK_ROOT) if re.fullmatch(r"\d{8}-\d{6}", d))[:-3]
    for d in old:
        shutil.rmtree(os.path.join(WORK_ROOT, d), ignore_errors=True)
    return work


def build(work):
    say("\n## 2. Build features (scratch copy: data/work/" + os.path.basename(work) + ")")
    env = {"LOL_RAW_DIR": RAW_DIR}
    run([sys.executable, os.path.join(work, "src", "build_features.py")], work, env)
    run([sys.executable, os.path.join(work, "src", "region_offsets.py")], work, env)
    return load_work(work)


def load_work(work):
    df = pd.read_csv(os.path.join(work, "data", "processed", "features.csv"),
                     parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    snaps = joblib.load(os.path.join(work, "data", "processed", "snapshots.joblib"))
    with open(os.path.join(work, "model", "region_offsets.json"), encoding="utf-8") as f:
        offsets_file = json.load(f)
    say(f"  {len(df)} games, {df.date.min().date()} to {df.date.max().date()}; "
        f"ratings as of {str(snaps['as_of'])[:10]}")
    return df, snaps, offsets_file


# ---------------------------------------------------------------- 3. gate
def windows_ending(cal_end):
    cal_end = pd.Timestamp(cal_end).normalize()
    fit_end = cal_end - pd.Timedelta(days=CAL_DAYS)
    cal_fit_end = fit_end + pd.Timedelta(days=HONEST_FIT_DAYS)
    return str(fit_end.date()), str(cal_fit_end.date()), str(cal_end.date())


def json_predict(df, m, elo_adj):
    from shipped_model import JsonCalibratedLR, JsonScaler
    X = np.column_stack([elo_adj if f == "elo_diff_adj" else df[f].to_numpy(float)
                         for f in m["features"]])
    return JsonCalibratedLR(m).predict_proba(JsonScaler(m).transform(X))[:, 1]


def fit_candidate(df, team_year, cal_end_date):
    """Retrain like train.py, with windows ending at cal_end_date and region
    offsets fit only on games before it (no peeking at the test games)."""
    import train as T
    from model_utils import IsotonicCalibrated
    from region_offsets import apply_offsets, fit_offsets
    from sklearn.preprocessing import StandardScaler
    fit_end, _, cal_end = windows_ending(cal_end_date)
    off = fit_offsets(df, team_year, cutoff=cal_end)["offsets_elo"]
    adj = np.asarray(apply_offsets(df, off, team_year), dtype=float)
    fm = (df.date < fit_end).to_numpy()
    cm = ((df.date >= fit_end) & (df.date < cal_end)).to_numpy()
    y = df.y.to_numpy(int)
    sw = T.recency_weights(df.date, pd.Timestamp(cal_end), T.HALF_LIFE_DAYS)
    swf = None if sw is None else sw[fm]
    out = {}
    for key, feats in (("nodraft", T.NODRAFT_FEATURES), ("full", T.FULL_FEATURES)):
        X = np.column_stack([adj if f == "elo_diff_adj" else df[f].to_numpy(float) for f in feats])
        sc = StandardScaler().fit(X[fm], sample_weight=swf)
        Xs = sc.transform(X)
        _, model, _ = T.fit_winner(Xs[fm], y[fm], Xs[cm], y[cm], swf, force_lr=True)
        cal = IsotonicCalibrated(model).fit(Xs[cm], y[cm])
        out[key] = np.clip(cal.predict_proba(Xs)[:, 1], 1e-6, 1 - 1e-6)
    return out, off, (fit_end, cal_end)


def gate(df, art, team_year, gate_from, min_games):
    from region_offsets import apply_offsets
    say("\n## 3. Shipping gate (shipped coefficients vs retrain on newest data)")
    test = (df.date >= gate_from).to_numpy()
    n = int(test.sum())
    res = {"gate_from": str(gate_from.date()), "n": n, "passed": False}
    if n < min_games:
        say(f"  only {n} games on/after {gate_from.date()} (need {min_games}): "
            "gate not run, shipped coefficients kept.")
        res["status"] = "skipped"
        return res
    off_s = art["region_offsets"]["offsets_elo"]
    adj_s = np.asarray(apply_offsets(df, off_s, team_year), dtype=float)
    cand, off_c, (fit_end, cal_end) = fit_candidate(df, team_year, gate_from)
    say(f"  test games: {n} ({gate_from.date()} to {df.date.max().date()}); "
        f"retrain windows: fit < {fit_end}, calibrate {fit_end} .. {cal_end}")
    y = df.y.to_numpy(int)[test]
    rng = np.random.default_rng(0)
    all_pass = True
    for key in ("nodraft", "full"):
        ps = np.clip(json_predict(df, art["models"][key], adj_s)[test], 1e-6, 1 - 1e-6)
        pc = cand[key][test]
        ls = -(y * np.log(ps) + (1 - y) * np.log(1 - ps))
        lc = -(y * np.log(pc) + (1 - y) * np.log(1 - pc))
        d = ls - lc
        boots = np.array([d[rng.integers(0, n, n)].mean() for _ in range(N_BOOT)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        ok = d.mean() >= GATE_MIN_GAIN and lo > 0
        all_pass &= ok
        res[key] = {"shipped_ll": float(ls.mean()), "retrain_ll": float(lc.mean()),
                    "gain": float(d.mean()), "ci": [float(lo), float(hi)], "pass": bool(ok)}
        say(f"  {key:8s} shipped ll {ls.mean():.4f} | retrain ll {lc.mean():.4f} | "
            f"gain {d.mean():+.4f} CI [{lo:+.4f}, {hi:+.4f}] -> {'PASS' if ok else 'FAIL'}")
    res["passed"] = bool(all_pass)
    res["status"] = "passed" if all_pass else "failed"
    say(f"  gate {'PASSED' if all_pass else 'FAILED'} (needs gain >= {GATE_MIN_GAIN} and CI > 0 "
        "for both models)")
    return res


# ---------------------------------------------------------------- 4. export
def bump(version, part):
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", version)
    a, b, c = map(int, m.groups())
    return f"{a}.{b + 1}.0" if part == "minor" else f"{a}.{b}.{c + 1}"


def splice_ratings(art, snaps, offsets_file):
    """Fresh data snapshot into the shipped artifact; models untouched."""
    art = json.loads(json.dumps(art))
    team_year = offsets_file.get("team_region", {})
    upd, added, regions = 0, [], 0
    teams = art["teams"]
    for t, elo in snaps["elo"].items():
        rec = teams.get(t)
        if rec is None:
            rec = teams[t] = {"elo": 0.0, "elo_raw": 0.0, "roster_delta": 0.0,
                              "form": 0.5, "eg_gold": 0.0, "region": None,
                              "turnover_2025_2026": None, "roster_2025": [], "roster_2026": []}
            added.append(t)
        else:
            upd += 1
        rec["elo_raw"] = round(float(elo), 2)
        rec["elo"] = round(rec["elo_raw"] + float(rec.get("roster_delta") or 0.0), 2)
        rec["form"] = round(float(snaps["form"].get(t, 0.5)), 4)
        rec["eg_gold"] = round(float(snaps["eg_gold"].get(t, 0.0)), 1)
        r = team_year.get(t) or snaps.get("team_region", {}).get(t)
        if r and rec.get("region") != r:
            rec["region"] = r
            regions += 1
    tables = {p: {k.lower(): round(float(v), 4) for k, v in tbl.items()}
              for p, tbl in snaps.get("champ_power_by_patch", {}).items()}
    cur = snaps.get("current_patch")
    art["blue_edge"] = round(float(snaps["blue_edge"]), 4)
    art["current_patch"] = cur
    art["recent_patches"] = sorted(tables)
    art["champion_power_by_patch"] = tables
    art["champion_power"] = tables.get(cur) or {k.lower(): round(float(v), 4)
                                                for k, v in snaps["champ_power"].items()}
    art["champions"] = sorted(snaps["champ_power"].keys())
    comfort = {}
    for k, v in snaps["team_champ_comfort"].items():
        t, c = k.rsplit("||", 1)
        comfort.setdefault(t, {})[c.lower()] = round(float(v), 4)
    art["team_champion_comfort"] = comfort
    art["snapshot_date"] = str(snaps["as_of"])[:10]
    say(f"  ratings: {upd} teams updated, {len(added)} new, {regions} region fixes; "
        f"current patch {cur}")
    return art


def promote_models(art, work, df_latest):
    """Retrain on windows ending at the newest data and put the new
    coefficients, calibration and region offsets into the artifact."""
    import train as T
    from export_artifacts import honest_to_cal, model_to_json
    say("  promoting: retraining on windows ending at the newest data")
    fit_end, cal_fit_end, cal_end = windows_ending(df_latest + pd.Timedelta(days=1))
    run([sys.executable, os.path.join(work, "src", "train.py")], work,
        {"LOL_FIT_END": fit_end, "LOL_CAL_FIT_END": cal_fit_end, "LOL_CAL_END": cal_end})
    bundle = joblib.load(os.path.join(work, "model", "model.joblib"))
    df = pd.read_csv(os.path.join(work, "data", "processed", "features.csv"), parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    for key in ("full", "nodraft"):
        mj = model_to_json(bundle, key)
        hj, _ = T.honest_map_from_bundle(bundle, df, key, fit_end, cal_fit_end, cal_end)
        mj["calibration_honest"] = honest_to_cal(hj)
        art["models"][key] = mj
    with open(os.path.join(work, "model", "region_offsets.json"), encoding="utf-8") as f:
        offs = json.load(f)["offsets_elo"]
    art["region_offsets"]["offsets_elo"] = {r: round(float(v), 1) for r, v in offs.items()}
    art["region_offsets"]["fitted_regions"] = sorted(offs)
    with open(os.path.join(work, "model", "metrics.json"), encoding="utf-8") as f:
        met = json.load(f)
    art["backtests"] = {k: {"n": v["n"], "accuracy": round(v["accuracy"], 4),
                            "log_loss": round(v["log_loss"], 4), "note": v.get("note", "")}
                        for k, v in met.get("backtests", {}).items()}
    art.setdefault("metrics", {})["holdout_period"] = [fit_end, cal_end]
    art["metrics"]["holdout_n"] = met["full"]["n"]
    art["metrics"]["holdout_accuracy"] = round(met["full"]["accuracy"], 4)
    say(f"  new windows: fit < {fit_end}, calibrate {fit_end} .. {cal_end}; offsets {art['region_offsets']['offsets_elo']}")
    say("  note: live in-game models and calibration_table display are unchanged")
    return ["region_offsets.json", "metrics.json"]


# ---------------------------------------------------------------- 5. check
SAMPLE_GAMES = [
    ("Gen.G", "Bilibili Gaming", None),
    ("T1", "Karmine Corp", None),
    ("Hanwha Life Esports", "G2 Esports", None),
    ("FURIA", "LØS", None),
    ("T1", "Bilibili Gaming", (["Aatrox", "Vi", "Ahri", "Kai'Sa", "Renata Glasc"],
                               ["Gwen", "Xin Zhao", "Taliyah", "Senna", "Nautilus"],
                               ["Azir", "Kalista", "Neeko", "Rumble", "Sejuani"],
                               ["Yone", "Wukong", "Orianna", "Varus", "Rell"])),
    ("Cloud9", "Karmine Corp", (["Jax", "Skarner", "Hwei", "Caitlyn", "Milio"],
                                ["K'Sante", "Nocturne", "Sylas", "Jinx", "Lulu"],
                                ["Aurora", "Ambessa", "Corki", "Ziggs", "Leona"],
                                ["Smolder", "Ezreal", "Rakan", "Braum", "Alistar"])),
]


def app_math(art, blue, red, draft):
    """Plain-Python copy of the app's predict.ts (elo_raw, current patch)."""
    import math
    tb, tr = art["teams"][blue], art["teams"][red]
    off = art["region_offsets"]["offsets_elo"]
    f = {"elo_diff_adj": tb["elo_raw"] - tr["elo_raw"] + off.get(tb.get("region") or "", 0)
         - off.get(tr.get("region") or "", 0),
         "eg_gold_diff": tb["eg_gold"] - tr["eg_gold"], "blue_edge": art["blue_edge"]}
    if draft:
        table = art["champion_power_by_patch"][art["current_patch"]]
        pw = lambda cs: sum(table.get(c.lower(), 0.5) for c in cs)  # noqa: E731
        cf = lambda t, cs, fb: sum(art["team_champion_comfort"].get(t, {}).get(c.lower(), fb)  # noqa: E731
                                   for c in cs)
        bp, rp, bb, rb = draft
        f["d_power"] = pw(bp) - pw(rp)
        f["d_comfort"] = cf(blue, bp, tb["form"]) - cf(red, rp, tr["form"])
        f["ban_edge"] = pw(bb) - pw(rb)
    m = art["models"]["full" if draft else "nodraft"]
    z = m["intercept"] + sum((f[n] - mu) / s * c for n, mu, s, c in
                             zip(m["features"], m["scaler_mean"], m["scaler_scale"], m["coef"]))
    p = 1 / (1 + math.exp(-z))
    cal = m["calibration"]
    p = min(max(p, cal["x_min"]), cal["x_max"])
    xs, ys = cal["xs"], cal["ys"]
    if p <= xs[0]:
        out = ys[0]
    elif p >= xs[-1]:
        out = ys[-1]
    else:
        import bisect
        i = bisect.bisect_right(xs, p) - 1
        out = ys[i] + (p - xs[i]) * (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]) if xs[i + 1] > xs[i] else ys[i]
    return min(max(out, 1e-6), 1 - 1e-6)


def check():
    """CLI (predict.py, from the files on disk) vs app math. Returns max diff."""
    import importlib
    import predict
    importlib.reload(predict)
    bundle, snaps, cp = predict.load_bundle()
    with open(ARTIFACT, encoding="utf-8") as f:
        art = json.load(f)
    worst, rows = 0.0, []
    for blue, red, draft in SAMPLE_GAMES:
        if blue not in art["teams"] or red not in art["teams"]:
            continue
        dr = None
        if draft:
            known = [[c for c in side if predict.norm_champ(c, cp)] for side in draft]
            draft = tuple(known)
            dr = predict.draft_features(blue, red, *[[predict.norm_champ(c, cp) for c in s] for s in known],
                                        snaps, cp)
        p_cli, _ = predict.predict_game(blue, red, dr, bundle, snaps, cp)
        p_app = app_math(art, blue, red, draft)
        worst = max(worst, abs(p_cli - p_app))
        rows.append(f"  {blue} vs {red}{' +draft' if draft else ''}: {p_app:.4f}")
    missing = sum(1 for v in art["teams"].values() if not v.get("region"))
    return worst, rows, missing


# ---------------------------------------------------------------- main
def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, separators=(",", ":"), ensure_ascii=False)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", help="use this Oracle's Elixir CSV (any season) instead of downloading")
    ap.add_argument("--no-download", action="store_true", help="use data/raw as is")
    ap.add_argument("--gate-from", help="first day of the gate's test games "
                    "(default: the day after the shipped snapshot date)")
    ap.add_argument("--min-gate-games", type=int, default=GATE_MIN_GAMES)
    ap.add_argument("--promote-model", action="store_true",
                    help="ship new coefficients if the gate passes (ask Thomas first)")
    ap.add_argument("--force-export", action="store_true",
                    help="re-export ratings even with no new games (syncs champion data)")
    ap.add_argument("--reuse-work", metavar="DIR", help=argparse.SUPPRESS)
    ap.add_argument("--dry-run", action="store_true", help="build + gate only; write nothing to model/")
    ap.add_argument("--to-app", nargs="?", const=DEFAULT_APP, default=None, metavar="APP_DIR",
                    help="copy the new artifact into the app repo (default ../lol-predictor-app)")
    args = ap.parse_args(argv)

    started = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    say(f"# Pipeline run {started}")
    with open(ARTIFACT, encoding="utf-8") as f:
        art = json.load(f)
    say(f"shipped artifact: v{art['model_version']}, ratings as of {art['snapshot_date']}\n")

    pull(args)
    os.makedirs(WORK_ROOT, exist_ok=True)
    work = args.reuse_work or make_work()
    if args.reuse_work:
        say(f"\n## 2. Build features: reusing {work}")
        df, snaps, offsets_file = load_work(work)
    else:
        df, snaps, offsets_file = build(work)

    from region_offsets import load_team_year
    team_year = load_team_year(os.path.join(work, "model", "region_offsets.json"))
    gate_from = pd.Timestamp(args.gate_from) if args.gate_from else \
        pd.Timestamp(art["snapshot_date"]) + pd.Timedelta(days=1)
    g = gate(df, art, team_year, gate_from, args.min_gate_games)

    say("\n## 4. Export")
    new_date = str(snaps["as_of"])[:10]
    promote = args.promote_model and g["passed"]
    if args.promote_model and not g["passed"]:
        say("  --promote-model ignored: the gate did not pass. Coefficients stay as shipped.")
    elif g["passed"] and not args.promote_model:
        say("  The gate PASSED. To ship the new coefficients, rerun with --promote-model "
            "(model change: decide first).")
    if new_date <= art["snapshot_date"] and not (promote or args.force_export):
        say(f"  no games newer than {art['snapshot_date']}: nothing to export.")
        status = "noop"
    elif args.dry_run:
        say("  --dry-run: model/ not touched.")
        status = "dry-run"
    else:
        new_art = splice_ratings(art, snaps, offsets_file)
        extra = []
        if promote:
            extra = promote_models(new_art, work, df.date.max().normalize())
            new_art["model_version"] = bump(art["model_version"], "minor")
        else:
            new_art["model_version"] = bump(art["model_version"], "patch")
        new_art["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        # write, check, roll back on failure
        backups = {}
        targets = [ARTIFACT, SNAPSHOTS] + [os.path.join(MODEL_DIR, x) for x in extra]
        for pth in targets:
            backups[pth] = pth + ".bak"
            shutil.copy2(pth, backups[pth])
        try:
            write_json(ARTIFACT, new_art)
            joblib.dump(snaps, SNAPSHOTS)
            for x in extra:
                shutil.copy2(os.path.join(work, "model", x), os.path.join(MODEL_DIR, x))
            say("\n## 5. Check (CLI vs app math)")
            worst, rows, missing = check()
            for r in rows:
                say(r)
            say(f"  max |CLI - app| = {worst:.1e}; teams without a region: {missing}")
            if worst > 1e-9:
                raise RuntimeError(f"CLI and app math disagree by {worst:.2e}")
        except Exception:
            for pth, b in backups.items():
                shutil.copy2(b, pth)
            say("  FAILED: model/ restored to the shipped files.")
            raise
        finally:
            for b in backups.values():
                if os.path.exists(b):
                    os.remove(b)
        say(f"  wrote model/phone_artifacts.json v{new_art['model_version']} "
            f"(ratings as of {new_date}) and model/snapshots.joblib")
        status = "promoted" if promote else "ratings-refreshed"

        if args.to_app:
            say("\n## 6. App")
            dest = os.path.join(args.to_app, "src", "data", "phone_artifacts.json")
            if not os.path.isdir(os.path.dirname(dest)):
                say(f"  app folder not found at {args.to_app}; pass --to-app <path>")
            else:
                shutil.copy2(ARTIFACT, dest)
                say(f"  copied to {dest}. Not live until it is committed and pushed to the app's main.")

    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
        f.write("\n## Gate result (json)\n```json\n" + json.dumps(g, indent=1) + "\n```\n")
    with open(RUN_LOG, "a", encoding="utf-8") as f:
        gl = g["status"] if g["status"] == "skipped" else (
            f"{g['status']} (nodraft {g['nodraft']['gain']:+.4f}, full {g['full']['gain']:+.4f}, n={g['n']})")
        f.write(f"\n## {started} (src/pipeline.py)\n- status: {status}; data through {new_date}; gate {gl}\n")
    say(f"\nDONE: {status}. Report: reports/pipeline_last_run.md")
    print(f"PIPELINE_STATUS={status}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001
        print(f"\nPIPELINE FAILED: {e}")
        print("PIPELINE_STATUS=failed")
        sys.exit(1)
