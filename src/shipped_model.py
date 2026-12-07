"""The shipped model, read from model/phone_artifacts.json.

The phone artifact is the single source of truth for what is live: the same
coefficients, scalers, calibration maps and region offsets the app scores
with. The CLI (src/predict.py) loads its models from here instead of a
pickled model.joblib, so the CLI and the app cannot drift apart again (the
old model.joblib was the initial-commit bundle and crashed on form_diff).

The math mirrors the app's src/model/predict.ts exactly:
  z = intercept + sum(coef_i * (x_i - mean_i) / scale_i)
  p_raw = sigmoid(z)
  p = isotonic map: clip p_raw to [x_min, x_max], linear interpolation over
      (xs, ys) with bisect_right semantics, clip to [1e-6, 1 - 1e-6]

load_shipped_bundle() returns a dict shaped like the old model.joblib bundle
(model_full/nodraft, scaler_full/nodraft, features_full/nodraft, fit_end,
cal_end), so predict.py's code path is unchanged.
"""
import json
import os

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT_PATH = os.path.join(BASE, "model", "phone_artifacts.json")

CAL_CLIP = 1e-6  # the app's final clip (predict.ts isotonicCalibrate)


def artifact_path():
    return os.environ.get("ARTIFACTS_PATH", ARTIFACT_PATH)


def load_artifact(path=None):
    with open(path or artifact_path(), encoding="utf-8") as f:
        return json.load(f)


def calibrate(p_raw, cal):
    """Vectorised app isotonic map (np.interp == the app's bisect_right interp
    for strictly increasing xs; repeated xs take the right-most y, as bisect_right
    does)."""
    p = np.clip(np.asarray(p_raw, dtype=float), cal["x_min"], cal["x_max"])
    xs = np.asarray(cal["xs"], dtype=float)
    ys = np.asarray(cal["ys"], dtype=float)
    out = np.empty_like(p)
    for i, v in enumerate(p.ravel()):
        if v <= xs[0]:
            y = ys[0]
        elif v >= xs[-1]:
            y = ys[-1]
        else:
            j = int(np.searchsorted(xs, v, side="right")) - 1
            x0, x1, y0, y1 = xs[j], xs[j + 1], ys[j], ys[j + 1]
            y = y0 + (v - x0) * (y1 - y0) / (x1 - x0) if x1 > x0 else y0
        out.ravel()[i] = y
    return np.clip(out, CAL_CLIP, 1 - CAL_CLIP)


class JsonScaler:
    def __init__(self, m):
        self.mean_ = np.asarray(m["scaler_mean"], dtype=float)
        self.scale_ = np.asarray(m["scaler_scale"], dtype=float)

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_


class JsonCalibratedLR:
    """Standardised-input LR + isotonic map, exactly as the app scores it."""

    def __init__(self, m, calibration_key="calibration"):
        self.coef_ = np.asarray(m["coef"], dtype=float)
        self.intercept_ = float(m["intercept"])
        self.calibration = m[calibration_key]

    def predict_raw(self, Xs):
        z = np.asarray(Xs, dtype=float) @ self.coef_ + self.intercept_
        return 1.0 / (1.0 + np.exp(-z))

    def predict_proba(self, Xs):
        p = calibrate(self.predict_raw(Xs), self.calibration)
        return np.column_stack([1 - p, p])


def bundle_from_artifact(art):
    bundle = {"source": "phone_artifacts.json",
              "model_version": art["model_version"],
              "snapshot_date": art.get("snapshot_date")}
    for key in ("full", "nodraft"):
        m = art["models"][key]
        bundle[f"features_{key}"] = list(m["features"])
        bundle[f"scaler_{key}"] = JsonScaler(m)
        bundle[f"model_{key}"] = JsonCalibratedLR(m)
    period = art.get("metrics", {}).get("holdout_period") or [None, None]
    bundle["fit_end"], bundle["cal_end"] = period[0], period[1]
    return bundle


def shipped_offsets(art):
    """(offsets_elo, team_region) as the app applies them."""
    offsets = (art.get("region_offsets") or {}).get("offsets_elo") or {}
    team_region = {t: v.get("region") for t, v in art["teams"].items() if v.get("region")}
    return offsets, team_region


def load_shipped_bundle(path=None):
    art = load_artifact(path)
    return bundle_from_artifact(art), art
