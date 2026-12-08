"""Score the live v2 model (model/live_v2.json) from a game state, exactly as
the app's src/model/liveV2.ts does. Used for the TS parity cases and by hand:

    py -3.13 src\\live_v2_predict.py --pre 0.6 --min 24 --gold 2.5 --towers 2 --baron-buff 1
"""
import argparse
import json
import math
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ["gold_k", "towers", "inhibs_down", "drakes", "soul_point", "soul",
        "elder_buff", "baron_buff", "barons"]


def load(path=None):
    with open(path or os.path.join(BASE, "model", "live_v2.json"), encoding="utf-8") as f:
        return json.load(f)


def predict(m, pre_p, minutes, state):
    """P(blue). state: dict of KEYS (blue minus red). None before min_minute."""
    if minutes < m["min_minute"]:
        return None
    lo, hi = m["tau"]["clip_min"]
    t = (min(max(minutes, lo), hi) - m["tau"]["center"]) / m["tau"]["scale"]
    c = dict(zip(m["names"], m["coef"]))
    pre_p = min(max(pre_p, 1e-6), 1 - 1e-6)
    x = dict(state, pre_logit=math.log(pre_p / (1 - pre_p)))
    z = m["intercept"] + c.get("_t", 0) * t + c.get("_t2", 0) * t * t
    for f in m["features"]:
        z += x.get(f, 0.0) * (c[f] + c[f + "_t"] * t + c[f + "_t2"] * t * t)
    return 1 / (1 + math.exp(-z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", type=float, required=True, help="pre-game P(blue)")
    ap.add_argument("--min", type=float, required=True, help="game minute")
    for k in KEYS:
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=0.0)
    a = vars(ap.parse_args())
    st = {k: a[k] for k in KEYS}
    p = predict(load(), a["pre"], a["min"], st)
    print("pre-game model (under 5 min)" if p is None else f"P(blue) = {p:.4f}")


if __name__ == "__main__":
    main()
