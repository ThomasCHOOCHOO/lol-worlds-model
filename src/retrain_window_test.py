"""Gate test for a full retrain: shipped fit/cal windows vs windows shifted to the newest data,
both scored on games after 2026-10-16 (unseen by either). Usage: python src/retrain_window_test.py <repo_root>"""
import sys, os, numpy as np, pandas as pd
root = sys.argv[1]; sys.path.insert(0, os.path.join(root, "src"))
import train as T
from model_utils import IsotonicCalibrated
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
df = pd.read_csv(os.path.join(root, "data/processed/features.csv"), parse_dates=["date"]).sort_values("date").reset_index(drop=True)
test = (df.date >= "2026-10-17").to_numpy()
t_now = pd.Timestamp("2026-10-16 23:59")
y = df.y.to_numpy(int)
def fit(feats, fit_end, cal_end, force_lr):
    X = df[feats].to_numpy(float)
    fm = (df.date < fit_end).to_numpy(); cm = ((df.date >= fit_end) & (df.date < cal_end)).to_numpy()
    sw = T.recency_weights(df.date, t_now, T.HALF_LIFE_DAYS); swf = None if sw is None else sw[fm]
    sc = StandardScaler().fit(X[fm], sample_weight=swf); Xs = sc.transform(X)
    name, model, _ = T.fit_winner(Xs[fm], y[fm], Xs[cm], y[cm], swf, force_lr=force_lr)
    cal = IsotonicCalibrated(model).fit(Xs[cm], y[cm])
    return name, np.clip(cal.predict_proba(Xs[test])[:, 1], 1e-3, 1 - 1e-3)
rng = np.random.default_rng(0); yt = y[test]; wl = (df.league[test] == "WLDs").to_numpy() if "league" in df else None
print("test games", test.sum(), "date", df.date[test].min(), df.date[test].max())
for key, feats in (("nodraft", T.NODRAFT_FEATURES), ("full", T.FULL_FEATURES)):
    na, pa = fit(feats, "2026-07-01", "2026-10-01", key == "nodraft")
    nb, pb = fit(feats, "2026-07-17", "2026-10-17", key == "nodraft")
    la = -(yt*np.log(pa)+(1-yt)*np.log(1-pa)); lb = -(yt*np.log(pb)+(1-yt)*np.log(1-pb))
    d = la - lb; bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    print(f"[{key}] shipped-window {na} ll={la.mean():.4f} | shifted {nb} ll={lb.mean():.4f} | gain={d.mean():+.4f} CI [{np.percentile(bs,2.5):+.4f},{np.percentile(bs,97.5):+.4f}] acc {((pa>.5)==yt).mean():.3f}/{((pb>.5)==yt).mean():.3f}")
