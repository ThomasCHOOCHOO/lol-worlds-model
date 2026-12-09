"""Gate test of extra soul/elder features vs live v2 (2026-12-09). Not shipped."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0,'src'); import train_live_v2 as T
from sklearn.linear_model import LogisticRegression
art=T.load_artifact('model/phone_artifacts.json')
df,_=T.build('data/live_v2',art)
df.to_pickle('/tmp/lv2/states.pkl')
y=df.y.to_numpy(int); tr=(df.date<T.FIT_END).to_numpy(); te=~tr; t=df.t_min.to_numpy()
def fit(feats):
    T.FEATS=feats; X,_=T.design(df); lr=LogisticRegression(C=1.0,max_iter=5000).fit(X[tr],y[tr]); return lr.predict_proba(X)[:,1], lr
base=["pre_logit"]+T.STATE
pb,_=fit(base)
variants={
 "+ elders count": base+["elders"],
 "soul by element": [f for f in base if f!="soul"]+["soul_"+x.lower() for x in T.SOUL_TYPES],
 "+ both": [f for f in base if f!="soul"]+T.SOUL_DETAIL,
 "no soul/soul point/elder (what if we ignored them)": [f for f in base if f not in ("soul","soul_point","elder_buff")],
}
for name,feats in variants.items():
    pv,lr=fit(feats)
    for lab,m in (("all minutes >=10",te&(t>=10)),("after soul exists (test)",te&(df[[c for c in df.columns if c.startswith('soul_')]].abs().sum(1)>0).to_numpy()|te&(df.soul!=0).to_numpy())):
        g,ci=T.boot_ci(df[m],pb[m],pv[m])
        print(f"{name:50s} {lab:26s} n={m.sum():6d} gain {g:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}]")
    if name=="+ both":
        c=dict(zip(_names:=T.design(df)[1], lr.coef_[0]))
        for f in T.SOUL_DETAIL: print("   ",f, " ".join("%+.2f"%(c[f]+c[f+'_t']*T.tau(mn)+c[f+'_t2']*T.tau(mn)**2) for mn in (25,30,35)))
T.FEATS=base
