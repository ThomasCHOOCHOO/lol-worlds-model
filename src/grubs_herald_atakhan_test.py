"""Gate test: grubs / heralds / Atakhan added to live v2 (2026-12-09). Not shipped.
Needs the state table from train_live_v2.build() pickled to /tmp/lv2/states.pkl."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,'src'); import train_live_v2 as T
from sklearn.linear_model import LogisticRegression
df=pd.read_pickle('/tmp/lv2/states.pkl')
y=df.y.to_numpy(int); tr=(df.date<T.FIT_END).to_numpy(); te=~tr; t=df.t_min.to_numpy()
def fit(feats):
    T.FEATS=feats; X,names=T.design(df); lr=LogisticRegression(C=1.0,max_iter=5000).fit(X[tr],y[tr]); return lr.predict_proba(X)[:,1], dict(zip(names,lr.coef_[0]))
base=["pre_logit"]+T.STATE
pb,_=fit(base)
for name,extra in (("grubs",["grubs"]),("heralds",["heralds"]),("atakhan",["atakhan"]),("all three",["grubs","heralds","atakhan"])):
    pv,c=fit(base+extra)
    out=[]
    for lab,m in (("10/15/20/25",te&np.isin(t,[10,15,20,25])),("every min>=10",te&(t>=10)),("min 5-20",te&(t>=5)&(t<20)),("min 20+",te&(t>=20))):
        g,ci=T.boot_ci(df[m],pb[m],pv[m]); out.append(f"{lab}: {g:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}]{' PASS' if g>=0.002 and ci[0]>0 else ''}")
    w=" ".join(f"{f}@15/25/35=" + "/".join("%+.2f"%(c[f]+c[f+'_t']*T.tau(mn)+c[f+'_t2']*T.tau(mn)**2) for mn in (15,25,35)) for f in extra)
    print(name, "|", " | ".join(out)); print("   ", w)
