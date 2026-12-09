"""Soul/elder facts from Leaguepedia timelines (reports/live_v2.md, 2026-12-09).
Run from the repo root with data/live_v2/ filled (see train_live_v2.py)."""
import pandas as pd, numpy as np
ev=pd.read_csv('data/live_v2/objective_timers.csv',low_memory=False,usecols=['oe_gameid','event_type','event_subtype','side','game_time_s','winner','team'])
f=pd.read_csv('data/live_v2/objective_firsts.csv',usecols=['oe_gameid','validation'])
bad=set(f.loc[f.validation.fillna('').str.contains('chronobreak|replayed'),'oe_gameid'])
ev=ev[~ev.oe_gameid.isin(bad)&ev.event_type.isin(['DRAGON','ELDER'])&ev.side.isin(['blue','red'])].sort_values(['oe_gameid','game_time_s'])
ok=bad_rule=elder_before=n=0; rows=[]
for g,d in ev.groupby('oe_gameid'):
    cnt={'blue':0,'red':0}; soul=None; soul_t=None; soul_type=None
    elders=[]
    for typ,sub,side,t,win,team in d[['event_type','event_subtype','side','game_time_s','winner','team']].itertuples(index=False):
        inferred_elder = soul is not None
        if inferred_elder != (typ=='ELDER'):
            bad_rule+=1
            if typ=='ELDER': elder_before+=1
        else: ok+=1
        if typ=='DRAGON' and soul is None:
            cnt[side]+=1
            if cnt[side]==4: soul, soul_t, soul_type = side, t, sub
        if typ=='ELDER': elders.append((side,t))
    w=d.winner.iloc[0]; blue_team=d.loc[d.side=='blue','team']
    n+=1
    if soul:
        st=d.loc[d.side==soul,'team'].iloc[0]
        rows.append(dict(g=g,soul_min=soul_t/60,soul_type=soul_type,soul_won=int(st==w),n_elder=len(elders),
          first_elder_soul_team=(int(elders[0][0]==soul) if elders else np.nan),
          first_elder_team_won=(int(d.loc[d.side==elders[0][0],'team'].iloc[0]==w) if elders else np.nan)))
print(f"games {n}; dragon events matching 'after soul = elder' rule: {ok}/{ok+bad_rule} ({bad_rule} mismatches, {elder_before} elders before any soul)")
r=pd.DataFrame(rows); print("games with soul:",len(r), "soul team win rate %.3f"%r.soul_won.mean())
print(r.groupby(pd.cut(r.soul_min,[0,20,25,30,35,99])).soul_won.agg(['mean','size']).round(3))
print(r.groupby('soul_type').soul_won.agg(['mean','size']).round(3))
e=r.dropna(subset=['first_elder_team_won']); print("games with elder:",len(e),"first elder taker wins %.3f"%e.first_elder_team_won.mean(), "soul team took first elder %.3f"%e.first_elder_soul_team.mean())
print("soul team win when other team took first elder: %.3f (n=%d)"%(e[e.first_elder_soul_team==0].soul_won.mean(), (e.first_elder_soul_team==0).sum()))
