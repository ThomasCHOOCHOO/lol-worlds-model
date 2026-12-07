"""v1.3.9 ratings-only patch: shipped v1.3.8 artifact, team elo_raw/form/eg_gold from the Dec 6 full rebuild.
elo = elo_raw + existing roster_delta (v1.3.8 precedent). Models, calibration, champ power untouched."""
import sys, json, joblib
from datetime import datetime, timezone
shipped, snaps, fresh_export, out = sys.argv[1:5]
a = json.load(open(shipped)); s = joblib.load(snaps); f = json.load(open(fresh_export))
el, fo, eg = s["elo"], s["form"], s["eg_gold"]
ch = []; upd = 0
for t, v in a["teams"].items():
    if t in el:
        old = v["elo_raw"]; v["elo_raw"] = round(float(el[t]), 2); v["elo"] = round(v["elo_raw"] + v["roster_delta"], 2)
        if t in fo: v["form"] = round(float(fo[t]), 4)
        if t in eg: v["eg_gold"] = round(float(eg[t]), 1)
        upd += 1; ch.append((t, old, v["elo_raw"]))
added = []
for t, v in f["teams"].items():
    if t not in a["teams"]:
        a["teams"][t] = {k: v[k] for k in ("elo", "elo_raw", "roster_delta", "form", "eg_gold", "turnover_2025_2026", "roster_2025", "roster_2026") if k in v}
        added.append(t)
a["model_version"] = "1.3.9"; a["snapshot_date"] = str(s["as_of"])[:10]
a["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
json.dump(a, open(out, "w"), separators=(",", ":"), ensure_ascii=False)
ch.sort(key=lambda x: -abs(x[2] - x[1]))
print("updated", upd, "added", len(added), added)
for t, o, n in ch[:12]: print(f"{t:30s} {o:8.2f} -> {n:8.2f} ({n-o:+.1f})")
