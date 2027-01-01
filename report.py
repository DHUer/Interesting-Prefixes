import json
from pathlib import Path
import sys
from statistics import median

root = Path(sys.argv[1])
data = json.loads((root / "grid.json").read_text())
truth = {int(i) for i, t in data["truth"].items() if int(i) >= 8 and all(t)}
runs = [json.loads(p.read_text()) for p in root.glob("trial-*.json")]
assert len(data["grid"]) == 48
assert len(runs) == 144, "Incomplete full sweep"
assert len({(r["budget"], tuple(r["plan"])) for r in data["grid"]}) == 48
print("budget plan calls prefill hits TP FP FN median_ms min_ms max_ms")
for r in data["grid"]:
    y = set(r["selected"])
    times = [1000*t["seconds"] for t in runs if t["plan"] == r["plan"] and t["budget"] == r["budget"]]
    chosen = data["choices"][str(r["budget"])] == r["plan"]
    assert len(times) == 3, r
    assert all(all(t[k] == v for k,v in r.items()) for t in runs
               if t["plan"] == r["plan"] and t["budget"] == r["budget"])
    print(r["budget"], "".join(map(str,r["plan"]))+("*" if chosen else ""),
          r["calls"], r["prefill"], r["hits"], len(y & truth), len(y-truth), len(truth-y),
          *(round(f(times),2) for f in (median,min,max)))
for layout in "DI":
    raw = {(i,p):v for i,p,l,v in json.loads((root / "scores.json").read_text()) if layout == l}
    print("Uncalibrated", layout, [i for i in range(8,32) if min(raw[i,0],raw[i,1]) > 0])
