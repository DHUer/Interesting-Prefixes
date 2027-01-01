"""Rebuild each short circuit from logged decisions and report paired shard ratios."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from packing import calibrate, load, orders

root = Path(sys.argv[1])
dev, test = load(root,"dev"), load(root,"test")
cuts = calibrate(dev[1],dev[2])
order = min(orders(dev[1]>=cuts,dev[0]),key=lambda x:x[1])[0]
baseline = (test[1]>=cuts).any(1)
names = ("sorted32","sorted8","contiguous","sorted")
times = {name:[] for name in names}
outputs = {name:[] for name in names}
stats = {name:[] for name in names}
for shard in range(1,8):
    sl = slice(shard*128,(shard+1)*128)
    data = json.loads((root/f"heldout-{shard}.json").read_text())
    for f,digest in data["code"].items():
        assert hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()==digest
    for name in names:
        t = data["records"][name]
        scores = {(i,p):v for i,p,v in t["decisions"]}
        assert len(scores)==len(t["decisions"])==t["calls"]
        guess = np.zeros(128,dtype=bool)
        work = 0
        calls = 0
        for i,length in enumerate(test[0][sl]):
            for p in order:
                work += 12 + (length if p==order[0] or name=="sorted32" else 0)
                calls += 1
                assert np.isfinite(scores[i,p])
                if scores[i,p]>=cuts[p]:
                    guess[i]=True
                    break
        assert calls==t["calls"] and work==t["prefill"] and 0<=t["peak"]<=512
        times[name].append(t["seconds"])
        outputs[name].extend(guess)
        stats[name].append([t[k] for k in ("calls","rounds","prefill","padded")])
truth = test[2][128:].any(1)
for name in names:
    x = np.array(times[name])
    ratio = np.array(times["sorted"])/x
    guess = np.array(outputs[name])
    print(name,"total seconds",round(x.sum(),3),"calls rounds prefill padded",np.sum(stats[name],axis=0),
          "disagreements with frozen",sum(guess!=baseline[128:]),"F1",round(2*(guess&truth).sum()/(guess.sum()+truth.sum()),4),
          "sorted relative time min median max",np.quantile(ratio,[0,.5,1]).round(4),
          "disagreements with sorted",sum(guess!=np.array(outputs["sorted"])))
