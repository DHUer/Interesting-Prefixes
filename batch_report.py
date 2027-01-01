import hashlib
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np
from packing import load, calibrate, orders

root = Path(sys.argv[1])
dev, test = load(root,"dev"), load(root,"test")
cuts = calibrate(dev[1],dev[2])
order = min(orders(dev[1]>=cuts,dev[0]),key=lambda x:x[1])[0]
code = hashlib.sha256(Path(__file__).with_name("batch.py").read_bytes()).hexdigest()
print("policy seconds(min median max) calls rounds prefill padded peak changed F1")
for name in ("uncached32","sorted32","matched","fixed4","contiguous","sorted"):
    trials = [json.loads((root/f"batch-{rep}-{name}.json").read_text()) for rep in range(3)]
    times, metrics = [], []
    for t in trials:
        assert t["code"] == code
        times.append(t["seconds"])
        decisions = {(i,p):v for i,p,v in t["decisions"]}
        assert len(decisions)==len(t["decisions"])==t["calls"]
        guess = np.zeros(128,dtype=bool)
        calls = 0
        for i in range(128):
            for p in order:
                calls += 1
                if decisions[i,p] >= cuts[p]:
                    guess[i] = True
                    break
        assert calls == t["calls"] and 0 <= t["peak"] <= 512
        if t["peak"]:
            assert t["prefill"] == test[0][:128].sum()+12*calls
        baseline = (test[1][:128]>=cuts).any(1)
        assert t["changes"] == np.flatnonzero(guess!=baseline).tolist()
        truth = test[2][:128].any(1)
        metrics.append([t[k] for k in ("calls","rounds","prefill","padded","peak")] +
                       [len(t["changes"]), round(float(2*(truth&guess).sum()/(truth.sum()+guess.sum())),4)])
    print(name, *(round(f(times),4) for f in (min,median,max)), *metrics[0])
    if metrics[1:] != [metrics[0]]*2:
        print("Other repetitions", metrics[1:])
