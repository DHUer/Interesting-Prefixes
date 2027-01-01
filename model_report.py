"""Check matched test rows and compare timing ratios on the same shards."""
import json
from pathlib import Path
import sys

import numpy as np
from packing import load,calibrate,orders

roots=list(map(Path,sys.argv[1:]))
assert len(roots)==2
for split in ("dev","test"):
    for offset in range(0,1024,128):
        rows=[json.loads((r/f"{split}-{offset:04d}.json").read_text())["rows"] for r in roots]
        for a,b in zip(*rows,strict=True):
            assert all(a[k]==b[k] for k in ("line","truth","length"))
for root in roots:
    dev,test=load(root,"dev"),load(root,"test")
    cuts=calibrate(dev[1],dev[2])
    order=min(orders(dev[1]>=cuts,dev[0]),key=lambda x:x[1])[0]
    ref=(test[1]>=cuts).any(1)
    labels=test[2].any(1)
    print(root,"order",order,"full F1",2*sum(ref&labels)/(sum(ref)+sum(labels)))
    runs=[json.loads((root/f"heldout-{i}.json").read_text())["records"] for i in range(1,8)]
    elapsed={k:np.array([r[k]["seconds"] for r in runs]) for k in runs[0]}
    for k,times in sorted(elapsed.items()):
        print(k,"sum",round(times.sum(),3),"sorted ratio",round(elapsed["sorted"].sum()/times.sum(),4),
              "sorted wins",sum(elapsed["sorted"]<times))
