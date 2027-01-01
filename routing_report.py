"""Validate recorded branches and compare per-shard median time."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from audit_report import thresholds
from packing import load,orders

root=Path(sys.argv[1])
dev=load(root,"dev")
truth=load(root,"test")[2][128:].any(1)
cuts,t=thresholds(root)
order=min(orders(dev[1]>=cuts,dev[0]),key=lambda x:x[1])[0]
names=("reference","guard","fused")
times={k:[] for k in names}
metrics={k:[] for k in names}
predictions={k:[] for k in names}
for shard in range(1,8):
    chunk=json.loads((root/f"routing-{shard}.json").read_text())
    for file,digest in chunk["code"].items():
        assert hashlib.sha256(Path(__file__).with_name(file).read_bytes()).hexdigest()==digest
    assert len(chunk["runs"])==9
    for name in names:
        runs=[r for r in chunk["runs"] if r["mode"]==name]
        assert sorted(r["rep"] for r in runs)==[0,1,2]
        times[name].append(np.median([r["seconds"] for r in runs]))
        for r in runs:
            guess=np.zeros(128,dtype=bool)
            routed=set(range(128))
            count=0
            if name!="reference":
                scores=r["detail"]["fused"]
                assert sorted(i for i,p,v in scores)==list(range(128))
                routed=set()
                for i,p,v in scores:
                    assert p==0 and np.isfinite(v)
                    count+=1
                    guess[i]=v>=t
                    if name=="guard" and abs(v-t)<1:
                        routed.add(i)
            assert len(routed)==r["routed"]
            scores={(i,p):v for i,p,v in r["detail"].get("reference",[])}
            for i in routed:
                guess[i]=False
                for p in order:
                    v=scores.pop((i,p))
                    assert np.isfinite(v)
                    count+=1
                    if v>=cuts[p]:
                        guess[i]=True
                        break
            assert not scores and count==r["calls"] and np.flatnonzero(guess).tolist()==r["selected"]
            assert all(r[k]==runs[0][k] for k in ("selected","routed","calls","rounds","padded"))
        predictions[name].extend(guess)
        metrics[name].append([runs[0][k] for k in ("routed","calls","rounds","padded")])
for name in names:
    pred=np.array(predictions[name])
    tp=sum(pred&truth)
    elapsed=np.array(times[name])
    print(name,"sum of medians",round(elapsed.sum(),4),"shard medians",elapsed.round(3))
    print("routed calls rounds padded",np.sum(metrics[name],axis=0),"disagreements",sum(pred!=predictions["reference"]),
          "precision recall F1",tp/sum(pred),tp/sum(truth),2*tp/(sum(pred)+sum(truth)))
