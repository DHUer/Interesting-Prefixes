"""Audit identical rows and measure query-level reformulation drift."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

from packing import calibrate,load


def read(root,split):
    rows=[]
    for i in range(8):
        b=json.loads((root/f"fused-{split}-{i}.json").read_text())
        for k,d in b["code"].items():
            assert hashlib.sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()==d
        chunk=json.loads((root/f"{split}-{128*i:04d}.json").read_text())["rows"]
        assert b["lines"]==[r["line"] for r in chunk]
        assert b["truth"]==[int(any(r["truth"])) for r in chunk]
        assert len(b["margins"])==128 and np.isfinite(b["margins"]).all()
        rows.append(b)
    return np.array([x for r in rows for x in r["margins"]]),sum(r["seconds"] for r in rows[1:])


def f1(pred,truth):
    return 2*(pred&truth).sum(-1)/(pred.sum(-1)+truth.sum(-1))


root=Path(sys.argv[1])
dev,test=load(root,"dev"),load(root,"test")
d,_=read(root,"dev")
x,elapsed=read(root,"test")
cut=calibrate(d[:,None],dev[2].any(1)[:,None])[0]
pred=x[128:]>=cut
truth=test[2][128:].any(1)
reference=(test[1][128:]>=calibrate(dev[1],dev[2])).any(1)
print("dev threshold",cut,"seconds",round(elapsed,3))
print("Fused vs frozen",sum(pred!=reference),"of",len(pred),"outputs differ")
for label,v in (("fused",pred),("frozen",reference)):
    print(label,"TP FP FN F1",sum(truth&v),sum(~truth&v),sum(truth&~v),f1(v,truth))
rng=np.random.default_rng(42)
stats=[]
for _ in range(100):
    sample=rng.integers(0,len(pred),size=(100,len(pred)))
    stats.extend(f1(pred[sample],truth[sample])-f1(reference[sample],truth[sample]))
print("Fused minus frozen F1 (paired 95% percentile interval)",f1(pred,truth)-f1(reference,truth),
      np.quantile(stats,[.025,.975]))
