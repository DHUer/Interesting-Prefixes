"""One-sided Clopper-Pearson limits via binomial CDF inversion."""
import hashlib
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
from packing import calibrate,load


def upper(k,n,alpha=.05/3):
    if k==n:
        return 1.
    j=np.arange(k+1)
    coeff=np.array([math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1) for i in range(k+1)])
    lo,hi=0.,1.
    for _ in range(52):
        p=(lo+hi)/2
        cdf=np.exp(coeff+j*math.log(p)+(n-j)*math.log1p(-p)).sum()
        if cdf > alpha:
            lo=p
        else:
            hi=p
    return hi


def thresholds(root):
    _,dev,y=load(root,"dev")
    parts=[]
    for i in range(8):
        r=json.loads((root/f"fused-dev-{i}.json").read_text())
        assert r["truth"]==y[128*i:128*(i+1)].any(1).tolist()
        parts.extend(r["margins"])
    return calibrate(dev,y),calibrate(np.array(parts)[:,None],y.any(1)[:,None])[0]


def main(root,source):
    for key in ("device","hardware","torch","model","revision","dtype"):
        assert len({json.loads((p/"environment.json").read_text())[key] for p in (root,source)})==1
    rng=random.Random(20270101)
    seen={}
    match=True
    truth=[]
    margins=[]
    for i in range(64):
        b=json.loads((root/f"audit-{i:02d}.json").read_text())
        for name,digest in b["code"].items():
            assert digest==hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        assert b["lines"]==[rng.randrange(43410) for _ in range(32)]
        if i==0:
            match &= b["margins"]==b["reversed"]
        for line,y,m in zip(b["lines"],b["truth"],b["margins"],strict=True):
            match &= seen.setdefault(line,(y,m))==(y,m)
            truth.append(y)
            margins.append(m)
    y=np.array(truth)
    m=np.array(margins)
    assert m.shape==(2048,7) and np.isfinite(m).all()
    cuts,t=thresholds(source)
    ref=(m[:,:6]>=cuts).any(1)
    fused=m[:,-1]>=t
    route=np.abs(m[:,-1]-t)<1.
    guard=np.where(route,ref,fused)
    print("Stable row scores",match,"repeated draws",2048-len(seen),"routed",route.sum())
    print("policy TP FP FN disagreements precision recall")
    for name,x in (("reference",ref),("fused",fused),("guard",guard)):
        tp=int((x&y).sum())
        print(name,tp,(x&~y).sum(),(~x&y).sum(),(x!=ref).sum(),tp/x.sum(),tp/y.sum())
    if match:
        p=1-upper(int((guard&~y).sum()),int(guard.sum()))
        r=1-upper(int((~guard&y).sum()),int(y.sum()))
        d=upper(int((guard!=ref).sum()),len(y))
        print("Lower precision, lower recall, upper disagreement",p,r,d)
        print("All criteria passed",p>=.5 and r>=.5 and d<=.05)
    else:
        print("Descriptive only due to score differences")


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
