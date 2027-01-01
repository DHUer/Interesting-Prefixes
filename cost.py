"""Fit a small device model on two development settings, then replay other queries."""
import itertools
import json
from pathlib import Path
import sys

import numpy as np

from batch import schedule
from packing import load
from survival import PLANS, specs


def predict(lengths, scores, order, cuts, plan):
    if plan=="retain":
        phases=[(order,True)]
    elif plan=="repack":
        phases=[([p],False) for p in order]
    else:
        assert plan=="defer"
        phases=[(order[:1],False),(order[1:],True)]
    active=np.arange(len(lengths))
    rounds=tokens=writes=reads=0
    for predicates,cached in phases:
        if not len(active):
            break
        groups=schedule(lengths[active],"sorted" if cached else "sorted32")
        survivors=[]
        for group in groups:
            live=active[group]
            width=int(max(lengths[live]))
            if cached:
                writes+=width*len(live)
            for j,p in enumerate(predicates):
                if not len(live):
                    break
                rounds+=1
                tokens+=len(live)*(12+(width if j==0 else 0))
                if j>0:
                    reads+=width*len(live)
                live=live[scores[live,p]<cuts[p]]
            survivors.extend(live)
        active=np.array(survivors,dtype=int)
    return np.array([rounds,tokens,writes,reads])


def fit_device(x,y):
    # Four dimensions permit an exhaustive nonnegative least-squares fit.
    best=np.inf
    result=None
    for keep in itertools.product([True,False],repeat=x.shape[1]):
        beta=np.zeros(x.shape[1])
        mask=np.array(keep)
        beta[mask]=np.linalg.lstsq(x[:,mask],y,rcond=None)[0]
        error=np.sum((y-x@beta)**2)
        if min(beta)>=0 and error<best:
            best,result=error,beta
    return result


def calibrate_device(root,dev):
    x,y=[],[]
    for shard in range(2):
        data=json.loads((root/f"dev-{shard}.json").read_text())
        sl=slice(128*shard,128*(shard+1))
        for r in data["runs"]:
            if r["q"]==50:
                x.append(predict(dev[0][sl],dev[1][sl],r["order"],r["cuts"],r["plan"]))
                y.append(r["seconds"])
    assert len(x)==12
    return fit_device(np.array(x),np.array(y)),sum(y)


def estimate(dev,order,cuts,beta):
    times={}
    for p in PLANS:
        estimates=[]
        for j in range(2,8):
            sl=slice(128*j,128*(j+1))
            estimates.append(float(predict(dev[0][sl],dev[1][sl],order,cuts,p)@beta))
        times[p]=sum(estimates)/len(estimates)
    return times


if __name__=="__main__":
    root,source=map(Path,sys.argv[1:])
    dev=load(source,"dev")
    beta,overhead=calibrate_device(root,dev)
    print("coefficients",beta,"calibration seconds",overhead)
    for depth,q,order,cuts in specs(dev):
        est=estimate(dev,order,cuts,beta)
        print(depth,q,min(est,key=est.get),np.round(list(est.values()),3))
