"""Select between prefix retention and survivor repacking by replaying development batches."""
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from batch import execute, schedule
from emotions import prompts
from packing import calibrate, load, orders
from runtime import start, save

QUANTILES=(10,30,50,70,90)
DEPTHS=(2,6)
PLANS=("retain","repack","defer")


def specs(dev):
    cuts=calibrate(dev[1],dev[2])
    order=min(orders(dev[1]>=cuts,dev[0]),key=lambda x:x[1])[0]
    for depth in DEPTHS:
        for q in QUANTILES:
            thresholds=cuts.copy()
            thresholds[order[0]]=np.percentile(dev[1][:,order[0]],q)
            yield depth,q,order[:depth],thresholds


def query(model,tok,rows,suffixes,order,cuts,plan):
    # Each tuple in phases specifies the predicates to run before regrouping.
    if plan=="retain":
        phases=[(order,True)]
    elif plan=="defer":
        phases=[(order[:1],False),(order[1:],True)]
    else:
        assert plan=="repack"
        phases=[((p,),False) for p in order]
    live=list(range(len(rows)))
    decisions=[]
    rounds=padded=prefill=peak=0
    for preds,cached in phases:
        if not live:
            break
        subset=[rows[i] for i in live]
        groups=schedule([len(d) for _,d,_ in subset],"sorted" if cached else "sorted32")
        r=execute(model,tok,subset,suffixes,preds,cuts,groups,cached)
        passed=set()
        for i,p,v in r["decisions"]:
            decisions.append((live[i],p,v))
            if v>=cuts[p]:
                passed.add(live[i])
        live=[i for i in live if i not in passed]
        rounds+=r["rounds"]
        padded+=r["padded"]
        prefill+=r["prefill"]
        peak=max(peak,r["peak"])
    return dict(log=decisions,rounds=rounds,padded=padded,prefill=prefill,peak=peak)


def fit(out):
    # Choose once per query from mean elapsed time on the first two development shards.
    estimates={}
    for j in range(2):
        for r in json.loads((out/f"dev-{j}.json").read_text())["runs"]:
            key=f'{r["depth"]}-{r["q"]}'
            values=estimates.setdefault(key,{p:0. for p in PLANS})
            values[r["plan"]]+=r["seconds"]/2
    return {key:min(v,key=v.get) for key,v in estimates.items()}


@torch.inference_mode()
def main():
    model,tok,out=start()
    source=Path(os.environ["SCORES"])
    baseline=json.loads((source/"environment.json").read_text())
    assert baseline==json.loads((out/"environment.json").read_text())
    dev=load(source,"dev")
    sync=getattr(torch,model.device.type).synchronize
    specs_list=list(specs(dev))
    jobs=[(*s,plan) for s in specs_list for plan in PLANS]
    code={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
          for name in ("survival.py","batch.py","emotions.py","packing.py")}
    for split,shards in (("dev",range(2)),("test",range(1,8))):
        if split=="test":
            path=out/"choices.json"
            if path.exists():
                assert json.loads(path.read_text())==fit(out)
            else:
                save(path,fit(out))
        all_rows,suffixes=prompts(tok,split)
        if split=="dev":
            for plan in PLANS:
                query(model,tok,all_rows[256:384],suffixes,specs_list[-1][2],specs_list[-1][3],plan)
        for j in shards:
            target=out/f"{split}-{j}.json"
            if target.exists():
                assert json.loads(target.read_text())["code"]==code
                continue
            rows=all_rows[128*j:128*(j+1)]
            records=[]
            for depth,q,order,cuts,plan in random.Random(731+j+100*(split=="test")).sample(jobs,len(jobs)):
                sync()
                begin=time.perf_counter()
                result=query(model,tok,rows,suffixes,order,cuts,plan)
                sync()
                seconds=time.perf_counter()-begin
                records.append(dict(depth=depth,q=q,plan=plan,seconds=seconds,
                                    order=order,cuts=cuts.tolist(),**result))
            save(target,dict(code=code,lines=[r[0] for r in rows],runs=records))
            print(split,j,round(sum(r["seconds"] for r in records),2),flush=True)


if __name__=="__main__":
    main()
