"""Reconstruct branch traces, work, and decisions for each physical plan."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from batch import schedule
from packing import load
from survival import DEPTHS, PLANS, QUANTILES, fit, specs


def check(run,lengths):
    plan=run["plan"]
    order=run["order"]
    cuts=run["cuts"]
    scores={(i,p):v for i,p,v in run["log"]}
    assert len(scores)==len(run["log"]) and np.isfinite(list(scores.values())).all()
    outcome=np.zeros(128,dtype=bool)
    survivors=sum(scores[i,order[0]]<cuts[order[0]] for i in range(128))
    if plan=="retain":
        stages=[(order,True)]
    elif plan=="repack":
        stages=[([p],False) for p in order]
    else:
        stages=[(order[:1],False),(order[1:],True)]
    prefill=padded=rounds=peak=0
    for predicates,cache in stages:
        remaining=np.flatnonzero(~outcome)
        groups=schedule(lengths[remaining],"sorted" if cache else "sorted32")
        for group in groups:
            live=remaining[group]
            width=max(lengths[live])
            if cache:
                peak=max(peak,width*len(live))
            for stage,p in enumerate(predicates):
                if not len(live):
                    break
                hit=cache and stage>0
                rounds+=1
                prefill+=12*len(live)+(0 if hit else lengths[live].sum())
                padded+=(12+(0 if hit else width))*len(live)
                for i in live:
                    outcome[i]=scores.pop((i,p))>=cuts[p]
                live=live[~outcome[live]]
    assert not scores and run["seconds"]>0
    assert (run["prefill"],run["padded"],run["rounds"],run["peak"])==(prefill,padded,rounds,peak)
    assert peak<=512
    return outcome,survivors


def main(out,root):
    definitions={(d,q):(list(o),cuts.tolist()) for d,q,o,cuts in specs(load(root,"dev"))}
    choices=json.loads((out/"choices.json").read_text())
    assert fit(out)==choices
    data={}
    for split,shards in (("dev",range(2)),("test",range(1,8))):
        for j in shards:
            ref=json.loads((root/f"{split}-{j*128:04d}.json").read_text())["rows"]
            lengths=np.array([r["length"] for r in ref])
            chunk=json.loads((out/f"{split}-{j}.json").read_text())
            assert chunk["lines"]==[r["line"] for r in ref]
            for name,digest in chunk["code"].items():
                assert hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()==digest
            assert len(chunk["runs"])==30
            seen=set()
            for run in chunk["runs"]:
                d,q,p=run["depth"],run["q"],run["plan"]
                assert definitions[d,q]==(run["order"],run["cuts"])
                assert p in PLANS and (d,q,p) not in seen
                seen.add((d,q,p))
                result,s=check(run,lengths)
                if split=="test":
                    data[d,q,p,j]=dict(outcome=result,survivors=s,**run)
    table=[]
    for d in DEPTHS:
        for q in QUANTILES:
            choice=choices[f"{d}-{q}"]
            rows=[]
            for p in PLANS:
                group=[data[d,q,p,j] for j in range(1,8)]
                diffs=sum(np.sum(data[d,q,"retain",j]["outcome"]!=r["outcome"]) for j,r in enumerate(group,1))
                value=dict(depth=d,percentile=q,plan=p,selected=int(choice==p),changed=diffs)
                for key in ("survivors","seconds","prefill","padded","rounds"):
                    value[key]=sum(r[key] for r in group)
                rows.append(value)
            print(d,q,choice,*[(round(r["seconds"],3),r["survivors"],int(r["changed"])) for r in rows])
            table.extend(rows)
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=table[0],lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    totals=[]
    for p in (*PLANS,"selected","oracle"):
        group=[]
        for j in range(1,8):
            t=0
            for d,q in definitions:
                if p=="selected":
                    name=choices[f"{d}-{q}"]
                elif p=="oracle":
                    name=min(PLANS,key=lambda k:sum(data[d,q,k,i]["seconds"] for i in range(1,8)))
                else:
                    name=p
                t+=data[d,q,name,j]["seconds"]
            group.append(t)
        totals.append(np.array(group))
        print(p,round(sum(group),4),np.round(group,2))
    best=min(totals[:3],key=np.sum)
    sample=np.random.default_rng(42).integers(0,7,size=(10000,7))
    print("selected / best fixed",totals[3].sum()/best.sum(),
          np.quantile(totals[3][sample].sum(1)/best[sample].sum(1),[.025,.975]))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
