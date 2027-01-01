"""Test frozen choices against actual times, including the ex post best fixed policy."""
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np

from survival import PLANS
from survival_report import check
from transfer import make_plan


def main(out,source,calibration):
    plan=json.loads((out/"plan.json").read_text())
    fresh=make_plan(source,calibration)
    for a,b in zip(plan["cases"],fresh["cases"],strict=True):
        for key in ("depth","q","chosen","order","cuts"):
            assert a[key]==b[key]
        for p in PLANS:
            assert np.isclose(a["times"][p],b["times"][p])
    if out.name=="transfer-mac":
        assert plan==json.loads(Path(__file__).with_name("transfer_plan.json").read_text())
    previous=set()
    for p in source.glob("test-*.json"):
        previous.update(row["line"] for row in json.loads(p.read_text())["rows"])
    assert len(previous)==1024
    # Verify disjointness and actual row IDs without including the original text.
    chosen=set()
    timings=np.zeros((6,3,7))
    changes=np.zeros_like(timings)
    survivors=np.zeros_like(timings)
    for j in range(7):
        d=json.loads((out/f"test-{j}.json").read_text())
        for name,digest in d["code"].items():
            assert digest==hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        assert len(d["lines"])==len(d["lengths"])==128
        assert not set(d["lines"])&(previous|chosen)
        chosen.update(d["lines"])
        assert len(d["runs"])==18
        records={(r["depth"],r["q"],r["plan"]):r for r in d["runs"]}
        for i,c in enumerate(plan["cases"]):
            for k,p in enumerate(PLANS):
                run=records[c["depth"],c["q"],p]
                assert c["order"]==run["order"] and c["cuts"]==run["cuts"]
                y,n=check(run,np.array(d["lengths"]))
                if k==0:
                    reference=y
                timings[i,k,j]=run["seconds"]
                changes[i,k,j]=sum(y!=reference)
                survivors[i,k,j]=n
    assert len(chosen)==896
    actual=timings.sum(2)
    fixed=timings.sum(0)
    selected=np.array([PLANS.index(c["chosen"]) for c in plan["cases"]])
    indices=np.arange(len(selected))
    total=timings[indices,selected].sum(0)
    gain=fixed.sum(1).min()-total.sum()
    print("fixed totals",fixed.sum(1),"selected",total.sum(),"oracle",actual.min(1).sum())
    sample=np.random.default_rng(937).integers(0,7,size=(10000,7))
    ratios=total[sample].sum(1)/fixed[:,sample].sum(2).min(0)
    print("ratio",total.sum()/fixed.sum(1).min(),"interval",np.quantile(ratios,[.025,.975]))
    print("calibration",plan["calibration"],"break-even repetitions",
          int(np.ceil(plan["calibration"]/gain)) if gain>0 else "none")
    print("selected disagreements",int(changes[indices,selected].sum()))
    rows=[]
    for i,c in enumerate(plan["cases"]):
        k=selected[i]
        best=int(actual[i].argmin())
        print(c["depth"],c["q"],c["chosen"],PLANS[best],actual[i].round(4),int(survivors[i,k].sum()))
        for m,p in enumerate(PLANS):
            rows.append(dict(depth=c["depth"],percentile=c["q"],plan=p,selected=int(k==m),
                             fastest=int(actual[i,m]==actual[i,best]),seconds=actual[i,m],
                             predicted=7*c["times"][p],changes=int(changes[i,m].sum()),
                             survivors=int(survivors[i,m].sum())))
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
