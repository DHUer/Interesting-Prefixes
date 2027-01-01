"""Time three query implementations on matched shards in randomized order."""
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from audit_report import thresholds
from batch import execute,schedule
from emotions import LABELS,prompts
from packing import load,orders
from runtime import start,save


def query(mode,model,tok,rows,suffixes,fused,order,cuts,threshold):
    answers=np.zeros(len(rows),dtype=bool)
    detail={}
    routed=list(range(len(rows)))
    calls=padded=rounds=0
    if mode!="reference":
        stages=execute(model,tok,rows,[fused],(0,),[threshold],
                       schedule([len(x[1]) for x in rows],"sorted32"),False)
        routed=[]
        for i,_,v in stages["decisions"]:
            answers[i]=v>=threshold
            if mode=="guard" and abs(v-threshold)<1:
                routed.append(i)
        detail["fused"]=stages["decisions"]
        calls+=stages["calls"]
        padded+=stages["padded"]
        rounds+=stages["rounds"]
    if routed:
        subset=[rows[i] for i in routed]
        groups=schedule([len(x[1]) for x in subset],"sorted")
        result=execute(model,tok,subset,suffixes,order,cuts,groups,True)
        answers[routed]=False
        detail["reference"]=[(routed[i],p,v) for i,p,v in result["decisions"]]
        for i,p,v in detail["reference"]:
            if v>=cuts[p]:
                answers[i]=True
        calls+=result["calls"]
        padded+=result["padded"]
        rounds+=result["rounds"]
    return dict(routed=len(routed),selected=np.flatnonzero(answers).tolist(),
                calls=calls,padded=padded,rounds=rounds,detail=detail)


@torch.inference_mode()
def main():
    model,tok,out=start()
    cuts,t=thresholds(out)
    dev=load(out,"dev")
    order=min(orders(dev[1]>=cuts,dev[0]),key=lambda x:x[1])[0]
    rows,suffixes=prompts(tok,"test")
    fused=tok.encode("\nDoes this comment express any of the following emotions: "+
                     ", ".join(LABELS.values())+"?<|im_end|>\n<|im_start|>assistant\n")
    args=(suffixes,fused,order,cuts,t)
    modes=["reference","guard","fused"]
    code={f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
          for f in ("routing.py","batch.py","packing.py","audit_report.py","emotions.py","fused.py")}
    sync=getattr(torch,model.device.type).synchronize
    for name in modes:
        query(name,model,tok,rows[:128],*args)
    for shard in range(1,8):
        target=out/f"routing-{shard}.json"
        if target.exists():
            assert json.loads(target.read_text())["code"]==code
            continue
        block=rows[128*shard:128*(shard+1)]
        records=[]
        for rep in range(3):
            random.Random(4200+shard*10+rep).shuffle(modes)
            for name in modes:
                sync()
                begin=time.perf_counter()
                result=query(name,model,tok,block,*args)
                sync()
                records.append(dict(mode=name,rep=rep,seconds=time.perf_counter()-begin,**result))
        save(target,dict(code=code,runs=records))
        print(shard,flush=True)


if __name__=="__main__":
    main()
