"""New GoEmotions rows, unprofiled query depths and reversed predicate order."""
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from cost import calibrate_device,estimate
from emotions import HASH, prompts
from packing import calibrate,load,orders
from runtime import start,save
from survival import PLANS,query


def make_plan(source,calibration):
    dev=load(source,"dev")
    beta,overhead=calibrate_device(calibration,dev)
    cuts=calibrate(dev[1],dev[2])
    ordered=min(orders(dev[1]>=cuts,dev[0]),key=lambda x:x[1])[0]
    cases=[]
    for depth in (3,5):
        order=ordered[::-1][:depth]
        for q in (15,45,75):
            t=cuts.copy()
            t[order[0]]=np.percentile(dev[1][:,order[0]],q)
            predicted=estimate(dev,order,t,beta)
            cases.append(dict(depth=depth,q=q,order=list(order),cuts=t.tolist(),
                              times=predicted,chosen=min(predicted,key=predicted.get)))
    return dict(coefficients=beta.tolist(),calibration=overhead,cases=cases)


def sample(tok):
    original,suffixes=prompts(tok,"test")
    path=Path(os.environ["GOEMOTIONS"])/"test.tsv"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==HASH["test"]
    lines=path.read_text().splitlines()
    unused=sorted(set(range(len(lines)))-{r[0] for r in original})
    header="<|im_start|>system\nClassify the emotion in a comment. Answer only Yes or No.<|im_end|>\n<|im_start|>user\nComment: "
    def tokens(i):
        return tok.encode(header+lines[i].rsplit("\t",2)[0])
    assert all(tokens(i)==d for i,d,_ in original)
    return [(i,tokens(i),None) for i in random.Random(936).sample(unused,896)],suffixes,original


@torch.inference_mode()
def main():
    model,tok,out=start()
    source=Path(os.environ["SCORES"])
    calibration=Path(os.environ["CALIBRATION"])
    assert all(json.loads((r/"environment.json").read_text())==
               json.loads((out/"environment.json").read_text()) for r in (source,calibration))
    code={f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
          for f in ("transfer.py","cost.py","survival.py","batch.py","emotions.py","packing.py")}
    plan=make_plan(source,calibration)
    path=out/"plan.json"
    if path.exists():
        assert json.loads(path.read_text())==plan
    else:
        save(path,plan)
    rows,suffixes,warm=sample(tok)
    sync=getattr(torch,model.device.type).synchronize
    jobs=[(case,p) for case in plan["cases"] for p in PLANS]
    for p in PLANS:
        case=plan["cases"][4]
        query(model,tok,warm[:128],suffixes,case["order"],case["cuts"],p)
    for j in range(7):
        target=out/f"test-{j}.json"
        if target.exists():
            assert json.loads(target.read_text())["code"]==code
            continue
        batch=rows[j*128:(j+1)*128]
        records=[]
        for case,p in random.Random(131+j).sample(jobs,len(jobs)):
            sync()
            start_time=time.perf_counter()
            r=query(model,tok,batch,suffixes,case["order"],case["cuts"],p)
            sync()
            records.append(dict(seconds=time.perf_counter()-start_time,plan=p,
                                **{k:case[k] for k in ("order","depth","q","cuts")},**r))
        save(target,dict(code=code,lines=[r[0] for r in batch],lengths=[len(r[1]) for r in batch],runs=records))
        print(j,flush=True)


if __name__=="__main__":
    main()
