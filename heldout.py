"""Run disjoint test shards with a fixed comparison protocol."""
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from batch import execute, schedule
from emotions import prompts
from packing import load, calibrate, orders
from runtime import start, save


def plans(lengths):
    sorted_ids = sorted(range(len(lengths)),key=lambda i:-lengths[i])
    fixed = [sorted_ids[i:i+8] for i in range(0,len(lengths),8)]
    # Split oversized groups, preserving length order and the 512-slot cap.
    safe = []
    for group in fixed:
        for local in schedule([lengths[i] for i in group],"contiguous"):
            safe.append([group[i] for i in local])
    return dict(sorted8=safe, **{name:schedule(lengths,name)
                                 for name in ("sorted32","contiguous","sorted")})


@torch.inference_mode()
def main():
    model,tok,out = start()
    dev = load(out,"dev")
    test = load(out,"test")
    cuts = calibrate(dev[1],dev[2])
    order = min(orders(dev[1]>=cuts,dev[0]),key=lambda x:x[1])[0]
    rows,suffixes = prompts(tok,"test")
    sync = getattr(torch,model.device.type).synchronize
    code = {f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
            for f in ("heldout.py","batch.py","packing.py","emotions.py")}
    for name,batches in plans(test[0][:128]).items():
        execute(model,tok,rows[:128],suffixes,order,cuts,batches[:1],name!="sorted32")
    for shard in range(1,8):
        target = out / f"heldout-{shard}.json"
        if target.exists():
            assert json.loads(target.read_text())["code"]==code
            continue
        sl = slice(shard*128,(shard+1)*128)
        jobs = list(plans(test[0][sl]).items())
        random.Random(42+shard).shuffle(jobs)
        records = {}
        for name,batches in jobs:
            sync()
            begin = time.perf_counter()
            result = execute(model,tok,rows[sl],suffixes,order,cuts,batches,name!="sorted32")
            sync()
            result["seconds"] = time.perf_counter()-begin
            records[name] = result
            print(shard,name,result["seconds"],flush=True)
        save(target,dict(code=code,records=records))


if __name__=="__main__":
    main()
