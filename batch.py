"""Batched OR execution with a hard limit on retained padded prefix slots."""
import hashlib
import random
import time

import numpy as np
import torch
from transformers import DynamicCache
from emotions import prompts
from packing import calibrate, load, orders
from runtime import start, save

BUDGET = 512


def schedule(lengths, policy):
    ids = list(range(len(lengths)))
    if policy in ("sorted","sorted32","matched"):
        ids.sort(key=lambda i: -lengths[i])
    if policy == "sorted32":
        policy = "uncached32"
    if policy == "matched":
        policy = "sorted"
    result = []
    for i in ids:
        limit = {"fixed4":4,"uncached32":32}.get(policy,32)
        if (not result or len(result[-1]) >= limit or
            (policy != "uncached32" and (len(result[-1])+1) *
             max(lengths[j] for j in result[-1]+[i]) > BUDGET)):
            result.append([])
        result[-1].append(i)
    return result


def execute(model, tok, rows, suffixes, order, cuts, batches, cached):
    device = model.device
    calls = rounds = padded = prefill = peak = 0
    decisions = []
    yes, no = [tok.encode(s)[0] for s in ("Yes","No")]
    pad = tok.encode("\n")[0]
    for batch in batches:
        live = batch
        width = max(len(rows[i][1]) for i in batch)
        prefix = None
        for p in order:
            if not live:
                break
            suf = suffixes[p]
            hit = prefix is not None
            rounds += 1
            calls += len(live)
            padded += len(live)*(len(suf)+(0 if hit else width))
            prefill += sum(len(suf)+(0 if hit else len(rows[i][1])) for i in live)
            indices = [batch.index(i) for i in live]
            ids = torch.tensor([suf if hit else rows[i][1][:1]+[pad]*(width-len(rows[i][1]))+
                                rows[i][1][1:]+suf for i in live],device=device)
            mask = torch.tensor([[1]+[0]*(width-len(rows[i][1]))+[1]*(len(rows[i][1])+len(suf)-1)
                                 for i in live],device=device)
            pos = (mask.cumsum(-1)-1).clamp_min(0)[:, -ids.shape[1]:]
            past = None
            if hit:
                ix = torch.tensor(indices,device=device)
                past = DynamicCache.from_legacy_cache(tuple(tuple(t.index_select(0,ix) for t in pair)
                                                            for pair in prefix))
            res = model(ids,attention_mask=mask, position_ids=pos, past_key_values=past,
                        use_cache=cached, logits_to_keep=1)
            if cached and not hit:
                prefix = tuple(tuple(t[:,:,:width].clone() for t in pair)
                               for pair in res.past_key_values.to_legacy_cache())
                peak = max(peak,len(live)*width)
                assert peak <= BUDGET
            scores = res.logits[:,-1]
            values = (scores[:,yes]-scores[:,no]).tolist()
            assert np.isfinite(values).all()
            decisions.extend((i,p,v) for i,v in zip(live,values))
            live = [i for i,v in zip(live,values) if v < cuts[p]]
            del res, past
    return dict(rounds=rounds, calls=calls, padded=padded, prefill=prefill,
                peak=peak, decisions=decisions)


@torch.inference_mode()
def main():
    model, tok, out = start()
    dev = load(out,"dev")
    test = load(out,"test")
    cuts = calibrate(dev[1],dev[2])
    order = min(orders(dev[1]>=cuts,dev[0]),key=lambda x:x[1])[0]
    rows, suffixes = prompts(tok,"test")
    rows = rows[:128]
    lengths = [len(d) for _,d,_ in rows]
    assert lengths == test[0][:128].tolist()
    baseline = (test[1][:128]>=cuts).any(1)
    policies = ["uncached32","sorted32","matched","fixed4","contiguous","sorted"]
    reuse = {"fixed4","contiguous","sorted"}
    code = hashlib.sha256(open(__file__,"rb").read()).hexdigest()
    jobs = {p:schedule(lengths,p) for p in policies}
    for policy in policies:
        execute(model,tok,rows,suffixes,order,cuts,jobs[policy][:1],policy in reuse)
    sync = getattr(torch,model.device.type).synchronize
    for rep in range(3):
        random.Random(42+rep).shuffle(policies)
        for policy in policies:
            target = out / f"batch-{rep}-{policy}.json"
            if target.exists():
                import json
                assert json.loads(target.read_text())["code"] == code
                continue
            sync()
            first = time.perf_counter()
            result = execute(model,tok,rows,suffixes,order,cuts,jobs[policy],policy in reuse)
            sync()
            result["seconds"] = time.perf_counter()-first
            guess = np.zeros(128,dtype=bool)
            for i,p,v in result["decisions"]:
                guess[i] |= v>=cuts[p]
            result["changes"] = np.flatnonzero(guess!=baseline).tolist()
            print(policy, result["seconds"], result["changes"], flush=True)
            save(target,dict(code=code, **result))


if __name__ == "__main__":
    main()
