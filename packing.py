"""Compare predicate orders and cache-constrained schedules on frozen predictions."""
from collections import OrderedDict
from itertools import permutations
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np


def load(root, split):
    records = []
    code = hashlib.sha256(Path(__file__).with_name("emotions.py").read_bytes()).hexdigest()
    for offset in range(0,1024,128):
        part = json.loads((root / f"{split}-{offset:04d}.json").read_text())
        assert part["code"] == code and part["suffix"] == [12]*6
        records.extend(part["rows"])
    assert len(records) == len({r["line"] for r in records}) == 1024
    assert np.isfinite([r["margins"] for r in records]).all()
    return tuple(np.array([r[k] for r in records]) for k in ("length","margins","truth"))


def calibrate(margins, truth):
    # Per-label empirical F1, ties resolved in favor of fewer predicted positives.
    cuts = []
    for scores,y in zip(margins.T,truth.T):
        candidates = np.unique(scores)[::-1]
        hits = scores[:,None] >= candidates
        f1 = 2*(hits*y[:,None]).sum(0)/(hits.sum(0)+y.sum())
        cuts.append(candidates[f1.argmax()])
    return np.array(cuts)


def orders(predictions, lengths):
    # Cache survivor counts and total prefix lengths by predicate subset.
    cost = {}
    for mask in range(63):
        idx = [j for j in range(6) if mask & (1<<j)]
        live = ~predictions[:,idx].any(1)
        cost[mask] = (int(live.sum()), int(lengths[live].sum()))
    for order in permutations(range(6)):
        calls = tokens = mask = 0
        for p in order:
            count, length = cost[mask]
            calls += count
            tokens += length + 12*count
            mask |= 1<<p
        yield order, calls, tokens


def groups(lengths, budget, policy):
    ids = list(range(len(lengths)))
    if policy.startswith("fixed"):
        size = int(policy[5:])
        return [ids[j:j+size] for j in range(0,len(ids),size)]
    if policy == "sorted16":
        ids.sort(key=lambda i: -lengths[i])
        return [ids[j:j+16] for j in range(0,len(ids),16)]
    bins, used = [], []
    if policy == "bestfit":
        ids.sort(key=lambda i: -lengths[i])
    else:
        assert policy == "contiguous"
    for i in ids:
        choices = range(len(bins)) if policy == "bestfit" else range(max(0,len(bins)-1),len(bins))
        j = max((j for j in choices if used[j]+lengths[i] <= budget and len(bins[j]) < 32),
                key=lambda j: used[j], default=len(bins))
        if j == len(bins):
            bins.append([])
            used.append(0)
        bins[j].append(i)
        used[j] += int(lengths[i])
    return bins


def replay(lengths, pred, order, budget, batches):
    assert sorted(i for batch in batches for i in batch) == list(range(len(lengths)))
    cache = OrderedDict()
    calls = used = prefill = launches = padded = misses = 0
    selected = set()
    for batch in batches:
        live = batch
        for p in order:
            if not live:
                break
            launches += 1
            calls += len(live)
            work = []
            remaining = []
            for i in live:
                length = int(lengths[i])
                if i in cache:
                    work.append(12)
                    cache.move_to_end(i)
                else:
                    work.append(12+length)
                    misses += 1
                    if length <= budget:
                        cache[i] = length
                        used += length
                        while used > budget:
                            used -= cache.popitem(last=False)[1]
                if pred[i,p]:
                    selected.add(i)
                else:
                    remaining.append(i)
            padded += max(work)*len(work)
            prefill += sum(work)
            live = remaining
    assert selected == set(np.flatnonzero(pred.any(1)))
    return dict(calls=calls, prefill=prefill, misses=misses, rounds=launches, padded=padded)


def main(root):
    dev, test = [load(root, s) for s in ("dev","test")]
    cuts = calibrate(dev[1], dev[2])
    lengths, margins, truth = test
    pred = margins >= cuts
    ref, guess = truth.any(1), pred.any(1)
    tp = int((ref & guess).sum())
    print("TP predicted true F1", tp, guess.sum(), ref.sum(), 2*tp/(ref.sum()+guess.sum()))
    plans = list(orders(dev[1]>=cuts, dev[0]))
    candidates = dict(original=tuple(range(6)), calls=min(plans,key=lambda a:a[1])[0],
                      tokens=min(plans,key=lambda a:a[2])[0],
                      oracle=min(orders(pred,lengths),key=lambda a:a[1])[0])
    print(candidates, "cuts", cuts, "max length", max(lengths))
    summary = []
    for name, order in candidates.items():
        for budget in (256,512,1024,2048):
            for policy in ("fixed1","fixed4","fixed8","fixed16","fixed32","sorted16","contiguous","bestfit"):
                result = replay(lengths,pred,order,budget,groups(lengths,budget,policy))
                if policy in ("fixed1","contiguous","bestfit") and max(lengths)<=budget:
                    assert result["prefill"] == lengths.sum()+12*result["calls"]
                if name == "calls" and budget == 512:
                    print(policy,result)
                summary.append(dict(plan=name, order="".join(map(str,order)), budget=budget,
                                    policy=policy, **result))
    with (root/"packing.csv").open("w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary[0], lineterminator="\n")
        w.writeheader()
        w.writerows(summary)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
