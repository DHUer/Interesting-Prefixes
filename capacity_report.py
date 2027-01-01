"""Reconstruct calls on each shard, compare timings and count changed row IDs."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from capacity import PLANS, REPS, groups
from packing import load, orders, calibrate


def main(root, scores):
    dev = load(scores, "dev")
    test = load(scores, "test")
    cuts = calibrate(dev[1], dev[2])
    order = min(orders(dev[1] >= cuts, dev[0]), key=lambda x: x[1])[0]
    times = {p: [] for p in PLANS}
    energy = {p: [] for p in PLANS}
    peak = {p: [] for p in PLANS}
    outputs = {p: [] for p in PLANS}
    for i in range(1, 8):
        d = json.loads((root/f"shard-{i}.json").read_text())
        for f, digest in d["code"].items():
            assert hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() == digest
        assert d["cuts"] == cuts.tolist() and d["order"] == list(order) and d["shard"] == i
        sl = slice(i*128, (i+1)*128)
        lengths = test[0][sl]
        assert len(d["runs"]) == len(PLANS)*REPS
        for width in ("32", "128"):
            for rep in range(REPS):
                paired = {r["plan"]:r for r in d["runs"] if r["rep"] == rep}
                cached, fresh = (paired[p+width] for p in ("reuse", "fresh"))
                assert [(i,j) for i,j,_ in cached["decisions"]] == [(i,j) for i,j,_ in fresh["decisions"]]
                assert cached["peak"] <= 66*int(width) and fresh["peak"] == 0
        for p in PLANS:
            runs = [r for r in d["runs"] if r["plan"] == p]
            assert [r["rep"] for r in runs] == list(range(REPS))
            for r in runs:
                assert r["ms"] > 0 and r["joules"] >= 0 and r["peak_bytes"] > 0
                log = {(j, k): v for j,k,v in r["decisions"]}
                assert len(log) == r["calls"] == len(r["decisions"])
                work = padded = peak_slots = count = rounds = 0
                y = np.zeros(128, dtype=bool)
                for ids in groups(lengths, p):
                    width = max(lengths[ids])
                    if not p.startswith("fresh"):
                        peak_slots = max(peak_slots, width*len(ids))
                    for k in order:
                        if not ids:
                            break
                        rounds += 1
                        miss = p.startswith("fresh") or k == order[0]
                        for j in ids:
                            assert np.isfinite(log[j,k])
                            y[j] = log[j,k] >= cuts[k]
                            count += 1
                            work += 12 + (lengths[j] if miss else 0)
                            padded += 12 + (width if miss else 0)
                        ids = [j for j in ids if not y[j]]
                assert (work, padded, peak_slots, count, rounds) == tuple(
                    r[k] for k in ("prefill", "padded", "peak", "calls", "rounds"))
                outputs[p].append(y)
                peak[p].append(r["peak_bytes"])
            times[p].append(np.median([r["ms"] for r in runs]))
            energy[p].append(np.median([r["joules"] for r in runs]))
    draws = np.random.default_rng(712).integers(7, size=(10000, 7))
    for p in PLANS:
        runs = np.array(outputs[p]).reshape(7, REPS, 128)
        assert (runs == runs[:, :1]).all()
        print(p, "seconds", round(sum(times[p])/1000, 4), "board joules", round(sum(energy[p]), 2),
              "max allocated MiB", round(max(peak[p])/2**20, 1),
              "changes vs retain512", (runs[:, 0] != np.array(outputs["retain512"])[::REPS]).sum())
    for a, b in (("reuse32","fresh32"), ("reuse128","fresh128"), ("reuse128","reuse32"),
                 ("reuse128","retain512"), ("fresh128","fresh32")):
        x, y = map(np.array, (times[a], times[b]))
        print(a, "/", b, round(x.sum()/y.sum(), 4),
              np.quantile(x[draws].sum(1)/y[draws].sum(1), [.025, .975]).round(4),
              "changes", (np.array(outputs[a])[::REPS] != np.array(outputs[b])[::REPS]).sum())


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
