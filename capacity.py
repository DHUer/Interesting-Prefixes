"""Paired cache and batch capacity controls on the seven original GoEmotions shards."""
import hashlib
import json
import sys
import os
from pathlib import Path
import random
import time

import pynvml as nv
import torch

import batch
from emotions import prompts
from packing import calibrate, load, orders
from runtime import save, start

# The 66-token maximum is fixed from the original replay. Include recomputation
# with identical group membership at both of the larger batch sizes.
PLANS = ("retain512", "reuse32", "fresh32", "reuse128", "fresh128")
REPS = 3


def groups(lengths, plan):
    if plan == "retain512":
        batch.BUDGET = 512
        return batch.schedule(lengths, "sorted")
    width = 128 if plan.endswith("128") else 32
    batch.BUDGET = width * 66
    rank = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    return [rank[j:j+width] for j in range(0, len(lengths), width)]


@torch.inference_mode()
def main():
    model, tok, out = start()
    source = Path(os.environ["SCORES"])
    assert json.loads((source/"environment.json").read_text()) == json.loads((out/"environment.json").read_text())
    nv.nvmlInit()
    assert torch.cuda.device_count() == nv.nvmlDeviceGetCount() == 1
    handle = nv.nvmlDeviceGetHandleByIndex(0)
    dev = load(source, "dev")
    test = load(source, "test")
    cuts = calibrate(dev[1], dev[2])
    order = min(orders(dev[1] >= cuts, dev[0]), key=lambda x: x[1])[0]
    rows, tails = prompts(tok, "test")
    assert [len(r[1]) for r in rows] == test[0].tolist() and max(test[0]) <= 66
    code = {n: hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
            for n in ("capacity.py", "batch.py", "emotions.py", "packing.py")}

    def trial(shard, plan):
        part = rows[128*shard:128*(shard+1)]
        batches = groups([len(r[1]) for r in part], plan)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        e = nv.nvmlDeviceGetTotalEnergyConsumption(handle)
        tic = time.perf_counter_ns()
        result = batch.execute(model, tok, part, tails, order, cuts, batches, not plan.startswith("fresh"))
        torch.cuda.synchronize()
        duration = (time.perf_counter_ns() - tic)/1e6
        energy = (nv.nvmlDeviceGetTotalEnergyConsumption(handle)-e)/1000
        return dict(plan=plan, ms=duration, joules=energy,
                    peak_bytes=torch.cuda.max_memory_allocated(), **result)

    for plan in PLANS:
        trial(0, plan)
    for shard in range(1, 8):
        target = out/f"shard-{shard}.json"
        if target.exists():
            assert json.loads(target.read_text())["code"] == code
            continue
        rng = random.Random(749 + shard)
        runs = [dict(rep=r, **trial(shard, p)) for r in range(REPS) for p in rng.sample(PLANS, len(PLANS))]
        save(target, dict(code=code, shard=shard, cuts=cuts.tolist(), order=order, runs=runs))
        print(shard, flush=True)


if __name__ == "__main__":
    if "--large" in sys.argv:
        import runtime
        import scale
        sys.argv.remove("--large")
        runtime.MODEL, runtime.REV = scale.MODEL, scale.REV
        if "--local" in sys.argv:
            folder = Path(sys.argv[sys.argv.index("--local")+1])
            for filename, digest in scale.SHARDS.items():
                with (folder/filename).open("rb") as fp:
                    assert hashlib.file_digest(fp, "sha256").hexdigest() == digest
    main()
