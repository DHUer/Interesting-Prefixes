"""Separate score drift, cut drift, and schedule effects. No inputs or GPU needed."""
import json
from pathlib import Path

import numpy as np

from packing import calibrate, load, orders

POLICIES = ("sorted32", "sorted8", "contiguous", "sorted")


def read(root):
    def get(name):
        return json.loads((root/name).read_text())

    dev = load(root, "dev")
    test = load(root, "test")
    cuts = calibrate(dev[1], dev[2])
    order = min(orders(dev[1] >= cuts, dev[0]), key=lambda t: t[1])[0]
    ref = (test[1] >= cuts).any(1)
    ids = [[row["line"] for j in range(0, 1024, 128)
            for row in get(f"{split}-{j:04d}.json")["rows"]] for split in ("dev", "test")]
    trials = [get(f"heldout-{i}.json")["records"] for i in range(1, 8)]
    times = np.array([[t[p]["seconds"] for t in trials] for p in POLICIES])
    assert np.isfinite(times).all() and times.min() > 0
    print(root, "order", order, "cuts", cuts, "selected", ref.sum())
    draws = np.random.default_rng(193).integers(7, size=(10000, 7))
    for p, row in zip(POLICIES, times, strict=True):
        ratio = times[-1][draws].sum(1)/row[draws].sum(1)
        print(p, "seconds", round(row.sum(), 4), "sorted/plan", round(times[-1].sum()/row.sum(), 4),
              "CI", np.quantile(ratio, [.025, .975]).round(4), "sorted wins", sum(times[-1] < row))
    return ids, dev, test, cuts, ref, get("environment.json")


def main():
    for tag in ("", "3b-"):
        a, b = [read(Path(f"results/emotions-{tag}{name}")) for name in ("mac", "rtx5080")]
        assert a[0] == b[0]
        for split in (1, 2):
            for field in (0, 2):
                assert np.array_equal(a[split][field], b[split][field])
        for key in ("revision", "model", "dtype", "source"):
            assert a[-1][key] == b[-1][key]
        for device, margin in zip(("Mac", "CUDA"), (a[2][1], b[2][1])):
            for origin, cuts in zip(("Mac", "CUDA"), (a[3], b[3])):
                y = (margin >= cuts).any(1)
                print(device, "scores", origin, "cuts", "selected", sum(y),
                      "different vs Mac", sum(y != a[4]), "vs CUDA", sum(y != b[4]))
        swapped = a[3].copy()
        swapped[2] = b[3][2]
        y = (b[2][1] >= swapped).any(1)
        print("CUDA scores with only approval cut changed from Mac to CUDA", sum(y),
              "different vs CUDA scores at Mac cuts", sum(y != (b[2][1] >= a[3]).any(1)),
              "vs all CUDA cuts", sum(y != b[4]))
        # Distinguish two close dev optima from score instability across the corpus.
        for label in range(6):
            print("label", label, "dev F1 at Mac and CUDA cuts on each device")
            for name, data in zip(("Mac", "CUDA"), (a, b)):
                truth = data[1][2][:, label]
                hits = data[1][1][:, label, None] >= np.array([a[3][label], b[3][label]])
                print(name, 2*(hits * truth[:, None]).sum(0)/(hits.sum(0)+truth.sum()))


if __name__ == "__main__":
    main()
