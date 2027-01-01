"""Validate QASPER OR decisions and compare paired document totals."""
import json
from pathlib import Path
import sys

import numpy as np

from accelerator import sha
from document import PLANS, REPS


def report(root):
    data = [json.loads(p.read_text()) for p in sorted(root.glob("paper-*.json"))]
    assert len(data) == len({d["key"] for d in data}) == 11
    assert len({q for d in data for q in d["questions"]}) == 22
    meta = json.loads((root/"environment.json").read_text())
    for name, digest in meta["code"].items():
        assert sha(Path(__file__).with_name(name)) == digest
    length = [d["length"] for d in data]
    truth = np.array([any(d["truth"]) for d in data])
    print(root.name, "tokens", min(length), np.median(length), max(length), "positives", sum(truth))
    times, outputs = {}, {}
    totals = []
    for plan in PLANS:
        per_doc, pred, energy, peak, tokens, calls = [], [], [], [], [], []
        for d in data:
            r = [a for a in d["runs"] if a["plan"] == plan]
            assert len(d["runs"]) == REPS*len(PLANS)
            assert sorted(x["rep"] for x in r) == list(range(REPS))
            for x in r:
                y = x["margins"]
                count = 1 if plan in ("stop", "retain") and y[0] >= 0 else 2
                assert len(y) == count and np.isfinite(y).all()
                copies = 1 if plan in ("retain", "branch") else count
                assert x["tokens"] == copies*d["length"] + sum(d["suffixes"][:count])
                assert x["ms"] > 0 and x["peak_bytes"] > 0 and x["joules"] >= 0
                peak.append(x["peak_bytes"])
            assert len({tuple(a["margins"]) for a in r}) == 1
            pred.append(max(y) >= 0)
            calls.append(count)
            tokens.append(x["tokens"])
            per_doc.append(np.median([a["ms"] for a in r]))
            energy.append(np.median([a["joules"] for a in r]))
        times[plan] = np.array(per_doc)
        outputs[plan] = np.array(pred)
        print(plan, "ms", round(sum(per_doc), 2), "board J", round(sum(energy), 2),
              "peak MiB", round(max(peak)/2**20, 1), "tokens", sum(tokens), "calls", sum(calls),
              "correct", sum(truth == pred), "different vs serial", sum(outputs["serial"] != pred))
    draws = np.random.default_rng(917).integers(len(data), size=(10000, len(data)))
    for a, b in (("branch","batch"), ("branch","serial"), ("retain","stop"), ("branch","retain")):
        x, y = times[a], times[b]
        print(a, "/", b, round(x.sum()/y.sum(), 4),
              np.quantile(x[draws].sum(1)/y[draws].sum(1), [.025, .975]).round(4),
              "wins", sum(x < y), "disagreements", sum(outputs[a] != outputs[b]))
    return [[d[k] for k in ("key", "questions", "truth", "length", "suffixes")] for d in data]


if __name__ == "__main__":
    small, large = map(report, map(Path, sys.argv[1:]))
    assert small == large
