"""Compare only matching replay-validated work after report.py passes."""
import csv
import json
from pathlib import Path
from statistics import median
import sys


def trials(root):
    cells = {}
    for path in root.glob("trial-*.json"):
        trial = json.loads(path.read_text())
        key = (trial["budget"], *trial["plan"])
        elapsed = trial.pop("seconds")
        work, times = cells.setdefault(key, (trial, []))
        assert trial == work and elapsed > 0, path
        times.append(elapsed)
    assert len(cells) == 48 and all(len(v[1]) == 3 for v in cells.values())
    return cells


base, target = map(Path, sys.argv[1:])
for field in ("model", "revision", "dtype", "source"):
    assert len({json.dumps(json.loads((p / "environment.json").read_text())[field], sort_keys=True)
                for p in (base, target)}) == 1, field
a, b = trials(base), trials(target)
assert a.keys() == b.keys()
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["budget", "order", "layout", "window", "matched", "base_ms", "target_ms", "base_over_target"])
for key in sorted(a):
    matched = a[key][0] == b[key][0]
    x, y = (1000 * median(c[key][1]) for c in (a, b))
    writer.writerow([*key, matched, x, y, x/y if matched else ""])
