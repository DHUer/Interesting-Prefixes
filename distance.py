"""Exact reuse distance for unique document prefixes under a two-filter schedule."""
import csv
import json
from pathlib import Path
import sys

from transformers import AutoTokenizer
from runtime import MODEL, REV
from run import evaluate, workload

root = Path(sys.argv[1])
tok = AutoTokenizer.from_pretrained(sys.argv[2] if len(sys.argv) > 2 else MODEL, revision=REV)
prompts, _ = workload(tok)
data = json.loads((root / "grid.json").read_text())
cuts = {(p,l): c for p,l,c in data["thresholds"]}
answers = {(i,p,l): v > cuts[p,l] for i,p,l,v in json.loads((root / "scores.json").read_text())}
rows = []
for order in ("01", "10"):
    first = int(order[0])
    for window in (1, 4, 24):
        stack = []
        distances = []
        for offset in range(8, 32, window):
            batch = list(range(offset, offset + window))
            for i in batch + [i for i in batch if answers[i,first,"D"]]:
                prefix = prompts[i,first,"D"][0]
                if prefix in stack:
                    distance = sum(map(len, stack[stack.index(prefix):]))
                    distances.append((distance, len(prefix)))
                    stack.remove(prefix)
                stack.append(prefix)
        assert len(stack) == 24
        for r in data["grid"]:
            if r["plan"] == [order, "D", window]:
                assert r["hits"] == sum(size for d,size in distances if d <= r["budget"])
        # Prefixes larger than the budget bypass LRU, so check the small
        # budgets separately and validate both sides of every breakpoint.
        largest = max(map(len, stack))
        budgets = set(range(largest + 1)) | {b for d,_ in distances for b in (d-1,d)}
        previous = None
        for budget in sorted(budgets):
            hits = sum(size for d,size in distances if d <= budget)
            actual = evaluate(list(range(8,32)), (order, "D", window), budget,
                              prompts, lambda key, *_: (answers[key], True))["hits"]
            if budget >= largest:
                assert hits == actual
            hits = actual
            if hits == previous:
                continue
            previous = hits
            rows.append(dict(order=order, window=window, budget=budget, hits=hits))
        print(order, window, rows[-1])
with (root / "distance.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
