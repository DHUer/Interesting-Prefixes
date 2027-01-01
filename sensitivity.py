"""Replay the same test rows in 100 different orders with frozen scores."""
import csv
import json
from pathlib import Path
import random
import statistics
import sys

from transformers import AutoTokenizer
from run import BUDGETS, evaluate, workload
from runtime import MODEL, REV

root = Path(sys.argv[1])
tok = AutoTokenizer.from_pretrained(sys.argv[2] if len(sys.argv) > 2 else MODEL, revision=REV)
prompts, _ = workload(tok)
data = json.loads((root / "grid.json").read_text())
cuts = {(p, l): c for p, l, c in data["thresholds"]}
answers = {(i,p,l): v > cuts[p,l] for i,p,l,v in json.loads((root / "scores.json").read_text())}
rows = []
for budget in BUDGETS:
    for seed in range(100):
        order = list(range(8, 32))
        random.Random(seed).shuffle(order)
        record = dict(budget=budget, seed=seed)
        for window in (1, 4, 24):
            result = evaluate(order, ("10", "D", window), budget, prompts,
                              lambda key, *_: (answers[key], True))
            assert sorted(result["selected"]) == [i for i in range(8,32) if all(answers[i,p,"D"] for p in (0,1))]
            record[f"w{window}"] = result["prefill"]
        rows.append(record)
    for window in (1, 4, 24):
        values = [r[f"w{window}"] for r in rows if r["budget"] == budget]
        print(budget, window, min(values), statistics.median(values), max(values))
with (root / "sensitivity.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
