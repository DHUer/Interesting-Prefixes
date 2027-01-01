"""Post hoc sensitivity test. Only row lengths and prompt identities use test inputs."""
import json
import sys
from pathlib import Path
from transformers import AutoTokenizer
from run import PLANS, BUDGETS, workload, evaluate
from runtime import MODEL, REV, save

root = Path(sys.argv[1])
tok = AutoTokenizer.from_pretrained(sys.argv[2] if len(sys.argv)>2 else MODEL, revision=REV)
prompts, truth = workload(tok)
data = json.loads((root / "grid.json").read_text())
cuts = {(p,l): c for p,l,c in data["thresholds"]}
scores = {(i,p,l): v for i,p,l,v in json.loads((root / "scores.json").read_text())}
test = list(range(8,32))


def predict(key, *_):
    i,p,l = key
    return scores[i % 8,p,l] > cuts[p,l], True


def observed(key, *_):
    i,p,l = key
    return scores[i,p,l] > cuts[p,l], True


result = []
for b in BUDGETS:
    expected = {i for i in test if all(truth[i % 8])}
    predictions = [evaluate(test, plan, b, prompts, predict) for plan in PLANS]
    best = min(predictions, key=lambda r: (len(expected.symmetric_difference(r["selected"])),r["prefill"]))
    actual = {}
    for plan in PLANS:
        row = evaluate(test, list(plan), b, prompts, observed)
        assert row in data["grid"]
        actual[plan] = row["prefill"]
    result.append(dict(budget=b, original=actual[tuple(data["choices"][str(b)])],
                       projected_plan=best["plan"], predicted=best["prefill"],
                       measured_by_replay=actual[best["plan"]]))
    print(result[-1])
save(root / "horizon.json", result)
