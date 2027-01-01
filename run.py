"""Conjunctive filters with segment-level KV reuse."""
from collections import OrderedDict
from itertools import product
import json
import random
import time

import torch
from transformers import DynamicCache
from runtime import start, save

PLANS = list(product(("01", "10"), ("I", "D"), (24, 4, 1)))
BUDGETS = (0, 512, 2048, 8192)


def workload(tok):
    def encode(s):
        return tuple(tok.encode(s, add_special_tokens=False))

    header = encode("<|im_start|>system\nAnswer Yes or No only.<|im_end|>\n<|im_start|>user\n")
    end = encode("<|im_end|>\n<|im_start|>assistant\n")
    questions = [encode("Question: " + q + " Answer Yes or No.\n") for q in
                 ("Did the package arrive late?", "Was the product damaged?")]
    prompts, truth = {}, {}
    for i in range(32):
        late, damage = i % 4 != 0, i % 8 in (1, 3, 4, 5)
        truth[i] = [late, damage]
        item = ("lamp", "chair", "desk", "shelf", "mirror")[i % 5]
        review = f"Review {i}: I ordered a {item} for my apartment. "
        review += ("I compared a few options online and looked through the photos. "
                   "The listing included the measurements, assembly instructions and a choice of colors. "
                   "I chose the plain version to match my room. "
                   "The store sent a receipt by email and gave me a tracking number. "
                   "I was at home when the driver rang the bell. "
                   "I opened the box and checked every part against the list. ")
        review += "The package arrived three days late. " if late else "The package arrived on time. "
        review += f"The {item} was broken and badly damaged." if damage else f"The {item} was in perfect condition."
        doc = encode(review + "\n")
        for p, q in enumerate(questions):
            prompts[i, p, "D"] = (header + doc, q + end)
            prompts[i, p, "I"] = (header + q, doc + end)
    return prompts, truth


def evaluate(rows, plan, budget, prompts, answer):
    order, layout, window = plan
    cache = OrderedDict()
    used = hits = total = calls = 0
    selected = []
    for offset in range(0, len(rows), window):
        live = rows[offset:offset+window]
        for p in map(int, order):
            passed = []
            for i in live:
                key = (i, p, layout)
                prefix, suffix = prompts[key]
                total += len(prefix) + len(suffix)
                calls += 1
                state = cache.pop(prefix, None)
                if state is not None:
                    hits += len(prefix)
                keep = len(prefix) <= budget
                yes, new = answer(key, prefix, suffix, state, keep)
                if keep:
                    if state is None:
                        used += len(prefix)
                    while used > budget:
                        used -= len(cache.popitem(last=False)[0])
                    cache[prefix] = new
                if yes:
                    passed.append(i)
            live = passed
        selected.extend(live)
    return dict(plan=plan, budget=budget, calls=calls, total=total, hits=hits,
                prefill=total-hits, selected=selected)


@torch.inference_mode()
def main():
    model, tok, out = start()
    prompts, truth = workload(tok)
    assert all(len(tok.encode(s)) == 1 for s in ("Yes", "No"))
    yes, no = [tok.encode(s)[0] for s in ("Yes", "No")]

    def score(key, prefix, suffix, state, keep):
        ids = suffix if state is not None else prefix + suffix
        past = DynamicCache.from_legacy_cache(state) if state is not None else None
        result = model(torch.tensor([ids], device=model.device), past_key_values=past,
                       use_cache=True, logits_to_keep=1)
        if keep and state is None:
            state = tuple(tuple(t[:, :, :len(prefix)].clone() for t in pair)
                          for pair in result.past_key_values.to_legacy_cache())
        scores = result.logits[0, -1]
        return (scores[yes] - scores[no]).item(), state

    labels = out / "scores.json"
    if not labels.exists():
        save(labels, [[*key, score(key, a, b, None, False)[0]] for key, (a, b) in prompts.items()])
    margins = {(i, p, l): y for i, p, l, y in json.loads(labels.read_text())}
    thresholds = {}
    for p, layout in product(range(2), "ID"):
        x = [margins[i, p, layout] for i in range(8)]
        values = sorted(set(x))
        cuts = [values[0]-1, values[-1]+1] + [(a+b)/2 for a, b in zip(values, values[1:])]
        thresholds[p, layout] = min(cuts, key=lambda c: (
            sum((v > c) != truth[i][p] for i, v in enumerate(x)), abs(c)))
    answers = {k: v > thresholds[k[1:]] for k, v in margins.items()}

    def infer(key, *args):
        margin, state = score(key, *args)
        return margin > thresholds[key[1:]], state

    def replay(key, *_):
        return answers[key], True

    test = list(range(8, 32))
    grid, choices = [], {}
    for budget in BUDGETS:
        scores = [evaluate(list(range(8)), plan, budget, prompts, replay) for plan in PLANS]
        expected = {i for i in range(8) if all(truth[i])}
        choices[budget] = min(scores, key=lambda r: (
            len(expected.symmetric_difference(r["selected"])), r["prefill"]))["plan"]
        grid.extend(evaluate(test, plan, budget, prompts, replay) for plan in PLANS)
    save(out / "grid.json", dict(truth=truth, choices=choices, grid=grid,
                                 thresholds=[[p, l, c] for (p, l), c in thresholds.items()]))
    jobs = list(product(BUDGETS, PLANS))
    evaluate(test[:3], ("01", "D", 1), 512, prompts, infer)
    for rep in range(3):
        random.Random(42 + rep).shuffle(jobs)
        for b, plan in jobs:
            path = out / f"trial-{rep}-{b}-{plan[0]}-{plan[1]}-{plan[2]}.json"
            if path.exists():
                continue
            if model.device.type != 'cpu':
                getattr(torch, model.device.type).synchronize()
            before = time.perf_counter()
            result = evaluate(test, plan, b, prompts, infer)
            if model.device.type != 'cpu':
                getattr(torch, model.device.type).synchronize()
            seconds = time.perf_counter() - before
            assert result == evaluate(test, plan, b, prompts, replay), result
            save(path, dict(**result, seconds=seconds))
            print(path, seconds, flush=True)


if __name__ == "__main__":
    main()
