"""A two-filter OR over a single, complete paper. No corpus text is saved."""
import argparse
import json
import os
from pathlib import Path
import random
import tarfile

import torch
from transformers import DynamicCache

from accelerator import load, measure, sha
from runtime import save

DATA = "a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a"
PLANS = ("serial", "batch", "branch", "stop", "retain")
REPS = 3
CHUNK = 1024


def tasks(tok):
    path = Path(os.environ["QASPER"])
    assert sha(path) == DATA
    with tarfile.open(path) as f:
        papers = json.load(f.extractfile("qasper-dev-v0.3.json"))
    for key, paper in sorted(papers.items()):
        eligible = []
        for q in paper["qas"]:
            labels = {a["answer"]["yes_no"] for a in q["answers"]}
            if len(labels) == 1 and None not in labels:
                eligible.append((q, labels.pop()))
        if len(eligible) < 2:
            continue
        text = "\n\n".join(p for section in paper["full_text"] for p in section["paragraphs"])
        doc = tok.encode("<|im_start|>system\nAnswer Yes or No using the paper.<|im_end|>\n"
                         "<|im_start|>user\nPaper:\n" + text)
        tails, ids, truth = [], [], []
        for q, label in eligible[:2]:
            tails.append(tok.encode("\nQuestion: " + q["question"] +
                                    "<|im_end|>\n<|im_start|>assistant\n"))
            ids.append(q["question_id"])
            truth.append(label)
        assert len(doc) + max(map(len, tails)) < 32768
        yield key, ids, truth, doc, tails


def execute(model, doc, tails, yes, no, plan):
    # Truncate each right-padded suffix at its own logit. Padding lies in the future.
    def prefill(batch):
        past = DynamicCache()
        for i in range(0, len(doc), CHUNK):
            x = torch.tensor([doc[i:i+CHUNK]] * batch, device=model.device)
            past = model(x, past_key_values=past, use_cache=True, logits_to_keep=1).past_key_values
        return past

    def score(past, queries):
        n = len(queries)
        if n > 1 and past.layers[0].keys.shape[0] == 1:
            past = DynamicCache.from_legacy_cache(tuple(
                tuple(t.expand(n, -1, -1, -1) for t in pair) for pair in past.to_legacy_cache()))
        width = max(map(len, queries))
        x = torch.tensor([q + [0] * (width - len(q)) for q in queries], device=model.device)
        cols = torch.tensor([len(q) - 1 for q in queries], device=model.device)
        scores = model(x, past_key_values=past, use_cache=True, logits_to_keep=cols).logits
        ix = torch.arange(n, device=model.device)
        result = (scores[ix, ix, yes] - scores[ix, ix, no]).float()
        assert torch.isfinite(result).all()
        return result.tolist()

    if plan in ("batch", "branch"):
        copies = 2 if plan == "batch" else 1
        margins = score(prefill(copies), tails)
    else:
        copies = 1
        past = prefill(1)
        margins = score(past, tails[:1])
        if plan == "serial" or margins[0] < 0:
            if plan == "retain":
                past.crop(len(doc))
                assert past.get_seq_length() == len(doc)
            else:
                del past
                past = prefill(1)
                copies += 1
            margins.extend(score(past, tails[1:]))
    return dict(margins=margins, tokens=copies*len(doc)+sum(map(len, tails[:len(margins)])))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices=["3b", "7b"])
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    model, tok, board = load(args.size, args.snapshot, args.out, ["document.py"])
    assert all(len(tok.encode(label)) == 1 for label in ("Yes", "No"))
    yes, no = (tok.encode(label)[0] for label in ("Yes", "No"))
    warm = True
    for j, (key, ids, truth, doc, tails) in enumerate(tasks(tok)):
        target = args.out / f"paper-{key}.json"
        if target.exists():
            continue
        if warm:
            for p in PLANS:
                execute(model, doc, tails, yes, no, p)
            warm = False
        records = []
        rng = random.Random(8127 + j)
        for rep in range(REPS):
            for p in rng.sample(PLANS, len(PLANS)):
                r, hw = measure(board, lambda: execute(model, doc, tails, yes, no, p))
                records.append(dict(plan=p, rep=rep, **r, **hw))
        save(target, dict(key=key, questions=ids, truth=truth, length=len(doc),
                          suffixes=list(map(len, tails)), runs=records))
        print(key, len(doc), flush=True)
    assert len(list(args.out.glob("paper-*.json"))) == 11


if __name__ == "__main__":
    main()
