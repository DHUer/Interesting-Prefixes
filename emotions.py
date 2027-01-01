"""Frozen document-first semantic predicates on GoEmotions. No comment text in outputs."""
import hashlib
import os
from pathlib import Path
import random

import torch
from runtime import start, save

HASH = {"dev":"575489c079c9de1097062a01738f998590d6b7ead66dd1c9fd1d2ba01fd8bc62",
        "test":"0587b2dd8b27b97352adbfc3fb083d46005c8946657fdc2b1ca8b1cc7f1f8be4"}
LABELS = {0:"admiration", 1:"amusement", 4:"approval", 15:"gratitude", 17:"joy", 18:"love"}


def dataset(split):
    path = Path(os.environ["GOEMOTIONS"]) / (split+".tsv")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == HASH[split]
    lines = path.read_text().splitlines()
    for i in random.Random(42).sample(range(len(lines)), 1024):
        comment, tags, _ = lines[i].rsplit("\t", 2)
        yield i, comment, [int(label in map(int, tags.split(","))) for label in LABELS]


def prompts(tok, split):
    header = "<|im_start|>system\nClassify the emotion in a comment. Answer only Yes or No.<|im_end|>\n<|im_start|>user\nComment: "
    suffixes = [tok.encode("\nDoes this comment express "+label+"?<|im_end|>\n<|im_start|>assistant\n")
                for label in LABELS.values()]
    rows = [(i,tok.encode(header+text),tags) for i,text,tags in dataset(split)]
    return rows, suffixes


@torch.inference_mode()
def main():
    model, tok, out = start()
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    yes, no = [tok.encode(s)[0] for s in ("Yes","No")]
    for split in HASH:
        rows, suffixes = prompts(tok, split)
        for offset in range(0,len(rows),128):
            path = out / f"{split}-{offset:04d}.json"
            if path.exists():
                import json
                assert json.loads(path.read_text())["code"] == code
                continue
            batch = rows[offset:offset+128]
            records = [dict(line=i, length=len(doc), truth=truth, margins=[]) for i,doc,truth in batch]
            for suffix in suffixes:
                for start_idx in range(0,len(batch),32):
                    docs = [d+suffix for _,d,_ in batch[start_idx:start_idx+32]]
                    width = max(map(len,docs))
                    ids = torch.tensor([d[:1]+[tok.encode("\n")[0]]*(width-len(d))+d[1:] for d in docs],device=model.device)
                    valid = torch.tensor([[1]+[0]*(width-len(d))+[1]*(len(d)-1) for d in docs],device=model.device)
                    logits = model(ids, attention_mask=valid, position_ids=(valid.cumsum(-1)-1).clamp_min(0),
                                   use_cache=False, logits_to_keep=1).logits[:, -1]
                    assert torch.isfinite(logits[:,[yes,no]]).all()
                    for j, margin in enumerate((logits[:,yes]-logits[:,no]).tolist()):
                        records[start_idx+j]["margins"].append(margin)
            save(path, dict(code=code, suffix=list(map(len,suffixes)), rows=records))
            print(path, flush=True)


if __name__ == "__main__":
    main()
