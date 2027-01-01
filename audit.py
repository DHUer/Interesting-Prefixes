"""Frozen selective-fusion audit. See ROUTING_PROTOCOL.md before running."""
import hashlib
import json
import os
from pathlib import Path
import random

import torch

from emotions import LABELS, prompts
from runtime import start, save

SHA = "1c254a142be5c00e80d819b9ae1bbd36d94b2eeb8f4b1271846508d57e57d9c5"
WIDTH = 128


def inputs(tok):
    path = Path(os.environ["GOEMOTIONS"])/"train.tsv"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    lines = path.read_text().splitlines()
    assert len(lines)==43410
    header = "<|im_start|>system\nClassify the emotion in a comment. Answer only Yes or No.<|im_end|>\n<|im_start|>user\nComment: "
    _,suffixes = prompts(tok,"dev")
    suffixes.append(tok.encode("\nDoes this comment express any of the following emotions: "+
                                ", ".join(LABELS.values())+"?<|im_end|>\n<|im_start|>assistant\n"))
    rng=random.Random(20270101)
    rows=[]
    for _ in range(2048):
        i=rng.randrange(len(lines))
        comment,tags,_=lines[i].rsplit("\t",2)
        y=bool(set(map(int,tags.split(","))) & set(LABELS))
        rows.append((i,tok.encode(header+comment),y))
    assert max(len(row[1]) for row in rows)+max(map(len,suffixes))<=WIDTH
    return rows,suffixes


@torch.inference_mode()
def main():
    model,tok,out=start()
    rows,suffixes=inputs(tok)
    yes,no,pad = [tok.encode(s)[0] for s in ("Yes","No","\n")]
    code = {name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("audit.py","emotions.py","ROUTING_PROTOCOL.md")}

    def score(batch):
        assert len(batch)==32
        margins=[]
        for suffix in suffixes:
            docs=[doc+suffix for _,doc,_ in batch]
            ids=torch.tensor([d[:1]+[pad]*(WIDTH-len(d))+d[1:] for d in docs],device=model.device)
            mask=torch.tensor([[1]+[0]*(WIDTH-len(d))+[1]*(len(d)-1) for d in docs],device=model.device)
            logits=model(ids,attention_mask=mask,position_ids=mask.cumsum(-1)-1,
                         use_cache=False,logits_to_keep=1).logits[:, -1]
            margins.append(logits[:,yes]-logits[:,no])
        m=torch.stack(margins,dim=1)
        assert torch.isfinite(m).all()
        return m.tolist()

    for i in range(64):
        target=out/f"audit-{i:02d}.json"
        if target.exists():
            assert json.loads(target.read_text())["code"]==code
            continue
        batch=rows[i*32:i*32+32]
        data=dict(code=code,lines=[r[0] for r in batch],truth=[r[2] for r in batch],
                  margins=score(batch))
        if i==0:
            data["reversed"]=score(batch[::-1])[::-1]
        save(target,data)
        print(i,flush=True)


if __name__=="__main__":
    main()
