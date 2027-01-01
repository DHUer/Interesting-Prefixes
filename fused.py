"""One-call reformulation of the six-predicate disjunction."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from emotions import LABELS, prompts
from packing import calibrate
from runtime import save, start


@torch.inference_mode()
def main():
    model,tok,out=start()
    suffix = tok.encode("\nDoes this comment express any of the following emotions: "+
                        ", ".join(LABELS.values())+"?<|im_end|>\n<|im_start|>assistant\n")
    yes,no,pad = [tok.encode(s)[0] for s in ("Yes","No","\n")]
    device = model.device
    sync = getattr(torch,device.type).synchronize
    code = {f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
            for f in ("fused.py","emotions.py")}
    def evaluate(rows):
        ids = sorted(range(len(rows)),key=lambda i:-len(rows[i][1]))
        padded = 0
        values = [None]*len(rows)
        for i in range(0,len(ids),32):
            batch = ids[i:i+32]
            docs = [rows[j][1]+suffix for j in batch]
            width = max(map(len,docs))
            padded += width*len(docs)
            x = torch.tensor([d[:1]+[pad]*(width-len(d))+d[1:] for d in docs],device=device)
            m = torch.tensor([[1]+[0]*(width-len(d))+[1]*(len(d)-1) for d in docs],device=device)
            logits = model(x,attention_mask=m,position_ids=m.cumsum(-1)-1,
                           use_cache=False,logits_to_keep=1).logits[:,-1]
            margins = (logits[:,yes]-logits[:,no]).tolist()
            assert np.isfinite(margins).all()
            for j,v in zip(batch,margins):
                values[j]=v
        return dict(margins=values, padded=padded)
    for split in ("dev","test"):
        rows,_ = prompts(tok,split)
        for i in range(8):
            path = out/f"fused-{split}-{i}.json"
            if path.exists():
                assert json.loads(path.read_text())["code"]==code
                continue
            chunk = rows[128*i:128*(i+1)]
            if i==0:
                evaluate(chunk[:32])
            sync()
            start_time = time.perf_counter()
            result = evaluate(chunk)
            sync()
            result["seconds"]=time.perf_counter()-start_time
            save(path,dict(code=code,lines=[r[0] for r in chunk],truth=[int(any(r[2])) for r in chunk],
                           suffix=len(suffix),**result))
            print(split,i,result["seconds"],flush=True)


if __name__=="__main__":
    main()
