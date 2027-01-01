"""Compare finite margins to unpadded reference prompts. Reproduce failed control in isolation."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from emotions import prompts
from packing import load
from runtime import start, save


@torch.inference_mode()
def main():
    model,tok,out = start()
    rows,suffix = prompts(tok,"test")
    _, observed, _ = load(out,"test")
    reference = []
    yes, no = [tok.encode(s)[0] for s in ("Yes","No")]
    for _,doc,_ in rows[:32]:
        ids = torch.tensor([doc+s for s in suffix],device=model.device)
        logits = model(ids,use_cache=False,logits_to_keep=1).logits[:, -1]
        reference.append((logits[:,yes]-logits[:,no]).tolist())
    reference = np.array(reference)
    assert np.isfinite(reference).all()
    differences = np.abs(reference-observed[:32])
    tests = {}
    for mode in ("left_original","left_newline","anchor_original","anchor_newline"):
        anchor = int(mode.startswith("anchor"))
        pad = tok.encode("\n")[0] if mode.endswith("newline") else tok.pad_token_id
        margins = []
        for s in suffix:
            docs = [d+s for _,d,_ in rows[:32]]
            width = max(map(len,docs))
            ids = torch.tensor([d[:anchor]+[pad]*(width-len(d))+d[anchor:] for d in docs],
                               device=model.device)
            mask = torch.tensor([[1]*anchor+[0]*(width-len(d))+[1]*(len(d)-anchor) for d in docs],
                                device=model.device)
            result = model(ids,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).clamp_min(0),
                           use_cache=False,logits_to_keep=1)
            scores = result.logits[:,-1]
            margins.append((scores[:,yes]-scores[:,no]).tolist())
        x = np.array(margins).T
        valid = np.isfinite(x)
        tests[mode] = dict(nonfinite=int((~valid).sum()),
                           max_error=float(abs(x[valid]-reference[valid]).max()) if valid.any() else None)
        if mode=="anchor_newline":
            assert np.allclose(x,observed[:32],atol=0.05)
    report = dict(code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  count=reference.size, median_error=float(np.median(differences)),
                  maximum_error=float(differences.max()), tests=tests)
    print(report)
    save(out/"padding.json",report)


if __name__=="__main__":
    main()
