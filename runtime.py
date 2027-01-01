import argparse
import hashlib
import json
import platform
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REV = "7ae557604adf67be50417f59c2c2f167def9a775"


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def start():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local", help="Directory containing the pinned HF snapshot")
    args = parser.parse_args()
    device, out = args.device, args.out
    out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(42)
    hardware = platform.machine()
    if device == "cuda":
        hardware = torch.cuda.get_device_name()
    elif device == "mps":
        import subprocess
        hardware = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    meta = dict(device=device, hardware=hardware, os=platform.system(), release=platform.release(),
                python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                transformers=transformers.__version__, model=MODEL, revision=REV,
                dtype="float32" if device == "cpu" else "float16",
                source={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in Path(__file__).parent.glob("*.py") if p.name in ("run.py", "runtime.py")})
    path = out / "environment.json"
    if path.exists() and json.loads(path.read_text()) != meta:
        raise ValueError("Environment or code changed. Use a fresh output directory.")
    save(path, meta)
    name = args.local or MODEL
    tokenizer = AutoTokenizer.from_pretrained(name, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=REV, dtype=getattr(torch, meta["dtype"]), attn_implementation="eager"
    ).to(device).eval()
    return model, tokenizer, out
