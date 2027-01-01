"""Pinned CUDA models and synchronized per-request measurements for the extension."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time

import numpy as np
import pynvml as nv
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from runtime import save
from scale import MODEL, REV, SHARDS

MODELS = {
    "3b": (MODEL, REV, SHARDS),
    "7b": ("unsloth/Qwen2.5-7B-Instruct-bnb-4bit", "bdd404162d94997f390efbfa660eb3f21cbbc81d",
           {"model.safetensors": "99b85155b7bb40344d8c3938c8ec1147b27028804bca5d2e5559cb8e6533747d"}),
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(size, folder, out, sources):
    torch.manual_seed(42)
    nv.nvmlInit()
    assert torch.cuda.device_count() == nv.nvmlDeviceGetCount() == 1
    board = nv.nvmlDeviceGetHandleByIndex(0)
    name, rev, weights = MODELS[size]
    files = {p.name: sha(p) for p in sorted(folder.iterdir()) if p.is_file()}
    assert all(files[k] == v for k, v in weights.items())
    dtype = torch.float16 if size == "3b" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        folder, dtype=dtype, attn_implementation="sdpa", device_map={"": 0},
        local_files_only=True).eval()
    assert all(p.is_cuda for p in model.parameters())
    assert bool(getattr(model, "is_loaded_in_4bit", False)) == (size == "7b")
    assert model.config._attn_implementation == "sdpa"
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    meta = dict(model=name, revision=rev, files=files, dtype=str(dtype), attention="sdpa",
                device=torch.cuda.get_device_name(), driver=nv.nvmlSystemGetDriverVersion(),
                cuda=torch.version.cuda, os=platform.system(), release=platform.release(),
                python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                packages={k: version(k) for k in ("accelerate", "bitsandbytes", "transformers", "nvidia-ml-py")},
                code={f: sha(Path(__file__).with_name(f)) for f in ["accelerator.py", *sources]})
    out.mkdir(exist_ok=True, parents=True)
    target = out / "environment.json"
    if target.exists() and json.loads(target.read_text()) != meta:
        raise ValueError("Changed run specification. Choose a fresh output directory.")
    save(target, meta)
    return model, tok, board


def measure(board, fn):
    """Whole-board counter deltas. GPU work outside this process is also counted."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    e = nv.nvmlDeviceGetTotalEnergyConsumption(board)
    start = time.perf_counter_ns()
    result = fn()
    torch.cuda.synchronize()
    ms = (time.perf_counter_ns() - start) / 1e6
    joules = (nv.nvmlDeviceGetTotalEnergyConsumption(board) - e) / 1000
    return result, dict(ms=ms, joules=joules, peak_bytes=torch.cuda.max_memory_allocated())
