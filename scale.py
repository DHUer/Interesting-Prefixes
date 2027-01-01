"""Run an existing inference protocol with a pinned 3B model."""
import hashlib
import importlib
import json
from pathlib import Path
import sys

import runtime

MODEL = "Qwen/Qwen2.5-3B-Instruct"
REV = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
SHARDS = {
    "model-00001-of-00002.safetensors":"67347b23fb4165b652eb6611f5e1f2a06dfcddba8e909df1b2b0b1857bee06c2",
    "model-00002-of-00002.safetensors":"a40d941d0e7e0b966ad8b62bb6d6b7c88cce1299197b599d9d0a4ce59aabfc1d",
}


def main():
    task = sys.argv.pop(1)
    if task not in ("qa","pooled","context_control","emotions","heldout","batch","verify_padding"):
        raise ValueError(task)
    if "--local" in sys.argv:
        folder = Path(sys.argv[sys.argv.index("--local")+1])
        for name, digest in SHARDS.items():
            with (folder/name).open("rb") as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
                    raise ValueError(f"Unexpected weights in {name}")
    runtime.MODEL, runtime.REV = MODEL, REV
    mod = importlib.import_module(task)
    original = runtime.start

    def start():
        model,tok,out = original()
        if model.config.num_hidden_layers!=36 or model.config.hidden_size!=2048:
            raise ValueError("Wrong model configuration")
        path = out / "scale.json"
        spec = dict(model=MODEL, revision=REV, shards=SHARDS,
                    launcher=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        if path.exists() and json.loads(path.read_text())!=spec:
            raise ValueError("Use a fresh directory")
        runtime.save(path,spec)
        return model,tok,out
    mod.start = start
    mod.main()


if __name__=="__main__":
    main()
