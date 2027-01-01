# Restart Interesting-Prefixes on the RTX 5080

The reference run lives in [results/mac-full](results/mac-full). Keep it unchanged.
This is an inference checkpoint. No model was trained. The scripts recreate the
synthetic inputs and load Qwen/Qwen2.5-0.5B-Instruct at Hugging Face revision
`7ae557604adf67be50417f59c2c2f167def9a775`. The Mac used a local snapshot.
Its model.safetensors SHA-256 was
`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`.
Weights and virtual environments are excluded from Git.

## Second data point

Run in Linux or WSL2 with Bash, a recent NVIDIA driver and Python 3.12.
Use a CUDA build of PyTorch supporting Blackwell (sm_120). The following uses
the CUDA 12.8 wheel index. The Mac used PyTorch 2.16.0 and NumPy 2.6.0.
Record any version differences when comparing results. CUDA has not been tested here.

```bash
git clone https://github.com/DHUer/Interesting-Prefixes.git
cd Interesting-Prefixes
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(), torch.cuda.get_arch_list()); print(torch.ones(1,device="cuda")+1)'
mkdir -p results/rtx5080
nvidia-smi > results/rtx5080/gpu.txt
python -m pip freeze > results/rtx5080/packages.txt
git rev-parse HEAD > results/rtx5080/commit.txt
bash experiment.sh cuda results/rtx5080
```

For an interrupted run, reactivate the environment and repeat the last command.
The runner checks hardware, software, model revision and hashes of run.py and
runtime.py before resuming. If these change or you modify the analysis scripts,
choose a new output directory. Use one writer per directory. Keep other GPU
work idle. Verify any local snapshot yourself since the revision argument
does not validate local files.

## Completion and comparison

The offline form is `bash experiment.sh mps results/new-mac /path/to/snapshot`.
The runner skips completed trials and scores. A complete run contains 128
margins, a 48-cell grid, 144 trial JSON files, summary.txt, horizon.json and
sensitivity.csv. Recheck with `python report.py results/rtx5080`. A failed
cached-versus-replay assertion may indicate a margin near a decision threshold.
Preserve that run and inspect the scores before changing precision or thresholds.

Compare summary.txt by budget and plan. Verify selected row IDs in grid.json
and call and token counts before interpreting latency differences. Each device
fits its own cuts on the same eight calibration rows. If predictions differ,
report them and restrict direct speed comparisons to equivalent work. Next
extend the test to longer, independently labeled documents and actual batched
inference before drawing a serving-engine conclusion.

After both reports pass, run the following from the repository root.

```bash
python compare.py results/mac-full results/rtx5080 > results/rtx5080/comparison.csv
```

Expect 48 rows plus a header. A ratio above one means CUDA took less time.
The script leaves the ratio blank when the trial records differ after removing
elapsed time. Inspect scores.json and grid.json before interpreting these rows.

The runner also writes distance.csv. Compare its breakpoints across devices only when predicate decisions match.
