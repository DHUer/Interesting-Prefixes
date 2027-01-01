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

## GoEmotions and batched execution

Use the same environment and a fresh directory. Run from the repository root.

```bash
set -euo pipefail
export GOEMOTIONS=../goemotions
mkdir -p "$GOEMOTIONS"
for split in dev test; do
    curl -fLsS "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/$split.tsv" -o "$GOEMOTIONS/$split.tsv"
done
out=results/emotions-rtx5080
python emotions.py --device cuda --out "$out"
python packing.py "$out" | tee "$out/packing.txt"
python test_schedule.py
python batch.py --device cuda --out "$out"
python batch_report.py "$out" | tee "$out/batch.txt"
```

For Mac substitute mps and results/emotions-mac. For offline use supply
`--local /path/to/model` to emotions.py and batch.py. Both scripts must use
the same model. Hash checks enforce the dataset versions. Repeating these
commands skips finished chunks and trials. Start a fresh directory for any
changes to code or dependencies. Keep other GPU work idle while timing.

Expect 16 score chunks, 128 rows in packing.csv and 18 timed trials. Compare
calibrated thresholds, predicate order, calls and changed IDs before comparing
speed. Each device calibrates on its own dev scores. JSON records use row
indices and numeric outcomes. Keep downloaded comments outside Git. The
padded batch budget covers only retained prefixes between predicate calls.
Transient model activations, selected copies and output tensors are extra.

Run `python verify_padding.py --device cuda --out "$out"` with the same
snapshot arguments and data environment after the score chunks are complete.
It compares 192 margins to unpadded inference and intentionally exercises
four padding variants. Nonfinite counts in the diagnostic controls are
recorded separately. Any nonfinite production margin fails the run.

The separate seven-shard comparison covers test positions 128–1023. Run
after batch.py with other accelerator work idle. This control uses one pass
per shard in randomized policy order. Only positions 0–127 serve as warmup.

```bash
python heldout.py --device cuda --out "$out"
python heldout_report.py "$out" | tee "$out/heldout.txt"
```

Expect seven shard files and four summary lines. The script checks that
the observed calls follow short-circuit order and that prefill matches
the expected document and suffix lengths. Check disagreement counts
before comparing performance across plans or devices.

## Fused prompt, selective routing and frozen audit

Keep the original GOEMOTIONS directory and 0.5B score files. Download the
third split into that directory. The audit samples with replacement from
the training file strictly for evaluation. The scripts do not train a model.

```bash
set -euo pipefail
curl -fLsS https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/train.tsv -o "$GOEMOTIONS/train.tsv"
out=results/emotions-rtx5080
python fused.py --device cuda --out "$out"
python fused_report.py "$out" | tee "$out/fused.txt"
python audit.py --device cuda --out results/audit-rtx5080
python audit_report.py results/audit-rtx5080 "$out" | tee results/audit-rtx5080/summary.txt
python routing.py --device cuda --out "$out"
python routing_report.py "$out" | tee "$out/routing.txt"
```

The Mac references use mps, results/emotions-mac and results/audit-mac.
Model runners accept --local as above. The [protocol](ROUTING_PROTOCOL.md)
fixes the guard width and criteria. Expect 16 fused score files, 64 audit
files with 2,048 draws and seven timing files with nine runs each. Recheck
the independent-device thresholds. Never transfer the Mac risk limits to
new model outputs or dynamic batching.

## 3B replication

Use the [Qwen research license](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/aa8e72537993ba99e69dfaafa59ed015b17504d1/LICENSE)
for noncommercial research. No weights are redistributed. Use the same
GOEMOTIONS inputs, a fresh output directory and the previously described
software environment. Optional --local paths must point to the 3B snapshot.
The launcher verifies both local weight hashes before inference.

```bash
out=results/emotions-3b-rtx5080
python scale.py emotions --device cuda --out "$out"
python packing.py "$out" | tee "$out/packing.txt"
python scale.py heldout --device cuda --out "$out"
python heldout_report.py "$out" | tee "$out/heldout.txt"
```

Compare the two native model runs after verifying the reports above.

```bash
python model_report.py results/emotions-rtx5080 results/emotions-3b-rtx5080
```

The comparison rejects mismatched row indices, input lengths or human labels.
It checks the same devices indirectly through the run directories you pass.
Inspect environment.json in both directories to verify hardware.

## Render the manuscript

Run `python -m pip install typst==0.15.2` in a separate Python 3.12
environment, then run `python render.py` in the repository root. The
renderer supports the Markdown subset used by PAPER.md. Review the PDF
after editing tables, links or section headings. The numerical discussion
is authored from the recorded reports and does not update automatically.

For the chart, run `python timing_figure.py results/emotions-mac results/emotions-3b-mac`.
The first and second arguments must contain the completed seven-shard runs
for the smaller and larger models respectively. The figure is written to
the second directory.

## Check the saved measurements without inference

Run `bash verify.sh` in the reference Python environment. It uses temporary
copies for regenerated files and requires no model or raw dataset. The
checks cover the new analysis, including recorded source hashes where
available. They do not regenerate the primary inference measurements.
Exact textual comparisons may be sensitive to NumPy formatting changes.

## First-predicate survival sweep

Complete the GoEmotions dev and test score chunks on this device first.
Keep GOEMOTIONS set and use the same 0.5B environment and snapshot.
SCORES must refer to the native run on this machine.

```bash
export SCORES=results/emotions-rtx5080
out=results/survival-rtx5080
python survival.py --device cuda --out "$out"
python survival_report.py "$out" "$SCORES" | tee "$out/report.txt"
```

For Mac use results/emotions-mac as SCORES, results/survival-mac for
output, and mps with the same optional --local path. Expect two dev files,
seven test files, choices.json and thirty summary rows. The probe chooses
one schedule per query before any test timing. Recheck the local choices
on each device. Compare each plan to the others at the same depth and
threshold only. Changing a threshold deliberately changes the classifier.
Run with no concurrent GPU experiments. Rerun the same commands to skip
completed shards. Use a fresh directory after code or environment changes.

## Test cost predictions on disjoint rows

Keep GOEMOTIONS and SCORES as in the preceding sweep. Set CALIBRATION to
the device's survival sweep directory. The [committed Mac predictions](transfer_plan.json)
precede the test run. On a different device, record a new plan before timing.
The runner persists this in plan.json and compares it when resuming.

```bash
export CALIBRATION=results/survival-rtx5080
out=results/transfer-rtx5080
python cost.py "$CALIBRATION" "$SCORES"
python transfer.py --device cuda --out "$out"
python transfer_report.py "$out" "$SCORES" "$CALIBRATION" | tee "$out/report.txt"
python survival_figure.py "$CALIBRATION"
```

Expect seven test files with 18 executions each. Look for output changes
against immediate retention and compute the best fixed total before
interpreting gains. Hardware prices and timings depend on device and runtime.
The Mac runner used --device mps, --local with the pinned 0.5B model,
SCORES=results/emotions-mac, CALIBRATION=results/survival-mac and
out=results/transfer-mac. The Mac comparison additionally checks the saved
plan against transfer_plan.json. CPU-only verification uses the recorded
coefficients with numerical tolerance for the LAPACK implementation.
