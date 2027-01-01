# When Does Prefix Reuse Speed Up Semantic Queries? Cache-Aware Scheduling of LLM Predicates

PVLDB Vol. 20 submission, Experiment, Analysis & Benchmark category.

Xinyu Qiu, Ruiyang Xu, Chuhong Xu, Shimeng Dai, Jack Liu, Bo Su, Shaoshuai Du

**[Paper (PDF)](vldb/main.pdf)** · [LaTeX source](vldb/main.tex) · [Simulated review and revision roadmap](vldb/REVIEW.md) · [Replication guide](CHECKPOINT.md) · [Transfer protocol](TRANSFER_PROTOCOL.md) · [Routing protocol](ROUTING_PROTOCOL.md) · [Measurements](results)

## Abstract

Semantic query processors evaluate natural-language predicates by calling a large language model (LLM) once per row and predicate. Prefix-reuse optimizations count the prefill tokens saved by reusing cached prompt prefixes. We show that, in an executor that retains one rectangular KV tensor per group of rows, saving input tokens can make a semantic query slower when reuse forces the engine to run hundreds of small batches. We derive the exact LRU budget under which a schedule retains a document prefix and a minimum-group packing rule for rectangular KV caches. We then evaluate schedules with Qwen2.5 models on an Apple M4 Max and an NVIDIA RTX 5080 using matched controls that hold calls, groups or decisions fixed. With 512 cached slots and 896 GoEmotions comments, sorted retention beat uncached batches of 32 on the M4 Max but lost on every shard on the RTX 5080. The ranking changed again when the cache could hold the same batches as the competitor: at width 128, reuse reduced CUDA time by 22.9% on Qwen2.5-0.5B and 51.6% on 3B with identical predicate calls and final decisions. On eleven full QASPER papers, sharing one prefill across two predicates reduced time by 44.5% on 3B and 43.5% on a quantized 7B model relative to batching two full inputs. A separate risk arises at calibration: on 0.5B the two stacks disagreed on four of 1,024 selections at fixed thresholds and on 114 after recalibration. A fitted cost model picked the right plans on a prospective suite, but its calibration cost was not repaid on CUDA. These results separate the cost of a reuse schedule from the value of the cached prefix and from the stability of the decisions it serves.

## Build the paper

```bash
cd vldb
tectonic main.tex    # or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```

The template files (`acmart.cls`, `pvldb.sty`, `ACM-Reference-Format.bst`) are the official [PVLDB Vol. 20 template](https://github.com/vldbproceedings/VLDB-Template). Figures in `vldb/figures` are PDF conversions of the SVG charts under `results/`.

## Reproduce the measurements

Run `python -m unittest discover` and `python reproduce.py` from the repository root to recompute the reports from the recorded outputs without inference. [CHECKPOINT.md](CHECKPOINT.md) gives the full commands, hardware records and model hashes for both the Apple M4 Max and RTX 5080 runs.
