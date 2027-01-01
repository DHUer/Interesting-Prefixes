# PVLDB Vol. 20 submission: build and simulated review

Build: `tectonic main.tex` (or `pdflatex main && bibtex main && pdflatex main && pdflatex main`). Before submitting, compile once with pdflatex in Overleaf, the official toolchain. Category: [Experiment, Analysis & Benchmark]. Limit: 12 pages excluding references. Current length: about 9.5 pages of body.

## Editorial decision (simulated, round 1): Major Revision

The panel had five seats: Journal-Fit, Methodology, Domain, Practice/Hardware and Devil's Advocate. All ran on the same model family, each with a fresh context and no view of the other reports. No seat recommended Accept; the Journal-Fit seat called it borderline Reject.

Consensus strengths:
- Matched controls that hold calls, groups or decisions fixed.
- Decision drift is logged.
- Negative results are reported honestly.
- The audit arithmetic is correct.
- The artifact is public.

### Fixed in this revision (text only)
- **Dropped hedges and labels restored.** These had been lost when condensing from PAPER.md:
  - exploratory and post hoc labels, and same-split notes
  - cross-session caveats
  - "nominally identical"
  - cost coefficients are not per-pass kernel times
- **Approval-cut sentence corrected.** Its direction was reversed (§8.1).
- **Setup corrected.** 3B QASPER used SDPA with 1,024-token chunks. The unsupported "64 GB" in Table 1 was removed.
- **Qwen2.5-3B KV sizes corrected.** head_dim is 128, so 512 slots hold 18 MiB, not 9, and 8,448 slots hold 297 MiB, not 148.5. **PAPER.md lines 114 and 260 have the same error.**
- **Recall lower bound rounded outward:** 53.03%, not 53.04%. The raw value is 0.530352. PAPER.md has the same value.
- **Scope narrowed to a rectangular-cache executor.** The title now asks a question. A Scope paragraph says which lessons should carry over to paged engines with continuous batching.
- **Host-overhead explanation for the CUDA reversal added.** It rests on numbers derived from the tables: per-pass time is nearly flat in width, and board power is about 104 W against 197 W.
- **Timing repetitions per table stated.** Exact sign test added.
- **Related work corrected.** Fairer descriptions of BatchLLM, Liu et al., Orca/Sarathi, CAESURA and ThalamusDB. Hydragen and ChunkAttention added for Branch, LOTUS cascades for the selective rewrite. DB analogues added (cooperative scans, MonetDB/X100, cost-constant calibration), all verified.

### Needs new experiments (not done; listed as threats to validity)
1. One production engine, vLLM APC or SGLang LPM, with prefix caching on and off, on the Table 7 and Table 9 workloads. All five seats asked for this.
2. A profile of the CUDA reversal: Nsight or torch.profiler split of host and GPU time, CUDA graphs, a Linux run.
3. A budget sweep between 512 and 2,112 slots to locate the crossover, with budgets stated as a fraction of free KV memory.
4. Three or more interleaved passes in one session for Tables 4, 5 and 11. Cross-session drift reaches 40% on 3B retain-512.
5. A second model family, or a larger FP16 model on a datacenter GPU.
6. Optional: a parametric workload sweep over prefix and suffix length, predicate count and selectivity.

### Open author decisions
- Confirm EA&B rather than Regular Research.
- Confirm the inferred affiliations of S. Dai (Michigan State) and S. Du (University of Amsterdam).
- Add acknowledgments and any disclosure of AI assistance required by ACM/VLDB policy (TODO in main.tex).
