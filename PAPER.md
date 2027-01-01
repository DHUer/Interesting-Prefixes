# Interesting Prefixes · How much cache does a semantic filter need?

## Abstract

A semantic query can ask multiple questions about the same document. With a bounded prefix cache, the work saved by the second question depends on which other documents the executor has processed since the first. We measure this effect in 144 executions of a two-filter query on an Apple M4 Max. At a 512-token cache budget, processing four reviews at a time instead of 24 reduces prefill by 30.6% and median query latency by 12.6% with the same 37 calls and nine output rows. A planner calibrated on eight reviews misses this opportunity at a larger budget. We show how the distance between uses of a prefix explains the failure and derive the budget required to retain every reusable prefix on this trace.

## 1. A physical property of the schedule

Consider a conjunction of two semantic predicates. With N documents and s survivors of the first predicate, short-circuit execution makes N + s calls. A cost model counting only calls is indifferent between evaluating the first predicate on the entire input and evaluating it on consecutive windows of four documents. Under document-first prompting, each survivor can reuse an exact prefix. The window determines how long the cache must retain it.

Let Pᵢ be the length in tokens of document i's reusable segment. For a survivor, let Dᵢ be Pᵢ plus the lengths of all distinct other segments referenced between its two uses. If each segment individually fits in the cache, LRU retains i precisely when Dᵢ ≤ B, the token budget. Every intervening segment is more recent than i. Once their total size with i exceeds B, LRU must evict i before evicting any of them. Conversely, older entries are evicted first whenever that set still fits. Thus the savings are the sum of Pᵢ over survivors satisfying the inequality. This analysis assumes an initially empty cache and indivisible segments.

## 2. Experiment

We use Qwen2.5-0.5B-Instruct in FP16 with eager attention. The first eight synthetic reviews calibrate separate Yes-minus-No thresholds for each predicate and layout. The remaining 24 form the test relation. Each of four budgets, two predicate orders, two layouts and three scheduling windows receives three timed executions in shuffled order. The executor passes cached tensors directly to the model and synchronizes the device around each trial. We exclude loading, tokenization and planning. Windows schedule single-request calls. The [method and raw data](README.md) describe the full grid.

## 3. Results

Damage-first evaluation makes 37 calls versus 42 for delay first. We hold damage first and document first fixed to isolate scheduling. Across these plans the output matches all nine positive rows with no false positives. The last column below comes from reuse-distance replay, while the timings come from the three measured trials per cell.

| Window | Prefill at B = 512 | Median ms | Range ms | Smallest B for all hits |
|---:|---:|---:|---:|---:|
| 1 | 3,382 | 586.67 | 562.36–591.25 | 115 |
| 4 | 3,382 | 588.32 | 573.03–605.86 | 457 |
| 24 | 4,871 | 672.85 | 665.30–720.20 | 2,628 |

At B = 2,048 the calibration relation fits in cache. The planner breaks a tie in favor of window 24 and saves 572 tokens on the test input. Window four saves 1,489. The next breakpoint for window 24 is just 11 tokens away at B = 2,059, where savings rise to 916. A post hoc projection repeats the calibration decisions over the test document lengths and chooses window four. Across 100 permutations of these test rows, window four always uses 3,382 tokens and window 24 uses 3,496–4,871. These permutations vary order alone.

The [breakpoint analysis](results/mac-full/distance.csv) also exposes an admission effect. At B = 113, window four saves 113 tokens. At B = 114 it saves zero. The executor bypasses oversized prefixes, so admitting more documents can evict a previously reusable prefix. We simulate those small budgets directly. Above the maximum prefix length we check LRU replay on both sides of each predicted breakpoint.

## 4. Limitations and next test

A simple window of one already captures all available reuse at 512 tokens. Demonstrating an optimizer advantage will require workloads where batching or competing prefixes make this schedule costly. The templated labels repeat every eight rows, and changing layout changes predictions. The experiment cannot establish cascade guarantees or general semantic accuracy. The [RTX 5080 run](CHECKPOINT.md) should first compare equivalent work across devices, followed by real batched inference on independent documents.
