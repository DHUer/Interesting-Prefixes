# Interesting Prefixes
## Optimizing semantic queries when LLM call costs depend on the schedule

[Paper PDF](PAPER.pdf) · [Manuscript](PAPER.md) · [Replication checkpoint](CHECKPOINT.md) · [Abstract](abstract.md) · [Original proposal](PROPOSAL.md)

## RTX 5080 measurements

On 896 comments, sorted prefix retention at 512 slots was slower than sorted uncached batches of 32 on every shard for both models. At a [matched width of 128](results/capacity-3b-rtx5080/report.txt), caching reduced time by 22.9% on 0.5B and 51.6% on 3B. Within each matched pair, the same predicate calls returned the same final rows. On eleven complete QASPER papers, reusing a document across two questions reduced time relative to a duplicated batch by 44.5% on 3B and 43.5% on quantized 7B. Threshold fitting also mattered. On 0.5B, the Mac and CUDA frozen runs differed on 114 of 1,024 comments with native cuts and four with fixed Mac cuts.

[Device analysis](results/rtx5080/devices.txt) · [3B comparison](results/emotions-3b-rtx5080/comparison.txt) · [Single-document trials](results/document-7b-rtx5080/report.txt)

## M4 Max reference results

## When should a query start caching?

In the six-predicate experiment, only 89 of 896 comments needed the second predicate at the lowest survival setting. Recomputing their prefixes let us regroup those comments and cut time from 8.66 to 6.26 seconds. At 796 survivors, retaining prefixes from the start was faster.

![Time by first-predicate survival and query depth](results/survival-mac/survival.svg)

The [frozen predictor](TRANSFER_PROTOCOL.md) picked five of six fastest plans on [new rows](results/transfer-mac/summary.csv). The advantage over always deferring was only 3.4%. A simple survival threshold agreed with all six choices in hindsight.

## When can a query change its prompts?

On the smaller model, one combined prompt changed 104 of 896 test outputs. Sending uncertain rows back to the six predicates cut that to 13 changes and reduced time by 18.9% relative to running all six with short-circuiting. The independent [fixed-shape audit](results/audit-mac/summary.txt) passed its [predeclared criteria](ROUTING_PROTOCOL.md). Its risk bounds apply to a different, fixed-shape protocol from the [timed query](results/emotions-mac/routing.txt).

## Why minimizing prefill is insufficient

![Query time by schedule and model](results/emotions-3b-mac/timing.svg)

The grouping rule beat the other three schedules on all seven shards for both tested models. On Qwen2.5-3B, sorted packing took 51.62 seconds versus 57.62 with groups of up to eight. Those schedules disagreed on two outputs. See the [matched comparison](results/emotions-3b-mac/comparison.txt).

On six semantic predicates over GoEmotions, caching four comments at a time was slower than recomputing with batches of 32. Filling a 512-slot prefix cache in decreasing length order reversed the result. Across seven additional shards, the capacity rule took 14.25 seconds versus 16.85 for sorted cached groups of up to eight. The policies disagreed on one of 896 rows.

Read the [grouping proof and experiments](PAPER.md), [timings](results/emotions-mac/heldout.txt) and [numerical checks](results/emotions-mac/padding.json). The query achieved 60.95% F1 on the full frozen test sample. The following pilot isolates reuse on synthetic reviews.

## Question and method

Can a semantic query processor reduce inference work without changing which
reviews pass two filters? A conjunction short-circuits after the first negative
answer. Evaluating damage before delay can therefore save calls. Even when
the calls stay fixed, the time between two questions about the same review
determines whether its key/value tensors are still available.

We evaluate 32 synthetic English reviews with templated descriptions, delivery
times and damage labels. We use the first eight to calibrate each predicate
and layout separately. We minimize classification errors over cuts between
distinct Yes-minus-No logits and two constant classifiers, breaking ties by
distance to zero. We test on the remaining 24 reviews, nine of which satisfy
both predicates. Label patterns repeat every eight rows. This deliberately
controlled workload provides little evidence of language generalization.

The executor stores one exact token segment per entry, either the header and
document (D) or the header and question (I). Each hit supplies the saved
prefix tensors to Qwen2.5-0.5B-Instruct. For a request of length L with a
resident prefix of length P, we charge L − P prefill tokens, otherwise L.
The LRU budget counts retained prefix tokens between calls. Temporary
tensors and suffixes are outside the budget. This omits partial trie matches.

Each of 48 cells combines one of four budgets, two layouts, two orders
(0 denotes delay and 1 damage), and three scheduling windows. A window of
one completes a tuple before advancing. A window of 24 runs the first filter
on the entire test set before processing survivors. Four is intermediate.
Each forward pass handles one request. The planner minimizes calibration
set disagreement with the true conjunction, then prefill tokens, retaining
the first enumerated plan on ties.

We run three shuffled passes after warmup on Apple M4 Max with MPS, FP16
and eager attention. Timings include Python execution, inference and cache
management with device synchronization at the boundaries. They exclude
model loading, tokenization, calibration and planning. Every trial starts
with an empty prefix cache. We check call counts, token accounting and
returned row IDs against a replay of uncached decisions.

## Results on the MacBook

At a 512-token budget, scheduling four reviews at a time reduced prefill
by **30.6%** and median execution time by **12.6%** relative to running
damage first across all 24 reviews. Both plans made the same 37 calls and
returned all nine positives with no false positives.

| Retained tokens | Window 24 prefill | Window 4 prefill | Window 24 ms | Window 4 ms | Planner window |
|---:|---:|---:|---:|---:|---:|
| 0 | 4,871 | 4,871 | 688.02 | 683.98 | 24 |
| 512 | 4,871 | 3,382 | 672.85 | 588.32 | 4 |
| 2,048 | 4,299 | 3,382 | 653.17 | 580.61 | 24 |
| 8,192 | 3,382 | 3,382 | 577.78 | 580.55 | 24 |

All rows use damage first and document first. At 512 tokens, changing
predicate order alone from delay first to damage first in window 24
reduced calls from 42 to 37 and prefill from 5,538 to 4,871. Moving to
window four then saved 1,489 tokens through exact prefix hits. Window one
also achieved 3,382 tokens and 586.67 ms. The data give no evidence that
the planner beats a simple tuple-at-a-time schedule on this workload.

At 2,048 tokens the planner made a costly choice. Eight calibration
documents fit together, but 24 test documents did not. Replaying 100
test row permutations with fixed decisions gave a window-24 range of
3,496–4,871 tokens (median 4,297.5), versus 3,382 throughout for window
four. A post hoc projection repeating calibration decisions across the
actual test lengths picked window four, saving 917 tokens in the observed
order. Testing this projection on new workloads remains necessary.

Layout affected answers. After calibration the instruction-first plan
returned eight true positives and 14 false positives. Without calibration
the document-first conjunction returned nothing. We therefore restrict
the timing comparison above to equivalent document-first answers. Three
timings per cell describe this run only. These results establish neither
a query-level accuracy guarantee nor a speedup against existing engines.

[All timings and ranges](results/mac-full/summary.txt) ·
[Plan decisions](results/mac-full/grid.json) ·
[Projection](results/mac-full/horizon.json) ·
[Permutation replay](results/mac-full/sensitivity.csv)

[Experimental paper and reuse-distance analysis](PAPER.md) · [Cache breakpoints](results/mac-full/distance.csv)
