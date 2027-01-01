# Interesting Prefixes · How much cache does a semantic filter need?

## Abstract

A semantic query can ask multiple questions about the same document. With a bounded prefix cache, the work saved by the second question depends on which other documents the executor has processed since the first. We measure this effect in 144 executions of a two-filter query on an Apple M4 Max. At a 512-token cache budget, processing four reviews at a time instead of 24 reduces prefill by 30.6% and median query latency by 12.6% with the same 37 calls and nine output rows. A planner calibrated on eight reviews misses this opportunity at a larger budget. Reuse distance explains the failure. Yet a second experiment with six predicates on GoEmotions shows that complete reuse can still lose to uncached execution. We prove a minimum-group scheduling rule for rectangular prefix caches. On 896 comments it cuts total query time by 15.4% relative to sorted cached groups of up to eight, despite processing slightly more padded tokens. Across these rows the two schedules disagree on one output.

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

## 5. A schedule that minimizes both prefill and initial batches

The two-filter experiment leaves a practical objection. A single tuple at a time already gives perfect reuse. On a parallel device, however, this schedule requires one initial forward pass per tuple. We now characterize the other extreme of the same prefill optimum.

Assume each tuple has its own document-first prefix of length Lᵢ ≤ B. The engine retains a rectangular KV tensor for each active group. A group G is feasible when |G| ≤ M and |G| maxᵢ∈G Lᵢ ≤ B, where M limits batch size. We evaluate all surviving predicates before moving to the next group. The model processes each document prefix once. Given fixed predicate outcomes and order, each suffix also runs exactly once per required call. This achieves the minimum unpadded input work for the model of indivisible, distinct prefixes. The bound excludes reuse of smaller common segments.

**Proposition.** Sort documents by nonincreasing length. Repeatedly take the longest remaining document of length L and the next documents up to a total of min(M, ⌊B/L⌋, remaining count). This minimizes the number of initial groups among feasible partitions.

**Proof.** Consider a minimum partition and the group containing the longest document. Its capacity is the greedy count. We can fill any empty slots by moving documents from other groups without increasing the number of groups. If a longer document outside this group precedes a shorter member in sorted order, exchange them. The first group's maximum stays unchanged and the other group's maximum cannot increase. Repeating yields the greedy first group. Apply the same exchange to the remaining partition. ∎

The bound concerns the initial groups. The number of later rounds also depends on which tuples survive. Two groups with one survivor each may need twice as many later rounds as one group containing both survivors. Nor does the result minimize latency when the engine can afford to recompute a prefix in a much larger batch. We check the proof against exhaustive partition search over 3,003 eight-document length multisets drawn from seven lengths at B = 512, and test the separate batch cap.

### Multilabel selection

We sample 1,024 comments without replacement from each of the development and test splits of [GoEmotions](https://arxiv.org/abs/2005.00547) using seed 42 separately. The query asks whether the comment expresses any of admiration, amusement, approval, gratitude, joy or love. Human annotations define a positive row if any of these six labels is present. The model processes a separate yes/no question per label. We fit each margin threshold on development F1, resolving ties toward fewer positives. We enumerate all 720 predicate orders on the development predictions and minimize the number of calls under short-circuit OR. Since every suffix has 12 tokens, this order also minimizes estimated unpadded prefill under complete prefix reuse. The held-out call oracle uses test predictions only as a diagnostic.

The replay uses frozen decisions and an LRU measured in unpadded tokens. Its rounds count nonempty predicate batches. The timed engine instead reserves actual padded prefix slots. It executes the first 128 sampled test rows at B = 512 and M = 32, with one warmup group per policy followed by three shuffled passes. We include tensor preparation, synchronized inference and cache management, excluding tokenization and plan construction. The engine records every executed margin so we can audit decision drift when padding, grouping or numerical precision changes.

[Liu et al.](https://arxiv.org/abs/2403.05821) optimize row and field order for prefix reuse. [LOTUS](https://arxiv.org/abs/2407.11418) exposes semantic operations and optimizations over them. Here the distinction is between grouping rows under a rectangular memory constraint and deciding which semantic calls survive. Neither system was run as a baseline. Our proof applies only to the stated grouping objective.

### Results on annotated comments

On 1,024 test comments, the frozen model selects 328 rows, of which 199 carry at least one target label. There are 325 labeled positives. Query precision is 60.67%, recall is 61.23% and F1 is 60.95%. Preserving the model's output is therefore a much weaker requirement than returning the human-labeled set.

Development optimization chooses approval, amusement, gratitude, love, admiration and joy. It reduces calls from 4,828 in the listed label order to 4,550, tying the best held-out count despite a difference in order. At a 512-token budget in unpadded replay, a fixed window of eight and a singleton both use 95,956 prefill tokens. Expanding to 16 raises prefill to 157,373. Sorting the same fixed window by decreasing length raises it further to 188,797, even as padded work falls from 199,002 to 193,379. Grouping the longest comments together reduces padding but can concentrate enough prefix bytes to induce eviction. **Length sorting needs a capacity rule.**

### What makes the measured query faster?

We first isolate the effects of grouping and reuse on 128 test comments. All policies produce the same final row IDs as the frozen run. The original-order uncached policy executes one extra call. The matched control uses the same groups as the proposed schedule and recomputes the input at every predicate. Times are medians over three passes.

| Policy | Calls | Forward passes | Prefill | Padded input | Median seconds |
|---|---:|---:|---:|---:|---:|
| Original order, uncached 32 | 544 | 24 | 28,779 | 36,598 | 3.171 |
| Sorted, uncached 32 | 543 | 24 | 28,735 | 30,965 | 2.762 |
| Matched groups, uncached | 543 | 66 | 28,735 | 29,472 | 3.317 |
| Cached, groups of four | 543 | 192 | 11,642 | 12,808 | 3.450 |
| Cached, fill in input order | 543 | 84 | 11,642 | 13,156 | 2.326 |
| Cached, sorted to capacity | 543 | 66 | 11,642 | 11,812 | 1.993 |

Holding grouping fixed, prefix reuse reduces median time by 39.9%. Holding unpadded work fixed, groups of four take 73.1% longer than the sorted schedule. In fact, caching four rows at a time loses to the large uncached batch. This reversal explains why token counts alone can recommend an inferior schedule.

We then time the remaining 896 test comments in seven disjoint shards of 128, once per policy per shard in shuffled order. The sorted-eight control splits any group that would exceed the same 512-slot budget. The original 128 rows serve only for warmup in this comparison. These are additional timing observations on the same test split used for replay.

| Policy | Total seconds | Forward passes | Padded input | Output changes vs. frozen | F1 (%) |
|---|---:|---:|---:|---:|---:|
| Sorted, uncached 32 | 20.841 | 168 | 233,871 | 1 | 60.67 |
| Sorted, cached up to eight | 16.849 | 669 | 85,144 | 1 | 60.67 |
| Cached, fill in input order | 16.966 | 607 | 95,119 | 1 | 60.67 |
| Cached, sorted to capacity | 14.251 | 463 | 85,559 | 0 | 60.78 |

The sorted capacity rule wins on all seven shards. It uses 415 more padded input positions than sorted-eight, but eliminates 206 forward passes and reduces total time by 15.4%. Relative to sorted uncached execution, the reduction is 31.6%. The observed ratios of sorted capacity time to sorted uncached time range from 0.664 to 0.701 across shards. One observation per policy per shard cannot separate all effects of device load or thermal behavior.

### Numerical validity

An initial FP16/MPS run produced nonfinite margins under left padding. We excluded that run and repeated the experiment. With a causal mask, positions preceding the first real token can have no valid key. We put padding immediately after the first real token, mask it as a key and assign positions using the cumulative valid-token count. The code rejects nonfinite production margins. A diagnostic on 32 test comments times six predicates found 123 nonfinite margins with the original left pad token, one with left-padded newlines and zero with either token after the first real token. This localizes the observed failure to the padding configuration on this stack. We did not establish its precise kernel cause.

Against unpadded inputs the corrected margins differ by at most 0.03125 on those 192 probes. On the seven timed shards, all three baseline differences from frozen outputs are false positives on two distinct rows. Their approval margins move from 0.96875 to 0.984375 or 1.0 at a threshold of 0.984375. The sorted policy makes 4,006 calls versus 4,000 or 4,001 for the alternatives. These executions differ slightly in work. A production system requiring identical answers should explicitly test score stability around its decision boundaries.

## 6. Implications and scope

For a short-circuit query, the useful optimization target is the number and shape of model executions at a given level of reuse. The sufficient condition for full reuse gives the optimizer a region of schedules to search. The grouping theorem then picks a minimum number of initial groups within the rectangular model. It says nothing about variable-length kernels, trie caches, scheduling across users or optimal hardware occupancy. The evidence comes from one small model, two tasks and a single unified-memory machine. A discrete GPU replication must recheck both rankings and decision stability. Formal cascade guarantees and comparisons with serving engines remain open.

[Replay](results/emotions-mac/packing.csv) · [Timing ranges](results/emotions-mac/batch.txt) · [Seven-shard report](results/emotions-mac/heldout.txt) · [Padding diagnostic](results/emotions-mac/padding.json) · [Replication instructions](CHECKPOINT.md)
