# Interesting Prefixes · When does less prefill make a semantic query slower?

## Abstract

An optimizer that minimizes prefill can schedule hundreds of small batches to avoid rereading a handful of documents. We identify two reasons. Reusing a document prefix can force smaller batches, and combining predicates can change which rows qualify. We derive the budget for exact reuse under segment LRU and prove a minimum-group rule for rectangular prefix caches. On 896 GoEmotions comments, the rule reduces time by 15.4% and 10.4% relative to sorted groups of up to eight for Qwen2.5 models of 0.5B and 3B parameters respectively. It processes slightly more padded tokens in both cases. The schedules disagree on one and two outputs respectively. When only 10% of rows require a second predicate, deliberately rereading survivors cuts time by 27.7% on a six-predicate query. A cost model predicts the fastest strategy on five of six new queries, but its device calibration takes nine repetitions to recover. With a single combined prompt the smaller model runs faster but changes 104 outputs. Rechecking uncertain comments reduces this to 13 while saving 18.9% of the six-predicate runtime. On a separate fixed-shape sample we bound disagreement at 1.85% while simultaneously lower-bounding human-label precision and recall. The bounds apply to that audit protocol. We report runtime stability separately.

## 1. Which work is the optimizer allowed to change?

A query that asks whether a review reports both a late delivery and a damaged item has several implementations. We can change which predicate runs first, how many reviews run together, or the prompt itself. Only some transformations preserve the meaning of an existing model call. We use the distinction to separate a scheduling problem from a statistical one.

**Preserve individual prompts.** Assume a stable answer for each document and predicate. Short-circuit execution changes how many calls are needed. Scheduling determines the distance between calls and the number of padded slots they occupy. We derive the cache requirement from the first quantity and an optimal initial grouping rule from the second. Because floating-point execution can violate the stability assumption, we log individual decisions and compare final row sets.

**Allow approximate rewrites.** One combined prompt can avoid most calls. It also changes the classifier. We examine the resulting quality tradeoff using a human-labeled disjunction, then audit a policy that sends uncertain rows back to the original query. A system that must reproduce every original answer cannot rely on a population-level error bound alone.

### Reuse distance for a conjunction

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

## 4. What the pilot cannot establish

A simple window of one already captures all available reuse at 512 tokens. Demonstrating an optimizer advantage will require workloads where batching or competing prefixes make this schedule costly. The templated labels repeat every eight rows, and changing layout changes predictions. The experiment cannot establish cascade guarantees or general semantic accuracy. We therefore introduce a second workload with human annotations and a real batched executor.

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

### Does the grouping result transfer to a larger model?

We replace the 0.5B model with Qwen2.5-3B-Instruct on the same M4 Max, preserving the sampled comments, labels, prefix lengths, seven shards, FP16 precision and schedule search. We check that sampled row indices, human labels and prefix lengths match. We recalibrate on the same development comments. Both models select the same order. The 3B model obtains 70.46% frozen test F1 and executes 4,044 calls instead of 4,550 on 1,024 rows. Its predicted disjunction accepts 430 rows, so short-circuiting saves more work.

| Policy | 0.5B seconds | 3B seconds | 3B calls | 3B forward passes | 3B changes vs. frozen |
|---|---:|---:|---:|---:|---:|
| Sorted, uncached 32 | 20.84 | 96.31 | 3,573 | 168 | 2 |
| Sorted, cached up to eight | 16.85 | 57.62 | 3,568 | 678 | 1 |
| Cached, fill in input order | 16.97 | 59.91 | 3,559 | 602 | 3 |
| Cached, sorted to capacity | 14.25 | 51.62 | 3,568 | 468 | 1 |

![Relative time to run the queries on each model](results/emotions-3b-mac/timing.svg)

On the larger model the sorted capacity policy again wins on all seven shards. It reduces total time by 46.4% against sorted uncached and 10.4% against sorted-eight. The latter pair uses identical call counts and 79,046 unpadded tokens each, yet differs on two final decisions. The caching advantage over recomputation grows while the advantage over another cached schedule shrinks. The workloads differ across models, so this comparison cannot isolate the effect of parameter count. The same 512 slots also represent different physical memory budgets (6 MiB at 24 layers versus 9 MiB at 36 layers, both with two 64-dimensional KV heads in FP16).

## 6. When should a plan start retaining prefixes?

The grouping theorem assumes that we want to retain every document from the first predicate onward. But a query that eliminates 90% of its input in one pass has little use for most of those prefixes. There is another cost. If each group has ten rows and only one survives, the next predicate gets one row at a time. The available cache can hold a much larger group of survivors.

### Three execution strategies

**Retain immediately** applies the sorted capacity rule to the input. Each group completes the entire disjunction before releasing its cache. It reads each document only once.

**Repack every stage** sorts the remaining rows by length and runs uncached batches of up to 32 at each predicate. The survivors from different input batches can now share later batches. This strengthens the earlier sorted-32 control, which kept the original batch boundaries through all predicates.

**Defer caching** runs the first predicate in uncached sorted batches of 32. It then repacks the survivors into sorted groups under the 512-slot limit and retains their prefixes until the end. This plan deliberately reads every surviving document twice. With two predicates there is no third use to justify caching. We keep this case as a control for the cost of building a cache with no future hits.

For a group of g rows with independent survival probability s, the probability that the next predicate issues a forward pass is 1 − (1 − s)^g. Conditional on issuing one, its expected batch size is gs divided by this probability. At g = 10 and s = 0.1, about 65% of groups issue that pass, with just 1.54 rows on average. A materialization boundary can remove those underfilled batches. Independence is an illustrative assumption here. Our planner replays the observed joint decisions.

### Controlled survival sweep

We vary the first predicate's threshold over five development percentiles, using the first two or all six predicates in the previously chosen order. A survivor of an OR filter is a negative row that still needs an answer. Changing a threshold changes the query. Timing comparisons hold the query fixed within each cell. We use the same 0.5B model and seven test shards. We randomize the thirty jobs per shard and execute each once. The curves use the observed share sent to the second predicate. Both panels report seconds, with different vertical scales.

![Query time by first-predicate survival and number of predicates](results/survival-mac/survival.svg)

At six predicates, 89 of 896 rows survive the most permissive first test. Deferral executes 98 passes versus 343 for immediate retention. Although padded work rises from 53,579 to 60,821 positions, total time falls from 8.66 to 6.26 seconds. At the opposite endpoint, 796 rows survive. Deferral takes 16.84 seconds versus 15.30 for immediate retention. With only two predicates, repacking every stage is fastest at the two lowest survival levels. Immediate retention is fastest at the other three. These crossings show why the first decision should be when to cache. Packing determines which groups to form once that decision is made.

### Is learning the switch worth the cost?

We first choose the fastest observed plan separately for every query using two development shards. The [selected schedules](results/survival-mac/choices.json) then take 92.63 seconds in total, versus 95.67 for the best fixed policy, deferral. The direct profiling cost is 82.33 seconds, more than 27 times the saving from one complete sweep. This is unattractive for a one-off query.

We instead fit a device cost model using only the two median-threshold queries, both development shards and all three strategies, for twelve observations. The model predicts elapsed time as a nonnegative linear combination of four counts. We fit by enumerating the active subsets of coefficients and solving least squares on each feasible subset. The coefficients fit total runtime and can absorb overlapping kernel costs.

| Quantity | What the replay counts | Fitted price |
|---|---|---:|
| Forward passes | Nonempty predicate batches | 9.79 ms per pass |
| Input positions | Prefix misses, suffixes and padding | 73.51 µs per slot |
| Cache writes | Newly retained padded prefix slots | 15.55 µs per slot |
| Cache reads | Padded slots gathered for survivors | 17.31 µs per slot |

The last two counts capture work hidden by input-token accounting. We replay the six remaining development shards using their frozen scores, predict time under each alternative and choose the smallest mean. The model assumes these prices remain useful over the studied range of batch sizes. Extrapolation to larger batches or longer documents needs another test.

### A prospective check on new rows and queries

After analyzing the preceding sweep, we committed the [transfer protocol](TRANSFER_PROTOCOL.md) and [six predictions](transfer_plan.json) before timing any new query. We draw 896 unused test comments without replacement, reverse the learned order, take its first three or five predicates and set the first threshold to the 15th, 45th or 75th development percentile. Each query and plan runs once per shard in randomized order. We include schedule construction and compare the same thresholds across plans. This tests a change in query shape and rows within one corpus. It does not test cross-device transfer.

| Depth | Threshold percentile | Retain (s) | Repack (s) | Defer (s) | Predicted | Fastest |
|---|---:|---:|---:|---:|---|---|
| 3 | 15 | 7.15 | 6.31 | 6.01 | Defer | Defer |
| 3 | 45 | 8.29 | 9.06 | 8.35 | Defer | Retain |
| 3 | 75 | 9.21 | 11.58 | 10.37 | Retain | Retain |
| 5 | 15 | 8.86 | 8.00 | 6.74 | Defer | Defer |
| 5 | 45 | 11.32 | 13.53 | 10.46 | Defer | Defer |
| 5 | 75 | 12.87 | 18.24 | 13.61 | Retain | Retain |

The selected plans take 53.64 seconds against 55.54 for the best fixed plan, deferral, and 53.57 for the fastest plan per query in hindsight. Resampling seven paired shards 10,000 times and reselecting the best fixed policy on every draw yields a time ratio of 0.966 (95% percentile interval 0.962–0.971). This interval conditions on the six queries and the fitted model. It omits variation in calibration and repeated timings. The selected plans change 12 of 5,376 query-row decisions relative to immediate retention. These threshold sweeps measure work. We evaluate label quality separately.

The predictor ranks five of six cases correctly but underestimates all 18 runtimes, with a mean absolute percentage error of 9.44%. A post hoc rule that defers below 50% estimated survival and retains otherwise chooses exactly the same plans on these six cases. The data support a switch in strategy. They do not establish that a learned model is necessary. At the observed gain of 1.90 seconds per six-query suite, recovering 16.26 seconds of device calibration takes nine repetitions, even before charging score collection or optimizer CPU time. For infrequent workloads the simple rule deserves consideration first.

## 7. When is it worth preserving six separate predicates?

A user who needs only the final Boolean answer could ask all six questions in one prompt. We test this alternative directly. We append a yes/no question asking whether the comment expresses any of the six named emotions. We choose a threshold on development F1 for the disjunction. On the 896 timing rows the single prompt takes 4.50 seconds in an exploratory run. It changes 104 decisions relative to the six-predicate frozen outputs, gaining six true positives but adding 48 false positives. F1 moves from 60.78 to 57.42. A paired percentile bootstrap of 10,000 row resamples gives a difference of −3.36 points (95% interval −6.62 to +0.05). The interval assumes exchangeable comments. We do not infer a clear population F1 loss. The disagreement itself matters when an application promises to preserve existing predicate semantics.

### A selective rewrite

We use the fused margin as a routing score. If its distance from the fused development threshold of −0.453125 is strictly below 1.0, we reevaluate that comment with the six separate predicates. Otherwise we return the fused decision. The width was chosen after inspecting development scores. We had already inspected test results for the two endpoints. We therefore froze a [protocol](ROUTING_PROTOCOL.md) before scoring a fresh audit sample. This is an internal prospective check of a single rule.

We use the GoEmotions training file only as an additional evaluation population. We draw 2,048 comments uniformly with replacement from its 43,410 rows, using seed 20270101. The model sees no training updates. Every prompt uses a fixed width of 128 positions and a batch size of 32. We score all seven questions to observe both potential decisions. The 54 repeated draws and a reversed first batch produce identical margins. These diagnostics support, but cannot prove, the assumption that the fixed-shape scoring function acts deterministically on each row.

| Policy | True positives | False positives | False negatives | Reference disagreements |
|---|---:|---:|---:|---:|
| Six predicates | 400 | 238 | 304 | 0 |
| Single prompt | 434 | 349 | 270 | 293 |
| Selective rewrite | 402 | 243 | 302 | 25 |

The selective rule routes 988 comments (48.2%) to the separate predicates. Its observed human precision is 62.33%, recall is 57.10% and disagreement with the model reference is 1.22%. Precision and recall refer to human annotations throughout. Agreement with an imperfect reference is a separate objective.

### A simultaneous audit of the final query

For each of three failure probabilities, we invert the binomial CDF to obtain an exact one-sided upper confidence limit at tail probability 0.05/3. The error counts are false positives among selected rows (243/645), false negatives among labeled positives (302/704), and disagreements among all draws (25/2,048). Conditional on their respective denominators, these counts are binomial under independent sampling from the fixed corpus and a fixed rowwise decision rule. Taking one minus the first two bounds gives lower limits for precision and recall. The union bound gives simultaneous coverage of at least 95% without requiring independence between metrics.

The [audit](results/audit-mac/summary.txt) gives lower limits of **58.13% precision** and **53.04% recall** and an upper limit of **1.85% disagreement**. These satisfy the predeclared targets of 50%, 50% and 5% respectively. The targets are modest, and the inference applies only to this corpus and scoring procedure. Applying the same limits after choosing among several candidate widths on these draws would invalidate the argument.

[SUPG](https://arxiv.org/abs/2004.00827) uses proxies for approximate selection with quality guarantees. Here the probability statement evaluates the final disjunction directly. The procedure spends labels on an independent audit. It does not allocate a risk budget across every stage or establish validity for future workloads.

### Timed routing on the original test shards

The audit above scores every potential branch at the same shape. A real executor must batch a variable number of uncertain comments. We therefore repeat the seven-shard test with a shared implementation of all three paths. We shuffle the methods over three passes per shard after warmup, log every branch and verify the short-circuit decisions from the recorded margins. The table sums the seven within-shard median times. It compares only runs in this timing session. In particular, the six-predicate total differs from the earlier single-pass result.

| Policy | Seconds | Forward passes | Padded tokens | Disagreements | Human F1 (%) |
|---|---:|---:|---:|---:|---:|
| Six predicates | 12.35 | 463 | 85,559 | 0 | 60.78 |
| Selective rewrite | 10.01 | 233 | 101,480 | 13 | 60.17 |
| Single prompt | 4.59 | 28 | 65,376 | 104 | 57.42 |

The selective rewrite sends 376 of 896 rows to the separate predicates. It reduces time by 18.9% despite processing 18.6% more padded tokens. The additional fused prompt costs work on every row. It also removes enough small predicate batches to nearly halve the number of forward passes. Across these implementations the quickest method is the single prompt, which changes 11.6% of reference outputs. The middle policy is useful only when this degree of change is too costly and some disagreement is acceptable. Its observed 1.45% disagreement here is descriptive. Variable batch shapes do not inherit the fixed-shape audit bounds.

## 8. Implications and scope

For a short-circuit query, the useful optimization target is the number and shape of model executions at a given level of reuse. Profile how many rows will survive the first predicate. When few survive, run it widely and regroup before retaining prefixes. When many survive, the additional prefill can outweigh the reduction in forward passes. Once the cache boundary is fixed, the grouping theorem gives a minimum number of initial groups within the rectangular model. It says nothing about variable-length kernels, trie caches, scheduling across users or optimal hardware occupancy. The evidence comes from two sizes of one model family, two tasks and a single unified-memory machine. Only the smaller model was used in the routing audit. A discrete GPU replication must recheck both rankings and decision stability. The fixed-shape audit leaves open the problem of transferring a quality guarantee to dynamic batching. [DeepSpeed-FastGen](https://arxiv.org/abs/2401.08671) combines prompt and generation work dynamically, and [PagedAttention](https://arxiv.org/abs/2309.06180) enables flexible sharing of KV pages. Evaluating the plan inside a serving engine with these capabilities remains future work.

[Replay](results/emotions-mac/packing.csv) · [Timing ranges](results/emotions-mac/batch.txt) · [Seven-shard report](results/emotions-mac/heldout.txt) · [Padding diagnostic](results/emotions-mac/padding.json) · [Replication instructions](CHECKPOINT.md)

## References

Dorottya Demszky et al. (2020). [GoEmotions: A Dataset of Fine-Grained Emotions](https://arxiv.org/abs/2005.00547).

Connor Holmes et al. (2024). [DeepSpeed-FastGen: High-throughput Text Generation for LLMs via MII and DeepSpeed-Inference](https://arxiv.org/abs/2401.08671).

Daniel Kang et al. (2020). [Approximate Selection with Guarantees using Proxies](https://arxiv.org/abs/2004.00827).

Woosuk Kwon et al. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180).

Shu Liu et al. (2024). [Optimizing LLM Queries in Relational Data Analytics Workloads](https://arxiv.org/abs/2403.05821).

Liana Patel et al. (2024). [Semantic Operators: A Declarative Model for Rich, AI-based Data Processing](https://arxiv.org/abs/2407.11418).

Qwen Team (2024). [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115).

C. J. Clopper and E. S. Pearson (1934). [The use of confidence or fiducial limits illustrated in the case of the binomial](https://doi.org/10.1093/biomet/26.4.404). Biometrika 26, 404–413.
