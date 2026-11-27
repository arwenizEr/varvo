# Theory

Claims about how Silt behaves, each marked **proved**, **conjecture** (open), **refuted** (tested and false) or **untested**. Each comes with its experiment, run on the 221k real sentence embeddings (bge-small, 384 dimensions) and 500 queries that the other benchmarks use. Run the experiments with `bench/.venv/bin/python bench/run.py theory <name>`; results are in `bench/results/theory_*_2026-11-27.json`. A claim here changes nothing in Silt until a benchmark shows it helps, as with int8 before.

## Claim 1: when an exact rerank can stop (proved)

Recall in two levels scores every candidate with a cheap estimate ŝ (a compressed code), then computes exact scores s for the best candidates only. How many must it compute exactly?

**Claim.** Suppose every estimate is within δ of its exact score: |ŝᵢ − sᵢ| ≤ δ. Go through the candidates in order of falling estimate, computing exact scores, and keep b, the k-th best exact score so far. Once the next estimate is below b − δ, the exact top k has been found.

**Proof.** Let s* be the true k-th best score. Every memory i in the true top k has sᵢ ≥ s*, so ŝᵢ ≥ s* − δ. The k-th best of a subset is at most the k-th best of all, so b ≤ s*, and the stopping threshold b − δ ≤ s* − δ ≤ ŝᵢ. So every memory of the true top k has an estimate at or above the threshold. Candidates go in order of estimate, so all of them were already scored exactly. ∎

**With a bound that holds only usually.** If δ is the q-quantile of the error, each true top-k memory is missed with probability at most 1 − q, so the expected recall@k is at least q. With δ the 99.9% quantile, at least 99.9%.

**Experiment** (`theory estimators`). δ is the 99.9% quantile of the error over each calibration query's 1,000 truly nearest memories (half the queries). The rule is tested on the other half with 2δ, more cautious than the proof needs. Compressed codes are taken after the same random rotation Silt applies.

| Code | Bytes per vector | Recall@10, estimate alone | Exact rerank of the top 20 / 50 / 1000 | δ | Stopping rule: recall, mean depth |
| --- | --- | --- | --- | --- | --- |
| int8 (Silt today) | 388 | 99.2% | 100% / 100% / 100% | 0.0012 | 100%, 11 |
| 4-bit | 200 | 87.4% | 99.4% / 100% / 100% | 0.019 | 100%, 79 |
| 2-bit, plain scalar | 104 | 47.4% | 63.9% / 81.6% / 99.6% | 0.10 | 100%, 41,260 |
| 1-bit, RaBitQ | 52 | 51.3% | 68.0% / 84.4% / 99.7% | 0.097 | 100%, 32,549 |

**What it means.**
- int8's estimate is nearly exact: rerank adds nothing.
- 4-bit codes with an exact rerank of the top 50 lose nothing, at half the bytes. In a large store that halves the vectors the page cache (or an encrypted store's decrypted pages) must hold.
- At 1 and 2 bits, one δ for every vector is far too loose: the rule is correct, but reranks tens of thousands. RaBitQ's own per-vector error bound, which depends on the code, should be much tighter, so that is what a 1-bit design must use.
- This is LEANN's two-level search (arXiv 2506.08276) and RaBitQ-SSD's in-memory codes with on-disk rerank, with a stopping rule proved instead of tuned.

### Claim 1b: the same rule with a bound per vector (proved, and measured)

**Claim.** If each estimate has its own bound, |ŝᵢ − sᵢ| ≤ δᵢ, go through the candidates in order of their upper bounds uᵢ = ŝᵢ + δᵢ. Once the next uᵢ is below b, the exact top k has been found.

**Proof.** Every memory i of the true top k has uᵢ ≥ sᵢ ≥ s* ≥ b, so its upper bound is above the threshold, and it was scored before the stop. ∎

RaBitQ gives such a bound for each vector from its code alone: 1.9 · √(1 − ⟨o, x⟩²) / (⟨o, x⟩ · √(D − 1)), where ⟨o, x⟩ is how well the code matches its vector. On the same queries, 1-bit RaBitQ with this bound reaches **99.84% recall@10, reranking 1,037 memories on average** (3,869 at the 99th percentile), against 32,549 with one bound for all.

**What it means.** At 12 clusters read, Silt now scans about 2.6 MB of int8 vectors a recall. 1-bit codes for the same clusters (about 0.36 MB) plus about 1,000 int8 reranks (about 0.39 MB) give the same recall from about 0.75 MB: roughly 3.5 times less to read, or room to read more clusters for more recall.

**Inside clusters** (`theory two_level`, plain k-means, 384 clusters), as a store would use it: 1-bit estimates for the candidates in the clusters read, then int8 rescoring until the rule stops, against today's int8 scan of every candidate.

| Clusters read | int8 scan: recall@10, KB read | 1-bit, then int8: recall@10, KB read |
| --- | --- | --- |
| 12 | 73.3%, 2,835 | 73.2%, 621 |
| 24 | 84.1%, 5,639 | 84.1%, 1,049 |
| 48 | 91.6%, 11,121 | 91.6%, 1,828 |
| 96 | 96.7%, 21,965 | 96.6%, 3,319 |

With ε₀ 2.5 instead of 1.9, the top 10 was identical to the int8 scan's on all 500 queries at 12 and at 48 clusters, rescoring 16% and 6.5% of the candidates.

**In the store (measured, and not kept).** The codes were built into the vectors files, and recall scored rows exactly only until the rule stopped. It gave the same hits, order and similarities as before on every query of a test store. But warm recall got slower on the 221k store: 3.20 ms against 2.91 at 12 clusters, 5.57 against 5.36 at 24, 10.36 against 9.70 at 48. A profile of warm recall showed why. The scoring the codes save is a small part of a recall. About 30% goes to reading the hits' records from their segments, and much of the workers' time to copying each cluster's whole vectors section, which the codes made 12% larger. So the codes pay only if recall reads the codes and then just the rows it rescores, instead of whole sections. That is a cold read, an encrypted store or a page cache too small for the vectors, not a warm one. The change is kept aside for that read path.

**Would a read path that takes only the codes and the rescored rows pay? (no, as the rows lie).** A 4 KiB page holds about 9.6 rows. If a recall rescores a share r of a cluster's rows, scattered as their ids are, it still touches 1 − (1 − r)^9.6 of the pages: 81% at 12 clusters (r ≈ 16%) and 48% at 48 (r ≈ 6.5%). With the codes (12% of the section) on top, a recall reads at least 93% and 60% of today's bytes, before a checksum per row that partial reads would need (the section has one CRC). A cold read would trade one sequential read of each section for about a thousand scattered ones. So the codes are kept aside: they would pay only if the rows likely to be rescored together sat in the same pages, which would mean ordering rows by more than their ids.

## Conjecture 2: clusters read for a target recall grow with the log of the clusters (refuted)

The scale benchmark suggested that keeping recall as the store grows needs only a few more clusters read. A natural guess was a log law: the probe p needed for a target recall is a·ln C + b, for C clusters of fixed size.

**Experiment** (`theory probes`). k-means at 576 memories a cluster on growing subsets of the 221k. A recall reads clusters in order of centroid similarity, and recall@10 counts the exact top 10 in the clusters read (plain k-means: no spill pointers).

| Memories | Clusters | Probe for 90% | 95% | 99% |
| --- | --- | --- | --- | --- |
| 13,806 | 23 | 8 | 10 | 15 |
| 27,613 | 47 | 12 | 17 | 26 |
| 55,227 | 95 | 17 | 26 | 47 |
| 110,455 | 191 | 26 | 42 | 84 |
| 220,910 | 383 | 39 | 67 | 147 |

The log law misses by 2.5 to 5 probes on average. A power law misses by 0.2 to 0.3: **p₉₀ ∝ C^0.56, p₉₅ ∝ C^0.67**. The higher the target, the faster the probe must grow.

**What it means.**
- Recall at a fixed probe falls as the store grows. To keep 90%, the probe must grow like the square root of the number of clusters: four times the clusters, about twice the probe. That matches what Silt measured (24 clusters read at 221k gave about what 48 gave at 1M).
- A store could choose its probe from its own size, `p = p₀ (C / C₀)^α`, with α measured once.
- Silt reads far fewer clusters than plain k-means: 93% at 24 clusters on 221k, where k-means needs 39 for 90%. That is the spill pointers' work (SPEC "Spill pointers").

**Silt's own stores** (BENCHMARKS, "Scale": grown by splitting, with spill pointers) need far fewer, and fewer and fewer. On the 3M store, measured at more probes (`bench/probes_3m.py`, `bench/results/theory_probes_silt_3m_2026-11-27.json`):

| Clusters read | 24 | 48 | 64 | 96 | 128 |
| --- | --- | --- | --- | --- | --- |
| Recall@10 at 3M (5,292 clusters) | 85.4% | 91.3% | 93.2% | 95.1% | 96.1% |
| Typical time | 4.9 ms | 8.6 ms | 11.7 ms | 15.9 ms | 22.1 ms |

The probe Silt needs for 92.9% recall@10 is about 24 at 221k memories (384 clusters), 48 at 1M (1,753) and 62 at 3M (5,292, interpolated between 48 and 64). That is **α ≈ 0.46 from 221k to 1M and 0.23 from 1M to 3M**: it falls, while plain k-means holds at 0.56. Over this range Silt's probe grows more slowly even than a log law, whose slope falls too, from 16 to 12 probes per factor e of clusters. Spill pointers, which put a memory near a boundary in its second cluster as well, are the likely reason: the further the store grows, the more of a query's neighbours are reachable from fewer clusters.

**Open:** whether α comes from the data's intrinsic dimension; where Silt's α settles; and a proof that spill pointers bound the probe for a target recall.

## Observation 5: where a warm recall's time goes (measured)

A sampling profile of warm recall at 12 clusters on the 221k store: about 30% of the time reads the hits' records from their segments, one `pread` per record. The workers spend much of theirs copying each cluster's vectors section out of the page cache, and the main thread waits for them. Scoring vectors is a small share. So the next speedups are in the reads: holding each hit's text where recall already reads, or reading fewer bytes per cluster, not faster arithmetic.

A second profile on a quiet machine found a cost the first hid: two full sorts of every candidate (about 7,300 at 12 clusters) took 28% of recall, though it returns 10. Sorting the fused order only as far as the hits need made warm recall about 15% faster with identical results (BENCHMARKS, "Warm recall on a quiet machine"). The meaning ranking is still sorted whole, since fusion uses every rank.

After that change, the busy time of a warm recall at 12 clusters (a sampling profile, idle threads left out) splits roughly: 18% decoding int8 rows and their dot products; 15% `pread` (vectors sections and hits' records); about 11% decoding each cluster's index section and building a hash map of its entries, every recall; 8% opening files (about 22 a recall: the clusters' caches and the hits' segments); 7% checking CRCs; and a few percent freeing large buffers and starting worker threads. No one part is large any more. Taken since, both exact: the merge of the sorted rows with the sorted index entries instead of a hash map (1–2%), and scoring int8 bytes in the order the decoded dot product uses, which turned out to be identical to the bit (3%). Left aside: keeping segment files open across recalls, since an open handle to a segment a delete has purged would keep its bytes on disk until it closes; and reusing buffers and threads.

## Claim 3: the decrypted-page cache thrashed because the benchmark loops over its queries (refuted)

At 64 MiB of decrypted pages, encrypted recall stayed almost as slow as with none (7.2 against 7.7 ms). The encryption benchmark runs the same 500 queries in a loop, and LRU gets no hits at all on a loop over more than it holds: a classic result. Was that the cause?

**Experiment** (`theory cache`). Traces of the clusters recall reads (12 per query, each cluster's int8 vectors read whole, 85.7 MB in all), in three orders, under three policies, by share of bytes served from the cache:

| Order | Cache: share of the vectors | LRU | CLOCK | 2Q |
| --- | --- | --- | --- | --- |
| The benchmark's loop | 25% / 50% / 75% | 44% / 74% / 91% | 58% / 80% / 94% | 45% / 74% / 90% |
| Random queries | 25% / 50% / 75% | 46% / 76% / 93% | 59% / 81% / 95% | 46% / 76% / 92% |
| Zipf 1.2 (some topics often) | 25% / 50% / 75% | 64% / 87% / 97% | 74% / 90% / 98% | 64% / 87% / 96% |

**Refuted.** The loop barely hurts: recall reads popular clusters many times within one pass, so a cache of 75% of the vectors serves 94% of the bytes under CLOCK. The 64 MiB result must have another cause. The decrypted pages also hold each cluster's index and terms sections, so the working set is larger than the vectors; that is the next thing to measure.

**What did hold:** CLOCK, Silt's policy, beat LRU and 2Q at every size and order tried, by 2 to 14 points.

## Proposition 4: which memories should fade first (tested: refuted as first stated, then corrected)

Sleep fades a memory when its strength (ACT-R activation) falls below a threshold. Suppose memory i will be recalled with probability pᵢ, and moving it to a shorter level saves Δbᵢ bytes at a loss Δuᵢ in what a recall of it is worth. Minimizing the expected loss Σ pᵢ Δuᵢ for a given number of bytes saved is a knapsack problem: taking memories in order of pᵢ Δuᵢ / Δbᵢ, smallest first, is optimal for the fractional problem, and within one memory of optimal otherwise (the classic greedy bound).

**As first stated**, with the same loss for every fade (Δuᵢ = 1), the order is pᵢ / Δbᵢ: a long, rarely recalled memory saves more, so it should fade first.

**Experiment** (`theory fade`, `bench/results/theory_fade_2026-11-27.json`). LoCoMo's 10 conversations: 5,882 turns, each a memory; a fade keeps a quarter of a turn's text. The questions are split at random: half are history (each use of a turn as evidence is an access), half the future, scored by whether all their evidence turns are still verbatim. pᵢ comes from ACT-R activation over each turn's accesses. Each order fades until the same share of bytes is saved (seed 0; seeds 1 and 2 agree within 3 points).

| Bytes saved | Weakest first (today) | pᵢ / Δbᵢ (as first stated) | pᵢ · Δbᵢ (weak and short first) | Random | Oracle (knows the future) |
| --- | --- | --- | --- | --- | --- |
| 10% | 88.2% | 87.1% | 91.8% | 79.6% | 100% |
| 20% | 78.8% | 75.7% | 84.4% | 65.3% | 100% |
| 30% | 72.4% | 62.9% | 74.5% | 52.2% | 100% |
| 50% | 58.2% | 36.9% | 51.3% | 26.5% | 99.9% |

(The third column is from a separate run with the same seed; it agrees with the others on the shared columns within 1.5 points.)

**Refuted as first stated.** Fading long memories first loses up to 21 points against today's order. The assumption that fails is a loss independent of length: the turns questions need are longer, 165 characters on average against 124 for all turns. A longer memory holds more, so fading it loses more.

**Corrected.** If what a fade loses is in proportion to what it saves, Δuᵢ = c · Δbᵢ, then the order pᵢ Δuᵢ / Δbᵢ = c · pᵢ: **fade the least likely to be recalled first, whatever its size. That is exactly Silt's strength threshold**, which the knapsack argument now shows is the optimal order under this loss. The data agree that it is the best of the rules that know nothing of the future at larger budgets, though fading weak short memories first does better while the budget is small (up to 20%).

**A better guess of pᵢ (measured, not adopted).** Since the turns questions need are longer, length predicts use: ordering by activation + β ln(length), β = 1.5 fitted on one seed, keeps 2.6 to 2.9 points more questions' evidence verbatim at 10% of bytes saved on the two other seeds, and up to 4 points at 20%; at 30% and more it changes nothing. Silt fades by a threshold, not to a byte budget, and a shorter memory saves fewer bytes per fade, so this small gain on a simulated protocol is not worth a new setting. The gap to the oracle remains the price of guessing the future from the past.

## Observation 5: where a warm recall's time goes (measured)

A sampling profile of warm recall at 12 clusters on the 221k store: about 30% of the time reads the hits' records from their segments, one `pread` per record. The workers spend much of theirs copying each cluster's vectors section out of the page cache, and the main thread waits for them. Scoring vectors is a small share. So the next speedups are in the reads: holding each hit's text where recall already reads, or reading fewer bytes per cluster, not faster arithmetic.

A second profile on a quiet machine found a cost the first hid: two full sorts of every candidate (about 7,300 at 12 clusters) took 28% of recall, though it returns 10. Sorting the fused order only as far as the hits need made warm recall about 15% faster with identical results (BENCHMARKS, "Warm recall on a quiet machine"). The meaning ranking is still sorted whole, since fusion uses every rank.

After that change, the busy time of a warm recall at 12 clusters (a sampling profile, idle threads left out) splits roughly: 18% decoding int8 rows and their dot products; 15% `pread` (vectors sections and hits' records); about 11% decoding each cluster's index section and building a hash map of its entries, every recall; 8% opening files (about 22 a recall: the clusters' caches and the hits' segments); 7% checking CRCs; and a few percent freeing large buffers and starting worker threads. No one part is large any more. Taken since, both exact: the merge of the sorted rows with the sorted index entries instead of a hash map (1–2%), and scoring int8 bytes in the order the decoded dot product uses, which turned out to be identical to the bit (3%). Left aside: keeping segment files open across recalls, since an open handle to a segment a delete has purged would keep its bytes on disk until it closes; and reusing buffers and threads.

## Claim 3: the decrypted-page cache thrashed because the benchmark loops over its queries (refuted)

At 64 MiB of decrypted pages, encrypted recall stayed almost as slow as with none (7.2 against 7.7 ms). The encryption benchmark runs the same 500 queries in a loop, and LRU gets no hits at all on a loop over more than it holds: a classic result. Was that the cause?

**Experiment** (`theory cache`). Traces of the clusters recall reads (12 per query, each cluster's int8 vectors read whole, 85.7 MB in all), in three orders, under three policies, by share of bytes served from the cache:

| Order | Cache: share of the vectors | LRU | CLOCK | 2Q |
| --- | --- | --- | --- | --- |
| The benchmark's loop | 25% / 50% / 75% | 44% / 74% / 91% | 58% / 80% / 94% | 45% / 74% / 90% |
| Random queries | 25% / 50% / 75% | 46% / 76% / 93% | 59% / 81% / 95% | 46% / 76% / 92% |
| Zipf 1.2 (some topics often) | 25% / 50% / 75% | 64% / 87% / 97% | 74% / 90% / 98% | 64% / 87% / 96% |

**Refuted.** The loop barely hurts: recall reads popular clusters many times within one pass, so a cache of 75% of the vectors serves 94% of the bytes under CLOCK. The 64 MiB result must have another cause. The decrypted pages also hold each cluster's index and terms sections, so the working set is larger than the vectors; that is the next thing to measure.

**What did hold:** CLOCK, Silt's policy, beat LRU and 2Q at every size and order tried, by 2 to 14 points.

## Proposition 4: which memories should fade first (untested)

Sleep fades a memory when its strength (ACT-R activation) falls below a threshold. Suppose memory i will be recalled with probability pᵢ, and moving it to a shorter level saves Δbᵢ bytes at a loss Δuᵢ in what a recall of it is worth. Then minimizing the expected loss Σ pᵢ Δuᵢ for a given number of bytes saved is a knapsack problem. Taking memories in order of pᵢ Δuᵢ / Δbᵢ, smallest first, is optimal for the fractional problem, and within one memory of optimal otherwise (the classic greedy bound).

**What it would mean.** A threshold on strength alone is that order only when every memory saves the same bytes at the same loss. A long, rarely recalled memory saves more per fade than a short one of equal strength, so it should fade first.

**To test:** a fade policy under a disk budget in sleep (today sleep fades by a strength threshold, with no budget), then LoCoMo's evidence-in-top-10 after fading to the same budget by each order. Blind truncation (`Truncate`) makes it free to run, if not realistic; a helper model makes it realistic, at a cost.
