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

**Next:** 1-bit codes in `vectors.silt` beside the int8 rows, with this rule, measured end to end in the store.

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

**Silt's own scale runs** (BENCHMARKS, "Scale", stores grown by splitting, with spill pointers) suggest spill pointers lower α itself. The probe Silt needs for 92.9% recall@10 is about 24 at 221k memories (384 clusters, interpolated between 12 and 24), 48 at 1M (1,753), and about 59 at 3M (5,292, extrapolated from 85.6% at 24 and 91.2% at 48). That is α ≈ 0.46 from 221k to 1M and about 0.19 from 1M to 3M, both below plain k-means's 0.56 for a lower target. This is three points, one extrapolated: it needs the scale benchmark at more probes (64, 96) at 3M before it is a finding.

**Open:** whether α comes from the data's intrinsic dimension, and whether Silt's α keeps falling as the store grows.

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

**To test:** the year simulation (`bench/run.py year`) with fades ordered by strength times loss per byte saved, against today's threshold: disk saved against facts lost.
