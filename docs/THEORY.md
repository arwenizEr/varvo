# Theory

Claims about how Varvo behaves, each marked **proved**, **conjecture** (open), **refuted** (tested and false) or **untested**. Each comes with its experiment, run on the 221k real sentence embeddings (bge-small, 384 dimensions) and 500 queries that the other benchmarks use. Run the experiments with `bench/.venv/bin/python bench/run.py theory <name>`; results are in `bench/results/theory_*_2026-11-27.json`. A claim here changes nothing in Varvo until a benchmark shows it helps, as with int8 before.

## Claim 1: when an exact rerank can stop (proved)

Recall in two levels scores every candidate with a cheap estimate ŝ (a compressed code), then computes exact scores s for the best candidates only. How many must it compute exactly?

**Claim.** Suppose every estimate is within δ of its exact score: |ŝᵢ − sᵢ| ≤ δ. Go through the candidates in order of falling estimate, computing exact scores, and keep b, the k-th best exact score so far. Once the next estimate is below b − δ, the exact top k has been found.

**Proof.** Let s* be the true k-th best score. Every memory i in the true top k has sᵢ ≥ s*, so ŝᵢ ≥ s* − δ. The k-th best of a subset is at most the k-th best of all, so b ≤ s*, and the stopping threshold b − δ ≤ s* − δ ≤ ŝᵢ. So every memory of the true top k has an estimate at or above the threshold. Candidates go in order of estimate, so all of them were already scored exactly. ∎

**With a bound that holds only usually.** If δ is the q-quantile of the error, each true top-k memory is missed with probability at most 1 − q, so the expected recall@k is at least q. With δ the 99.9% quantile, at least 99.9%.

**Experiment** (`theory estimators`). δ is the 99.9% quantile of the error over each calibration query's 1,000 truly nearest memories (half the queries). The rule is tested on the other half with 2δ, more cautious than the proof needs. Compressed codes are taken after the same random rotation Varvo applies.

| Code | Bytes per vector | Recall@10, estimate alone | Exact rerank of the top 20 / 50 / 1000 | δ | Stopping rule: recall, mean depth |
| --- | --- | --- | --- | --- | --- |
| int8 (Varvo today) | 388 | 99.2% | 100% / 100% / 100% | 0.0012 | 100%, 11 |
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

**What it means.** At 12 clusters read, Varvo now scans about 2.6 MB of int8 vectors a recall. 1-bit codes for the same clusters (about 0.36 MB) plus about 1,000 int8 reranks (about 0.39 MB) give the same recall from about 0.75 MB: roughly 3.5 times less to read, or room to read more clusters for more recall.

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
- Recall at a fixed probe falls as the store grows. To keep 90%, the probe must grow like the square root of the number of clusters: four times the clusters, about twice the probe. That matches what Varvo measured (24 clusters read at 221k gave about what 48 gave at 1M).
- A store could choose its probe from its own size, `p = p₀ (C / C₀)^α`, with α measured once.
- Varvo reads far fewer clusters than plain k-means: 93% at 24 clusters on 221k, where k-means needs 39 for 90%. That is the spill pointers' work (SPEC "Spill pointers").

**Varvo's own stores** (BENCHMARKS, "Scale": grown by splitting, with spill pointers) need far fewer, and fewer and fewer. On the 3M store, measured at more probes (`bench/probes_3m.py`, `bench/results/theory_probes_varvo_3m_2026-11-27.json`):

| Clusters read | 24 | 48 | 64 | 96 | 128 |
| --- | --- | --- | --- | --- | --- |
| Recall@10 at 3M (5,292 clusters) | 85.4% | 91.3% | 93.2% | 95.1% | 96.1% |
| Typical time | 4.9 ms | 8.6 ms | 11.7 ms | 15.9 ms | 22.1 ms |

The probe Varvo needs for 92.9% recall@10 is about 24 at 221k memories (384 clusters), 48 at 1M (1,753) and 62 at 3M (5,292, interpolated between 48 and 64). That is **α ≈ 0.46 from 221k to 1M and 0.23 from 1M to 3M**: it falls, while plain k-means holds at 0.56. Over this range Varvo's probe grows more slowly even than a log law, whose slope falls too, from 16 to 12 probes per factor e of clusters. Spill pointers, which put a memory near a boundary in its second cluster as well, are the likely reason: the further the store grows, the more of a query's neighbours are reachable from fewer clusters.

**Open:** whether α comes from the data's intrinsic dimension; where Varvo's α settles; and a proof that spill pointers bound the probe for a target recall.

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

**What did hold:** CLOCK, Varvo's policy, beat LRU and 2Q at every size and order tried, by 2 to 14 points.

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

**Corrected.** If what a fade loses is in proportion to what it saves, Δuᵢ = c · Δbᵢ, then the order pᵢ Δuᵢ / Δbᵢ = c · pᵢ: **fade the least likely to be recalled first, whatever its size. That is exactly Varvo's strength threshold**, which the knapsack argument now shows is the optimal order under this loss. The data agree that it is the best of the rules that know nothing of the future at larger budgets, though fading weak short memories first does better while the budget is small (up to 20%).

**A better guess of pᵢ (measured, not adopted).** Since the turns questions need are longer, length predicts use: ordering by activation + β ln(length), β = 1.5 fitted on one seed, keeps 2.6 to 2.9 points more questions' evidence verbatim at 10% of bytes saved on the two other seeds, and up to 4 points at 20%; at 30% and more it changes nothing. Varvo fades by a threshold, not to a byte budget, and a shorter memory saves fewer bytes per fade, so this small gain on a simulated protocol is not worth a new setting. The gap to the oracle remains the price of guessing the future from the past.

**Count a use, or every return? (measured, not adopted)** (`bench/run.py theory fade_uses 0,1,2 10`, and `5`; `bench/results/theory_fade_uses_2026-12-25.json`). Recall counts an access for every memory it returns. Some memory systems count only what the agent used (cited). The same set-up, three seeds, the history questions' accesses counted from their retrieved top k (exact cosine) as returned, as only the evidence among those, or as all their evidence (a bound no recall reaches):

| Bytes saved | Returned (today), k = 10 | Used among returned, k = 10 | Returned, k = 5 | Used among returned, k = 5 | All evidence (bound) | No history |
| --- | --- | --- | --- | --- | --- | --- |
| 10% | 83.9% | 83.7% | 83.0% | 82.8% | 89.1% | 81.4% |
| 20% | 73.8% | 72.8% | 71.2% | 71.6% | 81.2% | 66.7% |
| 30% | 61.8% | 61.8% | 61.5% | 59.9% | 74.6% | 55.1% |
| 50% | 35.9% | 42.5% | 38.0% | 40.0% | 57.4% | 30.7% |

Counting only uses is no better up to 30% of bytes saved, and better only when half the bytes go. A returned memory that was not the evidence is still near the question, and the next question about the same thing often needs it. The gap to the bound is recall missing evidence, not counting too much. Not adopted: recall keeps counting what it returns. A use signal would also need an agent that reports it, which most don't.

## Quantum experiments (measured, classically)

Three ideas from quantum computing and quantum information retrieval, each tested on Varvo's data as a quantum researcher tests an algorithm without the hardware: by simulating it exactly, or by running its classical counterpart (`bench/run.py quantum born|qubo|grover`, `bench/results/quantum_*_2026-11-28.json`).

### Born-rule ranking: a session is a subspace (mixed: not adopted)

Quantum probability scores relevance by the Born rule: the squared length of a state's projection onto a subspace (Van Rijsbergen's geometry of IR; Uprety et al.'s survey). Here a session's rounds span a subspace, and the query's relevance to the session is ‖P_r q‖², its squared projection onto the rank-r subspace of the session's top r principal directions. Ranking by the best single round asks whether one round matches; the projection asks whether the session, taken together, covers the question.

| Answer sessions found | Best round (max cosine) | Born rule, rank 8 | Mean cosine | Density matrix q·ρ·q |
| --- | --- | --- | --- | --- |
| LongMemEval-S, first session right (held out) | 85.5% | **87.7%** (rank 4 chosen on the other half) | — | — |
| LongMemEval-S, in the top 5, all ranks shown | 92.5% | 93.0% | 89.6% | 90.0% |
| LongMemEval-M, in the top 5 (held out, 470 questions, ~500 sessions each) | 74.2% | **76.8%** | — | — |
| LoCoMo, in the top 3 (held out, 1,536 questions, ~27 sessions each) | **60.3%** | 56.8% | — | — |

- The rank is chosen on half the questions and scored on the other half. On both sets the projection is better by 2 to 2.5 points: 8 questions better and 3 worse on S (p = 0.23), 18 and 12 on M (p = 0.36), 26 and 15 together (p ≈ 0.12). Rank 1 is worse than the best round; the gain grows to rank 8 and stops (16, 32 and the full span do no better).
- It helps most where an answer is spread over a session: multi-session +4.8 points, preferences +13.3 on S; it is slightly worse on knowledge updates and single facts the user stated.
- The mixed state, ρ = the mean of the rounds' |e⟩⟨e| (q·ρ·q, the mean squared cosine), is worse than the best round: averaging dilutes a session with one matching round, while the projection does not.
- **The larger test went the other way.** On LoCoMo, three times as many questions, the projection was worse: 74 questions better, 93 worse (p = 0.16). It still helped where an answer is spread (multi-hop +1.5 points, open-domain +4.5) and lost on single facts (−5.4) and time questions (−5.1). LoCoMo's sessions are many short turns, and most of its questions need one of them.
- **So:** a session's subspace helps the questions whose answer is spread over it and hurts the ones answered by one memory, on every set tried. It is not a better ranking in general, and it is not adopted. A mix of the two scores, chosen per question type, would need to know the type first.

### Context selection as a QUBO, solved by annealing (refuted here)

Choosing a context's memories under a length budget, rewarding relevance and penalizing redundancy, is a quadratic binary optimization (QUBO), the problem a quantum annealer solves (arXiv 2607.12334 does this for RAG evidence). Its classical counterpart is simulated annealing; QuantumCLEF 2025 found the two give comparable results. On LongMemEval-S (40 candidate rounds, 16,000 characters, the weight tuned on half the questions):

| Answer sessions covered (held out) | Greedy top-k | MMR (greedy with redundancy) | QUBO, annealed |
| --- | --- | --- | --- |
| All types | **90.7%** | 90.5% | 86.5% |
| Multi-session | **87.5%** | 87.2% | 79.3% |

Penalizing redundancy did not help: the rounds that hold an answer are already the most relevant, and the rounds that repeat each other are not the ones a question lacks. A better solver of this objective cannot fix that, so a quantum annealer would not either.

### Grover search on Varvo's scores (simulated exactly)

Quantum minimum finding (Dürr and Høyer, built on Grover search with an unknown number of marked items, BBHT) finds the best of N scores with about √N oracle calls. Simulated exactly from its success probabilities sin²((2j+1)θ), on the real cosine scores of queries over LongMemEval-M's rounds, and counted generously (it stops as soon as it holds the best, which the real algorithm cannot know):

| Memories N | Oracle calls, top 1 | Calls / √N | Top 10 (ten searches, upper estimate) | Varvo's scored candidates (3.9% of N) |
| --- | --- | --- | --- | --- |
| 1,000 | 98 | 3.1 | 977 | 39 |
| 10,000 | 292 | 2.9 | 2,919 | 390 |
| 100,000 | 806 | 2.6 | 8,058 | 3,900 |
| 1,000,000 | 2,854 | 2.9 | 28,537 | 39,000 |

The counts meet only near a million memories, and Varvo reads a smaller share as a store grows (Conjecture 2: its probe exponent falls to 0.23), so the meeting point moves further out. Each oracle call is also a coherent 384-dimensional distance computation over all N memories held in quantum RAM, which does not exist, and loading the memories into a quantum state costs about N steps each time. Under the same data-access assumptions, the exponential quantum speedups once claimed for recommendation were matched classically (Tang, 2018). So Grover search would not make recall faster, not because the idea is wrong, but because Varvo already avoids the linear scan it improves on.

## Latent and 4-bit vectors: what a KV cache's tricks do for Varvo's vectors (measured)

A model's KV cache is shrunk two ways: multi-head latent attention keeps one small learned vector per token instead of full keys and values, and KV quantization stores them in fewer bits, usually after a rotation that spreads each vector's energy. Varvo's vectors section is the same kind of cache: in a 221k-memory store it is 182 MB of 667 MB (spill pointers keep a second copy of many vectors), more than the index (34 MB) or the keyword lists (105 MB). Both tricks, tested on 200,000 real LongMemEval-M rounds searched with its 470 questions, scoring how much of the exact top 10 each finds (`bench/run.py latent`), each scanning with the small vectors and rescoring the best R candidates with the full int8 vectors every record already holds:

| Vector bytes | Scan only | Rescoring 20 | Rescoring 50 | Rescoring 100 |
| --- | --- | --- | --- | --- |
| 384, int8 (today) | 96.2% | — | — | — |
| 192, 4 bits per dimension, rotated first | 82.8% | 94.9% | **96.2%** | — |
| 192, 4 bits, not rotated | 61.5% | 80.2% | 92.6% | — |
| 192, top principal directions (latent) | 75.7% | 91.4% | 95.5% | 95.9% |
| 128, latent | 63.8% | 82.0% | 92.2% | 94.8% |
| 64, latent | 40.5% | 55.7% | 73.3% | 82.9% |

- **Rotated 4-bit vectors with a rescore of 50 lose nothing** at half the bytes: the rotation matters most, as it does for quantized KV caches. A latent projection of the same size loses more, since a store's embeddings spread their energy over many directions.
- **What it would buy:** the vectors section halved (about 13% of this store's disk), twice the clusters in the page cache, half the bytes scanned per recall.
- **What it would cost:** about 40 more record reads per recall to rescore, and reading hits' records is already the largest single cost of a warm recall (Observation 5). Built as `recall.vector_bits = 4` and measured on a 221k store (BENCHMARKS, "4-bit vectors files"): the vectors files 45% smaller, the same recall, and, once the rescore read only embeddings and the 4-bit dot product was vectorized, the same warm speed (2.46 ms against 2.39).
