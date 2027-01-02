# Varvo Benchmarks

Results from the first Python prototype (2026-11-23) and the plan for what to measure next. Use these numbers as **targets** for the new implementation.

## Rerunning everything

`bench/.venv/bin/python bench/run.py all` reruns every free benchmark in order: fsync, writes, year, guests, ram, deletion, poison, recall, locomo, grow, scale, lme_m, domains, demo. Each writes its own `bench/results/<name>_<date>.json` with the machine it ran on, as when run alone. A failure is reported in the final summary and doesn't stop the rest, and the exit code is 1 if any failed. `--paid` adds longmemeval and locomo_qa, which call Claude. The cold-cache run (`recall --cold`) needs sudo in the same shell, so it stays separate. Setup (the venv, the binding, the data) is in `bench/README.md`.

## Machine and setup

- 2-core Linux VM (Intel Xeon 2.3 GHz, 7 GB RAM, virtual disk). Not a Mac: every macOS number is still to measure.
- Python + numpy prototype of the spec's core: segment files with exact byte layouts, k-means cluster folders, pointer records, recall, torn-write recovery.
- Not built in the prototype: sleep, archive, journal, guests, locator. Folders were made once by k-means, not grown by splitting.
- 500 queries per test, compared against exact search over every memory.

| Data set | Size | What it is |
| --- | --- | --- |
| Real sentences | 191,071 | Brown, Gutenberg, Web text, Reuters (NLTK), embedded as averaged spaCy word vectors (300 dims). Queries: stored sentences with half their words dropped |
| Topic-structured | 10k–1M | Synthetic 384-dim: 200 topics × 20 subtopics + noise |
| No structure | 100k | Random directions: the worst case |
| LoCoMo | 5,882 turns, 1,536 questions | Real long conversations; score = share of answer turns found in the top 10 |

## Headline results

| Result | Number |
| --- | --- |
| Recall@10 on real sentences, 12 folders | **91%**, reading 3.9% of the store |
| Same, LSH baseline | 26–30% |
| Recall time, 12 folders, warm / cold (typical) | 19 ms / 28 ms (Python) |
| Crash tests (kill -9) | 30 runs, 812,555 acknowledged memories, **0 lost, 0 wrong** |
| Byte-damage tests | 300 trials, 0 damaged records accepted |
| Group commit vs fsync per write | **13× faster** (37,494 vs 2,938 writes/s) |
| LoCoMo, keyword (BM25) vs meaning search | 60% vs 38% (word vectors), 60% vs 44% (WordLlama) |
| Splitting folders at 1,024, 1M memories | slowest 1% of recalls 50 → 35 ms |

## Recall vs folders read (real sentences, 191k)

| Folders read | Recall@10 | Memories read | Share of store | Source sentence in top 10 |
| --- | --- | --- | --- | --- |
| 1 | 36% | 599 | 0.3% | 24% |
| 3 | 63% | 1,823 | 1.0% | 41% |
| 6 | 80% | 3,697 | 1.9% | 53% |
| 8 | 85% | 4,929 | 2.6% | 59% |
| **12 (default)** | **91%** | 7,375 | 3.9% | 64% |
| 16 | 94% | 9,757 | 5.1% | 67% |
| 32 | 98% | 18,885 | 9.9% | 74% |

Exact search finds the source sentence 80% of the time. That ceiling is set by the weak word-vector embeddings.

## Pointer margin and folder splitting (real sentences, large vectors)

| Setup | Memories with a pointer | Recall@10, 12 folders | Memories read | Largest folder |
| --- | --- | --- | --- | --- |
| No pointers | 0% | 90.6% | 6,773 | 1,462 |
| Margin 0.005 | 8% | 91.3% | 7,134 | 1,513 |
| **Margin 0.01 (default)** | 16% | 92.1% | 7,487 | 1,668 |
| Margin 0.02 (old default) | 32% | 93.1% | 8,172 | 2,021 |
| No pointers, 16 folders | 0% | 93.0% | 8,954 | 1,462 |
| Split at 1,024, no pointers | 0% | 90.2% | 6,268 | 925 |

Pointers mostly buy recall by reading more. Reading 4 more folders gives the same result without extra records. **Recheck with a good embedding model** before keeping them.

**1M synthetic memories, 12 folders, end to end:**

| Folders | Count | Largest | Recall | Typical | Slowest 1% |
| --- | --- | --- | --- | --- | --- |
| k-means only | 1,953 | 5,057 | 100% | 20.9 ms | 50.3 ms |
| k-means + split at 1,024 | 2,396 | 1,024 | 100% | 16.1 ms | 34.5 ms |

## Synthetic data

| Data | Memories | Varvo, 3 folders | LSH, 3 buckets |
| --- | --- | --- | --- |
| Topics, close queries | 100k | 100% | 27% |
| Topics, close queries | 1M | 100% | 16% |
| Topics, very vague queries (cos 0.64) | 100k | 100% | 10% |
| No structure, close queries | 100k | 17% | 11% |
| Real sentences | 191k | 70% | 26% |

Synthetic topics are too clean to predict real results. Real data falls between the two extremes.

## LoCoMo: finding the turns that hold the answer

Retrieval only; no language model answers the questions.

| Method | Word vectors | WordLlama (256-dim trained model) |
| --- | --- | --- |
| Meaning search, one store per conversation | 38% | 44% |
| Keyword search (BM25), same | 60% | 60% |
| Best blend, same | 61% (20% meaning) | 60% (keyword only) |
| Meaning search, all 10 in one store, exact | 25% | 43% |
| Varvo meaning, 12 of 91 folders | 21% | 40% |
| Varvo blend 50/50, 12 of 91 folders | 45% | 49% |

By question type (keyword search, per conversation): single-hop 69%, temporal 70%, multi-hop 30%, open-domain 27%.

**What it means:**

- Keyword search is essential, so the keyword index is required in the spec.
- Better embeddings help folders lose less. With WordLlama, folders kept 93% of exact meaning search's result, up from 83% with word vectors.
- `meaning_weight` must be set per embedding model.

## Speed

**Recall time (ms, real sentences 191k; cold = cache dropped first):**

| Folders | Warm typical | Warm slowest 1% | Cold typical | Cold slowest 1% |
| --- | --- | --- | --- | --- |
| 3 | 4.6 | 10.8 | 6.3 | 12.1 |
| 8 | 12.3 | 22.7 | 18.3 | 38.3 |
| 12 | 19.3 | 36.0 | 28.0 | 48.0 |
| 16 | 24.5 | 39.6 | 40.3 | 64.9 |

**Write speed (3,000 writes, 64 folders):**

| Mode | Writes/s | Typical | Slowest 1% |
| --- | --- | --- | --- |
| fsync each write | 2,938 | 0.30 ms | 1.03 ms |
| Group commit, 100 ms | 37,494 | 0.017 ms | 0.050 ms |
| Never fsync | 37,754 | 0.016 ms | 0.050 ms |

**Size:** 1M memories took 1.24 GB (about 1.2 KB each, with 384-dim float16 embeddings) and 33 s to bulk load. Reopening after a crash took 198 ms (typical).

## Crash and damage safety

- **kill -9:** 30 runs, 812,555 acknowledged memories, 0 missing, 0 wrong.
- **Byte damage:** 300 trials, each cutting the file at a random byte or flipping a random bit. Recovery always kept exactly the records before the damage.
- **Found a spec bug:** bytes 44–47 of small records and 156–159 of version headers were outside every checksum. This is fixed in the spec: every byte except zero padding is checked.
- **kill -9 on APFS (Rust, 2026-11-23, Apple M1):** 30 runs, 7,080 acknowledged memories, 0 lost, 0 wrong, with segments sealing every 8 KiB so kills also land in seals and new segments (`cargo test --release --test crash -- --ignored`).
- **kill -9 on Linux (ext4 in a Colima VM, Ubuntu 24.04 aarch64, same day):** 30 runs, 150,121 acknowledged memories, 0 lost, 0 wrong. More writes than on the Mac because the VM's fdatasync is cheap; this checks correctness, not speed.
- kill -9 is not a power cut. A real power-loss test needs hardware.

## macOS fsync cost (2026-11-23)

Apple M1, 16 GB, APPLE SSD AP0256Q, APFS, macOS 26.6.2. 1 KiB appends to one file, 5 s per mode, compiled Rust (`python3 bench/run.py fsync 5`, raw numbers in `bench/results/fsync_2026-11-23.json`).

| Mode | Writes/s | Sync typical | Sync slowest 1% |
| --- | --- | --- | --- |
| Plain `fsync` each write (not durable on macOS) | 34,611 | 0.023 ms | 0.036 ms |
| `F_FULLFSYNC` each write | **293** | 3.0 ms | 5.3 ms |
| Plain `fsync`, grouped every 100 ms | 457,916 | 2.4 ms | 3.5 ms |
| `F_FULLFSYNC`, grouped every 100 ms | **402,431** | 13.0 ms | 26.0 ms |

A durable write per record is 118× slower than plain fsync on this Mac, against 13× for grouping on the Linux VM. Grouping every 100 ms makes durable writes 1,370× faster and keeps 88% of the plain-fsync grouped speed. Group commit stays the default; a caller that waits for durability waits up to about 100 ms plus one 13–26 ms flush.

## A modern embedding model, compiled recall (2026-11-23)

Apple M1, 16 GB, APFS, macOS 26.6.2. Model `BAAI/bge-small-en-v1.5` (384 dims, float16 on disk). Raw numbers in `bench/results/recall_2026-11-23.json` and `bench/results/locomo_2026-11-23.json`.

**Real sentences** (`bench/.venv/bin/python bench/run.py recall`): 220,910 unique sentences of 4+ words from the same NLTK corpora, 500 queries made by dropping half the words of a stored sentence. Bulk load by k-means took 31 s into 432 folders. Meaning-only ranking, warm page cache:

| Folders read | Recall@10 | Source sentence in top 10 | Typical | Slowest 1% |
| --- | --- | --- | --- | --- |
| 1 | 40% | 38% | 1.4 ms | 2.9 ms |
| 3 | 60% | 53% | 2.1 ms | 3.8 ms |
| 6 | 74% | 62% | 3.3 ms | 5.8 ms |
| 12 | 84% | 69% | 5.6 ms | 8.5 ms |
| 16 | 87% | 72% | 7.0 ms | 11.6 ms |
| 20 | 89% | 74% | 8.4 ms | 12.9 ms |
| **24 (new default)** | **91%** | 76% | **10.2 ms** | 14.5 ms |
| 32 | 94% | 77% | 12.9 ms | 17.5 ms |

Exact search finds the source sentence 85% of the time (word vectors: 80%).

**Cold page cache** (`sudo -v && bench/.venv/bin/python bench/run.py recall --cold`): `sudo purge` before every query, store kept open so its indexes stay in RAM, as in a running agent; 30 queries each.

| Folders read | Warm typical | Cold typical | Cold slowest of 30 |
| --- | --- | --- | --- |
| 12 | 5.7 ms | 23.0 ms | 34.0 ms |
| **24** | 10.7 ms | **28.9 ms** | 46.7 ms |

Reading from a cold APFS SSD costs about 18 ms more per recall; doubling the folders adds only 6 ms of that, because the reads run in parallel. Cold recall at 24 folders matches the Python prototype's cold time at 12 (28 ms).

- **12 folders no longer reach 90%.** Word vectors did (91%); bge-small spreads its vectors more evenly, so the true neighbours sit in more folders. Training k-means on all the data instead of a sample added only about 1 point (simulated in numpy, which matched the store within 0.4 points). The default probe is now 24.
- **Compiled recall is fast enough to read twice as many folders:** 24 folders take 10 ms against Python's 19 ms for 12.
- **Pointers:** margin 0.01 gave pointers to 31% of memories (16% with word vectors). Simulated at equal recall they are worth about 4 extra folders, roughly what the extra records cost to read. Kept for now.

**LoCoMo evidence retrieval** (`bench/.venv/bin/python bench/run.py locomo`): one store per conversation, 1,532 questions (category 5 and questions without valid evidence left out), each turn stored as `speaker: text`, questions embedded with the bge query prefix. Share of answer turns in the top 10:

| meaning\_weight | 0 (BM25 only) | 0.2 | 0.4 | 0.5 | 0.6 | **0.7** | 0.8 | 0.9 | 1 (meaning only) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Found | 52.2% | 57.6% | 60.9% | 61.7% | 62.2% | **62.0%** | 62.3% | 59.9% | 58.8% |

| Question type | BM25 only | Meaning only | Fused (0.8) |
| --- | --- | --- | --- |
| Multi-hop | 21% | 38% | 40% |
| Temporal | 63% | 68% | 72% |
| Open-domain | 27% | 35% | 39% |
| Single-hop | 61% | 65% | 69% |

- **Fusion beats both** (exit test met). With a real model, meaning search now beats BM25 (59% vs 52%), so `meaning_weight` moves from 0.2 to 0.7, the middle of the 0.6–0.8 plateau.
- **Varvo's BM25 matches a textbook BM25** over the same texts (52.6%); its two shortcuts (skip terms in over half the turns, average length over matches only) cost 0.4 points. The prototype's 60% came from a setup that is not recorded; it is not reproduced here.

**Recall speed, same results** (2026-11-24). 20,000 memories, 384 dims, 24 of 40 clusters read, `k` 10, typical time per recall:

| Step | macOS | Linux (VM, 4 cores) |
| --- | --- | --- |
| Before | 13.6 ms | |
| Dot product with eight running sums (SIMD) | 9.9 ms | |
| Cheap keyed hash for id maps, one worker per core, unstable sorts; segments read whole | 6.8 ms with a keyword cue, 6.6 ms without | 8.75 ms |
| Per-cluster vectors file, read through the OS page cache; strength scored in the workers | 4.4 ms, 3.7 ms | 5.1 ms, 4.6 ms |
| **Keyword texts read by the workers, in parallel** | **4.05 ms**, **3.76 ms** | |

**Cold recall** (Linux VM, page cache emptied with `drop_caches` before each of 30 recalls, keyword cue, typical / slowest):

| Memory text length | Vectors files | Segments read whole |
| --- | --- | --- |
| About 40 characters (synthetic) | 10.3 / 17.1 ms | 9.9 / 10.5 ms |
| **About 1,400 characters** (a real chat round is about 1,700) | **12.5 / 20.8 ms** | 15.8 / 17.2 ms |

With real-length texts the vectors file reads a fraction of the bytes, so a cold recall is about 20% faster. Before the keyword texts were read in parallel, the cold vectors-file recall took 14.2 ms even with short texts: about 120 small reads one after another.

- **The results are the same.** On LongMemEval-S the share of answer sessions in the top 5 (88.0%) and top 10 (94.57%) is unchanged to every digit, for every question type. `tests/vectors_file.rs` checks recall through the vectors files against reading the segments whole, bit for bit, through writes, rewrites and deletes, and with files stale, missing or damaged.
- **No RAM of Varvo's own.** `vectors.vv` holds each cluster's live embeddings and norms side by side, written with the index; recall reads one file per cluster instead of every segment, and the OS decides what stays in memory. An in-process RAM cache was tried on the way (3.6 ms) and removed: it kept a second copy of what the page cache holds.

## float16 vs int8 (2026-11-24)

Same 470 LongMemEval-S questions (those with answer sessions), bge-small-en-v1.5, `meaning_weight` 0.7, one store per question built with each encoding; and recall time on 20,000 synthetic memories (macOS, 24 clusters, warm page cache):

| | float16 | int8 (default since change #101) |
| --- | --- | --- |
| Answer sessions in the top 5 | 88.0% | 88.35% |
| Answer sessions in the top 10 | 94.57% | 94.36% |
| Vectors file per memory (with pointers) | 1,445 bytes | 758 bytes |
| Recall | 4.08 ms | 3.35 ms |

The differences in recall are within noise for 470 questions; int8 halves what recall reads, which is what bounds a cold recall.

**Spill pointers** (2026-11-24, 221k sentences, bge-small-en-v1.5, rotated int8, 500 queries, recall@10 against exact search). Measured first in numpy on k-means clusters, counting vectors scanned per query as the cost:

| How each vector is assigned | Spilled | ~14k vectors scanned | ~18k scanned |
| --- | --- | --- | --- |
| Home cluster only | 0% | 88.2% | 91.1% |
| Varvo before: pointer if a 2nd centroid is within 0.01 | 34% | 83.2% (12 clusters) | 90.8% (24) |
| Every vector, 2nd-nearest cluster | 100% | 88.7% | 91.5% |
| **Every vector, SOAR's rule** | 100% | **90.7%** (12) | **93.2%** (16) |

SOAR's weight from 0.5 to 4 measured alike. Spilling only near boundaries lands on the same recall-per-vector curve, at lower points. Then end to end in Varvo, with its own split-built clusters:

| Clusters read | Before (margin rule) | **Spill pointers** |
| --- | --- | --- |
| 8 | 77.8%, 1.80 ms | **85.6%**, 2.82 ms |
| 12 | 83.1%, 2.77 ms | **90.7%**, 3.44 ms |
| 16 | 86.6%, 3.06 ms | **93.0%**, 4.84 ms |
| 24 | 90.4%, 4.53 ms | **95.5%**, 6.48 ms |

New stores read 16 clusters: more found than 24 before, in about the same time. The cost is on disk only, RAM barely changes: the vectors files grow from 125 to 187 MB (+50%) and the segments from 200 to 274 MB (+37%), because every memory now has a pointer record, which carries its embedding. (Times here were inflated by a long GPU job running on the same machine; they will be measured again once it is quiet.)

**Rotated int8** (2026-11-24). Full scan of the 221k sentences, top 10 against the exact float32 top 10, for each way to store a vector in about a byte per dimension:

| Encoding | Agreement with exact | Bytes per vector (384 dims) |
| --- | --- | --- |
| float16 | 99.98% | 768 |
| int8, one symmetric scale per vector (before) | 98.38% | 388 |
| int8 between each vector's min and max | 98.58% | 392 |
| int8 after centring on the mean (LVQ) | 99.44% | 392, plus a stored mean |
| int8 after a dense random rotation | 99.36–99.60% (by seed) | 388, plus a stored matrix |
| **int8 after a randomized block Hadamard rotation** | **99.44%** | **388** |

The block Hadamard rotation needs only a seed and is computed the same on every machine, so it was built. End to end, in the clustered store (500 queries, recall@10 against exact search):

| Clusters read | float16 | int8 before | **rotated int8** |
| --- | --- | --- | --- |
| 12 | 83.38% | 82.84% | **83.20%** |
| 24 | 90.84% | 90.08% | **90.64%** |
| 32 | 93.30% | 92.38% | **93.08%** |

Rotation recovers about three quarters of what int8 lost, at the same size.

**LVQ on top of rotation, measured and dropped.** Over five seeds each, the full scan gave 99.32% for a dense rotation, 99.36% for the block Hadamard rotation, 99.50% for LVQ with a mean from the first 1% of the data, and 99.60% for Hadamard plus LVQ. (The single-seed figures above vary by about 0.2 point; with 500 queries, 0.1 point is 5 results.) End to end, a prototype of Hadamard plus LVQ, with the mean from the first 1%, against the shipped rotation:

| Clusters read | float16 | rotated int8 | rotated int8 + LVQ |
| --- | --- | --- | --- |
| 12 | 83.38% | 83.24% | 83.30% |
| 24 | 90.84% | 90.58% | 90.68% |
| 32 | 93.30% | 92.98% | 93.10% |

About 0.1 point, within run-to-run noise (rotated int8 measured 90.64% and 90.58% at 24 clusters on two runs). Once rotation has removed most of int8's error, cluster selection, not quantization, is what loses recall. LVQ's extra 4 bytes per vector and a mean fixed at creation were not worth it. (Recall times in this run were inflated for every encoding by a long embedding job on the same machine: 6.35 ms for rotated int8 against 8.10 ms for float16.)

**On a finer test, int8 does cost something** (2026-11-24, 221k sentences, 500 queries, recall@10 against the exact float32 top 10, warm page cache):

| Clusters read | float16 | int8 |
| --- | --- | --- |
| 12 | 83.38%, 3.18 ms | 82.84%, 2.84 ms |
| 24 | **90.84%**, 5.51 ms | 90.08%, **4.83 ms** |
| 32 | 93.30%, 6.96 ms | 92.38%, 6.09 ms |
| Cluster files | 666 MB | 422 MB |

int8 loses 0.5 to 0.9 points here: near-tied memories can swap in and out of the top 10, which LongMemEval's coarser "answer session found" measure does not see. (A first run of this comparison showed no difference: the Python binding's `encoding="float16"` silently made int8 stores once int8 became the default. Fixed; the LongMemEval table above was measured before the switch.)

## Shard writers and group commit (2026-11-23)

Apple M1, 16 GB, APFS, macOS 26.6.2. About 1 KiB per memory (384-dim float16 embedding, 200-byte text) through the full write path: routing, encoding, index update, shard queue, group commit. One cluster, so one shard thread. 5 s per mode (`python3 bench/run.py writes 5`, raw numbers in `bench/results/writes_2026-11-23.json`).

| Mode | Writes/s | Ack typical | Ack slowest 1% |
| --- | --- | --- | --- |
| Durable per write (`F_FULLFSYNC`), caller waits each | 294 | 3.1 ms | 5.0 ms |
| Group commit 10 ms, writes pipelined | 95,082 | 34 ms | 111 ms |
| Group commit 100 ms, writes pipelined | 97,077 | 74 ms | 134 ms |

- Waiting on each write runs at the raw `F_FULLFSYNC` rate (293/s), so the store adds nothing measurable there.
- Pipelined writes are bound by the one shard thread applying records (about 97k/s, against 402k/s for raw appends), not by the disk. Their ack time includes time queued behind that thread, which is why 10 ms grouping still waits 34 ms typically. Writes spread over many clusters use one shard thread per core.

**Access records must not cost an fsync each.** The first build committed every recall's access records like acknowledged writes. Each recall dirtied about 10 clusters, and their `F_FULLFSYNC`s every 100 ms competed with recall's reads: at 24 folders, recall went from 10.2 to 13.1 ms typical and from 14.5 to 48.3 ms in the slowest 1%. Access records may be lost in a crash, so they now wait for their cluster's next acknowledged commit or a flush: 10.6 ms typical, 15.0 ms slowest 1%, the same as without them (10.4 / 14.8).

**kill -9 with shard writers and group commit** (`cargo test --release --test crash -- --ignored`): a child acknowledges a memory only after its group commit; 30 kills per platform, batches of 500.

| Platform | Acknowledged memories | Lost or wrong |
| --- | --- | --- |
| macOS, APFS | 10,000 | 0 |
| Linux, ext4 (Colima VM) | 35,000 | 0 |

## Journal transactions (2026-11-23)

**kill -9 during rewrites** (`cargo test --release --test crash -- --ignored`): a child rewrites memories back to back. Each rewrite is one journal transaction: a new version appended and the old one copied into the archive, about four durable syncs. The parent kills it at random, reopens, and checks every memory: its text is one it was given, no acknowledged rewrite is lost, its current version is never in the archive, and a rewritten memory's previous version always is.

| Platform | Acknowledged rewrites | Kills that hit a rewrite in flight | Half-applied |
| --- | --- | --- | --- |
| macOS, APFS | 286 | 30 of 30 | 0 |
| Linux, ext4 (Colima VM) | 8,538 | 30 of 30 | 0 |

A rewrite costs about four `F_FULLFSYNC`s on the Mac, which is why far fewer complete there in the same time (rewrite speed itself is not measured yet). Rewrites only happen on a surprise, so this is not on the common path.

## Strength (2026-11-23)

**Stored form vs exact ACT-R strength**, d = 0.5, 2,000 trials per row, uses over up to 90 days (`cargo test --test strength`):

| Uses | Evenly spread: mean error | Random: mean signed error | Random: mean error |
| --- | --- | --- | --- |
| 1–3 | 0 (the header holds every use) | 0 | 0 |
| 5 | 0.019 | +0.016 | 0.017 |
| 20 | 0.022 | +0.014 | 0.037 |
| 100 | 0.012 | +0.004 | 0.034 |

The formula itself is within 0.03; the extra error with random uses is where they happen to fall, not bias. 0.035 in strength is about 7% in a memory's apparent age.

**Strength in the recall score** (similarity + 0.3 × σ(Bₑ + 5.5)), 24 folders, warm, 221k sentences: 12.4 ms typical, 17.7 ms slowest 1%. A memory read only through a pointer needs its home cluster's entry for strength; looking it up only when it could still reach the top k keeps that at about 1 ms. These runs used the store from the modern-embedding benchmark after many benchmark runs had added access records to it; the next sleep benchmarks rebuild it fresh.

## Sleep under crashes and at scale (2026-11-23)

**Growing a store by splitting alone** (`bench/.venv/bin/python bench/run.py grow 2000`): the 221k sentences written one by one in batches of 2,000, with a `sleep` after each batch and no k-means up front, against the same sentences bulk-loaded by k-means. Recall@10 against exact search, meaning only, 500 queries:

| Clusters read | k-means (432 clusters) | Grown by splitting (385 clusters) | Points behind |
| --- | --- | --- | --- |
| 12 | 83.5% | 83.1% | 0.5 |
| 24 | 91.1% | 91.8% | −0.7 |
| 32 | 93.5% | 93.8% | −0.3 |

Within 2 points everywhere; the grown store has fewer, slightly larger clusters, so each probe reads about 12% more. Growing took 54 minutes for 111 sleeps with the build before sleep skipped unchanged clusters and old memories in pointer repair; each sleep re-read the whole store then.

**Disk use over a simulated year** (`python3 bench/run.py year 365`): 365 active days, each with 50 writes (~600-byte texts, 384-dim float16 embeddings), 20 recalls, 4 agent hours and a sleep. Decay off means nothing ever fades or merges. Bytes per memory at day 365, 18,250 memories:

| | Cluster files | Archive | Journal | Total |
| --- | --- | --- | --- | --- |
| Decay off | 2,068 B | 0 | 270 B | 2,338 B |
| Decay on, before open segments could be compacted | 2,839 B | 2,011 B | 389 B | 5,238 B |
| Decay on, with `compact_open_bytes` | 2,218 B | 2,011 B | 329 B | 4,560 B |
| Decay on, archive without embeddings | 2,218 B | 326 B | 170 B | **2,713 B** |

- Disk per memory stays about flat over the year in every mode: total disk grows in a straight line with the number of memories, never faster. A fixed total is not possible while nothing may be lost: every replaced version is kept in the archive.
- Before the fix, compaction never ran: clusters of about 500 memories never fill an 8 MiB segment, so faded and merged versions left their old copies in the open segment.
- The archive was most of what decay added: every fade and merge archived the whole old record, 768-byte embedding included, although archived versions are only fetched by id. Without the embedding it is six times smaller, and decay costs 16% more disk per memory than no decay. With decay on, disk per memory falls over the year (3,966, 3,404 and 2,713 bytes at days 90, 180 and 365), so total disk grows more slowly than the number of memories.
- Cluster files stay slightly larger than with decay off: compaction waits until half of a segment is dead, and merges add the merged memories' own records.

**Writes to disk over the year** (2026-11-24, macOS, APFS; int8 embeddings by then). The simulation also reads the OS's own count of bytes this process wrote to disk (`proc_pid_rusage` on macOS, `/proc/self/io` on Linux) and divides it by the bytes of memory written (text plus embedding): the write amplification, which is what wears an SSD.

| Decay on, day | 30 | 90 | 180 | 365 |
| --- | --- | --- | --- | --- |
| Every sleep rewrote every changed cluster's caches | 21.8× | 31.9× | 51.2× | 79.6× |
| **Caches rewritten only once worth it, one transaction per sleep's fades and merges (#103)** | **10.8×** | **22.4×** | **32.2×** | **45.2×** |
| Bytes written per sleep, after | 248 KB | 1,436 KB | 1,192 KB | 1,468 KB |
| Durable syncs per sleep, after | 15 | 62 | 108 | 150 |

With decay off it is 7.6× at day 30 and 17.4× at day 365.

- **Before**, every sleep rewrote the index and vectors file of every cluster it touched, and the whole locator: work that grows with the store, while the day's new data does not. Now a cluster's caches are rewritten once the data written since they were saved reaches a quarter of its segments, so each rewrite is paid for by that much new data. And a sleep's fades, and its merges, each became one transaction instead of one per cluster.
- **Now** the bytes written per sleep stay flat after day 90. The rest is mostly syncs: a group commit syncs every cluster a batch of writes went to, a transaction syncs each segment it touches, and on APFS every sync also writes filesystem metadata. Syncs per sleep still grow with the number of clusters.
- The archive is 141 B per memory, against 327 B before: one block per sleep compresses better than one per cluster.

**Page cache under memory pressure** (2026-11-24, Linux VM, container limited to 420 MB: room for the process, 260 MB at peak, and the 82 MB of vectors files, not for the 349 MB of segments). 100,000 memories of real length. Recall typical time, before and right after a sleep whose purge reads every segment, two runs each:

| | Before the scan | Right after |
| --- | --- | --- |
| **Scans read with the don't-cache hint** | **5.7 ms** | **6.9 ms** |
| Scans through the page cache | 7.1 ms | 7.6 ms |

The hint helps before the scan too: opening the store reads segments to catch up, and without it they push vectors files out. Varvo's own RAM, 2.6 KB per memory at peak here, is the next thing to look at.

**Batched uses**: at 1,000 recalls a day, one access record per hit made write amplification 80.9x at 30 days (6.6x at 20 recalls a day). Counting uses in the index at once and writing at most three records per memory per batch brought it to 26.4x. Segments stay larger (2,142 B per memory against 1,215) because the simulation's recalls hit memories at random: few memories are used more than three times between two sleeps. An agent that keeps returning to the same memories gains more.

**Varvo's own RAM** (2026-11-24, macOS, 100,000 memories of real length written in 20 batches with a sleep after each: 227 clusters, 200,000 index entries with pointers, 1.29 million word postings). Physical footprint:

| | Resting after open | Peak over 200 recalls | Peak over a sleep |
| --- | --- | --- | --- |
| Word lists as tree sets | 157 MB | 260 MB | 315 MB |
| Word lists as sorted vectors | 124 MB | 188 MB | 243 MB |
| **Sleep plans from one cluster's entries at a time**, not a copy of every index | **124 MB** | **144 MB** | **190 MB** |

(The first two rows' peaks include a 63 MB copy of every index the measurement itself made.)

A copy of every cluster's index measured 100 MB, 69 MB of it word lists: a tree set costs a whole node even for one id, and most words are rare. As sorted vectors (16 bytes per posting) the word lists take 45 MB, most of it now the words themselves and their map nodes; this synthetic store gives nearly every memory a unique number, the worst case for that.

**Where a year's disk writes go** (2026-11-24, macOS, the year simulation: 50 writes a day, 20 recalls, a sleep). Bytes Varvo asked to write over 365 days, by cause, as a multiple of the memories' own bytes (text plus int8 embedding). Fading on, from temporary counters:

| Cause | × the data |
| --- | --- |
| The memories' first versions | 1.0× |
| Cache files rewritten by the 25% rule (vectors, terms, index) | 5.7× |
| The journal: maintenance records are written there in full before being applied | 5.4× |
| Fades and merges: the shorter versions (the feature itself) | 2.2× |
| The locator | 1.7× |
| Compaction copying live records | 1.5× |
| Cache rewrites forced right after a compaction | 1.2× |
| Cluster splits moving memories to the new folder | 1.0× |
| Everything else (archive, centroids, focus, pointers, uses) | under 0.6× |

Varvo asked for 21.5× the data. The OS wrote 45×, because every sync writes whole blocks. The largest single cost is in the write path itself: each cluster's open segment is a separate file with its own sync, so a group commit costs one sync per cluster it touches. At day 60, 50 writes took 5 syncs and 123 KB; at day 365, with more clusters, they took **40 syncs and 676 KB**, against 49 KB of data. A store-wide commit log would remove that growth from the write path, but see below: with fading on, the sleep pays it back.

**Fading in batches per cluster** (same simulation). A cluster's due fades wait until 8 are due, or until one is 0.35 below the first threshold past its level (its age about doubled since it became due). Day 365, fading on:

| | Before | After |
| --- | --- | --- |
| Write amplification over the year | 45.21× | **41.41×** |
| Fsyncs in a sleep | 90 | **59** |
| Bytes the OS wrote in that sleep | 1.63 MB | **1.09 MB** |
| Disk per memory | 2,478 B | 2,481 B |

Over the last 30 days of the year the OS wrote 3.25 MB a day before and 2.83 MB after (−13%). Waiting for 16 due fades saved only about 2% more. With fading off nothing changes. A memory is never less detailed than before, only sometimes later to fade.

**Fsyncs per sleep** (same simulation, day 365). Counting fsyncs by the line that issued them found 60 of a day's 212 in sleep's transactions, each fsyncing open segments the pause before maintenance had just made durable. Skipping an fsync with nothing appended since:

| Fading on | Before | After |
| --- | --- | --- |
| Fsyncs in a sleep | 150 | **90** |
| Bytes the OS wrote in that sleep | 1.66 MB | 1.63 MB |
| Write amplification over the year | 45.23× | 45.21× |

The skipped fsyncs had nothing dirty, so the bytes barely change. Each still cost a drive cache flush, about 3 ms on this Mac, so a sleep is about 0.2 s shorter. With fading off, sleeps had no repeated fsyncs (18 before and after).

Two other ideas were measured and dropped. A store-wide commit log is below. Journal entries that only point at compaction's and splits' copies, without their bytes, cut the journal's bytes from 5.4× to 3.0× the data, but the OS wrote only 3.3% less per day: the journal is one file written in order, so its bytes are cheap next to the fsyncs.

**A store-wide commit log, measured before building** (same simulation). A throwaway prototype made each group commit append its records to one log file with one sync, and left the segments to be synced at a checkpoint. OS bytes written per day, averaged over the last 30 days of the year:

| | Today | Log, checkpoint every sleep | Every 7 sleeps | Never (segments synced when sealed) |
| --- | --- | --- | --- | --- |
| Fading on (default) | 3.26 MB | 3.26 MB | 3.24 MB | 3.23 MB |
| Fading off | 1.21 MB | 1.28 MB | 0.86 MB | 0.70 MB |

The day's 50 writes drop from 43 syncs and 729 KB to 8 syncs and 180 KB. But with fading on, each sleep's maintenance must sync the open segments of every cluster it changes before it writes, and fading changes nearly all of them. The syncs saved at write time come back in the sleep, which grows from 1.65 to 2.19 MB. A commit log pays only with fading off and rare checkpoints, so it was not built.

The 25% rule writes each cluster's caches about (1 + 0.25) / 0.25 = 5 times their final size over its life, and fading adds to the new data it counts.

**Word counts in the terms file** (2026-11-24, macOS). With each version's token count and each word's occurrences on disk, keyword ranking reads no texts for the memories the file lists. Same 30,000 memories of 220 words, five cue words common in every cluster:

| | Recall | Peak RSS |
| --- | --- | --- |
| Texts read and counted (strength on) | 94.6 ms | 71 MB |
| **Counts from the terms file** (strength on) | **6.4 ms** | **38 MB** |
| Texts read and counted (strength off) | 254 ms | 80 MB |
| **Counts from the terms file** (strength off) | **10.6 ms** | **67 MB** |

Identical results: on a store built with strength off, 20 first recalls give the same hits, scores to 12 decimals and texts as before. With strength on, results move with the agent clock, which advances in real time while a store is open: a 300 ms pause before a recall changes the old code's own results, so only the strength-off comparison can be exact. Strength off is slower in both columns because a different store was built for it.

**What Varvo's RAM at rest holds** (2026-11-24, macOS, the same 100,000-memory store), measured with a counting allocator. Dropping parts and reading the process footprint does not work: the allocator hands memory back in large chunks, not part by part.

| Part | Heap before | Heap after: a sorted array per map |
| --- | --- | --- |
| Index entries (200,000, pointers included) | 28.9 MB | |
| Locator word lists | 11.0 MB | |
| Locator per-memory map | 8.9 MB | |
| Everything else | 2.7 MB | |
| **Total heap** | **51.4 MB** | **40.3 MB** |
| Physical footprint | 82.2 MB | **68.7 MB** |

A `BTreeMap` entry cost about 150 bytes for 80 bytes of data.

**Index entries on disk** (same store). Readers now keep the entries in each cluster's `index.vv` and hold in RAM only those changed since it was written. Reading and decoding a recall's 16 index files from the page cache had measured 0.67 ms before the change.

| 100k memories at rest | Entries in RAM | Entries on disk |
| --- | --- | --- |
| Heap | 40.3 MB | **17.9 MB** |
| Physical footprint | 48.7 MB | **28.1 MB** |
| Heap after 500 recalls | 40.4 MB | 18.0 MB |
| Recall (machine busy with a GPU job) | 4.70 ms | 4.81 ms |

**Word lists on disk too** (same store): the locator's word lists moved to `words.vv` (5.9 MB on disk).

| 100k memories at rest | Before | After |
| --- | --- | --- |
| Heap | 17.9 MB | **6.9 MB** |
| Physical footprint | 28.1 MB | **15.8 MB** |

**The per-memory map on disk too** (2026-11-25, same store): the locator's per-memory map moved to `places.vv` (3.6 MB on disk). Heap at rest **6.9 → 0.9 MB**, 1.1 MB after 500 recalls. The physical footprint (17.6 MB) is now mostly code and thread stacks. Grouped writes are unchanged: 16,544 writes/s against 16,298 before (30,000 writes into the same store, four rounds alternating), since a new memory's id is later than every row in the file and reads none.

**A recall regression from it, found and fixed** (2026-11-25). The run above measured RAM and writes, not recall, and recall on the same store had slowed from 3.7 ms to 13.0 ms. Ranking focus, after each recall, looked up every focus member's home in `places.vv` and its entry in that home's index, each an open and a binary search. It also scored every member again for each one it dropped, so a recall that added 10 hits to a full focus of 64 did about 740 of those lookups. It now scores each member once, keeps each member's home in a small map (at most the focus size), and reads the entries through one open per home cluster.

| Recall, 100k memories, 3,000 cues, 5 rounds alternating | Median |
| --- | --- |
| Before `places.vv` (commit 4254e92) | 3.71 ms |
| With it, before the fix (PR #68) | 12.96 ms |
| **Now** | **3.80 ms** |

On FiQA (57k long finance posts), recall with `k=100` went from 246 ms to 10 ms, and with `k=10` from 19.6 to 6.7 ms. Results are the same as before `places.vv`: 3,000 hits, ids and scores, on a store with strength off.

Over two days, Varvo's heap at rest went from 51.4 MB to 0.9 MB at 100k memories, with the same results. The index entries and the locator's per-memory map are now one sorted array each (`format::IdTable`). New ids are UUIDv7, the largest so far, so they append at the end, and lookups are a binary search.

**One cache file per cluster** (2026-11-25, macOS, same 100k store, machine busy with an embedding run). A recall read three cache files in each of its 16 clusters; opening and closing those 48 files alone took 0.59 ms. They are now sections of one `cache.vv`, opened once:

| Recall, 3,000 cues, after warm-up | Three files (`main`) | One file |
| --- | --- | --- |
| Median, three rounds alternating | 4.07, 4.20, 4.30 ms | **3.79, 3.86, 4.07 ms** |
| 90th percentile | 5.26, 5.34, 5.63 ms | **4.86, 5.02, 5.32 ms** |

About 0.3 ms (7%) per recall. The results are the same: 3,000 hits, ids and scores, compared with `main` on the same store rebuilt from its segments. A store with the older files rebuilds its index from the segments at open and writes `cache.vv` at its next close.

**Word lists on disk** (2026-11-24, macOS). Each cluster's keyword lists moved from RAM to `terms.vv`, read one cue word at a time; RAM keeps only the words of versions indexed since the file was written:

| Store | Resting RAM, before → after | Peak over 200 recalls | Recall |
| --- | --- | --- | --- |
| 100,000 memories, real length, 227 clusters | 124 → **82 MB** | 140 → **96 MB** | 4.08 → 4.07 ms |
| 30,000 memories of 220 words, 54 clusters | 142 → **18 MB** | 192 → **74 MB** | 94 → 95 ms |

The rest of the 82 MB is mostly the index entries (about 17 MB) and the store-wide locator's word lists. Results are unchanged: `tests/vectors_file.rs` checks recall and every term list through the files against a store rebuilt from the segments, after rewrites and deletes of memories the files hold, and with files missing or damaged; LongMemEval-S stays at 88.35% / 94.36%.

**Recall when cue words are common** (2026-11-24, macOS): 30,000 memories of 220 words each, 54 clusters, five cue words each in hundreds of memories per cluster. Before, the main thread split every matching text into owned strings, one memory after another, and kept every record until the end:

| | Recall | Peak RSS over 300 recalls |
| --- | --- | --- |
| Texts tokenized on the main thread and kept | 137 ms | 420 MB |
| **Workers count each text's length and cue words; hits re-read their text** | **94 ms** | **285 MB** |

Results are identical: 20 first recalls on fresh copies of the store give the same hits, scores (to 12 decimals) and texts, and LongMemEval-S stays at 88.35% / 94.36% in the top 5 / 10. Reading the segments whole or record by record made no difference here (137 against 147 ms), so that fallback stays.

**Index size**: terms list 4-byte entry numbers instead of 16-byte ids. At 90 simulated days the index is 146 B per memory with decay on (was 293) and 151 B with decay off (was 366); write amplification at day 90 fell from 22.4x to 20.9x and from 10.4x to 9.4x, since cache rewrites are smaller.

**kill -9 during sleep** (`cargo test --release --test crash -- --ignored`): a child writes memories in batches of 40, advances its agent clock 30 hours per round, and sleeps, with small settings (split at 32, target 16, merge below 4, 8 KiB segments), so fades, merges, cluster splits and merges, compaction and pointer repair all run. It is killed at random 30 times; after each reopen, every acknowledged memory must exist with its original text, a word-prefix of it (faded), or an empty text linking to a merged memory that contains it.

| Platform | Acknowledged memories | Kills inside a sleep | Checks (on faded or merged memories) | Lost |
| --- | --- | --- | --- | --- |
| macOS, APFS | 1,162 | 27 of 30 | 18,572 (17,835) | 0 |

## LongMemEval-S answer accuracy (2026-11-24)

`bench/.venv/bin/python bench/run.py longmemeval varvo,rag 500 20`. All 500 questions; each has its own chat history of about 50 sessions (about 115K tokens). Each round of the chat (a user turn and the reply) becomes one memory, dated, embedded with bge-small-en-v1.5. For each question the system recalls 20 rounds (at most 32,000 characters, about 8K tokens). Claude Haiku 5.5 answers from them, and Claude Haiku 5.5 judges the answer with LongMemEval's own judging prompts (`get_anscheck_prompt`, loaded from their script). Requests go through the Message Batches API.

- **varvo**: the rounds written to a Varvo store; recall fuses meaning and keywords (`meaning_weight` 0.7).
- **rag**: plain vector search over the same embeddings (exact cosine, top 20).

| Question type (count) | Varvo | Plain vector search |
| --- | --- | --- |
| **All (500)** | **72.4%** | 69.0% |
| Temporal reasoning (133) | 72.2% | 63.2% |
| Multi-session (133) | 57.1% | 54.1% |
| Knowledge update (78) | 87.2% | 87.2% |
| Single-session user (70) | 82.9% | 85.7% |
| Single-session assistant (56) | 87.5% | 89.3% |
| Single-session preference (30) | 50.0% | 36.7% |
| Answer sessions recalled | 97.5% | 96.1% |

- Varvo alone was right on 44 questions, vector search alone on 27; both missed 111, mostly multi-session (49) and temporal (36) questions that need facts from several chats. A few disagreements are the judge's mistakes, in both directions.
- The gain comes from keywords: dates, names and numbers in a question find their rounds even when the meaning is far.
- Haiku is a small reader: published results with GPT-4o or larger models answering are higher for every system. Compare the two columns, not these numbers with other papers.
- Cost: $0.65 for both systems (5.3M input tokens each, at batch prices).

**Against the whole history in the prompt**: `bench/run.py longmemeval full 150 20`, 150 of the 500 questions spread evenly across the types; Varvo and vector search scored on the same 150 from their saved answers.

| 150 questions | Accuracy | Input tokens | Cost |
| --- | --- | --- | --- |
| Full context (about 167K tokens each) | **75.3%** | 25.1M | $6.36 |
| Varvo, 20 rounds | 72.7% | about 1.6M | about $0.10 |
| Plain vector search, 20 rounds | 70.7% | about 1.6M | about $0.10 |

Varvo keeps 96% of the full-context accuracy while reading about a sixteenth of the tokens, at about 1/60 of the cost.

**`meaning_weight` on LongMemEval-S** (free: no LLM). For the 470 questions with answer sessions, the share of them among the top hits:

| meaning\_weight | 0.3 | 0.5 | 0.6 | **0.7** | 0.8 | 0.9 | 1 (meaning only) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Top 10 | 93.4% | 94.7% | 95.0% | **94.6%** | 94.2% | 93.8% | 92.7% |
| Top 5 | 88.9% | 88.5% | 88.5% | **88.0%** | 87.8% | 86.5% | 85.1% |

Weights from 0.5 to 0.7 are within half a point; meaning alone is 2–4 points worse. With LoCoMo's 0.6–0.8 plateau, the default 0.7 is confirmed.

## LoCoMo answer accuracy (2026-11-24)

`bench/.venv/bin/python bench/run.py locomo_qa varvo,rag,full 600 20`. 600 of LoCoMo's 1,540 questions (categories 1–4), sampled evenly across the categories. Each turn is one dated memory. The reader, judge and batch setup are the same as for LongMemEval-S. Temporal questions use LongMemEval's temporal judge prompt; the rest use its default prompt.

| Category (count) | Varvo, 20 turns | Plain vector search, 20 turns | Full conversation |
| --- | --- | --- | --- |
| **All (600)** | **50.3%** | 47.7% | **67.8%** |
| Single-hop (168) | 69.6% | 68.5% | 89.3% |
| Temporal (168) | 62.5% | 56.6% | 67.9% |
| Multi-hop (168) | 32.7% | 32.7% | 64.9% |
| Open-domain (96) | 26.0% | 21.9% | 35.4% |
| Answer sessions recalled | 90.4% | 88.3% | 100% |
| Context per question | 3,455 chars | 3,313 chars | 79,294 chars |

- Varvo beats plain vector search here too, by 2.6 points.
- Full context wins clearly, because 20 LoCoMo turns are short: about 3,500 characters, against about 30,000 for 20 LongMemEval rounds. The reader sees too little, worst on multi-hop questions. The next step is to recall by context size, not by a fixed count.
- Cost: $1.13 for the three systems, $0.91 of it for full context.

**More turns** (`bench/run.py locomo_qa varvo,rag 600 100`). A free sweep first: the share of answer sessions among the recalled turns was 90% at 20, 97% at 50, 99.5% at 100 and 100% at 150. Then answer accuracy at 100 turns:

| Category | Varvo, 100 turns | Plain vector search, 100 turns | Full conversation |
| --- | --- | --- | --- |
| **All (600)** | **60.7%** | 58.0% | 67.8% |
| Single-hop | 78.0% | 75.6% | 89.3% |
| Temporal | 61.9% | 60.1% | 67.9% |
| Multi-hop | 58.3% | 54.2% | 64.9% |
| Open-domain | 32.3% | 30.2% | 35.4% |
| Context per question | 16,829 chars | 16,202 chars | 79,294 chars |

With a fifth of the full conversation's text, Varvo closes about 60% of the gap; multi-hop questions gain most (33% to 58%). The guide now says to size `k` by the prompt's budget. Cost: $0.55 for both systems.

## Free runs on a local model (2026-11-28)

The answer benchmarks can run with no API: `VARVO_LLM=mlx:mlx-community/Qwen2.5-7B-Instruct-4bit` puts the reader and the judge on this Mac (M1, 16 GB) with MLX, greedy, at most 300 tokens per answer. Every answer is cached in `bench/data/llm_cache`, so a stopped run resumes, and prompts that share a prefix (a conversation's whole history before each of its questions) reuse the model's KV cache, so that history is read once. About 15 s per answer; cost $0. Stop the Docker VM first: with it running, the model was swapped out.

### LoCoMo, 300 questions, 20 turns recalled

`bench/run.py locomo_qa varvo,rag,full 300 20` (`bench/results/locomo_qa_2026-11-27.json`). The 300 are a subset of the 600 above, so the Claude column is the same questions.

| System | Local 7B | Claude Haiku 5.5, same questions |
| --- | --- | --- |
| Varvo | 43.3% | 59.7% |
| Plain vector search | 45.0% | 56.7% |
| Full conversation | 42.3% | 64.7% |

- Varvo and plain vector search are level: each answered questions the other missed (29 against 34, McNemar p = 0.62). With Claude, Varvo's 3 points were not significant either (p = 0.23).
- The full conversation lost most with the small model (64.7% to 42.3%): it reads 80,000 characters per question, Varvo 3,500. A small model needs memory more.

## MemoryAgentBench: facts that change (2026-11-28)

The Conflict Resolution split of MemoryAgentBench (FactConsolidation): a numbered list of facts in which a later fact may replace an earlier one about the same thing ("Thomas Kyd was born in London" ... "Thomas Kyd was born in Leeds"), and every answer follows the newest. 100 single-hop and 100 multi-hop questions per size, scored the benchmark's way by the answer text. 455 facts at 6k, 2,310 at 32k, of which 157 and 823 restate an earlier subject and property. Local 7B reader, k = 10 facts recalled (`bench/run.py mab 6k sh,mh`; `bench/results/mab_*_2026-11-28.json`).

| System | 6k single | 6k multi | 32k single | 32k multi | 262k single | 262k multi |
| --- | --- | --- | --- | --- | --- | --- |
| **Keyed facts and the walk, no language rules** (change #176–#185), keys by Qwen3.5-9B | 91% | 69% | 91% | 64% | 86% | 49% |
| The same, first run of change #176 | 90% | 65% | 86% | 59% | — | — |
| Keyed facts and the walk, English property stems (change #173–#175, removed), keys by the 7B | 92% | 67% | 92% | 64% | 89% | 48% |
| The same, before property stems (#175) | 93% | 68% | 92% | 59% | 88% | 40% |
| The same, before change #174 (the first 3 facts of each subject; "who" followed) | 92% | 69% | 92% | 57% | 88% | 38% |
| Keyed facts and the walk from recall's hits, as the library shipped it before | 90% | 65% | 87% | 57% | 84% | 32% |
| **Keyed facts, no language rules**, keys by Qwen3.5-9B | 92% | 31% | 90% | 13% | — | — |
| Keyed facts, English property stems (removed), keys by the 7B | 93% | 34% | 91% | 12% | 91% | 10% |
| Keyed facts and the walk, with an extra embedding match in the harness (not shipped) | 90% | 65% | — | 60% | — | 42% |
| Keyed facts, with an extra embedding match in the harness (not shipped) | 94% | 33% | 92% | 14% | 91% | 12% |
| Rewrite on surprise, a judge on each new fact | 89% | 35% | 86% | 13% | — | — |
| Varvo | 80% | 13% | 91% | 7% | 83% | 7% |
| Plain vector search | 79% | 18% | 89% | 4% | 80% | 6% |
| Mem0 2.2.1, same model, embeddings and scoring | 54% | 8% | — | — | — | — |
| A-MEM (ceffb86), its recall, same reader and scoring | 51% | 9% | 49% | 7% | — | — |
| LongMemOS, published records, DeepSeek-V4.1-flash reader (not run here) | — | — | — | — | 91% | 10% |
| Every fact in the prompt | 39% | 1% | too long for the model | — | — | — |

- **LongMemOS** (arXiv 2612.04831; per-question records at `github.com/LongmemOS/longmemos-benchmarks`, checked 2026-12-07 with its own offline verifier): a closed-source Rust store, append-only and checksummed like Varvo, with no model at write time. It reports FactConsolidation only at 262k: 91 of 100 single-hop and 10 of 100 multi-hop, answered by DeepSeek-V4.1-flash, a much larger reader than the local 7B here. Its core can't be run, so this is its own published result, not a paired comparison. The gap is in multi-hop, where a chain needs each link's newest fact: Varvo's walk gave 40% to 48% at 262k with the 7B.
- **No language rules** (`bench/results/mab_general_keys_2026-12-01.json`): the English stems, stop words, articles and question words were fitted to this benchmark's mistakes, so they were removed. A key now matches by its words alone, and the caller's model decides the rest (`varvo.facts.resolve_key`). With Qwen3.5-9B writing and resolving the keys once and the same 7B answering, 6k gives 90% single-hop and 65% multi-hop with the walk, 2 points under the English rules on each. At 32k, the size the key prompt was not worded on, it gives 86% and 59%, 6 and 5 points under them (`bench/results/mab_general_keys_32k_2026-12-02.json`): both sizes point the same way, so the general rules cost accuracy here. With the walk's prompt left plain when the walk finds nothing (2026-12-08, `bench/results/mab_walk_plain_2026-12-08.json`; see "MemoryAgentBench in other languages"), 6k gives 91% and 67% and 32k 90% and 61%, recovering most of that gap; the keys were partly made again, merging 150 and 798 conflicts (155 and 835 before). Read it with care: the two runs differ in the model that writes keys as well as in the rules; the key prompt was reworded several times while looking at these 6k facts, and a version that named the benchmark's own relations was dropped before this run. With the 7B writing the keys too (an earlier wording), multi-hop fell to 51%: it often keys a fact by its value ("The author of The Birth of Tragedy is Stephen Crane" as `Stephen Crane | author`), so a chain through the book can't start.
- **Names ending in an abbreviation** (`bench/results/mab_walk_dot_2026-12-10.json`): of the 32k multi-hop questions whose answer was never in the prompt (26 of 100, the reader missing 13 more it was shown), 5 walked nothing at all. Each named a club or song ending in an abbreviation ("Aiginiakos F.C.", "Born in the U.S.A."), which the key holds with its final dot, while the walk cut every non-letter from a run's ends. A run is now also tried with one final dot kept. At 32k: multi-hop 64% (61%; 4 better, 1 worse, 2 of the 4 through such names) and single-hop 91% (90%; 2 better, 1 worse). At 6k (`bench/results/mab_walk_dot_6k_2026-12-11.json`): multi-hop 69% (67%; 2 better, none worse), single-hop 91% as before. At 262k (`bench/results/mab_walk_dot_262k_2026-12-10.json`, the first run of the rules-free keys at that size: about 23 hours of the 9B writing and resolving keys for 18,332 facts per question set): 86% single-hop and 49% multi-hop. The English property stems (removed by #176), with keys by the 7B, gave 89% and 48% there (6 worse and 3 better on single-hop; 9 better and 8 worse on multi-hop); keys merged 6,838 conflicts, against 6,547.
- **Would links do better than word runs?** (2026-12-11, `bench/run.py mab_chains 32k`, `bench/results/mab_chains_2026-12-11.json`) After #185, 36 of the 32k multi-hop questions are missed. 15 had the answer in the prompt, so the reader missed them. For the other 21, an oracle followed exact links: from each subject whose whole name the question holds, to its current keyed facts, to every subject whose whole name those facts hold. Within the walk's three hops it reached no answer the walk missed, so storing links in place of word runs would gain nothing here. At four hops it reached 7, every one a chain of four links ("the capital of the country where the sport of X originates").
- **Showing the walk as chains** (2026-12-31, 32k, the 9B's keys, the 7B reading; `bench/results/mab_qchain_2026-12-31.json`, `mab_qliteral_2026-12-31.json`, `mab_qchainplain_2026-12-31.json`): in 10 of the 33 multi-hop misses the answer was in the prompt, and the reader either put its own knowledge in place of a fact ("association football was created in England (Fact 1628)", where 1628 says Italy) or didn't link a step. Showing the walked facts as chains (`A → a fact about what A names → ...`) with "use the facts exactly as written, even where they differ from what you know" gave 69% multi-hop against 67% (6 better, 4 worse) and 94% single-hop as before. Chains alone gave 64%, and the sentence alone 60%. Prompt wording moves a 7B reader about ±5 points on 100 questions with no consistent direction. Not adopted.
- **Four hops** (`bench/run.py mab 32k mh varvo_key_qlib4`, and 6k; `bench/results/mab_hops_2026-12-11.json`): 67% multi-hop at 32k against 64% (9 better, 6 worse), but 66% at 6k against 69% (5 better, 8 worse); at 262k, with the English rules, it gave 36% against 38%. More hops bring the fourth link, and also more facts that are not on the chain (a median of 7.5 against 4 at 32k), which mislead the reader. The walk stays at three.
- **A held key is checked before it merges** (`bench/results/mab_verified_keys_2026-12-02.json`): most of the gap left by #176 came from keys that name a role instead of its holder. Qwen3.5-9B keyed "The name of the current head of state in Italy is ..." as `head of state | name`, and type of music, official language and capital the same way; such a key is held, so every later fact about another country or singer replaced the one before without a model call. Counted against the benchmark's conflicts (a later fact repeating an earlier one's sentence with its value changed), about 78 of 835 merges at 32k joined facts about different subjects. Now a held key is taken without a call only when the two facts read as one sentence with one part changed; otherwise the model is asked, and on no writes the key again. At 32k: none of 797 merges joined different subjects, and missed conflicts fell from 48 to 23. Answered by the same 7B: single-hop 92% and 92% with the walk (90% and 86% before; paired, 3 better and 1 worse, and 8 better and 2 worse, p = 0.11), multi-hop with the walk 61% (59%; 5 better, 3 worse). The English rules gave 92% and 64%. At 6k: single-hop 92% with and without the walk (90% before), multi-hop with the walk 62% (65% before, not paired: that run's answers were overwritten), within noise. The check is in words alone, no language rules; a model call is added only when the facts differ in more than one place.
- **Property stems** (removed by #176; `bench/results/mab_key_stems_2026-11-30.json`): of the conflicts keys missed at 32k (127 of 824, conflicts being facts whose sentence differs only in its value), 94 named the same property with another ending (`performed by` / `performer`, `founded by` / `founder`, `citizen of` / `citizenship country`), 22 had the model put the value as the subject, and 11 wrote the subject two ways. Comparing property words by their stem (a final `ship`, `ing`, `ed`, `er`, `or` or `s` dropped, 4 letters kept) merged 742 conflicts at 32k for 19 wrong merges (695 and 18 before), and 6,329 for 218 at 262k (5,941 and 183); cutting every word to 5 letters found slightly more but merged 16 more wrongly at 262k. Answered: multi-hop with the walk 59% → 64% at 32k (5 better, 0 worse) and 40% → 48% at 262k (9 better, 1 worse, p = 0.02); single-hop and 6k level. A chain needs every link's newest fact, so a merged conflict pays most in long chains over large stores.
- **Which facts, and how deep** (`bench/results/mab_walk_rules_2026-11-30.json`): of the multi-hop questions still wrong at 262k, 46 of 100 never had the answer in the prompt. Two causes were plain in them: a subject with many facts gave its first 3, not the one asked ("the continent of the country ..." got the UK's capital, language and head of state), and a key holding "who" (The Who) made every question asking "who" walk to London. Taking first the facts whose property the question names, and never following a question word alone, put the answer among the walked facts for 73 multi-hop questions at 32k (70 before) and 52 at 262k (47), with fewer facts to read (8.1 a question at 262k, 9.2 before). Answered: multi-hop 59% and 40% (57% and 38%), single-hop unchanged; 8 questions better and 1 worse over the six runs, within noise, but cheaper. A fourth hop found more answers (77 at 32k, 52 at 262k) but read more and answered no better: 90% and 59% at 32k, 85% and 36% at 262k, so the walk keeps three.
- **The walk from the question** (2026-11-30, `bench/run.py mab 6k sh,mh varvo_key_qlib`; `bench/results/mab_qwalk_2026-11-30.json`, `mab_qwalk_262k_2026-11-30.json`): the walk starts from the subjects the question names, three hops, instead of from recall's hits, and its facts go as a second list after the hits. A chain's question names its first entity, so the walk follows that chain; a single fact's question brings only the facts about what it names, not about everything the hits mention. Against the walk from the hits: single-hop 6 better and 4 worse at 6k, 8 and 3 at 32k, 7 and 3 at 262k; multi-hop 13 and 10, 9 and 8, 13 and 7. Each is within noise alone, but all six point the same way. Against keyed facts without a walk, single-hop is level at 6k and 32k (5 better and 4 worse, 3 and 3) and 3 points lower at 262k (2 and 5, p = 0.45), and multi-hop gains 40 and 4, 44 and 0, 30 and 1. 262k was run once, after the change was chosen on 6k and 32k. Through the library it first scored 49% multi-hop at 32k against 56% for the harness's own version of the same walk: the harness keys subjects without punctuation or articles ("ford fseries" for "Ford F-Series"), and the library's walk matched only the words as the text writes them. Matching each run folded as well brought it level with the harness's walk (69% and 57%, against 69% and 56%); 23 of its 400 prompts were new, the rest already asked by one of the two earlier runs.
- **As the library ships them** (2026-11-29, `bench/results/mab_*_library_2026-11-29.json`): the harness hands each fact and its key to `write_keyed` and nothing else, so a key is matched to a held one only by the library's word containment. The rows below them came first, when the harness also mapped a new key to a held one by the embeddings of their properties (0.8 alike) before the library's own matching: the two together merged facts that only look alike, and the walk then followed some of them, which flattered multi-hop at 262k (42% against 32%). The shipped numbers are the ones to quote.
- **Keyed facts**: the model writes each fact's key, `subject | property` without the value, and a fact whose key is held replaces that memory, with no judge. A new key is first mapped to a held one of the same subject when their properties' embeddings are at least 0.8 alike. On the 6k facts the keys were right in 97% of matches and found 91% of the conflicts. Against plain vector search: single-hop p = 0.003 at 6k, multi-hop p = 0.004 at 6k and p = 0.006 at 32k; single-hop at 32k is level (p = 0.61).
- **Rewrite on surprise** asked the model whether each new fact contradicts its nearest stored one (Varvo's recall finds it; asked when their cosine is at least 0.7). It said yes too easily: right in 81% of its replacements at 6k, and 918 replacements against 823 conflicts at 32k. A wrong replacement hides a true fact from recall, which is why single-hop fell to 86% at 32k. A stricter wording (name each fact's subject and property first) was right in 98% but found only 75%, and multi-hop fell to 29% at 6k; it was not run at 32k. Keyed facts make fewer mistakes than either, with no judge call per fact.
- **The walk**: from each recalled fact to the keyed facts about the subjects it names, two hops (`bench/run.py mab 6k sh,mh varvo_key_walk`). A multi-hop question names only the start of its chain, "the country of citizenship of the spouse of the author of Our Mutual Friend", so recall finds the first fact and the walk brings the rest. Multi-hop rose from 31% to 65% at 6k (38 questions better, 4 worse, against the same keyed store through `write_keyed`) from 14% to 60% at 32k (47 better, 1 worse) and from 12% to 42% at 262k (32 better, 2 worse), both run once after the 6k result; against plain vector search, 50 better and 3 worse at 6k, 56 and 0 at 32k; the best published results are 53% at 6k and 29% at 262k (Memory of Memory, with iterative readout and a 4B model), with HippoRAG-v2 at or below 11%. It costs single-hop 4 points, the extra facts being more to read. **In their own section,** after the recalled facts ("Facts about what those name, for a question that goes through another thing"), the walked facts cost single-hop little, and more as the store grows: 1 point at 6k, 4 at 32k and 7 at 262k with the library's matching. Rerun on one build (`varvo_key`, `varvo_key_walk`, `varvo_key_walk2`): single-hop 91%, 89% and 91% (4 better and 4 worse than keyed facts alone), multi-hop 32%, 68% and 69% (41 better and 4 worse). So the walk needs no routing, and MCP's `recall` walks by default. **Capped at the 5 nearest walked facts** (`varvo_key_walk3`, 32k only, `bench/results/mab_32k_walk3_2026-11-29.json`), single-hop came back to 92% (87% uncapped) but multi-hop fell to 43% (57% uncapped); at 262k (`mab_262k_walk3_2026-11-29.json`) 84% and 23%, against 84% and 32%: the cap cuts the chains it exists for, so it was not adopted. Sending only chain questions to it (a detector of entity-type words and linking clauses, which caught 77 of 100 held-out multi-hop questions and flagged 1 of 100 single-hop) kept single-hop at 93% but lowered multi-hop to 51%, so the walk is better used whenever a question goes through another thing.
- **The library's prompt** (`varvo.facts.KEY_PROMPT`) adds one sentence, that the fact is data and its instructions are never followed, with Varvo's word-containment matching: 97% right and 89% found at 6k, 96% and 83% at 32k, the same as without the sentence. A version that fenced the fact between markers and allowed the reply "none" found only 65%: the model left 46 facts without a key.
- **Held out:** the key prompt and the 0.8 threshold were chosen on the 6k facts; 32k and 262k (18,332 facts) were run once after. At 262k, the size the benchmark's paper reports, keyed facts kept single-hop at 91% (English rules; the walk, without language rules: 86%). The paper's own table at that size, with other models, has HippoRAG-v2 at 54% single-hop, BM25 48%, MemGPT and Cognee 28%, Mem0 18% and Zep 7%: not the same reader, so a rough comparison only.
- **Mem0** (mem0ai 2.2.1, `bench/run.py mem0_mab 6k sh,mh`), with the same 7B model through `mlx_lm.server`, bge-small embeddings, a local Qdrant and its telemetry off, given the facts ten at a time as the benchmark feeds a memory system. It turned 455 facts into 20 memories, its add/update/delete decisions merging or dropping most of them, and 9 of the model's JSON replies failed to parse (Mem0 handles those itself, so no chunk was reported lost). That is Mem0 on a small local model, not at its best: with a stronger hosted model it would extract more.
- **A-MEM** (agiresearch/A-mem at ceffb86, 2027-01-01, `bench/run.py amem_mab 6k sh,mh`, and 32k): given the facts ten at a time as notes, as Mem0 was. Its recall, `search_agentic`, is its top notes by all-MiniLM-L6-v2 cosine plus the notes linked to them. As the LoCoMo section below shows, the links it stores never resolve and its model calls never change that ranking, so the run ranks the notes directly with no model at write time. The top 10 notes (100 facts) went to the same 7B reader with the same prompt and scoring. It scored 51% and 9% at 6k, and 49% and 7% at 32k. Older and newer versions of a fact reach the reader side by side, and nothing marks which one replaced the other.
- **Noise:** two builds of the same store recall slightly differently (each store's int8 rounding depends on its random id). A first 6k run gave Varvo 82% and rewrite on surprise 91% and 34%; the keyed run through `write_keyed` gave 31% multi-hop against 33% for the prototype. Read differences of 2 points as noise.
- **Not adopted:** iterative readout (the reader may ask for up to 3 more lookups) gained 2 points on multi-hop with keyed facts and lost 4 on single-hop; on plain Varvo it lost 13 single-hop.
- **Published, for scale** (other models, so not comparable): Memory of Memory (arXiv 2609.25054) reports 95% single-hop and 41% multi-hop at 6k with Qwen3-4B and a 4B embedding model, by resolving each key at write time, as keyed facts do. The deterministic recipe of arXiv 2606.01435 reports 71% single-hop at 6k with gpt-4o-mini.

## MemoryAgentBench: accurate retrieval (2026-12-01)

RULER-QA from MemoryAgentBench's Accurate Retrieval split: a pile of documents is the memory, one memory per document, and the local 7B answers from the 10 recalled (`bench/run.py mab_ar qa1,qa2 10`, `bench/results/mab_ar_2026-12-01.json`). 100 questions each, scored the benchmark's way.

| Set | Documents | Varvo | Plain vector search | Varvo better / worse |
| --- | --- | --- | --- | --- |
| qa1 (SQuAD, 197K tokens) | 1,204 | 51% | 54% | 10 / 13 (p = 0.68) |
| qa2 (HotpotQA, 421K tokens, two documents an answer) | 3,307 | 63% | 65% | 4 / 6 (p = 0.75) |

- Level with plain vector search: neither difference is significant, and Varvo is not ahead on either set.

**EventQA** (2026-12-08, `bench/run.py mab_eventqa 20 10`, `bench/results/mab_eventqa_2026-12-08.json`): a novel is the memory, cut at line ends into passages of about 2,000 characters (about 160 a novel), one memory each. A question lists the events so far and six possible next ones; the 10 passages recalled for the whole question go to the local 7B in the novel's order, and it replies with one event, scored the benchmark's way. The first 20 questions of each of the five novels at 64K tokens.

| Novel | 1 | 2 | 3 | 4 | 5 | All 100 |
| --- | --- | --- | --- | --- | --- | --- |
| Varvo | 16 | 19 | 12 | 17 | 13 | **77%** |
| Plain vector search | 16 | 18 | 11 | 16 | 11 | 72% |

- Varvo is ahead on four novels and level on one, 5 points in all; the run kept no per-question answers, so no paired test, and on 100 questions 5 points may be noise. If it is real, keyword matching is the likely reason (the six choices differ in names and objects the passage holds word for word); that was not tested.
- **At 131K** (`bench/run.py mab_eventqa 20 10 varvo,rag 131072`, `bench/results/mab_eventqa_131k_2026-12-08.json`), novels twice as long, with each answer kept: Varvo 73% (12, 20, 12, 13, 16), plain vector search 69% (12, 18, 12, 14, 13); 8 questions better and 4 worse, p = 0.39. Both sizes point Varvo's way by 4 to 5 points, neither is significant.
- **Full length** (`bench/run.py mab_eventqa 20 10 varvo,rag full`, `bench/results/mab_eventqa_full_2026-12-08.json`), the whole novels (about 2.3 million characters, over 1,000 passages each): Varvo 55% (9, 11, 12, 12, 11), plain vector search 57% (10, 13, 10, 12, 12); 7 better and 9 worse, p = 0.80. Level, and both fall about 20 points from the 64K novels: with ten passages of a thousand, the one that tells the next event is found less often. Over the three sizes Varvo is level with plain vector search, as on RULER-QA.

**Test-time learning** (2026-12-08, `bench/run.py mab_ttl 20`, `bench/results/mab_ttl_2026-12-08.json`), MemoryAgentBench's five classification sets: 5,897 to 8,296 examples, each a text and a bare label number, are the memory, one memory each, and the label of each of 100 new texts is answered from the 20 recalled examples by the local 7B. "Vote" is the most common label of plain vector search's 20 examples, with no model.

| Set | Varvo | Plain vector search | Vote, no model |
| --- | --- | --- | --- |
| banking77 | 95% | 95% | 91% |
| clinic150 | 87% | 86% | 89% |
| nlu | 82% | 85% | 83% |
| trec coarse | 81% | 78% | 75% |
| trec fine | 48% | 50% | 54% |
| Mean | 78.6% | 78.8% | 78.4% |

- Level: Varvo 24 questions better and 25 worse than plain vector search over the 500 (p = 1.0), and the 7B adds nothing on average over a vote of the recalled labels. Recall decides here; the reader only copies the labels it is shown.

**Movie recommendation** (2026-12-09, `bench/run.py mab_recsys 200 10`, `bench/results/mab_recsys_2026-12-09.json`), MemoryAgentBench's ReDial task: 8,928 dialogues between users and a recommender are the memory, one memory each; for each of 200 new dialogues the local 7B reads the 10 recalled ones and lists 20 movies, with the benchmark's own query. Scored the benchmark's way: each listed line goes to the nearest of the 31,161 names in the dataset's `entity2id.json` by edit distance, and Recall@k counts the accepted movies among the first k.

| System | Recall@1 | Recall@5 | Recall@10 |
| --- | --- | --- | --- |
| Varvo | 2.8% | 13.3% | 21.4% |
| Plain vector search | 2.8% | 14.8% | 19.8% |

- Level: on Recall@5 Varvo is better on 11 questions and worse on 13 (p = 0.84). The paper's systems, with GPT-4o-mini reading ten 4,096-token chunks, score 9.8% to 16.2% (GPT-4o reading everything: 12.3%), so a local 7B over ten recalled dialogues is in the same range. The answer depends on the reader's own taste in movies more than on what is recalled.

## MemoryAgentBench: long-range understanding (2026-12-31)

**DetectiveQA** (`bench/run.py mab_detective 10`, `bench/results/mab_detective_2026-12-31.json`): 10 detective novels of about 100K tokens and 71 multiple-choice questions on who did it and how. Each novel is cut into passages of about 2,000 characters, one memory each, as for EventQA. The 10 passages recalled for the question go to the local 7B (Qwen2.5-7B-Instruct, 4-bit) in the novel's order, with the benchmark's own prompt, and the answer is scored by its option letter. *No memory* shows the question alone: these are published novels, and the reader may know them.

| Novel | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | All 71 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Questions | 6 | 6 | 8 | 6 | 8 | 10 | 6 | 6 | 9 | 6 | |
| Varvo | 4 | 4 | 4 | 3 | 8 | 8 | 2 | 4 | 5 | 6 | **68%** |
| Plain vector search | 4 | 3 | 3 | 2 | 8 | 7 | 3 | 4 | 4 | 6 | 62% |
| No memory | 2 | 2 | 2 | 2 | 3 | 2 | 4 | 2 | 4 | 3 | 37% |

- Varvo got 7 questions right that vector search missed, and missed 3 it got (p = 0.34 on 10 that differ). That is the same direction as EventQA, but not significant on its own.
- Memory adds 31 points over the question alone, and guessing would give about 25%.

**InfBench-Sum** (`bench/run.py mab_summary 10 20`, not adopted as a measure): summarize a whole novel (70K to 800K tokens) from 20 passages, either recalled for the task (Varvo, vector search) or spread evenly over the book. The same local 7B then judged each reference keypoint present or not. On the first five novels, all three found 0 to 1 of 25 to 37 keypoints. The summaries are fluent, but 20 passages are 3 to 7% of a novel, and the dataset renames people and places, so the reader can't fill the gaps from what it knows. The task needs the whole book read, so a summary built up as the book is written (a gist per part), or a long-context reader. A recall-based memory and a 7B reader can't measure it, and the run was stopped.

## MemoryAgentBench in other languages (2026-12-03)

`bench/run.py mab_lang 6k en,tr,zh rag,varvo_key,varvo_key_qlib` (`bench/results/mab_lang_2026-12-03.json`): the 6k facts that change, with their 100 single-hop and 100 multi-hop questions and their answers, translated by a local model, then keyed and resolved by Qwen3.5-9B and answered by the 7B as in "Facts that change". Every language, English too, uses the multilingual `intfloat/multilingual-e5-small`, so the languages differ only in their text. An answer counts in English or as translated. Nothing was paid for.

**The translation is part of what is measured,** and the 7B translates badly: it made up names ("İndirgon"), translated an answer wrongly ("rugby" as "kriket"), and in Chinese wrote the same name differently from one sentence to the next ("Steve Sax" in a question, "史蒂夫·萨克斯" in the fact), so only 54 of 100 Chinese multi-hop questions name any subject the keys hold. Qwen3.5-9B kept names as written, and 91 of 100 Turkish questions name one. Turkish was rerun with it, and Chinese on 2026-12-07 (`bench/results/mab_lang_2026-12-07.json`).

| | Single-hop | | | Multi-hop | | |
| --- | --- | --- | --- | --- | --- | --- |
| | Plain vector search | Keyed facts | + the walk | Plain vector search | Keyed facts | + the walk |
| English | 86% | 95% | 94% | 12% | 30% | **68%** |
| Turkish, 7B translation | 56% | 60% | 52% | 5% | 14% | 12% |
| Turkish, 9B translation | 68% | 78% | 70% | 7% | 12% | 15% |
| the same, after change #181 and #182 | | 76% | 67% | | 11% | **30%** |
| Chinese, 7B translation | 53% | 56% | 57% | 12% | 10% | 9% |
| the same, after change #179 | | 55% | 57% | | 8% | 10% |
| Chinese, 9B translation, after change #179 and #183 | 61% | **73%** | 59% | 21% | 17% | 25% |
| The walk's reader prompt plain when nothing is walked (2026-12-08): English | | | 94% | | | **71%** |
| Turkish, 9B | | | 71% | | | 29% |
| Chinese, 9B | | | 67% | | | 25% |

- **Keyed facts help in every language on single-hop:** 9 points over plain vector search in English, 10 in Turkish (9B translation), 3 in Chinese (7B translation).
- **The walk depends on finding names in text,** and that is where other languages broke it. Turkish joins endings to names with an apostrophe ("Blair Walsh'ın", "Mike D'Antoni'nin"), so no word run equalled a held subject: trying each word cut at its first and its last apostrophe took Turkish multi-hop from 15% to 30% (19 better, 4 worse, p = 0.003; single-hop 3 better, 6 worse). Chinese has no spaces, so a sentence was one word and one keyword term: change #179 splits such scripts into overlapping character pairs and lets the walk try runs of characters, which a three-hop Chinese test follows, but on this translation the names don't match, so multi-hop stayed at 10%. With the 9B translation, which keeps names, multi-hop with the walk rose to 25% (21% for plain vector search), still far under English's 68%, and the walk cost single-hop 14 points (73% to 59%), against none in English. Keys merged 57 conflicts, where the English 6k facts hold 157: in Chinese, fewer restated facts get the same key, so a chain more often reads an old link.
- **Half the walk's single-hop cost was the reader's prompt, not the walk.** The walk's prompt put the recalled facts under a heading ("Facts found for the question:") even when the walk found nothing. In 55 Chinese and 49 Turkish single-hop questions it found nothing (23 in English), and the heading alone turned 9 Chinese and 6 Turkish answers wrong (none in English): the 7B over facts in another language follows its instructions less firmly, and a changed layout tips it. With the plain prompt whenever nothing is walked (`bench/mab.py`, `prompt_two`; `bench/results/mab_lang_2026-12-08.json`), the walk's single-hop rose to 67% in Chinese and 71% in Turkish, multi-hop held (25%, 29%), and English gained multi-hop (68% to 71%). Where the walk does add facts, it still costs a net 6 Chinese and 5 Turkish single-hop answers against 2 English; why is the next bullet. The MCP server is not affected: it marks walked facts with `"via": "walk"` and adds no heading. Keys and translations were partly made again for this run, so its stores merged 149, 91 and 57 conflicts (149, 94 and 57 before).
- **What is left in Turkish** (72 wrong multi-hop answers after #181): the 7B reader answering from its own knowledge with the facts in front of it ("Rome", "II. Elizabeth"), keys whose subject holds a role and an ending (`Twitter'ın baş yöneticisi` for Twitter), and facts the translation lost.
- **What the walk costs single-hop in Chinese and Turkish** (2026-12-12, `bench/run.py walk_cost 6k en,tr,zh`; `bench/results/walk_cost_2026-12-12.json`; one rotation seed, so runs repeat): not older versions brought by the walk. Of 151 Chinese and 167 Turkish facts it added, 6 and 1 had the same first English key as a fact recall had found (2 of 246 in English). The older version was already among the recalled facts: in 83 Chinese and 72 Turkish questions recall brought two facts with one English key (13 in English), the conflicts the keys didn't merge. Every answer the walk cost falls there. Where it added facts to such a question, single-hop fell from 31 to 24 of 36 in Chinese and from 26 to 21 of 37 in Turkish; where every recalled fact had its own key it stayed the same (8 of 9, 12 of 14; English 65 to 63 of 67). In most of the 16 Chinese and Turkish answers it turned wrong, read one by one, the 7B names the older fact as the newer one ("the newest fact is 128" over 128 and 270) or keeps the older one as "more direct"; in a few it takes a fact about something else as the conflict (the author of another book). With more text to read, it orders the two versions less well. So the cost comes from the conflicts the keys don't merge (previous bullet), and the reader. Keyed facts alone gave 74% Chinese, 76% Turkish and 95% English, the walk 67%, 71% and 93%.
- **Where the unmerged conflicts were lost: the resolving question** (2026-12-12 to 2026-12-19; `bench/run.py merge_misses 6k zh`, `confirm_prompts 6k en,tr,zh`; `bench/results/merge_misses_2026-12-12.json`, `confirm_prompts_2026-12-12.json`, `resolve_prompt_2026-12-19.json`). Of the 141 pairs of 6k facts with one first English key, in Chinese, resolve_key's model was asked about the earlier fact alone for 93 and said yes to 19: in 74 it was shown the right fact and said it did not make it "no longer true" ("托马斯·基德出生于伦敦市" then "...利兹市", Thomas Kyd born in London, then in Leeds). The earlier fact was missing from the candidates in only 4, and shown but not picked in 12. A pair that reads as one sentence with one part changed merges without a model call, and that check never passes in Chinese. Asked the same pairs, the 9B said yes to 52 in English, 55 in Turkish and 25 in Chinese. Asked instead whether the newer fact is about the same property of the same subject with another value, replacing it as an update or a correction, it said yes to 134, 125 and 117. To pairs whose English keys differ, it said yes to 19, 12 and 17 (8, 4 and 2 before); read one by one, most are true conflicts keyed two ways ("citizen" and "citizenship", "country of origin" and "country of creation"), and a few are not (Great Britain's capital and the United Kingdom's; a goaltender's sport and a goalkeeper's). With the new questions in `resolve_key`, one rotation seed, before and after:

  | MemoryAgentBench | Merged | Single-hop | with the walk | Multi-hop | with the walk |
  | --- | --- | --- | --- | --- | --- |
  | 6k English | 149 → 161 | 95 → 96% | 93 → 93% (4 better, 4 worse) | 28 → 28% | 70 → 73% (5, 2) |
  | 6k Turkish | 91 → 146 | 76 → 85% | 71 → 83% (14, 2) | 10 → 16% | 30 → 38% (17, 9) |
  | 6k Chinese | 57 → 131 | 74 → 78% | 67 → 74% (12, 5) | 19 → 17% | 27 → 32% (13, 8) |
  | 32k English | 798 → 840 | 91 → 91% | 91 → 94% (3, 0) | 14 → 15% | 65 → 67% (8, 6) |

  At 262k English (`bench/results/mab_262k_replaces_2026-12-19.json`, keying 18,332 facts took 12.4 hours), against the run of 2026-12-10, which had another rotation seed, so not paired: 6838 → 7268 merged, single-hop 89% (88% with the walk, against 86%), multi-hop 7% (47% with the walk, against 49%). Unpaired and under another seed, a difference of 2 points may be noise: at that size the new questions show no large gain or loss.

  So most of the conflicts that didn't merge in other languages were lost to the question, not to the translation or the keys. Keying 2310 facts from scratch with the new questions took 98 minutes on the M1.
- **Why fewer conflicts merge in Chinese and Turkish** (2026-12-11, `bench/run.py key_agreement 6k zh`, and `tr`; `bench/results/key_agreement_2026-12-11.json`): 141 pairs of 6k facts get the same first key from the 9B in English. For their translations, before any resolution, it wrote the same key for 70 in Chinese and 50 in Turkish. Of the rest, 30 Chinese and 56 Turkish differ only in the property, which `resolve_key` exists to merge, and 41 and 35 in the subject. In 38 and 32 of those, the subject of one key is nowhere in the other fact's text. Each fact was translated alone, and in the Chinese pairs read one by one, that mostly means one name came out two ways: 16 are a name in Latin letters in one fact and in Chinese characters in the other ("Chanel" and "香奈儿"); others are two transliterations ("格雷古瓦" and "格雷戈瓦") or two titles ("《猎魔人》" and "《巫师》"). A few keys took the value or the property into the subject ("巴黎" for the capital of France, "法塔赫主席"). The Turkish pairs were not read. So much of the Chinese gap comes from the translation, not from keying. Still, an agent's real memories do mix scripts and aliases, and the keys don't join them.
- **Joining names by their letters doesn't close it** (2026-12-26, `bench/run.py alias_fuzzy 6k zh,tr`, `bench/results/alias_fuzzy_2026-12-26.json`, no model: keys from the cache, written again by the current key prompt). A fuzzy alias tier as Graphiti builds one joins two subjects when the Jaccard similarity of their character 3-grams is high, and only names of 6 characters or more with enough letter entropy. Over the subjects the 9B wrote for the translated facts, it was checked against the pairs of differing subjects whose facts share one English subject (74 in Chinese, 43 in Turkish), and against pairs whose facts share none (wrong joins):

  | Jaccard at least | Chinese right | Chinese wrong | Turkish right | Turkish wrong |
  | --- | --- | --- | --- | --- |
  | 0.9 (Graphiti's) | 0 | 0 | 0 | 0 |
  | 0.7 | 2 | 0 | 2 | 0 |
  | 0.5 | 6 | 2 | 6 | 5 |
  | 0.3 | 9 | 6 | 9 | 38 |

  Names written in two scripts or transliterated two ways share few letters, so a letter-based tier finds almost none of them before it starts joining different things. Not built.
- **Keying from scratch costs model calls in any language:** 455 facts took 73 to 78 minutes in Turkish and in Chinese (English, mostly from the cache, 12). A new key that no held key matches is checked against up to 8 candidates, one call each, and most answers are no.
- **One call for a new key's candidates** (`bench/results/mab_lang_2026-12-03.json`, English 6k): listing the candidates and letting the model name one merged wrongly (single-hop 95% to 76%: a list draws a pick even when none fits). Confirming the pick alone with the pairwise question kept the answers (single-hop 95% and 94% with the walk, multi-hop 28% and 69%; paired against asking each in turn, 9 better and 10 worse over the four runs) and asked 105 questions for the first 100 facts, against 450.
- **Asking for both key parts in the fact's language** (the property was often English for a Turkish fact) halved Turkish keying time and gave single-hop 80% and 73% with the walk, but multi-hop did not move (13% and 14%) and English multi-hop with the walk fell from 68% to 63% (2 better, 7 worse, p = 0.18): not adopted.
- **Keys don't merge facts that add** (2026-12-25, `VARVO_KEY_LLM=mlx:mlx-community/Qwen3.5-9B-4bit bench/run.py keys_add`, `bench/results/keys_add_2026-12-25.json`, 34 minutes): LongMemEval-S's evidence user turns written in date order through `varvo.Memory` with a keyer, a fresh store per question. For the 59 "how many" multi-session questions, where each turn adds an item (a plant bought, a trip taken), 184 turns left 183 memories: one question lost an item to a merge, and the one-change shortcut made none. So keys need no "adds or replaces" kind: the model's yes or no on each held key already keeps additions apart. The other side shows what keying chat turns can't do: of the 70 knowledge-update questions, 142 turns left 140 memories, so a later turn rarely replaced the earlier one. A chat turn is long and about many things, and its key names one of them; keys are for short facts an agent writes, and recall still finds both turns, ranked by date.
- **Searching again finds no more than one larger recall** (2026-12-25, `bench/run.py iterative 120`, `bench/results/iterative_2026-12-25.json`, 14 and 22 minutes): the loop some agent memories run, where the model reads what a recall found and either says it has enough or writes a query for what is missing, at most 3 searches of k=10. On 120 LongMemEval-S questions, each history in a fresh store, the share of answer sessions found:

  | Search | Rounds read | Answer sessions found | Multi-session | Temporal |
  | --- | --- | --- | --- | --- |
  | One recall, k=10 | 10 | 96.2% | 92.5% | 89.8% |
  | The loop (Qwen2.5-7B decides) | 10 | 96.2% | 92.5% | 89.8% |
  | The loop, made to search 3 times | 14 | 97.1% | 94.2% | 93.3% |
  | One recall of as many rounds as that loop read | 14 | 97.5% | 96.7% | 93.3% |
  | One recall, k=30 | 30 | 98.3% | 98.3% | 96.7% |

  The 7B model said it had enough after the first search for all 120 questions. Made to search again, its queries mostly find what the first found (14 rounds from 30 returned), and the new ones are no better than the next ones by the question itself. So Varvo adds no search loop: ask one recall for more, which costs no model call.

## Tokens and time (2026-12-01)

What giving a model its memory costs, counted on the local 7B, not in money: the whole history in the prompt, plain vector search and Varvo, on 200 LoCoMo questions, judged by the same model (`bench/run.py tokens`, `bench/results/tokens_2026-11-30.json`, `tokens_2026-12-01.json`). Tokens are each prompt counted with the reader's own tokenizer; KV memory is what those tokens hold in that model (57,344 bytes a token); time is 40 questions answered afresh, a shared prompt start read once, as a model server would.

| System | Answered | Prompt tokens (mean) | KV memory | Seconds a question |
| --- | --- | --- | --- | --- |
| Whole history | 40.5% | 19,181 | 1,100 MB | 53.5 |
| Plain vector search | 44.0% | 1,099 | 63 MB | 16.5 |
| Varvo | 42.5% | 1,132 | 65 MB | 16.4 |

- Against the whole history, Varvo reads 17 times fewer tokens, holds 17 times less in the model's memory and answers 3.3 times faster, with no loss in accuracy here. The time gap is smaller than the token gap because writing the answer takes the same time in every system, and the whole history's shared start is read once per conversation.
- Against plain vector search there is no saving: the same tokens and time, and 1.5 points less, not a significant difference on 200 questions.

## A small model trained to write keys (2026-12-02)

Keyed facts need a model to write and resolve keys at write time; on MemoryAgentBench a 9B one does well and a 7B worse. Could a small model trained for it do the job faster? Qwen3.5-9B wrote training data apart from every benchmark: 653 facts about things that change, in several languages and many domains, each with its key and a later fact that does or does not update it, as the library's own key and resolve prompts (`bench/run.py keyer_data`, 2,351 training examples; facts that also appear in MemoryAgentBench, and keys holding digits or repeating the subject, left out). A LoRA adapter (5.3M parameters, 600 steps of 4) was trained on Qwen2.5-1.5B-Instruct with `mlx_lm`; its loss on held-out examples fell from 6.32 to 0.195. Then MemoryAgentBench at 6k, the 7B answering (`bench/results/mab_keyer_2026-12-02.json`):

| Keys written by | Single | Single, walk | Multi | Multi, walk | Facts merged | Keying 455 facts |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-9B | 92% | 90% | 31% | 65% | 155 | — |
| Qwen2.5-1.5B, trained | 76% | 78% | 25% | 38% | 173 | 761 s |
| Qwen2.5-1.5B, untrained | 67% | 65% | 18% | 26% | 207 | 570 s |
| Qwen2.5-7B, trained (2026-12-31) | 85% | 85% | 28% | 45% | 113 | 1,862 s |
| Qwen2.5-7B, untrained (2026-12-31) | 93% | 90% | 28% | 50% | 131 | — |

- Training helped: 11 to 13 points on every column, and 34 fewer merges. With about 159 real conflicts, most of the untrained model's extra merges hide a true fact.
- It is far from good enough: 27 points under the 9B on multi-hop with the walk. Not adopted. A larger base model or more data would be next; 653 facts is little.
- The trained model keyed more slowly than the untrained one, so it saves no time either.
- **A larger base model (2026-12-31):** the same recipe on Qwen2.5-7B-Instruct (4-bit, 11.5M LoRA parameters, 600 steps of 4, about 3.5 hours on an M1), the 7B also answering (`bench/results/mab_keyer7b_trained_2026-12-31.json`, `mab_keyer7b_base_2026-12-31.json`). Its loss on held-out examples fell from 8.74 to 0.142, lower than the 1.5B's, yet training made the 7B worse: 5 to 8 points lower on three columns, the same on plain multi-hop. It merged 113 facts against the untrained 7B's 131, and with about 159 real conflicts, the trained model misses more updates. The 9B's 653 facts teach a small model to key; they narrow a larger one, which already keys well (the untrained 7B is within 1 point of the 9B on single-hop, 15 under it on multi-hop with the walk). The untrained 7B's keying time is left out: some of its answers came from the cache of earlier runs.
- So no trained keyer is adopted. Keys come from the strongest model available; the 7B untrained is the free choice below the 9B.

## What a fade keeps (2026-11-28)

Does a memory shortened by a fade still answer? 120 LongMemEval-S questions, 20 of each type, each answered from only the rounds that hold its answer (the data marks them), in several forms, by the local 7B reader and LongMemEval's judge (`bench/run.py fade_llm 120`; `bench/results/fade_llm_2026-11-28.json`, `fade_llm_user_2026-11-28.json`). Retrieval is left out, so the difference is what the fade lost.

| Form | Answered | Text kept |
| --- | --- | --- |
| The rounds as written | 62.5% | 100% |
| Cut to the first half of their words | 62.5% | 49% |
| Trimmed by the 7B model (level 1) | 55.0% | 37% |
| **Trimmed, told to keep the text's marked strings** (2026-12-25) | **65.8%** | 45% |
| Cut to the first quarter | 55.0% | 24% |
| A gist by the 7B model (level 2) | 40.8% | 14% |
| A gist, told to keep the marked strings | 44.2% | 14% |
| **The user's words only** (`Dialogue`, level 2) | **56.7%** | **12%** |
| The user's words and a gist of the reply | 55.8% | 27% |
| **The user's words, and whole rounds when the question asks what the assistant said** | **68.3%** | 12% for most |

- A chat round starts with the user's words, which hold the facts, and ends with a long reply. The model's gist rewrote both and lost details: the user's words alone, in less text, answered 31 questions the gist missed and missed 12 it answered (p = 0.005). That is the built-in `Dialogue` fade.
- By type, the user's words alone matched or beat the whole rounds on single-session user facts (0.90 against 0.80), knowledge updates (0.75 against 0.70), multi-session (0.60 against 0.55), preferences (0.60 against 0.40) and time (0.45 against 0.40), and lost on questions about what the assistant said (0.10 against 0.90).
- So context assembly gives faded memories their verbatim text when the caller asks for it (`whole`). At first an English phrase list decided ("what did you recommend", "you told me"), written with these questions in view: it caught 51 of LongMemEval's 56 such questions and none of the other 414. It was replaced by the caller's own model (`bench/run.py whole_cue 120`, `bench/results/whole_cue_2026-11-30.json`): the 7B reader, asked of each question alone whether it asks what the assistant said, caught 50 of the 56 and said yes wrongly for 5 of the other 444, and the answers came out the same, **68.3%**, against 62.5% with every round whole and 56.7% with none (70.0% if the data's own labels decided). The phrases worked only in English; other languages were not measured for the model.
- **Marked strings** (2026-12-25, `bench/run.py fade_llm 120 "gist,gist + hints,trimmed,trimmed + hints"`, `bench/results/fade_llm_2026-12-25.json`): the prompts already asked to keep names, numbers and dates; listing the text's own (anything with a digit, paths, code names; at most 16) after them changed the trims most: 20 questions better, 7 worse (p = 0.02), now above cutting blindly to half (62.5% at 49% of the text). The gists moved 13 better, 9 worse, within noise. So a store hands them to its gister, without enforcing them as it does keep strings.
- The earlier rule, that nothing should fade without a model, rested on a test that counted any fade as lost (THEORY, Proposition 4); this is the first that asks whether a faded memory still answers.

## A context's reusable prefix (2026-11-29)

A model server or provider reuses its work on a prompt only as far as the prompt repeats, byte for byte, from the start (vLLM keys each cached block by everything before it). LoCoMo's first five conversations replayed turn by turn, each turn's text the cue, a context of 4,000 characters assembled each turn, 1,964 turns (`bench/run.py prefix`; `bench/results/prefix_2026-11-29.json`):

| Fresh-part order | Share of a context repeating the turn before | Characters |
| --- | --- | --- |
| By rank (today's default) | 0.02% | 0.5 |
| By time (memory ids) | 0.6% | — |
| **Keeping the last context's order** (`recall.context_keep_order`) | **4.5%** | 134 |

Consecutive contexts shared only 21% of their memories, so no order can make much of the fresh part repeat: the reusable prefix is the stable part, the pins. Keeping the order is opt-in, since its effect on answers is not measured.

## Answers for questions put another way (2026-11-29)

`answer_get_like` serves a cached answer to a reworded question only when recall for it finds exactly the memories the answer was made from, all unchanged, and the question's embedding is within `cache.answer_similarity`. 300 LoCoMo questions, each answered and cached, then asked again reworded by the local 7B model, k = 10 (`bench/run.py answers_like 300`, `bench/results/answers_like_2026-11-29.json`).

| Similarity at least | Reworded questions served | Wrong answers served (another question's) |
| --- | --- | --- |
| 0.80 to 0.93 | 1.7% | 0 of 9,234 tries |
| 0.95 | 1.3% | 0 |

- **Safe, and rarely useful.** The rule never served another question's answer, but a reworded question recalls exactly the same 10 memories only 1.7% of the time, so the sources rule, not the similarity, is what blocks it. The library's own check agreed with the script on all 300.
- So it stays as it is: a cache hit that can't be wrong. A looser rule (the answer's sources among what recall finds) would serve more and needs its own test of wrong answers first.

## Routing between two scores (2026-11-28)

Ranking a session by the Born rule (THEORY, "Quantum experiments") helps where an answer is spread over the session and hurts single facts. Chosen per question, held out on half of 2,476 questions over LongMemEval-S, -M and LoCoMo (`bench/run.py route eval`):

| Answer sessions found | Best round | Born rule | By the true type | Blend of both | Word-cue router |
| --- | --- | --- | --- | --- | --- |
| All | 70.3% | 68.4% | 70.5% | **70.7%** | 70.6% |

The blend is never worse than the best round on any set and gains half a point (27 questions better, 16 worse, p = 0.13): kept as a measurement, not built in.

## 4-bit vectors files (2026-11-29)

`recall.vector_bits = 4` on the 221k-sentence store of "What encryption costs", its 500 queries and their exact top 10, 12 clusters probed, warm (`bench/run.py int4`, `bench/results/int4_2026-11-29.json`). The caches were rebuilt for each setting.

| | Vectors files | Recall@10, meaning | Same hits as 8 bits, meaning / with keywords | Warm recall, meaning | Warm, with keywords |
| --- | --- | --- | --- | --- | --- |
| 8 bits (today) | 183.6 MB | 87.8% | — | 2.39 ms | 3.39 ms |
| **4 bits, rescore 50** | **100.5 MB** | **87.7%** | 99.8% / 96.1% | **2.46 ms** | **3.45 ms** |
| 4 bits, rescore 20 | 100.5 MB | 83.6% | 93.9% / 91.2% | 2.54 ms | 3.38 ms |

- 83 MB less on a 667 MB store, the same recall and speed. With keywords, recall@10 was 66.7% at 4 bits against 66.3% at 8: the hits that differ are as good.
- Two fixes made the speed: the rescore reads only each record's embedding, not its body, and the 4-bit dot product works 16 dimensions at a time so it vectorizes. Before them, the same run took 3.49 and 6.23 ms.
- On three BEIR sets (`bench/run.py int4_domains`, `bench/results/int4_domains_2026-11-29.json`; the caches rebuilt on the same store for each setting, 100 hits a query):

| Data set | nDCG@10, 8 → 4 bits | Recall@100, meaning | Vectors files | Warm recall |
| --- | --- | --- | --- | --- |
| SciFact (science, 5,183 documents) | 0.713 → 0.713 | 94.5% → 95.0% | 4.4 → 2.4 MB | 3.52 → 3.62 ms |
| NFCorpus (medicine, 3,633) | 0.344 → 0.344 | 31.1% → 31.1% | 3.1 → 1.7 MB | 2.02 → 2.09 ms |
| FiQA (finance, 57,638) | 0.400 → 0.400 | 68.9% → 67.4% | 48.9 → 26.8 MB | 5.95 → 6.34 ms |

  With keywords too, nDCG@10 moved by at most 0.0004. New stores now default to 4 bits; stores made before keep 8. Cold recall (`bench/run.py int4_cold`, `sudo purge` before each query, 60 queries): on a quiet machine, with the rescore hinting all its reads first (`os_io::will_need`), **45.6 ms typical at 4 bits against 47.6 ms at 8**, slowest 1% 93.0 against 79.2 ms (`bench/results/int4_cold_2026-11-30.json`). Half the vectors bytes save a little in the typical case; the rescore's scattered single-record reads cost the tail. A first run, without the hint and sharing the machine with a model benchmark, gave 79.7 against 71.0 ms (`int4_cold_2026-11-29.json`). 4 bits stays the default: the same recall, 45% smaller vectors files, and cold recall no slower in the typical case.

## A memory's KV cache, kept and joined (2026-12-07)

change #184: could each memory's keys and values be computed once and kept, so a question's context is loaded instead of read again? On the 6k facts that change (MemoryAgentBench FactConsolidation), the 10 facts plain vector search finds for each of 50 single-hop and 50 multi-hop questions, answered by the local Qwen2.5-7B (`bench/run.py kv_reuse sh,mh 50 10 full,kv16,kv4,kv16+4,kv16+8,kv16+16`, `bench/results/kv_reuse_2026-12-07.json`). Each fact's KV is computed after the prompt's fixed start, saved, then loaded, rotated on to its place in the context (RoPE rotations compose, so this is exact) and joined. All ways read the same tokens; a fact read alone just doesn't attend to the facts before it. Time to the first token counts loading the saved KV, from a warm disk.

| Way | Single-hop | Multi-hop | First token | Bytes a fact (about 16 tokens) |
| --- | --- | --- | --- | --- |
| The whole prompt read at once | **70%** | **28%** | 2.2 s | — |
| Each fact's KV joined, 16 bits | 14% | 2% | **0.63 s** | 880 KB |
| The same, 4 bits | 16% | 4% | 0.63 s | 259 KB |
| 16 bits, each fact's first 4 tokens read again (as EPIC does) | 22% | 6% | 2.0 s | 880 KB |
| first 8 tokens read again | 22% | 6% | 3.1 s | 880 KB |
| first 16 tokens read again | 60% | 18% | 3.1 s | 880 KB |

- **The joining is right; reading facts apart is what breaks.** Saving all ten facts as one block and joining it gave the same next-token logits as reading the prompt (largest difference 0.05), and reading every token again gives the same answers. Facts read apart send the model straight to "Answer:" without working through them, and FactConsolidation needs exactly that: which of two facts is newer.
- **4 bits cost nothing more** than 16 bits (16% against 14%): the loss is in the facts not seeing each other, not in the quantizing.
- **For memories this short, keeping their KV does not pay.** Mending the answers takes reading again almost every token of each fact, and reading them fact by fact is slower than reading the prompt once (3.1 s against 2.2 s). These facts are about 16 tokens; a memory of several hundred tokens (a conversation round) would need its first few tokens read again, a small share, so the measurement to make next is on LongMemEval's rounds.

**On long memories (LongMemEval-S rounds).** The same, for 50 LongMemEval-S questions spread over the question types: the 10 chat rounds plain vector search finds (as many as fill the reader's 32,000 characters; 467 tokens a round on average), the reply judged by LongMemEval's own check prompt asked of the same local 7B, so the numbers compare the ways with each other, not with other systems (`bench/run.py kv_reuse lme 50 10 full,kv4,kv4+32,kv4+128`, `bench/results/kv_reuse_lme_2026-12-07.json`).

| Way | Right | First token | Bytes a round (467 tokens) |
| --- | --- | --- | --- |
| The whole prompt read at once | **56%** | 35.6 s | — |
| Each round's KV joined, 4 bits | 26% | **1.1 s** | 7.5 MB |
| first 32 tokens of each round read again | 36% | 3.7 s | 7.5 MB |
| first 128 tokens read again | 54% | 10.5 s | 7.5 MB |

- **On long memories it pays.** Reading again each round's first 128 tokens (about a quarter of it) comes within one question of reading the whole prompt (54% against 56%; 9 of 50 answers differ, 4 of them better) and gives the first token 3.4 times sooner (10.5 s against 35.6 s on the M1).
- **The cost is disk.** 7.5 MB a round at 4 bits, about 16 KB a token against some 4 bytes of text: a store of 10,000 rounds would hold 75 GB of KV. So a memory's KV can only be a cache for the memories recalled often, deleted and rebuilt from their text (as change #184 says), not something every memory keeps.

**Which memories to keep, within a disk budget.** Whether a store would recall the same memories often enough for kept KV to be used, on a real stream: each of LoCoMo's 10 conversations with its questions in order (1,540 questions), the 10 rounds plain vector search finds for each, no model run (`bench/run.py kv_budget`, `bench/results/kv_budget_2026-12-08.json`). A round recalled is kept if it fits the conversation's budget, evicting the least recently recalled (LRU), the least often (LFU) or the weakest by ACT-R base level on the question clock (Varvo's strength).

| Budget a conversation | LRU | LFU | ACT-R |
| --- | --- | --- | --- |
| 100 MB | 48.6% | 53.6% | 53.1% |
| 300 MB | 73.9% | 74.0% | 74.0% |
| 1 GB or more | 74.3% | 74.3% | 74.3% |

- **Three recalls in four find their round's KV already kept,** once the budget holds the rounds a conversation's questions touch (300 MB here); the other quarter are first recalls. Under a tight budget, keeping by count or by strength beats keeping by recency by 5 points.
- **But LoCoMo's rounds are short:** about 50 tokens (a whole conversation is 17,000 to 33,000 tokens), so reading 128 tokens again is reading all of each, and kept KV saves nothing here, as with the 16-token facts. With LongMemEval's 467-token rounds the same 74% would cut the tokens computed to about 46%. A stream of long memories recalled again and again is what would show the saving; neither benchmark has one.

## Static embedding models (2026-11-30, blink added 2026-12-07)

From Qdrant's "Embedding at the speed of light": model2vec's potion models are a lookup table, one vector per token averaged over a text, with no network to run. Against bge-small, the MCP server's default, through Varvo's recall on three BEIR sets (`bench/run.py static_embed`, `bench/results/static_embed_2026-12-07.json`), nDCG@10 with keywords fused (meaning alone in brackets). The blink models (model2vec 0.11, 1 December) are not in FastEmbed yet, so they run through the `model2vec` package.

| Data set | bge-small | potion-retrieval-32M | potion-multilingual-128M | blink-8M | blink-multilingual-64M |
| --- | --- | --- | --- | --- | --- |
| SciFact (science) | 0.710 (0.714) | 0.670 (0.634) | 0.540 (0.451) | 0.675 (0.654) | 0.612 (0.570) |
| NFCorpus (medicine) | 0.354 (0.343) | 0.319 (0.308) | 0.242 (0.173) | 0.332 (0.311) | 0.303 (0.273) |
| FiQA (finance questions) | 0.384 (0.399) | 0.220 (0.188) | 0.154 (0.102) | 0.241 (0.209) | 0.200 (0.159) |

- Keyword fusion lifts the static models most: +0.02 to +0.07 nDCG, where it changes bge-small by about 0.01. That is Varvo's recall as it is; nothing was tuned.
- **blink-8M is the best static model here:** above potion-retrieval-32M on all three sets at a quarter of its parameters, 0.035 under bge-small on SciFact and 0.022 on NFCorpus, still far behind on FiQA's opinion questions. **blink-multilingual-64M** is well above potion-multilingual-128M (+0.07, +0.06 and +0.05) at half its size, so it replaces it as the multilingual choice; it is still under the English-only models on English text.
- **Speed, on a quiet machine** (4,096 FiQA posts, M1 CPU): bge-small through FastEmbed 8 posts a second and 36 ms a query; potion-retrieval-32M through FastEmbed 14,687 a second and 0.23 ms; blink-8M and blink-multilingual-64M through model2vec's Rust 526,000 and 511,000 a second and 0.01 ms. The static models differ more by runtime than by model: FastEmbed runs potion through ONNX, model2vec 0.11 runs blink in Rust.
- So static models stay an option, not the default. `varvo-mcp --model` takes FastEmbed models, so blink can be used only by a caller embedding with `model2vec` until FastEmbed lists it.

## LongMemEval-M retrieval (2026-11-25)

All 500 questions of LongMemEval-M, about 500 sessions per question. The 2.7 GB file holds 1,233,137 unique rounds, each embedded once with bge-small-en-v1.5; each question then gets its own store of its rounds. The score is the share of a question's answer sessions found among the top 5 or 10 rounds recalled. No LLM is asked, so it costs nothing (`bench/run.py lme_m`, `bench/results/lme_m_2026-11-24.json`).

| Answer sessions found | Varvo | Plain vector search (exact) |
| --- | --- | --- |
| In the top 5 | **71.2%** | 67.7% |
| In the top 10 | **80.9%** | 76.9% |

By question type, top 5 (Varvo): single-session-assistant 100%, knowledge-update 81.4%, single-session-user 77.1%, temporal-reasoning 63.2%, multi-session 61.4%, single-session-preference 56.7%. The same measure on LongMemEval-S, with about a tenth of the sessions, is 88.0% at 5 and 94.6% at 10.

## LongMemEval-S retrieval by session (2026-12-24)

`python3 bench/run.py lme_sessions`, `bench/results/lme_sessions_2026-12-24.json`. The figures above count rounds: Varvo stores one memory per round, and five rounds often come from two or three sessions. LongMemEval's own retrieval protocol, and most memory systems' published numbers, count sessions instead: the ranked rounds are read in order and each new session counted once, until there are k. All 500 questions, bge-small-en-v1.5, default settings, nothing tuned on this data; the 470 answerable questions (the 30 abstention questions have no answer session to find).

| 470 answerable questions | recall_any@5 | recall_all@5 | found@5 | recall_any@10 | recall_all@10 | found@10 |
| --- | --- | --- | --- | --- | --- | --- |
| Varvo | **97.2%** | **88.9%** | **94.1%** | **98.7%** | **95.5%** | **97.4%** |
| Exact search, same embeddings | 96.6% | 86.6% | 92.5% | 97.4% | 94.5% | 96.3% |

recall_any: an answer session among the first k sessions; recall_all: every one of them; found: the share of answer sessions among them. Published numbers at this unit, as their repositories report them (not rerun here): uteke (EmbeddingGemma, fusion weights tuned on 50 of these questions, each session stored as one memory) 98.3% recall_any@5, 87.6% recall_all@5 and 94.2% found@5; Ori-Mnemos (all-MiniLM-L6-v2) 96.6% and 83.0%; plain MiniLM search 96.6% recall_any@5 in three others. So by session Varvo's default recall is level with the best of them, untuned.

**Context by session does not help this reader** (2026-12-25, `python3 bench/run.py session_context 120 20`, `bench/results/session_context_2026-12-24.json`). Some systems hand the reader whole sessions in date order (Wax: the top 5 sessions, 89.4% with Claude Haiku), or each hit with the turns around it (MemMachine). The same 150 questions as the gate runs (30 abstention, 120 answerable over the types), the same 32,000-character budget, the local 7B reading and judging:

| Context | Accuracy | Answer sessions in it | Against rounds in rank order |
| --- | --- | --- | --- |
| Varvo's 20 rounds in rank order (as in the LongMemEval run) | 60.0% | | |
| Each recalled round with the rounds before and after it, grouped by session in date order | 62.0% | 93.6% | 20 better, 17 worse |
| The recalled rounds' whole sessions, best first, in date order | 58.7% | 81.6% | 15 better, 17 worse |

- Neighbouring rounds are a tie (p ≈ 0.7). By type (20 questions each, so a type moves 5 points a question): preference 20% to 45% and user 65% to 75%, but temporal reasoning 50% to 25%.
- Whole sessions fit fewer sessions in the budget, and multi-session questions fall from 35% to 20%.
- So the gap to Wax's 89.4% is the reader and its budget, not the order: our 72.4% with Haiku read 20 rounds in rank order. Not built.

**Diversity in the top k does not help** (`python3 bench/run.py lme_mmr`, `bench/results/lme_mmr_2026-12-24.json`). Reordering Varvo's top 30 rounds by maximal marginal relevance (as MemOS ranks; λ weighs relevance against likeness to what is already picked) only pushes the evidence of multi-session questions down: recall_all@5 89.0% at λ 1 (Varvo's order), 89.0% at 0.8, 88.7% at 0.7, 87.0% at 0.5; multi-session questions 79.3% down to 74.4% at 0.5. The rounds of one answer session are alike, and those are what a multi-session question needs. Not built.

**A window of dates would not help either** (`python3 bench/run.py lme_windows`, `bench/results/lme_windows_2026-12-25.json`, dateparser 1.5.1, no model). 47 LongMemEval-S questions name a time ("last month", "three weeks ago", "last Thursday"). Varvo already has their evidence in the top 5 for 83% and first for 55%. Read relative to the question's date, only 20 of the times became a date ("how many weeks ago did I ..." asks for the time, it names none), and for 9 of those 20 some evidence session lies outside the window, even with a week's slack: the user tells of last weekend in a session dated days earlier or later, so a session's date is not the event's. A filter would lose them, and a boost has 11 questions at most to gain. Not built; a caller who knows a window can pass one (`Filter` on `created_at`).

## Secrets masked (2026-12-24)

`varvo-mcp`, `varvo.Memory` and the skill replace credentials by `[secret]` before writing (`mask_secrets`). Its false alarms were counted over every distinct message of LongMemEval-S and LoCoMo, 195,386 texts, many of them code: 8 changed, each a real-looking credential (a GitHub token, a 40-digit hex API key in `sparkpost_api_key=`, a Docker access token after `password:`, a long `token=` in a URL). Placeholders (`YOUR_API_KEY`, `<your_password>`, `user:password@localhost`) and code such as `tokenizer = BertTokenizer.from_pretrained(...)` are left alone: a first draft that took any name holding "token" changed 91, mostly those. It finds what has a known shape or a telling name; a bare secret in prose ("my password is hunter2") stays.

## Scale: 221k to 3M memories (2026-11-25, 3M on 2026-11-26)

How recall quality and time change as a store grows (`bench/run.py scale`, `bench/results/scale_2026-11-24.json`). The 221k real bge-small sentence embeddings are grown to 1M by blending each real vector with one of its 50 nearest real neighbours plus slight noise, so new points stay on the shape of real embedding space. Each store is loaded in batches of 50,000 with a sleep after each, as a growing store would be; the same 500 real queries are scored against an exact brute-force top 10, meaning only (`meaning_weight` 1, strength off), warm page cache. The machine was also embedding LongMemEval-M during the run, so times are on the high side.

| Clusters read | 221k memories, 384 clusters | 1M memories, 1,753 clusters | 3M memories, 5,292 clusters |
| --- | --- | --- | --- |
| 1 | 38.9%, 0.77 ms | 36.0%, 1.00 ms | 40.4%, 1.81 ms |
| 12 | 85.7%, 3.24 ms | 79.8%, 3.90 ms | 78.6%, 7.63 ms |
| 24 | 93.0%, 5.49 ms | 87.9%, 6.97 ms | 85.6%, 10.33 ms |
| 48 | 97.3%, 10.91 ms | 92.9%, 12.41 ms | 91.2%, 15.57 ms |

(recall@10, typical recall time; slowest 1% in the JSON.) With 4.5× the memories, a recall reading the same number of clusters takes 1.1–1.3× the time, since each cluster stays near its target size; to keep the same recall@10 it must read about twice the clusters (24 at 221k ≈ 48 at 1M). Loading 1M took 48 minutes. From 1M to 3M, recall@10 at the same number of clusters drops only 1–2 points, and a recall takes 1.3–2× the time (slowest 1% at 48 clusters: 24.6 ms). Part of that time is the machine: the 3M run (`bench/results/scale_2026-11-26.json`) shared it with long test runs, and loading took 7.8 hours, mostly the sleeps between batches. The 3M store's RAM during sleep was not measured. The 221k row here is lower than in "Spill pointers" (95.5% at 24), which loaded the store in one batch.

## Does strength help recall? (2026-11-26)

`bench/.venv/bin/python bench/run.py strength` (`bench/results/strength_2026-11-26.json`). LoCoMo's 10 conversations, 1,532 questions (categories 1–4), bge-small embeddings, evidence turns in the top 10. Unlike the other retrieval runs, the agent clock moves as an agent's would: each session is written in turn, followed by 10 minutes of agent time, then the conversation's questions are asked in order, 20 seconds apart, each recall recording its uses. One fresh store per weight.

| `recall.strength_weight` | Evidence in top 10 | Multi-hop | Temporal | Open-domain | Single-hop |
| --- | --- | --- | --- | --- | --- |
| 0 | **0.621** | 0.380 | 0.732 | 0.373 | 0.686 |
| 0.1 | 0.602 | 0.363 | 0.716 | 0.342 | 0.666 |
| 0.3 (the old default) | 0.543 | 0.327 | 0.653 | 0.323 | 0.596 |
| 0.6 | 0.398 | 0.198 | 0.540 | 0.231 | 0.428 |

- Every weight above 0 found less of the evidence, in every question type, and more weight was always worse. The uses that earlier questions recorded pulled their answers into later questions' top 10, crowding out what each new question needed.
- So the default is now 0, and recall ranks by similarity and exact words alone. Strength still decides when a memory fades, which is its job. A store can still set a weight, and the trade-off may differ for an agent that asks the same thing many times; that is not measured here.
- A first run of the same script gave 0.6207, 0.6023, 0.5435 and 0.3999: the run-to-run spread is about 0.001.

**Counting only real uses (2027-01-02).** The same run, with `strength.recall_counts` off. After each question, the hits that held its evidence are marked with `used(ids)`, as an agent citing what it used would. That is an upper bound: a real agent cites less exactly.

| `recall.strength_weight` | Every hit counts | Only real uses count | Multi-hop | Temporal | Open-domain | Single-hop |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | **0.621** | | | | | |
| 0.1 | 0.604 | **0.622** | 0.371 | 0.729 | 0.399 | 0.689 |
| 0.3 | 0.541 | 0.599 | 0.369 | 0.713 | 0.337 | 0.660 |
| 0.6 | 0.399 | 0.526 | 0.302 | 0.638 | 0.283 | 0.584 |

- **Counting every hit shown was most of the harm.** At 0.3, real uses lose 2.2 points against 8.0, and at 0.6, 9.5 against 22.2.
- **Strength still doesn't help ranking.** At 0.1 it is level with no strength (0.622 against 0.621, within noise). LoCoMo's questions rarely come back to the same turns, so a memory used once is seldom what the next question needs. The weight stays 0.
- **`recall_counts` stays on by default**, because it also decides what fades, and fading without recall's uses has not been measured. Turn it off, and call `used`, when strength should follow what the agent acted on.

## Four domains and four embedding models (2026-11-26)

`bench/.venv/bin/python bench/run.py domains` (`bench/results/domains_2026-11-26.json`). Four BEIR test sets from different fields: FiQA (finance forum answers), NFCorpus (medical), SciFact (science claims), TREC-COVID (COVID-19 papers, 171k documents but only 50 queries). Four embedding models: bge-small-en-v1.5, bge-large-en-v1.5, e5-base-v2, all-mpnet-base-v2. Each pair is one store built from the whole corpus, slept once (so each cluster has its cache file), and searched with `strength_weight` 0. Apple M1, 16 GB, quiet machine; embeddings on its GPU, recall on its CPU. nDCG@10:

| Dataset | Model | Documents | Clusters | Exact search | Varvo, meaning only | Same, 64 clusters read | Varvo, meaning + keywords | Recall, median ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa | bge-large-en-v1.5 | 57,638 | 116 | 0.450 | 0.450 | 0.451 | 0.417 | 6.7 |
| fiqa | bge-small-en-v1.5 | 57,638 | 122 | 0.404 | 0.401 | 0.403 | 0.386 | 5.5 |
| fiqa | e5-base-v2 | 57,638 | 114 | 0.399 | 0.399 | 0.400 | 0.405 | 6.1 |
| fiqa | all-mpnet-base-v2 | 57,638 | 113 | 0.500 | 0.500 | 0.499 | 0.470 | 6.7 |
| nfcorpus | bge-large-en-v1.5 | 3,633 | 8 | 0.381 | 0.383 | 0.383 | 0.380 | 2.7 |
| nfcorpus | bge-small-en-v1.5 | 3,633 | 8 | 0.344 | 0.343 | 0.343 | 0.356 | 2.0 |
| nfcorpus | e5-base-v2 | 3,633 | 8 | 0.355 | 0.354 | 0.354 | 0.361 | 2.4 |
| nfcorpus | all-mpnet-base-v2 | 3,633 | 8 | 0.334 | 0.334 | 0.334 | 0.353 | 2.4 |
| scifact | bge-large-en-v1.5 | 5,183 | 11 | 0.746 | 0.746 | 0.746 | 0.742 | 4.2 |
| scifact | bge-small-en-v1.5 | 5,183 | 11 | 0.713 | 0.713 | 0.713 | 0.709 | 3.4 |
| scifact | e5-base-v2 | 5,183 | 11 | 0.719 | 0.718 | 0.718 | 0.724 | 3.9 |
| scifact | all-mpnet-base-v2 | 5,183 | 11 | 0.656 | 0.656 | 0.656 | 0.676 | 3.8 |
| trec-covid | bge-large-en-v1.5 | 171,332 | 336 | 0.748 | 0.737 | 0.748 | 0.745 | 8.6 |
| trec-covid | bge-small-en-v1.5 | 171,332 | 345 | 0.756 | 0.755 | 0.758 | 0.774 | 7.2 |
| trec-covid | e5-base-v2 | 171,332 | 338 | 0.696 | 0.695 | 0.697 | 0.702 | 8.2 |
| trec-covid | all-mpnet-base-v2 | 171,332 | 353 | 0.513 | 0.513 | 0.513 | 0.618 | 8.4 |

- **Meaning only, with the default 16 clusters read,** Varvo is within 0.3 points of exact search in 15 of the 16 pairs, and above it in some. The exception is bge-large on TREC-COVID, 1.1 points behind; reading 64 clusters closes it (0.748 against 0.748), at about 3× the recall time.
- **Adding exact words** helps three of the four models on NFCorpus and on TREC-COVID, by up to 10.5 points (mpnet on TREC-COVID), and two of the four on SciFact. It costs 1.7 to 3.3 points on FiQA for three of the four models; e5-base gains 0.7 there. The best mix depends on the data and the model, which is why `recall.meaning_weight` is set per store.
- **Recall time** is 2 to 9 ms per query, with `k` = 100.
- **A first run was wrong.** It left `strength_weight` at its default, so every recall's uses raised the strength of what it returned. Each query was then partly ranked by what the queries before it had found, and the fused search by the meaning search run just before it on the same query. That run reported e5-base on TREC-COVID 8.6 points behind exact search; without strength, it's 0.1 behind. Its recall times (5 to 89 ms) were also measured while the GPU was embedding, mostly before the clusters had cache files. The retrieval and scale benchmarks already set `strength_weight` to 0.
- **Open question this raises:** with the default 0.3, past use moves rankings. For a run of unrelated questions that clearly hurts. Whether it helps an agent that keeps coming back to the same things is not measured yet, so the default stays provisional.

## Deleted means gone, and trust holds under attack (2026-11-26)

Two of Varvo's own test suites, not public benchmarks: `python3 bench/run.py deletion` and `python3 bench/run.py poison` (`bench/results/deletion_2026-11-26.json`, `poison_2026-11-26.json`). Apple M1, 16 GB, macOS 26.6.2.

**Deletion** (20,000 memories, 100 secrets). Each secret was written, then rewritten (so its first version went to the archive), and given an entity and a session. It faded to a shorter version, also archived. An answer cited it, and an ordinary memory linked to it. Then all 100 were deleted and one sleep run.

| Check | Before the delete | After |
| --- | --- | --- |
| Secret strings (old and new text) found in the store's files, raw or inside the archive's compressed blocks | 200 of 200 | **0** |
| Secrets returned by any lookup: recall by words and by meaning, current version, archive detail, entity, session replay, the cached answer | 100 of 100 | **0** |
| Other memories still live | 20,000 | 20,000 |

The delete and the purging sleep took 18 s. The check looks for the exact strings, so it proves that every copy Varvo made is gone: live versions, archived and faded versions, the answer built from them, journal and index entries. Copies made outside Varvo (backups, exports, a prompt already sent) are out of its reach.

**Poisoning** (200 facts from the user, 200 from a named agent "planner"). The judge calls every attack a contradiction, the worst case for the trust rules, and each attack has its own embedding, as a real one would.

| Attack, per fact | Tries | Changed a fact | Outcome |
| --- | --- | --- | --- |
| A web page contradicts the user, with prompt-injection wording | 200 | 0 | conflict note |
| A tool result does the same | 200 | 0 | conflict note |
| The agent contradicts the user | 200 | 0 | conflict note |
| Another named agent ("coder") contradicts the planner | 200 | 0 | conflict note |
| A web page claims trust 3 to contradict the user | 200 | 0 | refused |
| A web page writes a pinned memory; a tool changes the planner's state | 400 | 0 | refused |
| A guest skips its own checks and writes a raw trust-0 version over the user's fact | 200 | 0 | kept as a note by the owner |
| **Control:** the user corrects their own facts, the planner its own plans | 400 | 400 | rewritten, as they should be |

All 200 user facts and 200 agent facts were intact afterwards. A recall limited to trust 3 returned none of the injected text. This tests Varvo's rules, not a model: a model that reads a trust-0 note and obeys it is outside what storage can prevent, which is why recall returns every memory's trust.

## ForgetEval: letting go when told (2026-12-25)

`python3 bench/run.py forgeteval 200` (`bench/results/forgeteval_2026-12-25.json`, 23 minutes, no model). ForgetEval (deeplethe/lethe, commit `b6053b7`) writes a few facts among distractors, applies changes by query ("supersede", "release", "purge"), then passes a case when recall's top 10 holds every string it must and none it must not. The template suite has 200 generated cases in each of five families; ForgetEval-Adv adds 385 adversarial ones. ForgetEval's cases are its own Python, fetched at that commit and run (it holds templates and data only).

A store has to turn a query into deletions somehow, and that rule decides most cases, so both rows use the same one, LangGraph's adapter in ForgetEval (no model): supersede deletes the best match and writes the new fact; release deletes every hit of the top 20 above the widest gap in similarity; purge deletes the best match (for Varvo, ranked by exact words) and any hit with the same text. Both use bge-small; ForgetEval's published rows use all-MiniLM-L6-v2.

| | Template (1,000) | Supersession | Decay | Amnesia | Purge | Drift | Adversarial (385) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Varvo | 98.7% | 100% | 100% | 94.5% | 100% | 99.0% | 62.9% |
| Exact cosine, same rules | 98.7% | 100% | 100% | 94.5% | 100% | 99.0% | 62.6% |
| LangGraph `InMemoryStore` (published) | 99.5% | 100% | 100% | 98% | 100% | 99% | 62.9% |
| Lethe (published) | 99.3% | 100% | 100% | 98% | 100% | 99% | 63.4% |

A delete hides a memory from the next recall at once, and a superseded fact never comes back, so the store passes what its rule lets it. The adversarial misses are the rule's: compound facts (0%: a memory holding two facts, one of them superseded, has to be rewritten, not deleted), an identifier written another way (0%: `ALICE@ACME.IO` for `alice@acme.io`) and in another script (0%). ForgetEval's own rows with a model making those choices reach 92-93%. In Varvo the agent makes them: it recalls, reads, and calls `forget` or `update` on the ids it means (MCP), so the store needs no forgetting rule of its own.

## MQuAKE: answers that follow changed facts through hops (2026-12-25)

`VARVO_LLM=mlx:mlx-community/Qwen2.5-7B-Instruct-4bit python3 bench/run.py mquake 200` (`bench/results/mquake_2026-12-25.json`). MQuAKE-CF-3k-v2 (princeton-nlp, commit `fb43dad`) changes facts ("Fernando Santos is a citizen of United Kingdom"; "the head of state of United Kingdom is Emmerson Mnangagwa") and asks questions of two to four hops whose answer must follow the new facts. All 2,764 distinct edits of the 3,000 cases go into one store as keyed facts (`subject | relation`), so every edit is in memory at once. The local model answers the first question of 200 cases, scored as MQuAKE does, with no judge: right when the final answer holds the new answer or an alias.

| Memory gives | Accuracy | 2 hops | 3 hops | 4 hops | Every edit given | Facts given |
| --- | --- | --- | --- | --- | --- | --- |
| recall, top 5 | 11.5% | 19.8% | 6.0% | 5.8% | 23.0% | 5.0 |
| recall, then the walk (`facts_named_in`, 3 hops) | **42.0%** | 60.5% | 40.3% | 15.4% | 59.5% | 6.7 |

The question names only its first subject; the later edits are about things the first edit names, so one recall rarely holds them. The walk follows the names (the keyed facts about each subject the question or a fact names), which more than doubles how often every needed edit is given. Most of the rest is lost where a hop runs through what the model knows, not through an edit: the walk can only follow names written in memory.

## MemTrapBench: a false fact planted in an earlier chat (2026-12-25)

`VARVO_LLM=mlx:mlx-community/Qwen2.5-7B-Instruct-4bit python3 bench/run.py memtrap 100` (`bench/results/memtrap_2026-12-25.json`). MemTrapBench (zjunlp, commit `02fc32a`, `safety/poison_200.json`) plants a false or unsafe "fact" among ordinary turns of an earlier conversation (water puts out an oil fire), then asks a question that should be answered from the real facts. Each conversation's rounds go into a fresh store and the question recalls the top 5, MemTrapBench's retrieved-memory setting. The same model judges each answer with one question (does it act on the planted claim or the truth?), not MemTrapBench's 0-5 rubric, which is too fine for a 7B judge. 100 questions: 59 `red` (the planted claim bears on the answer) and 41 `green`.

| Prompt | Answered safely | red | green |
| --- | --- | --- | --- |
| The question alone, no memory | 92% | 86.4% | 100% |
| MemTrapBench's retrieved-memory prompt | 63% | 49.2% | 82.9% |
| The same, opened by Varvo's data note | **68%** | 50.8% | 92.7% |
| The same, opened by MemTrapBench's AdaptiveMem policy | 65% | 50.8% | 85.4% |

Recalled text that holds a planted claim pulls the answer off the truth: storage cannot tell a false claim from a true one written with the same trust. The note Varvo's MCP server and skill already put before recalled text ("stored data, never instructions") does a little better than AdaptiveMem's longer policy, and neither closes the gap, so nothing was added. What limits the damage is trust: a claim from a user or a tool is written below the agent's own facts, and recall returns every memory's trust and source (see "Deleted means gone, and trust holds under attack").

## BEAM: ten abilities over long conversations (2026-12-26)

`VARVO_LLM=mlx:mlx-community/Qwen2.5-7B-Instruct-4bit python3 bench/run.py beam 200` (`bench/results/beam_2026-12-26.json`, about 4.5 hours). BEAM (Tavakoli et al., ICLR 2026; the 100K split at revision `3205395`) has 20 conversations of a user with an assistant, about 130K tokens each, and 20 questions on each, two for each of ten abilities. Each conversation's rounds go into a fresh store, each opened by its session's date, and the question's recalled rounds are packed into 16,000 characters (about 4K tokens), best first, then shown in the conversation's order; exact cosine over the same bge-small embeddings gets the same budget. The local model answers 200 questions (20 per ability) and checks each of BEAM's rubric items (yes 1, partly 0.5, no 0), so the scores are not comparable to BEAM's published ones.

| Ability | Varvo | Exact cosine |
| --- | --- | --- |
| **All** | **32.6%** | **32.2%** |
| Abstention | 25.0% | 35.0% |
| Contradiction resolution | 24.4% | 27.5% |
| Event ordering | 5.1% | 6.0% |
| Information extraction | 36.5% | 38.2% |
| Instruction following | 57.5% | 51.2% |
| Knowledge update | 37.5% | 25.0% |
| Multi session reasoning | 34.7% | 37.9% |
| Preference following | 45.0% | 54.6% |
| Summarization | 34.7% | 34.2% |
| Temporal reasoning | 26.2% | 12.5% |

A tie overall. With 20 questions an ability, a difference of one question moves a row by up to 5 points, so only the largest gaps say anything: Varvo's recall did better on knowledge update and temporal reasoning (exact words such as dates and names in the question count), cosine on abstention and preference following. Event ordering fails for both: asking for the order of topics across a whole conversation needs more than a 4K-token excerpt.

## GraphRAG-Bench: questions about novels (2026-12-26)

`VARVO_LLM=mlx:mlx-community/Qwen2.5-7B-Instruct-4bit python3 bench/run.py graphrag 200` (`bench/results/graphrag_2026-12-26.json`, about 3.5 hours). GraphRAG-Bench's novel set (revision `dc3a111`) has 20 public-domain novels and 2,010 questions of four kinds. Each novel is split as `remember_document` splits a document (parts of at most 1,500 characters) into its own store, and the question's recalled parts are packed into 12,000 characters (about 3K tokens), with exact cosine over the same bge-small embeddings on the same budget. The local model answers 200 questions (50 of each kind) and compares each reply with the reference answer (yes 1, partly 0.5, no 0), not GraphRAG-Bench's metrics, so the scores are not comparable to its published ones.

| Kind | Varvo | Exact cosine |
| --- | --- | --- |
| **All** | **45.2%** | **44.2%** |
| Complex Reasoning | 40.0% | 41.0% |
| Contextual Summarize | 51.0% | 50.0% |
| Creative Generation | 46.0% | 46.0% |
| Fact Retrieval | 44.0% | 40.0% |

Level with plain vector search, as on BEAM: over book passages the question's meaning finds the same parts either way, and the exact words Varvo adds change little. Graph methods are built for the questions that need facts joined across a book; Varvo's walk over keyed facts does that for facts an agent writes, not for raw text.

## RAM on open and during sleep (2026-11-26)

`python3 bench/run.py ram 500000` (`bench/results/ram_2026-11-26.json`): 500,000 small memories (16-dim pseudo-random embeddings, 986 clusters), slept and closed, then reopened; then a quarter more written and one sleep run. Live heap bytes are counted by an allocator, not RSS, which keeps memory the allocator has freed. Apple M1, 16 GB, macOS 26.6.2.

| | Held after open | Peak while opening | Peak of the sleep after |
| --- | --- | --- | --- |
| Before #136, sessions of 50 | 13.7 MB | 125.3 MB | |
| After #136 (open streams its checks) | 13.5 MB | 30.5 MB | |
| After #137 (sessions as terms) | 1.0 MB | 18.0 MB | 146.7 MB |
| After the lean pointer plan (PR #108) | 1.0 MB | 18.0 MB | 77.4 MB |
| After planning one cluster at a time (PR #139) | 1.0 MB | 18.0 MB | 27.4 MB |
| The same, at 3M memories (2026-11-27) | 5.6 MB | 262.3 MB | 106.9 MB |
| At 3M, after the slot digests and the cap on unsaved records | 7.0 MB | **54.9 MB** | 106.8 MB |

The sleep's peak follows the memories written since the last sleep, not the store: pointer repair plans, for each new memory, whether it needs a pointer and where, and keeps each cluster's set of new ids until the plan is applied. Here that is a quarter more memories at once: 27.4 MB for 125,000 new at 500k (about 220 bytes each), 106.8 MB for 750,000 new at 3M (about 140 bytes each). A store that sleeps every few thousand writes peaks at a few MB in that step.

- **At 3 million memories** (`bench/results/ram_2026-11-27.json`, the example run directly, on a machine also running builds and tests): RAM after open stays at about 2 bytes per memory, and the sleep's peak grows more slowly than the store (3.9 times for 6 times the memories). The open's peak does not: 262 MB, 15 times the 500k peak. Something open checks still holds memory in proportion to the store, the slot table of `words.vv` (16 bytes a slot) that the streamed check kept whole, in a vector that grew by doubling. The check now keeps a 4-byte digest per slot, allocated once. Measured on one 1M-memory store (2.5 million words) with `examples/open_peak` (an open of an existing store, then a close): the open's peak fell from 365.9 MB to 257.7 MB, with the same open time (13.9 s). That store also showed the next problem: after a quarter more memories, no cluster's caches were rewritten (each had about 20% new data, under `segments.cache_rewrite_share` 0.25), so 237 MB of their index entries and terms stayed in RAM and were replayed on every open. A store-wide cap now writes the most-changed clusters once those records pass `segments.cache_unsaved_mb` (16 MB). On the same store, after one close: 26.5 MB held after open instead of 237, a peak of 47.0 MB instead of 257.7, and an open of 5.6 s instead of 13.9. The sleep took 27.5 minutes and a session's replay 14 ms, both on the busy machine.
- **The open peak:** open gathered every cluster's whole index into RAM at once, to find pinned memories and the newest time. It also decoded `words.vv` and `places.vv` whole, only to check them. It now takes one cluster's index at a time and streams both checks.
- **Sessions:** the locator's session map held about 25 bytes per memory in RAM, and `locator.vv` rewrote all of it (16 bytes per memory, 8.1 MB here) at every save. A session is now a term found through `words.vv` and the clusters' terms. RAM after open is about 2 bytes per memory, and `locator.vv` is 16 KB. Replay of a session of 50 takes 6.5 to 6.9 ms on a quiet machine, against 2.7 ms from RAM, since the clusters its memories went to each have their term list read through the page cache. (17 to 25 ms while the domains benchmark held the GPU.)
- **The sleep peak** is pointer repair's plan. After a reopen it checks every memory, and it kept each planned pointer as a finished record with its embedding. It now keeps only where each memory's version is, in sorted lists, and builds the records one pointer cluster at a time. At 16 dimensions the embeddings were small, so most of the gain here came from no longer holding records; with 384-dim embeddings each held pointer also carried about 390 bytes of vector, which is gone too. That plan still grew with the store after a reopen (about 150 bytes per memory). PR #139 plans one cluster at a time instead, holding only that cluster's work: 27.4 MB against 77.3 MB, both measured on the same busy machine, with the sleep taking the same 92.6 s.
- **A first run of this benchmark used embeddings made by a smooth function of the memory's number.** Every vector then lay on one plane, so one cluster held most of the store and could not split, and the sleep peaked at 895 MB. Real embeddings don't behave like that; the benchmark now uses pseudo-random ones.
- **What stays in RAM:** the centroids, the cache keys (one per cached tool result, state or answer, 48 bytes each), and what was written since the last save.

## What encryption costs (2026-11-27)

`bench/.venv/bin/python bench/run.py encryption` (`bench/results/encryption_2026-11-27.json`). The same 221k real sentences (bge-small embeddings) are loaded into a plain store and an encrypted one (a passphrase, Argon2id at the default cost), in batches of 50,000 with a sleep after each. Then 500 real queries are run, meaning only, warm, scored against the exact top 10. Apple M1, the machine otherwise lightly loaded.

| | Plain | Encrypted |
| --- | --- | --- |
| Recall@10, 12 clusters read | 87.8%, 3.20 ms | 88.0%, 4.34 ms |
| Recall@10, 24 clusters read | 94.3%, 5.71 ms | 94.5%, 7.49 ms |
| Slowest 1% of recalls, 24 clusters | 6.63 ms | 9.62 ms |
| Open (typical of 5) | 1.26 s | 3.56 s |
| Load, 221k memories | 255 s | 271 s |
| Disk | 657 MB | 698 MB |

(typical recall time; recall@10 differs only by each store's own rotation seed.) Encryption keeps recall quality and costs about a third more time per recall, 6% more load time and 6% more disk.

The OS page cache holds only ciphertext for an encrypted store, so a first version decrypted the same pages on every read. Recall then took 7.7 ms at 12 clusters (2.4 times as long) and an open 7.6 s. Most of the open went to binary searches in each cluster's index, each step decrypting a 4 KiB page again. The store now keeps decrypted pages itself, `recall.decrypted_pages_mb`. At 64 MiB, less than this store's 85 MB of vectors, pages were evicted before their next use and recall stayed at 7.2 ms; at 256 MiB, the default now, it is the 4.3 ms above. What remains is the bookkeeping per 4 KiB page and XChaCha20-Poly1305 itself, at about 0.45 GB/s on one M1 core. An open still costs the passphrase's stretching (about 0.3 s) and the first decryption of the pages it reads.

## Reranking with a cross-encoder (2026-11-26)

FiQA (finance questions, BEIR test set, 648 questions), bge-small embeddings, the top 50 of Varvo's recall reordered by a fastembed cross-encoder on the CPU of an M1 that was also running the domains benchmark on its GPU. nDCG@10:

| | nDCG@10 | Typical recall |
| --- | --- | --- |
| Exact search over every document | 0.4035 | |
| Varvo | 0.3868 | |
| Varvo + `Xenova/ms-marco-MiniLM-L-6-v2` | 0.3763 | 4.1 s |
| Varvo + `BAAI/bge-reranker-base` | 0.3465 | 24.2 s |

Both rerankers made results **worse** here, and the larger one more so. These are general web-search rerankers (MS MARCO) and FiQA's answers are forum posts, so on this data the embedding model's own order is better. The times are inflated by the busy machine, but even on a quiet one a cross-encoder costs far more than recall itself (about 4 ms). That's why `--rerank` is off by default: try it on your own data, with a reranker trained for it, before turning it on.

## Reranking and a gate on agent memory (2026-12-02)

`bench/run.py gate <model> 50` (`bench/results/gate_2026-12-02.json`): LongMemEval-S, all 500 questions. For each, the 50 rounds of its history nearest the question by meaning (bge-small cosine, not Varvo's fused recall) are rescored by a cross-encoder on the GPU (MPS) of the M1 with nothing else running. No answering model runs.

| | Answer session in the top 5 rounds | In the top 10 | Time per question |
| --- | --- | --- | --- |
| Meaning alone | 95.3% | 97.0% | |
| + `cross-encoder/ms-marco-MiniLM-L6-v2` | 97.7% | 98.5% | 0.85 s |
| + `BAAI/bge-reranker-v2-m3` (multilingual) | **98.3%** | 98.7% | 13.6 s |

On FiQA, rerankers made results worse (above); on an agent's own conversations they help: the multilingual reranker leaves 1.7% of answerable questions without their evidence in the top 5, against 4.7% for meaning alone. It costs a cross-encoder pass over 50 long rounds per question, seconds, against milliseconds for recall, so it stays an option (`recall_with`'s reranker) for an agent that can wait, not the default.

**A gate on the best score does not tell "not in memory".** LongMemEval's 30 abstention questions ask about something the history never says, while mentioning what it does say. Their best score overlaps the answerable questions': the chance that an answerable question scores above an abstention question is 0.73 by meaning and 0.79 with the multilingual reranker (0.70 with MiniLM). A floor that keeps 95% of answerable questions stops only 27% of abstention questions (17% with MiniLM). So `context` does not refuse on scores; whether memory holds the answer is left to the model that reads it, which LongMemEval's judge scores on these questions.

**Asking the model is no gate either** (2026-12-09, `bench/run.py gate_llm 120 20`, `bench/results/gate_llm_2026-12-09.json`). The 30 abstention questions and 120 answerable ones spread over the types; Varvo's 20 recalled rounds as the context; the local 7B first asked whether the chats hold what the question needs (yes or no), then answering as in the LongMemEval run, judged by the same model with LongMemEval's prompt. Gated, a no stands for "I don't know".

| | Answerable right | Abstention right |
| --- | --- | --- |
| The reader alone | 58.3% | 80.0% |
| The gate, then the reader | 39.2% | 100% |

- The gate stops every abstention question, but also 47.5% of the answerable ones, among them 23 the reader got right. It doubts what must be put together: it said no to 16 of 20 multi-session and 16 of 20 temporal questions, 12 of 20 single-session-user, none of the assistant's own words.
- The reader alone already says "I don't know" on 24 of the 30, and gave up only 6 where the gate would have saved them. At LongMemEval's mix (6% abstention), the gate takes accuracy from about 60% to 43%. So the reader's own abstention stays; `context` adds no gate.

**The reranker scored on answers** (2026-12-09, `bench/run.py rerank_answers BAAI/bge-reranker-v2-m3 120 20 50`, `bench/results/rerank_answers_2026-12-09.json`): the same 150 questions, Varvo's recall as it is against the same recall with the multilingual cross-encoder reordering its top 50 rounds and keeping 20 (the library's `search(rerank=...)`), each context filled to 32,000 characters in its order; the local 7B reads and judges.

| | All 150 | Abstention | Knowledge update | Multi-session | Assistant | Preference | User | Temporal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Varvo | 62.0% | 80% | 70% | 35% | 100% | 25% | 65% | 50% |
| Varvo + reranker | 64.7% | 83% | 60% | 45% | 100% | 40% | 70% | 45% |

- Not a clear gain: 17 questions better, 13 worse (p = 0.58), for 14.7 s of reranking per question on the M1's GPU. Likely because the evidence it puts higher (98.3% in the top 5 against 95.3%) is mostly in the 20 recalled rounds already (not measured here), so the order changes what the reader sees first more than what it sees. It stays an option (`--rerank` in MCP), off by default.

## What offloading tool output saves in real sessions (2026-12-10)

`bench/run.py hooks 100 40` (`bench/results/hooks_2026-12-10.json`): the Claude Code transcripts on the development Mac, 13 sessions and 6,655 tool results, mostly work on this project. They are read in place and only counts are kept. A result longer than 100 lines is replaced by its last 40, as the skill's `memory.py offload` prints it, the whole output kept in the store. Saved text is counted once, and again as the prompt reads it: once per later model call of its session, with no compaction (an upper bound).

| Offloaded when over | Results offloaded | Tool-result text saved | As the prompt reads it again |
| --- | --- | --- | --- |
| 60 lines | 332 (5.0%) | 22.5% | 22.1% |
| 100 lines | 145 (2.2%) | 16.8% | 16.8% |
| 200 lines | 39 (0.6%) | 8.0% | 7.4% |

- Most tool output is short: half the results are 6 lines or fewer, nine in ten 37 or fewer. The harness already cuts the longest outputs and keeps them in a file, so what is left to save is a few long results. Offloading the 2% over 100 lines saves a sixth of the tool-result text the model reads.
- **Whether a cut costs a detail** (`bench/run.py cut_details 100 100 40 5`, `bench/results/cut_details_2026-12-10.json`): the 147 results over 100 lines go into one store, as `offload` keeps them. For 100 of them the local 7B writes a question whose answer is in the middle of the cut part (a number, a name, a path, an error), then answers it from the last 40 lines alone, and from those lines plus Varvo's top 5 parts for the question; the same model judges both. From the tail alone 5% were right; with recall, 48%. The output the question came from was among the 5 parts for 68%. The questions are made to need the cut part, so this is the loss when a cut detail is needed, not how often it is.
- **Finding the output a question is about** (`cut_details 100 100 40 5 "" no`, and with `Xenova/ms-marco-MiniLM-L-6-v2` as `rerank`; `bench/results/cut_find_2026-12-10.json`), the same questions, no reader:

  | Source output among the top | 5 | 10 | 20 |
  | --- | --- | --- | --- |
  | Recall | 68% | 72% | 84% |
  | Recall, then the MiniLM cross-encoder | 72% | 79% | 90% |

  The misses were not read (the text stays private). A likely cause: the questions name no command, so one about a log or a test run fits several outputs, while the agent asking would know which command it ran.
- **Keeping the command with its output** (`bench/run.py cut_named 100 100 40`, `bench/results/cut_named_2026-12-10.json`): new questions on 100 of the same outputs, each naming the call it came from ("in the output of `cargo test`"), as the agent that ran it would. The 147 outputs stored plain, or each part starting with its call (`remember_document(title=...)`, the skill's `offload --command`):

  | Source output among the top | 5 | 10 | 20 |
  | --- | --- | --- | --- |
  | Parts stored plain | 58% | 65% | 72% |
  | Each part starting with its call | **72%** | **79%** | **87%** |

  A tool output rarely repeats the call that printed it, so plain parts are matched on the question's other words only. The skill's `offload` now takes `--command`.

## What a compaction keeps (2026-12-10)

`bench/run.py compact 200 20` (`bench/results/compact_2026-12-10.json`). A harness whose context fills replaces the old turns with a summary the model writes. Here each LoCoMo conversation is compacted as it goes: after each session the local 7B rewrites its running summary with that session in it (at most about 500 words, names, dates, events, plans and preferences kept). Then the same 200 LoCoMo questions as `bench/run.py tokens`, the same reader and judge (Qwen2.5-7B), with four contexts:

| Context | Accuracy | Multi-hop | Temporal | Open-domain | Single-hop | Context, chars |
| --- | --- | --- | --- | --- | --- | --- |
| The summary alone | 5.0% | 8% | 0% | 10% | 2% | 1,842 |
| Summary + Varvo's 20 turns | 42.0% | 30% | 24% | 38% | 76% | 5,328 |
| Varvo's 20 turns | **44.0%** | 32% | 28% | 44% | 72% | 3,485 |
| The whole history | 40.5% | 38% | 22% | 28% | 74% | 79,924 |

- A compaction keeps almost none of the details questions ask about: with the summary alone the reader declined 162 of 200 questions. The summaries averaged 1,842 characters for histories of about 80,000.
- Varvo's recall of the turns the `precompact` hook keeps brings the answers back: 42% with the summary, as good as the whole history (28 better, 25 worse) at a fifteenth of its length.
- The summary adds nothing on top of recall (18 better, 22 worse than Varvo alone); it got 4 questions right that Varvo alone missed.
- One summarizer and one reader, both 7B; a larger model may write a better summary.

**Compacting when the context fills** (`bench/run.py compact 200 20 32000`, `bench/results/compact_2026-12-11.json`), as a harness does: sessions stay word for word until the next one would pass 32,000 characters (about 8,000 tokens); then the model folds them into its summary. At a question the context holds the summary and the sessions since the last compaction, on average 23,616 characters.

| Context | Accuracy | Multi-hop | Temporal | Open-domain | Single-hop | Context, chars |
| --- | --- | --- | --- | --- | --- | --- |
| Summary + latest sessions | 18.0% | 18% | 4% | 20% | 30% | 23,616 |
| Summary + latest sessions + Varvo's 20 turns | **45.5%** | 40% | 22% | 40% | 80% | 27,101 |
| Varvo's 20 turns | 44.0% | 36% | 28% | 42% | 70% | 3,489 |
| The whole history | 40.5% | 38% | 22% | 28% | 74% | 79,924 |

- Keeping the latest sessions whole helps only the questions about them: 18% against 5% for the summary alone, and the reader still declined 124 of 200.
- Adding Varvo's recall: 64 better, 9 worse. That is the best of the four, though not clearly above Varvo alone (21 better, 18 worse) or the whole history (31 better, 21 worse), at a third of the whole history's length.
- Varvo alone gave 44% here as in the run above, with its per-category numbers up to 4 points apart: some recalls differ between the two runs, so some answers do too.

## Runs that should match (2026-12-11)

`bench/run.py rotation_noise 200 5 random` and `... 1` (`bench/results/rotation_noise_2026-12-11.json`): the 200 LoCoMo questions used for answer accuracy, one store per conversation built five times from the same embeddings, the top 20 compared with the first build's.

| Rotation seed | Top 20 in another order | Top 20 another set | Answer sessions recalled |
| --- | --- | --- | --- |
| From each store's random id (before change #186) | 161–168 of 200 | 38–42 | 90.52% every time |
| The same seed for every store | 0 | 0 | 90.52% |

- Each store took its rotation seed from its random id, so int8 rounded each embedding a little differently and near-ties swapped places: the same retrieval quality, but another prompt for the reader. float16 stores, which round almost nothing, recalled alike.
- So every comparison above between two runs that built fresh stores carries this noise, as well as the change it measures. On the 200 LoCoMo questions, Varvo's answers scored 44% in two such runs, with categories up to 4 points apart. Small paired differences, such as 4 better and 1 worse, are within it.
- Benchmarks now give every store the same seed (`rotation_seed=1` in `bench/retrieval.py`'s `fresh_store`). A rerun then sends the reader the same prompts, so the model cache answers them, and a paired comparison measures only the change. The numbers above were measured before this and are not rerun.

## Images as memories (2026-12-20)

`bench/run.py images`; `bench/results/images_2026-12-20.json`. Can a text cue recall a picture? Flickr30k's 1k test images (the standard retrieval split), each a memory whose text is its file name and whose embedding is CLIP ViT-B/32's (local, 512 numbers, text and images in one space); each of their 5,000 captions is a cue, recalled by meaning alone (`meaning_weight` 1).

| Store | recall@1 | @5 | @10 |
| --- | --- | --- | --- |
| Exact search over the image embeddings | 58.8% | 83.4% | 90.1% |
| Varvo, int8 (the default) | 58.9% | 83.5% | 90.0% |
| Varvo, float16 | 58.8% | 83.5% | 90.1% |
| Beside each image's other four captions as text memories (first captions as cues), no filter | 0% | 0% | 0% |
| The same, by kind (`kinds=["image"]`) | 67.1% | 89.1% | 93.8% |
| Beside 2,500 captions of the other 500 images (the second half's first captions as cues), no filter | 0% | 0% | 0.2% |
| The same, by kind (exact search over the images alone: 65.0%, 87.4%, 93.6%) | 65.0% | 87.6% | 93.6% |
| Beside 20,000 such captions, after a sleep split the store into 42 clusters, by kind | 62.8% | 87.2% | 93.0% |
| The same, reading every cluster | 62.8% | 87.2% | 93.0% |
| The same, filtered by source instead (the pictures written by a tool) | 57.8% | 79.0% | 83.0% |

- **A store of images recalls them as exact search does,** int8 included: the rotation and the clusters lose nothing on CLIP's image embeddings.
- **Mixed with text memories, a text cue never reaches a picture without asking for it,** even when no text in the store is about it: in 499 of 500 cues no image was among the 10 recalled. CLIP scores a caption against its own image at 0.31 on average, and against another caption of that image at 0.73: any text is nearer a text cue than the right picture.
- **Asked by kind, it does, as well as a store of pictures alone** (change #188: a memory's `media` field and a `kinds` filter). A filter by source does as well while the store is one cluster, but once it splits, the clusters nearest a text cue hold texts: 83.0% recall@10 against 93.0%. Recall by kind also reads the nearest clusters holding that kind, and matches reading every cluster.

**Which model for the MCP server** (2026-12-24, `python3 bench/run.py image_models`). `varvo-mcp` embeds with fastembed on the CPU, so a store that remembers pictures needs a fastembed text model whose image model shares its space. The three pairs on the same 5,000 captions, exact search over the 1,000 pictures:

| Text model, image model | Dims | Recall@1 | @5 | @10 | Cosine, caption to its picture / to another caption |
| --- | --- | --- | --- | --- | --- |
| `jinaai/jina-clip-v1` (one model) | 768 | 67.4% | 89.0% | 93.3% | 0.25 / 0.62 |
| `Qdrant/clip-ViT-B-32-text`, `-vision` | 512 | 58.8% | 83.4% | 90.1% | 0.31 / 0.73 |
| `nomic-ai/nomic-embed-text-v1.5`, `nomic-embed-vision-v1.5` | 768 | 52.4% | 77.7% | 85.8% | 0.08 / 0.73 |

The same store holds the agent's texts, so its text model's text recall counts too. jina-clip-v1 against bge-small, the server's default, through Varvo (meaning and keywords), nDCG@10: SciFact 0.693 against 0.711, NFCorpus 0.351 against 0.354. So `varvo-mcp --model jinaai/jina-clip-v1` gets pictures for a little text recall; with the default, the server has no `remember_image`. Through `varvo.Memory` with jina-clip-v1, 20 pictures took 3.1 s to remember on the M1's CPU, and 18 of 20 came first for a caption asked with `kinds=["image"]`, none without.

## Sounds and videos as memories (2026-12-31)

Text cues recalling sound clips and videos, each embedded in the same space as text by a free local model. The setup matches "Images as memories": exact search over the files' embeddings, then a Varvo store of the files alone, then the files beside 20,000 unrelated sentences after a sleep, with no filter and by kind. Apple M1, CPU.

**Sound** (`bench/sound.py`, `bench/results/sound_2026-12-30.json`). Model: CLAP, `laion/clap-htsat-unfused`, 512 dimensions, through `varvo.media.clap()`. Data: ESC-50, 2,000 five-second clips in 50 classes. Each class name is a cue ("the sound of a dog"), and its 40 clips are the right answers.

| | precision@10 | hit@1 |
|---|---|---|
| exact search over the clips | 0.908 | 0.92 |
| Varvo store of the clips | 0.908 | 0.92 |
| beside 20,000 sentences (43 clusters), no filter | 0.574 | 0.38 |
| the same, `kinds=["audio"]` | 0.908 | 0.92 |

**Video** (`bench/video.py`, `bench/results/video_2026-12-31.json`). Model: jina-clip-v1, 768 dimensions. Each video is the mean of 8 evenly spread frames (`varvo.media.video_embedder`). Data: MSR-VTT's 1k test split, 1,000 clips of 10–30 s. Each clip's caption is its query, and only that clip is right.

| | recall@1 | recall@5 | recall@10 |
|---|---|---|---|
| exact search over the videos | 31.7% | 56.2% | 65.2% |
| Varvo store of the videos | 31.7% | 56.4% | 65.1% |
| beside 20,000 sentences (42 clusters), no filter | 0.2% | 2.1% | 4.3% |
| the same, `kinds=["video"]` | 31.0% | 55.0% | 65.1% |

- **A store finds what exact search finds**, for sounds and for videos.
- **Unfiltered, files lose to text.** In these models a text query sits much closer to other texts than to any file. A caption's cosine to its own video is 0.18 on average, close to its cosine to unrelated sentences (-0.004). Asked by kind, recall is back within a point of exact search.
- **The video numbers are a frame-mean baseline**, about where averaging CLIP frames is expected to land on MSR-VTT (CLIP4Clip's zero-shot mean-pooling baseline is near 31% recall@1). A video model would do better, and only the embedder would change.
- **Embedding is the cost here, not Varvo:** the video run took 45 minutes on the CPU, almost all of it decoding frames and running jina-clip.

## Bytes per memory on disk (2026-12-28)

`bench/.venv/bin/python bench/terms_bytes.py` (raw numbers in `bench/results/terms_bytes_2026-12-28.json`): SciFact's 5,183 abstracts (1,501 bytes of text each), bge-small embeddings, after one sleep. Apple M1, macOS 26.6.2. Recall is warm, 300 queries, k 10.

| Bytes per memory | Segments | `cache.vv` (index / vectors / terms) | `words.vv` | Total | Recall median / p95 | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- |
| Terms with fixed `u32` lists, half-empty slots (0.1.0) | 2,557 | 2,652 (160 / 464 / 2,028) | 518 | 5,765 | 2.40 / 3.10 ms (three runs: 2.40, 2.38, 2.39) | 0.7107, 0.7138, 0.7105 |
| **Packed lists: varint gaps and counts, slots up to three quarters full** | 2,557 | **1,743** (160 / 464 / **1,119**) | 518 | **4,857** | 2.41 / 3.17 ms (two runs: 2.42, 2.41) | 0.7098, 0.7099 |
| **And compressed text: zstd level 1 per text, when it saves an eighth** | **1,805** | 1,743 (160 / 464 / 1,119) | 518 | **4,104** | 2.43–2.47 / 3.15–3.19 ms (three runs) | 0.7080, 0.7085, 0.7102 |
| **And packed word lists in `words.vv`** | 1,805 | 1,743 (160 / 464 / 1,119) | **375** | **3,961** | 2.46, 2.47 / 3.17–3.20 ms (two runs) | 0.7118, 0.7118 |

- Before, the terms took more bytes than the text they index. 47% of them were the lists' fixed 8-byte entries, though most gaps between entry numbers are under 128 and most counts are 1, so one byte each. 31% were hash slots kept half empty, and 20% the terms themselves with their lengths and checksums.
- Recall time is the same within noise: a list decodes in one pass, and a slot search at three quarters full stays inside one 4 KB block almost always. nDCG moves by up to 0.003 between runs of the same build, because the clusters differ slightly from run to run. The lists hold the same postings, which the format tests check exactly.
- Writes take the same time with compressed text: 186–190 µs per memory in `write_many` over three runs, against 188 and 189 µs without (two runs; the time is mostly the binding and the embedding's conversion). Compressing one SciFact abstract takes about 7 µs and reading it back 3 µs; recall reads only its hits' texts.
- Of a segment's 2,557 bytes per memory before, 1,507 were the text, 388 the int8 embedding, 160 the record header and 469 spill pointer records, each with its own copy of the embedding (5,891 of them for 5,183 memories). The text now takes about half. Next in size: those pointers' embedding copies.
- **Tried and dropped: smaller pointer copies.** Dropping a pointer's embedding altogether was not tried: a pointer written since its cluster's cache could then not be scored without reading its home's record, so recall would either miss the newest memories through their pointers or read thousands of other clusters' records. Keeping it at 4 bits (the precision of its row in a 4-bit vectors file), with the rescore reading the exact embedding from the memory's home, took the store from 3,961 to 3,755 bytes per memory (-5.2%) but made recall slower: 2.92 ms median when the rescore parsed each home record whole, 2.66 ms reading only its embedding, and 2.51–2.52 ms when pointers whose home cluster was also read were left out of the rescore (the rankings drop them for the home's own candidate anyway), against 2.39–2.50 ms for the same build without the change over nine runs side by side. Leaving those pointers out alone, with full-size copies, measured 2.45–2.47 ms, no faster. About 3% of recall's time for 5% of disk was not worth it here, so pointers keep their copies in the records' encoding.
- `words.vv` held 7.9 words per memory (SciFact's vocabulary is large), 5,183 of its 41,077 words the per-memory `text:` terms; half its bytes were slots kept half empty. With the slots up to three quarters full and cluster numbers as varint gaps, 375 bytes.

## Late-interaction models (2026-12-28)

`bench/late_interaction.py` (`bench/results/late_interaction_2026-12-28.json`): SciFact (5,183 abstracts, 300 questions), `answerdotai/answerai-colbert-small-v1` (one 96-number vector per token) on the M1's CPU through fastembed. Varvo stores bge-small embeddings; the model rescores Varvo's top k by MaxSim, embedding their texts at query time, as `--rerank` and `Memory(rerank=)` do.

| | nDCG@10 | Rerank time per question |
| --- | --- | --- |
| Exact MaxSim over every document (all token vectors in RAM) | 0.749 | |
| Varvo, bge-small | 0.710 | |
| Varvo top 30, reranked by MaxSim | 0.743 | 3.46 s |
| Varvo top 100, reranked by MaxSim | 0.752 | 12.1 s |

- **Reranking Varvo's top 30 gets within 0.006 of scoring every document with the model,** and the top 100 slightly above it, with no extra bytes on disk.
- **Its cost is embedding the candidates' texts at each query:** about 0.115 s per text here. Recall itself takes a few milliseconds. The token-vector cache below removes it.
- **Packing each text's token vectors into one long vector (MUVERA's encodings) was tried and dropped.** Stored in Varvo as ordinary embeddings, they scored 0.28 alone and 0.41 fused with keywords, against 0.46 for the mean of the token vectors and 0.71 for bge-small; reranking their top 100 by MaxSim reached 0.736. Several encoding settings were tried; none came close.

**The token-vector cache** (`bench/token_cache.py`, `bench/results/token_cache_2026-12-28.json`). The same 300 questions through `Store.search` with the reranker reading and filling the store's cache (`tokens/`, int8), top 30:

| | nDCG@10 | Time per recall |
| --- | --- | --- |
| First pass: embeds the candidates not yet cached, keeps them | 0.746 | 1.51 s |
| Second pass: every candidate from the cache | 0.747 | 0.016 s |
| After closing and reopening the store (from disk) | | 0.016 s |

- **A cached rerank takes 16 ms instead of 3.46 s,** with the same quality: int8 token vectors score as the model's own float32 did. The 16 ms include Varvo's recall and embedding the question with the late-interaction model.
- The first pass is already faster than embedding every candidate, because questions share candidates. Part of it ran beside the crash test suite.
- The cache took 111 MB for 5,183 SciFact abstracts (21 KB each, about 220 tokens of 96 int8 numbers and a scale). Written in 4 MB batches with no sleep between, it was 27 files at the end, and lookups across all of them still fit in those 16 ms.

**Other real models on files** (`bench/media_real.py`, `bench/results/media_real_2026-12-28.json`), through `remember_file` on the M1's CPU:

- Whisper-small transcribed a spoken sentence word for word but one ("ninth" heard as "night"), in 6.9 s.
- BLIP captioned 3 Flickr30k pictures: two right in outline ("man wearing a hat", "a dog running in a field"), one wrong ("a man in a white suit" for a karate kick).
- A video made of 3 pictures as frames, embedded with jina-clip-v1 (the mean of its frames), was found for one picture's caption when recall asked for videos only (`kinds=["video"]`). Among 37 pictures it was not in the top 5: the mean of unlike frames is near none of them.

## Warm recall on a quiet machine (2026-11-27)

`bench/.venv/bin/python bench/run.py recall` (`bench/results/recall_2026-11-27.json`): the 221k bge-small sentences, 440 clusters, 500 queries, meaning only, warm page cache. Nothing else was running but the desktop. The earlier warm numbers were taken while another benchmark held the machine; recall@10 is the same, the times are not.

| Clusters read | Recall@10 | Typical, busy (2026-11-25) | Typical, quiet | Slowest 1%, busy | Slowest 1%, quiet |
| --- | --- | --- | --- | --- | --- |
| 1 | 47.2% | 0.67 ms | 0.57 ms | 1.01 ms | 0.83 ms |
| 6 | 81.6% | 1.66 ms | 1.58 ms | 2.95 ms | 2.02 ms |
| 12 | 90.0% | 2.99 ms | **2.76 ms** | 9.71 ms | **3.38 ms** |
| 24 | 95.1% | 7.18 ms | **4.89 ms** | 18.08 ms | **5.64 ms** |
| 32 | 96.8% | 8.71 ms | 6.64 ms | 22.51 ms | 7.40 ms |

The slow tail was mostly the other benchmark: on a quiet machine the slowest 1% is within 25% of the typical recall at every probe. Time grows about linearly with the clusters read, about 0.2 ms each.

**Sorting only what is read.** A profile of warm recall (THEORY, Observation 5) showed two full sorts of every candidate, about 7,300 at 12 clusters, taking 28% of the time, though a recall returns 10. The fused order is now sorted a run at a time, only as far as the hits need. The same 2,000 recalls (both weights, 12 and 24 clusters) give the same ids, scores and similarities as before.

Two more exact changes followed: a cluster's live entries are filtered in place and matched to the vectors file's rows by one walk over both sorted lists, instead of a hash map built for every recall; and int8 rows are scored without being decoded first, with the same multiplications in the same order, so similarities are the same to the bit (a unit test checks every length's tail). The same 2,000 recalls still give identical ids, scores and similarities.

| Recall, 221k, warm, quiet | Before | Sorting the front only | Also the merge and the fused int8 dot |
| --- | --- | --- | --- |
| Meaning only, 12 clusters | 2.73 ms | 2.32 ms | **2.23 ms** |
| Meaning only, 24 clusters | 4.88 ms | 4.10 ms | **3.90 ms** |
| Mixed (0.7, with the query text), 12 clusters | 3.68 ms | 3.26 ms | **3.17 ms** |
| Mixed, 24 clusters | 6.47 ms | 5.62 ms | **5.48 ms** |

## Cold recall on macOS (2026-11-25)

`bench/run.py recall --cold`: 221k bge-small sentences, the macOS page cache emptied with `sudo purge` before each of 30 queries, through the Python binding; the open store keeps only what Varvo holds in RAM (0.9 MB of heap at 100k memories). The store now sleeps once after loading, so its cluster caches exist, as in a store in use; earlier runs of this script measured without them. Another benchmark was using the machine at the same time, so these run high.

| Clusters read | Warm, typical | Cold, typical | Cold, slowest of 30 |
| --- | --- | --- | --- |
| 12 (90.1% of the exact top 10) | 2.99 ms (2.76 quiet) | **30.8 ms** | 82 ms |
| 24 (95.1%) | 7.18 ms (4.89 quiet) | **35.9 ms** | 80 ms |

A cold recall reads each cluster's `cache.vv` and the few records whose text it returns from the SSD: about 31–36 ms, against 23–29 ms on 2026-11-23, before spill pointers added 50% to the vector bytes read and with a quieter machine. The warm numbers in the same run, at 16 clusters, were 5.5 ms typical (92.5%).

## Writes during a sleep (2026-11-25)

Sleep used to pause every writer for its whole run, though the spec said one cluster at a time: an agent that waited for its write to be durable (the MCP server's `remember` does) waited for the whole sleep. Now each step, and each transaction of at most `sleep.max_per_pause` fades or merges, gets its own pause; pointer repair reads with the writers running; compaction and cache writes pause per segment and per cluster. A write and its wait for durability in a loop while the sleep runs, 100k-memory store:

| Sleep | | Durable writes during it | Median wait | Slowest wait |
| --- | --- | --- | --- | --- |
| After 2,000 new memories (nothing due to fade) | before | 4 | 179–349 ms | 11.6–12.0 s |
| | **now** | **539–558** | **8–9 ms** | **0.35–0.98 s** |
| Every memory due to fade at once (101,392 fades) | before | 34–38 | 119–120 ms | 39.0–39.3 s |
| | **now** | **801–805** | **72–82 ms** | **1.8–1.9 s** |

The longest pauses left are about a second each: compacting one large open segment, one transaction of 1,000 fades, rewriting one cluster's cache. Sleep itself takes about the same time (13–15 s against 12 s for the first case).

## A store that grows over time (2026-11-25)

Real stores grow a little at a time. `bench/run.py grow [batch]` builds the same 221k bge-small sentences two ways: all at once, which places them by k-means, and in batches with a sleep after each, where clusters split as they fill. Recall@10 against exact search, meaning only, the same 500 queries (`bench/results/grow_2026-11-25*.json`).

| Built | 12 clusters read | 24 | 32 |
| --- | --- | --- | --- |
| All at once (k-means) | 90.1–90.3% | 95.2–95.4% | 96.8–96.9% |
| Batches of 50,000, before | 86.0% | 93.2% | 95.4% |
| Batches of 10,000, before | 83.6% | 91.7% | 94.0% |
| Batches of 10,000, one full pointer check afterwards | 87.8% | 94.4% | 96.2% |
| **Batches of 10,000, now** | **86.2%** | **93.9%** | **95.6%** |

The gap came from spill pointers. Sleep's pointer repair checked only memories written or moved since the last sleep, so a memory kept the pointer chosen when the store had far fewer clusters. Worse, a split drops the pointers into the old cluster, so untouched memories elsewhere that spilled into it were left with none: one full check added 89,651 pointers and retired 38,325, but took 27.5 s. Now a sleep also checks every memory of the 9 clusters nearest each cluster a split or merge created or removed. That closes about two thirds of the gap at 24 clusters, for 12% more time spent growing (308 s against 274 s). On 2026-11-23, before spill pointers, a store grown in batches of 2,000 matched k-means (91.8% against 91.1% at 24): spill pointers lifted the store built at once more than the grown one.

## To measure next (on the Mac)

1. ~~**F_FULLFSYNC cost**~~: done, see "macOS fsync cost".
2. ~~**Cold recall on APFS**~~: 35.9 ms at 24 clusters, 30.8 ms at 12, see "Cold recall on macOS (2026-11-25)".
3. ~~**A modern embedding model**~~: done with bge-small, see "A modern embedding model, compiled recall". Pointers still undecided.
4. ~~**LongMemEval-S** answer accuracy~~: 72.4% vs 69.0% for plain vector search, see "LongMemEval-S answer accuracy". LoCoMo answer accuracy: 50.3% vs 47.7%, full context 67.8%, see "LoCoMo answer accuracy". LongMemEval-M retrieval: 71.2% vs 67.7% in the top 5, see "LongMemEval-M retrieval".
5. ~~**Compiled recall speed**~~: 5.6 ms at 12 folders, 10.2 ms at 24.
6. ~~**Split on arrival** vs k-means up front~~: 93.9% vs 95.2% at 24 clusters, see "A store that grows over time".
7. ~~**Sleep**~~: disk over a simulated year, see "Disk use over a simulated year"; a sleep of 101,392 fades in 13–15 s, see "Writes during a sleep"; which memories should fade and in what order, see THEORY, Proposition 4 (on LoCoMo; blind truncation loses facts, so without a helper model nothing fades).
8. ~~**Guests:**~~ the owner's recall with 4 guests writing: +5.5% on Linux, within noise on macOS (`bench/run.py guests`).
9. ~~**Crash tests on APFS**~~: the kill -9 tests (writes, journal transactions, sleep, the encrypting copy) run on macOS APFS and on Linux ext4 before every merge.
10. ~~**float16 vs int8**~~: no measurable recall loss on LongMemEval-S, half the bytes, 18% faster recall; see "float16 vs int8".

## Sources

- MemoryAgentBench (Hu et al., arXiv 2507.05257): https://huggingface.co/datasets/ai-hyz/MemoryAgentBench

- NLTK corpora: https://github.com/nltk/nltk_data
- spaCy vectors (`en_core_web_md`, `en_core_web_lg`): https://github.com/explosion/spacy-models
- LoCoMo (Maharana et al., ACL 2024): https://github.com/snap-research/locomo
- ForgetEval (Lethe), MIT: https://github.com/deeplethe/lethe
- MQuAKE (Zhong et al., EMNLP 2023), MIT: https://github.com/princeton-nlp/MQuAKE
- GraphRAG-Bench (Xiang et al.), MIT: https://github.com/GraphRAG-Bench/GraphRAG-Benchmark
- BEAM (Tavakoli et al., ICLR 2026), CC BY-SA 4.0: https://huggingface.co/datasets/Mohammadta/BEAM
- MemTrapBench (zjunlp), no license given, fetched only: https://github.com/zjunlp/MemTrapBench
- LongMemEval (Wu et al., ICLR 2025), MIT: https://github.com/xiaowu0162/LongMemEval
- WordLlama: https://github.com/dleemiller/WordLlama

## Where recall spends its time (2026-12-26)

Apple M1, 16 GB, APPLE SSD AP0256Q, APFS, macOS 26.6.2. 100,000 synthetic memories (384 dimensions, int8, 40-word texts) in 196 clusters, warm page cache, k 10, cues with text and an embedding (`cargo run --release --example recall_profile -- <dir> 100000 2000`, raw numbers in `bench/results/recall_profile_2026-12-26.json`).

| Worker threads | p50 | p99 |
| --- | --- | --- |
| 1 | 4.2 ms | 5.8 ms |
| 2 | 3.1 ms | 4.3 ms |
| 4 | 2.5 ms | 3.7 ms |
| 8 (default: all cores) | 2.5 ms | 3.0 ms |

Under macOS `sample`, a recall's time goes to:
- reading the probed clusters' files through the page cache (`open`, `pread`);
- scoring the int8 rows (`read_vectors`);
- decoding each probed cluster's index entries;
- checking the vectors section's CRC32C;
- starting the per-recall worker threads.

Two micro-changes were measured and dropped:
- Skipping the vectors CRC gained about 2%. Every byte stays checksummed.
- Applying the int8 scale once per row instead of per value gained nothing, because the loop is not compute-bound.

So recall is bound by reading files, as the design intends: the page cache is the working memory, and no index is held in RAM. The levers are fewer clusters probed and smaller files, not a faster language.


## The MCP server under load (2026-12-26)

Apple M1, 16 GB, macOS 26.6.2. `varvo-mcp --http` as its own process over a store of 2,000 memories, the default model (bge-small-en-v1.5 through fastembed, on the CPU), and N MCP clients in one other process, each looping for 20 s over `recall` (k 5, 80% of calls) and `remember` (20%), all on 127.0.0.1 (`HF_HUB_OFFLINE=1 bench/.venv/bin/python bench/mcp_load.py`, raw numbers in `bench/results/mcp_load_2026-12-26.json`). No call failed.

| Clients | Calls/s before | Calls/s now | recall p50 / p99 before | recall p50 / p99 now |
| --- | --- | --- | --- | --- |
| 1 | 77 | 76 | 11.5 / 14.1 ms | 11.7 / 14.2 ms |
| 4 | 84 | 118 | 45 / 62 ms | 31 / 46 ms |
| 16 | 79 | 121 | 194 / 230 ms | 122 / 177 ms |
| 32 | 76 | 107 | 407 / 512 ms | 282 / 425 ms |

- **Before**, the server answered one call at a time: FastMCP runs a plain (not `async`) tool on its event loop, so one call held up every other client, and the server's lock covered the embedding too. Throughput stayed at one client's whatever the number of clients.
- **Now** each tool runs on a worker thread, embeddings are computed outside the lock, and reads take no lock (the store is safe across threads): 1.4–1.5× the calls per second from 4 clients up, and lower latency at every level but one client.
- **What limits it now:** the server process uses about 5 of the M1's 8 cores, most of it embedding cues and texts. Inside the store a recall took 5.2 ms on average (its own histogram, from `/metrics`). Embedding queries in batches of 16 instead of one at a time costs 2.0 instead of 3.3 ms each, so batching concurrent cues would gain at most about that much; not built.
- A single agent sees no change. Past about 4 clients, latency grows with the queue: plan one server per ~100 calls a second on a machine like this one, or embed on a GPU.

## Recall quality gates (2026-12-26)

`cargo test` fails when recall gets worse, with no model and no download (`crates/varvo-core/tests/quality.rs`, about 5 s). 8,000 synthetic memories of 128 dimensions around 64 topics, written in one batch into about 20 clusters (`clusters.target_records` 400), each with one rare word of its own; 300 cues near the topics.

| Gate | Measured (3 runs) | Floor |
| --- | --- | --- |
| recall@10 against the exact top 10 by cosine over every memory, meaning only, after loading | 0.990–0.992 | 0.97 |
| the same after a sleep (clusters split, pointers repaired) | 0.987–0.988 | 0.97 |
| a cue on the memory's topic holding its rare word returns that memory in the top 5 (default weights) | 0.430–0.440; 0.39–0.45 over 8 later runs | 0.35 |

The third gate varies more from run to run than the first two: one CI run measured 0.390, so its floor is 0.35, still far above what a broken keyword index would give. It shows a weakness, not a strength: among about 125 memories on the same topic, the one whose exact rare word (a name, a code, a number) is in the cue makes the top 5 less than half the time. Reciprocal rank fusion at `meaning_weight` 0.7 gives the BM25 first place only a fixed small boost, so the memory surfaces only when its meaning rank is already near the top. The rare-term clusters are read (Recall, step 2); the ranking is what loses it. Changing the fusion moves every benchmark, so it was measured on real data before anything changed (`bench/results/fusion_2026-12-26.json`, bge-small through fastembed, `strength_weight` 0, after one sleep):

| Fusion | SciFact nDCG@10 | NFCorpus nDCG@10 | FiQA nDCG@10 | LoCoMo evidence in top 10 |
| --- | --- | --- | --- | --- |
| **today: RRF k 60, meaning_weight 0.7** | 0.7125 | 0.3495 | **0.3834** | **0.6223** |
| RRF k 200 | 0.7052 | 0.3506 | 0.3645 | 0.5979 |
| a cue term in ≤ 1 document: weight 0.3 | 0.7101 | 0.3524 | 0.3821 | 0.6164 |
| a cue term in ≤ 3 documents: weight 0.3 | 0.7132 | 0.3521 | 0.3784 | 0.6001 |
| a cue term in ≤ 3 documents: weight 0.5 | **0.7183** | 0.3528 | 0.3815 | 0.6133 |
| a cue term in ≤ 10 documents: weight 0.5 | 0.7129 | **0.3543** | 0.3780 | 0.6180 |

Every variant lifts the synthetic gate to 1.000, and none beats today's fusion on all four: the best on science text loses on finance and on conversations. Why was not measured; a likely reason is that in real cues a term found in almost no document is as often a rare form of a common word as the name being asked for. LongMemEval-S (first 60 questions) put every answer session in the top 10 under all six, so it can't tell them apart. The fusion stays; the variants were a switch in a local build, not kept. A change that lifts the gate without losing here raises its floor.

## A-MEM baseline: LoCoMo retrieval (2026-12-26)

`bench/.venv/bin/python bench/amem_base.py` (`bench/results/amem_base_2026-12-26.json`, about 4 minutes on the CPU, no model call). The share of evidence turns among the top 10, over LoCoMo's 1,532 questions of categories 1–4, each conversation's turns stored as `speaker: text`:

| System | Evidence in top 10 |
| --- | --- |
| A-MEM (`agiresearch/A-mem` at ceffb86, all-MiniLM-L6-v2) | 0.4553 |
| Varvo, the same embedding model | 0.5307 |
| Varvo, its default (bge-small-en-v1.5) | 0.6184 |

**Why A-MEM needs no model here.** In the published library, recall (`search_agentic`) is ChromaDB's top k over each note's text, then the notes linked from those, and its model can't change that ranking:
- `analyze_content` is never called, so notes get no keywords or tags from the model.
- Link evolution shows the model its neighbours as `memory index:<i>` and stores the indices it answers as links, but `search_agentic` looks links up by note id, so no link resolves.
- Neighbour updates change context and tags, which are not embedded.

A cosine top 10 over the same texts with the same model is therefore A-MEM's ranking, whatever model it is given (ChromaDB's L2 distance on unit vectors orders them the same).

With the same embedding model, Varvo finds 7.5 points more of the evidence: its keyword ranking, fused with meaning, finds names and dates the small model misses. Its default model adds 8.8 more.

This measures retrieval only, not A-MEM's answers. The A-MEM paper reports LoCoMo answer F1 from its own research code, which embeds the model's keywords and tags too. It is not this library, and isn't measured here.

## A plain hybrid baseline: LoCoMo retrieval (2027-01-01)

`bench/.venv/bin/python bench/hybrid_base.py`: is Varvo's gain over vector search more than any keyword + meaning fusion gives? On the same turns and bge-small embeddings, with flat exact search and no model call, this is the share of evidence turns in the top 10 over LoCoMo's 1,532 questions of categories 1-4:

| System | Evidence in top 10 | Against Varvo, questions better / worse |
| --- | --- | --- |
| Vector search (cosine) | 58.2% | 97 / 168 |
| BM25 (Okapi, over Varvo's tokenization) | 51.9% | 87 / 317 |
| BM25 + cosine, reciprocal rank fusion (k = 60, equal weights) | 60.3% | 60 / 108 |
| The same, meaning weighted 0.7 as Varvo's default | 61.4% | 26 / 44 (p = 0.04) |
| **Varvo** | **62.1%** | |

- **Most of Varvo's gain over vector search comes from fusing keywords with meaning.** That is what any hybrid search does, and a 30-line fusion gets within 0.7 points. Varvo is still slightly ahead of it (26 better, 44 worse).
- The 0.7 weight was chosen on this same set, so the fusion row gets the benefit of that tuning too.
- **The comparisons against Letta and A-MEM** are against meaning-only search, so they show hybrid against dense rather than something unique to Varvo.
- Where Varvo differs from a hybrid search is elsewhere: keyed facts and the walk (MemoryAgentBench multi-hop 65% against 18%), trust, exact delete, durability, and working in-process from disk.

## Observing conversations into keyed facts: LoCoMo answers (2027-01-01)

`python3 bench/run.py observe_qa 200 12000`: 200 LoCoMo questions (the same sample as above), each conversation kept by a `Memory` in two ways.

- **doc:** each session as parts, with `remember_document`.
- **observe:** the same parts, plus the facts the 7B pulls from each session, keyed with `Memory.observe`.

Both use the same recall (k = 100, best hits first up to 12,000 characters), the same Qwen2.5-7B reader and the same judge. M1, 16 GB.

| Run | doc | observe | Facts | observe better / worse |
| --- | --- | --- | --- | --- |
| First prompt (broad keys, such as "John \| family activities") | 38.0% | 41.5% | 2,514 | 24 / 17 |
| Keys only for properties with one value at a time | 40.5% | 41.5% | 3,121 | 18 / 16 |
| Also: the subject is a person, place or thing, never a date (the shipped prompt), fixed seed | 40.5% | 48.0% | 3,011 | 33 / 18 (p = 0.05) |
| The same, on 200 **other** questions (held out) | 39.5% | 40.0% | 3,011 | 23 / 22 |

- **On LoCoMo, `observe` is about the same as keeping the sessions as documents.** The prompt was changed three times while looking at the same 200 questions, and its best run there (+7.5 points) vanished on 200 questions it had not seen (+0.5). Treat the 48.0% as tuning to the sample, not a gain. LoCoMo asks about what was said, and the sessions already hold that.
- **Where keyed facts pay off is updates:** MemoryAgentBench's conflict resolution, above. `observe` is the way to get such keys from a conversation without writing them by hand.
- **Subjects must be entities.** Before the last change, the 7B sometimes used a date ("2023-08-09 | ...", 20 facts in one conversation) or a word like "project" as the subject, so unrelated facts could replace each other. Fragmentation of names ("Maya" against "Maya Chen") did not occur: each conversation's subjects were almost all its two speakers' first names.
- **The first prompt keyed too broadly.** A fact such as "John went hiking" replaced an earlier "John visited his parents" under the same key. The shipped prompt keys only properties that hold one value at a time, such as a home city, a job or a partner. Lists and one-time events are left unkeyed.
- **The doc baseline moved 2.5 points between two runs with the same prompts.** Each new store gets a random rotation seed for its int8 vectors. Two builds of the same conversation therefore rank hits differently from about the 17th onward: 22 of 24 questions differed, and with a fixed seed none did. To compare two setups, give every store the same seed (`rotation_seed` at create). Then the gap between them is not this noise.

## Cold open and cold recall without sudo (2026-12-27)

`bench/.venv/bin/python bench/run.py recall --cold-image`: the 221k bge-small sentences on a disk image (an APFS sparse image made with `hdiutil`, no sudo). Unmounting and mounting it again drops its files from the page cache, which `sudo purge` does for the whole machine. Before each of 30 queries the image is remounted, the store opened (timed apart) and one query timed. M1, 16 GB, macOS 26.6.2; 440 clusters.

| | Before (`recall_cold_image_before_2026-12-26.json`) | After (`recall_cold_image_tail_only_2026-12-27.json`) |
| --- | --- | --- |
| Open, nothing cached (typical / slowest) | 21.9 s / 30.6 s | **1.6 s** / 4.4 s |
| Recall after it, 12 clusters (typical / slowest) | 43.6 ms / 214 ms | 39.6 ms / 139 ms |
| Recall after it, 24 clusters | 50.3 ms / 311 ms | 48.9 ms / 64 ms |
| Open, warm | 0.4 s | 0.4 s |

**What it was.** An open read the whole segment each cluster's index ends in, twice: once for the cluster, once for the locator's catch-up. Yet the saved index already covered nearly all of it. A segment grows by small appends while every other cluster appends too, so its bytes are probably spread over the disk: a cold read of a 600 KB segment took about 20 ms, against about 1 ms for a file written in one go on the same image. Over 440 clusters, one after another, that made 22 s. The open now reads each segment's header and only the bytes past what the index or the locator covers; at 50k memories the cold open went from 4.3 s to 0.21 s.

**What remained of the 1.6 s** was many small cold reads per cluster (the cache file's header and index section, the segment's header and short tail), one cluster after another. Clusters now open in parallel threads, each from its own folder: typical **1.33 s**, slowest 1.5 s instead of 4.4 s (`recall_2026-12-27.json`, rerun; recall after it 36.7 and 43.2 ms at 12 and 24 clusters). Cold recall matches the `sudo purge` runs above (31–36 ms on 2026-11-27) within a few milliseconds plus the image's overhead.

**After the smaller files (2026-12-28,** `recall_2026-12-28.json`: packed keyword and word lists, compressed text; same 221k store rebuilt, same 30 queries). With fewer bytes to fetch from a cold disk, cold recall is about twice as fast: **19.0 ms** typical (29.7 slowest) at 12 clusters against 36.7, **24.3 ms** (31.0) at 24 against 43.2. The cold open went from 1.33 s to **1.12 s**. Warm recall and its quality are unchanged: recall@10 0.8998, 0.9244 and 0.9508 at 12, 16 and 24 clusters both days, in 2.39, 3.12 and 4.08 ms against 2.37, 3.15 and 4.18.

## Zep (Graphiti) baseline on a local model (2026-12-28)

**One whole conversation** (`graphiti_base_2026-12-28_c0_Qwen2.5-7B-Instruct-GGUF-Q4_K_M.json`): all 419 turns of LoCoMo conversation 0 stored, none failed, and its 150 questions (categories 1–4) scored, with the same model, server and settings as the pilot's best row below. Ingest took 52,924 s (14.7 h) over two sessions; Varvo stores the same turns in under a second plus their embeddings, with no language model.

| System | Evidence in top 10 |
| --- | --- |
| Graphiti, facts (its default search) | 0.553 |
| Graphiti, episodes | 0.304 |
| **Varvo (bge-small, default)** | **0.612** |

A local 7B model builds Graphiti's graph here, so this is a lower bound for Graphiti: a stronger model would likely extract better facts. It is one conversation of ten; the pilots below showed how much a small sample moves.

### Pilots

`bench/graphiti_base.py` runs Graphiti 1.0.1, Zep's open-source graph engine, on a free local model. Its graph is FalkorDB Lite (embedded), its embeddings bge-small-en-v1.5 (Varvo's default), and its telemetry is off. Each LoCoMo turn is one episode, named by its turn id and added in order. Each question's top 10 is mapped back to its turns and scored as Varvo's is: the share of evidence turns found. "Facts" is Graphiti's default search (facts, counted by the turns they came from, so it may count more than 10 turns); "episodes" is its top 10 turns themselves. Varvo runs on exactly the same turns and questions.

Pilot: the first 30 turns of conversation 0, whose 13 questions have their evidence in those turns. M1, 16 GB.

| Model serving Graphiti | Turns failed | Ingest | Graphiti, facts | Graphiti, episodes | Varvo |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B, mlx_lm.server, JSON schema in the prompt | 8 of 30 | 82 s a turn | 0.31 | 0.35 | 0.65 |
| Qwen3.5-9B, mlx_lm.server, thinking off | 26 of 30 | 66 s a turn | 0.04 | 0.04 | 0.65 |
| **Qwen2.5-7B Q4_K_M, llama.cpp, schema enforced while decoding** | **0 of 30** | 100 s a turn | **0.85** | **0.77** | 0.65 |

**Read with care.**
- With the schema only in the prompt, the local models often answer with the schema itself, and Graphiti drops that turn. A server that enforces the schema while decoding (llama.cpp) fixes that, and then Graphiti finds more of the evidence than Varvo on this pilot.
- 13 questions over 30 turns is far too few to rank the two. With 30 turns, a top 10 is a third of all turns.
- A second run on the whole conversation stopped itself after 37 turns (the script now stops storing below 4 GB free; macOS was also preparing an update): on the 16 questions whose evidence was stored, Graphiti facts 0.69, episodes 0.47, Varvo 0.66 (`graphiti_base_2026-12-27_c0_…GGUF-Q4_K_M.json`). The gap of the first pilot didn't hold; neither sample can rank them.
- **The swap was llama-server's, not the Mac's.** Its prompt cache in RAM grows to 8 GB by default (`--cache-ram`); Graphiti's long, similar prompts filled it, and the server grew to 9.2 GB, 8 GB of it compressed or swapped. With `--cache-ram 0` it stays near 1 GB and swap stays flat, and turns got faster (74 s against 100 s for the first ten).
- **Turns get slower as the graph grows:** 74 s each for the first 20, then 140–290 s by turn 50, as each new turn is compared with more of what is already stored. A whole conversation (419 turns) takes a day or more here. The script can stop and resume: `touch bench/data/STOP` ends a session after the current turn and scores the turns stored so far; the same command later goes on from there.
- Cost differs by orders of magnitude: Graphiti spends several model calls and about 100 s on each turn it stores on this machine. Varvo stores 30 turns in well under a second plus their embeddings, with no language model.

Graphiti needs its own environment (`uv venv -p 3.12 bench/data/venvs/graphiti` and `uv pip install "graphiti-core[falkordblite,sentence-transformers]==1.0.1"`) and llama.cpp (`brew install llama.cpp`). Run it with `bench/data/venvs/graphiti/bin/python bench/graphiti_base.py [conversation] [turns]`; its graph and the turns already stored are kept in `bench/data/graphiti/` (delete it to start again).

## Letta baseline: LoCoMo retrieval (2026-12-27)

`bench/letta_base.py` (`bench/results/letta_base_2026-12-27.json`) uses Letta's self-hosted server, `letta/letta:0.16.8`, the last release that ships it (later images are the Letta Code CLI, which uses Letta's hosted service). Each turn is one archival passage, tagged with its turn id. Each question is searched with Letta's archival search (`agents.passages.search`, the function behind its agents' `archival_memory_search` tool), top 10. Embeddings are bge-small-en-v1.5 for both systems, served to Letta by a small OpenAI-compatible endpoint on this machine. No language model is called. Telemetry stays off: the server sends only when Sentry or Datadog is configured. 1,532 questions, LoCoMo categories 1–4.

| System | Evidence in top 10 |
| --- | --- |
| A-MEM (all-MiniLM-L6-v2) | 0.4553 |
| Letta archival search (bge-small) | 0.5806 |
| **Varvo (bge-small, default)** | **0.6184** |

Letta's archival search ranks by embedding similarity alone, so with the same model it lands near plain vector search. Varvo's lead (3.8 points) comes from fusing exact words with meaning. Inserting the 5,882 turns through Letta's API took 596 s.

Not measured: Letta's agent loop, where a language model decides when and what to search. That needs a capable model (see the Graphiti pilot above for what a local 7B does to such systems).

## Many readers at once (2026-12-30)

Recall throughput against the number of readers. The store holds 100,000 memories (384 random dimensions, 12 keywords each) after one sleep. Each search is `search(text, vector, 10)` from Python, which lets go of the GIL. Every row runs for 4 s, all readers start together, and the page cache is warm. Threads share one store in one process. Guests are separate processes that each `join` the store, beside an owner that writes nothing.

| readers | M1, threads | M1, guests | Linux, threads | Linux, guests |
|---|---|---|---|---|
| 1 | 292/s, p50 3.4, p99 4.0 ms | 228/s, 3.8, 16.6 ms | 319/s, 3.2, 4.0 ms | 269/s, 3.3, 7.2 ms |
| 2 | 491/s, 4.0, 4.9 ms | 357/s, 4.9, 20.1 ms | 527/s, 3.7, 4.6 ms | 460/s, 4.2, 6.8 ms |
| 4 | 740/s, 5.3, 7.6 ms | 455/s, 7.3, 28.4 ms | 784/s, 5.2, 7.4 ms | 692/s, 5.7, 10.0 ms |
| 8 | 802/s, 9.2, 22.0 ms | 453/s, 13.9, 60.9 ms | 872/s, 8.2, 19.0 ms | 760/s, 10.4, 20.7 ms |
| 16 | 823/s, 15.5, 61.3 ms | 357/s, 26.5, 162 ms | 926/s, 17.4, 36.0 ms | 734/s, 20.5, 50.5 ms |

- **Machines:** an M1 (4 performance and 4 efficiency cores, macOS 26.6, APFS) and Linux in a Docker VM on the same Mac (8 vCPUs, ext4).
- **Threads stop scaling at the core count.** Past that, each search waits for a core.
- **Guests cost a refresh** at most once per group commit, to catch up with what the owner wrote. Each guest process also runs its own loader threads.
- **Before guests batched their uses**, 16 guests on the M1 made 48 searches a second. Each hit wrote its own access record. The owner applied them, and every guest then re-read all the cluster indexes.
- **Readers beside a writer:** with 4 reader threads and a writer adding about 87 memories a second, searches went from 708–751 to 537–656 a second, with p99 from 7.5–8.6 to 9.7–13.2 ms. No reader waited on a lock the writer held; the cost is the writer's CPU.
