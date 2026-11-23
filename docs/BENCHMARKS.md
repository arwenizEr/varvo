# Silt Benchmarks

Results from the first Python prototype (2026-11-23) and the plan for what to measure next. Use these numbers as **targets** for the new implementation.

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

| Data | Memories | Silt, 3 folders | LSH, 3 buckets |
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
| Silt meaning, 12 of 91 folders | 21% | 40% |
| Silt blend 50/50, 12 of 91 folders | 45% | 49% |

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

## To measure next (on the Mac)

1. ~~**F_FULLFSYNC cost**~~: done, see "macOS fsync cost".
2. **Cold recall on APFS** with `sudo purge`, vs warm.
3. **A modern embedding model** (from Hugging Face): recall@10, LoCoMo retrieval, re-set `meaning_weight`, decide on pointers.
4. **LongMemEval** S and M, and **LoCoMo answer accuracy**, with an LLM answering.
5. **Compiled recall speed** vs Python's 19 ms.
6. **Split on arrival** vs k-means up front.
7. **Sleep:** fade, merge and compaction speed; disk use over a simulated year; recall as memories fade.
8. **Guests:** inbox draining under load; the owner's recall latency with 4 guests writing.
9. **Crash tests on APFS**, including during journal transactions and sleep.
10. **float16 vs int8** embeddings: recall loss vs space saved.

## Sources

- NLTK corpora: https://github.com/nltk/nltk_data
- spaCy vectors (`en_core_web_md`, `en_core_web_lg`): https://github.com/explosion/spacy-models
- LoCoMo (Maharana et al., ACL 2024): https://github.com/snap-research/locomo
- WordLlama: https://github.com/dleemiller/WordLlama
