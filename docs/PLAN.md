# Silt Build Plan

A fresh implementation of `SPEC.md`, built on macOS (APFS) and kept working on Linux. Each phase ends with an **exit test**. Don't start the next phase until it passes.

The earlier Python prototype covered phases 1–3 partly and some of 4. Its results are in `BENCHMARKS.md`. Use them as targets, not as code to copy.

## Phase 0: setup and language

- [x] Choose the core language. **Recommended: Rust.** Reasons: exact byte layouts, real threads for thread-per-shard, easy `fcntl` calls, no GC pauses in recall, and Python bindings via PyO3 for benchmarks. Python reached 19 ms per recall; compiled code should be several times faster.
- [x] Create the repo layout: `crates/silt-core`, `crates/silt-py`, `bench/`, `docs/`.
- [x] Set up `cargo test`, a format-test folder, and GitHub Actions running on macOS and Linux. (CI deferred by decision on 2026-11-23: no workflow yet. Tests run locally on macOS, and on Linux through Docker, see CLAUDE.md "Commands".)
- [x] Check that the name "silt" and the `.silt` extension are free on crates.io, PyPI and npm. If not, choose a package name now (the format name can stay). (2026-11-23: `silt` is taken on all three. Packages: `silt-core` on crates.io, `silt-memory` on PyPI and npm; all free that day. Format name and `.silt` stay.)

**Exit test:** an empty `cargo test` passes on both OSes in CI.

## Phase 1: format layer (no I/O)

- [x] Magic bytes, the 40-byte common header and its CRC.
- [x] The 160-byte version record header, the embedding block (float16, int8 + scale) and tagged body fields (critical < 0x4000, optional ≥ 0x4000).
- [x] The 48-byte small records: access, note, tombstone, pointer.
- [x] `scan_segment` with the torn-write rule.
- [x] UUIDv7, little-endian helpers, 8-byte alignment with zero padding.

**Exit test:**
- Every record kind round-trips.
- Flipping any single byte of any record, except zero padding, is detected. This test found two checksum gaps in the prototype.
- Cutting a segment at every byte offset keeps exactly the records before the cut.

## Phase 2: files, clusters, recovery, platform layer

- [x] Platform layer: `durable_sync` (F_FULLFSYNC on macOS), `sync_dir`, `prefetch`, `uncached`, `flock`, `atomic_replace`.
- [x] `MANIFEST` with its checksum line and `MANIFEST.bak` fallback.
- [x] Cluster folders, open/sealed segments, sealing at `seal_bytes`.
- [x] Index file, and rebuilding it from segments.
- [x] Open-time recovery: clean `tmp/`, recover open segments, rebuild missing caches.
- [x] **macOS fsync benchmark:** writes per second with plain `fsync` vs `F_FULLFSYNC`, per write vs grouped every 100 ms.

**Exit test:** delete every index and centroid file, reopen, and get the same store. Record the fsync numbers in `BENCHMARKS.md`.

## Phase 3: write and recall

- [x] Router: centroids in RAM, nearest = home, pointer within `boundary_margin` (0.01).
- [x] Initial clusters: k-means on a bulk load. Growth by splitting comes in Phase 6.
- [x] Recall: probe 24 (was 12, see SPEC #42), parallel sequential reads, embeddings first and bodies only for the top K, pointer follow-up.
- [x] Keyword index per cluster + BM25, and weighted RRF with `meaning_weight`.
- [x] Python binding with just enough for benchmarks: `open`, `write_many`, `write`, `recall`, `flush`.
- [x] **Benchmarks, using a modern embedding model** (this needs Hugging Face, which works on the Mac): recall@10 vs exact search, LoCoMo evidence retrieval, latency warm and cold (`sudo purge`).

**Exit test:** at 191k real sentences, recall@10 ≥ 0.90 at the default probe (12 when written; 24 since SPEC #42, because a modern model needs it). LoCoMo: the fused ranking is at least as good as BM25 alone. Re-set `meaning_weight` for the chosen model.

## Phase 4: writers, group commit, crash safety

- [x] Thread per shard; write queues; acknowledge after group commit.
- [x] Access-record queue from recall.
- [x] Agent clock (`clock.silt`): 30-minute idle cap, never runs backward.
- [x] **Crash tests:** kill -9 a writer at random times, 30+ runs. Zero acknowledged memories may be lost or wrong. Repeat on APFS.

**Exit test:** crash tests pass on macOS and Linux. Write speed is recorded for each durability mode.

## Phase 5: journal, rewrite on surprise, trust

- [x] Journal files: APPEND with full bytes, REPLACE_FILE, COMMIT; replay on open; idempotent apply.
- [x] Archive files.
- [x] Rewrite on surprise: fast path, a pluggable judge returning exactly one of three outcomes, and trust applied by the store.
- [x] Trust rules 1–6, provenance field, importance only at trust ≥ 2, pinned only at trust 3. (Rule 2, lowest trust for derived content, is applied where content is derived: fades and merges in Phase 6.)

**Exit test:**
- Kill during a journal transaction: after reopening, it is fully applied or fully absent.
- A trust-0 contradiction never changes a trust-3 memory; it becomes a note.

## Phase 6: sleep

- [x] Strength Bₑ from headers (Petrov hybrid). Test it against the exact form: within 0.03. (Holds for evenly spread uses; random uses show the same small bias but a typical error of 0.035, see SPEC #57.)
- [x] Fade to levels 1 and 2 with the `keep` field preserved, the old version archived, and the helper model pluggable (small local model by default). (Pluggable `Gister`; the built-in fallback is extractive until a local model is chosen in Phase 10.)
- [ ] Merge at level 3, same trust only.
- [x] Expire `cache` records.
- [ ] Split above 1,024 and merge below 64, through the journal.
- [x] Compact segments under half live.
- [x] Repair pointers.
- [ ] **Split on arrival:** grow from an empty store by splitting only, no up-front k-means.

**Exit test:**
- A store grown from empty by splitting reaches recall within 2 points of the k-means store.
- Disk use over a simulated year (on the agent clock) stays bounded with decay on.
- Kill during each sleep step loses nothing.

## Phase 7: locator, focus, other lookups

- [ ] Locator file: ids, exact words, cache keys, sessions. Rebuild it from indexes and the archive.
- [ ] Recall detail (from the archive), cache lookup, session replay.
- [ ] Focus file, max 64 entries.

**Exit test:** every lookup works after deleting the locator and reopening.

## Phase 8: several programs (owner and guests)

- [ ] `OWNER` lock and guest mode.
- [ ] Inbox files, drained at each group commit with a DRAIN entry and `.mark` file.
- [ ] Guests see their own writes at once; others see them after the next drain.
- [ ] Takeover when the owner dies.

**Exit test:**
- 4 guests + 1 owner writing at full speed: no lost or doubled memories, and the owner's recall latency rises less than 10%.
- Kill the owner mid-drain: a guest takes over, and nothing is applied twice.

## Phase 9: delete and model change

- [ ] Delete: tombstones, regenerating derived versions, rewriting the archive, compaction; finished within 24 hours.
- [ ] Changing the embedding model: build `clusters.next/` beside the old clusters, then switch in one journal transaction.

**Exit test:**
- After delete + sleep, the deleted text appears in no file in the store (grep the raw bytes).
- A model change killed at any point leaves a working store on the old or the new model.

## Phase 10: public benchmarks

- [ ] LongMemEval (S, then M), answer accuracy with an LLM.
- [ ] LoCoMo answer accuracy (not only retrieval).
- [ ] MemoryAgentBench (forgetting, conflicts).
- [ ] MemCut (deleted facts must not be recoverable).
- [ ] MemPoison (trust rules).
- [ ] Baselines: full context, plain vector RAG, Letta, A-MEM, Zep.

**Exit test:** a results table in `BENCHMARKS.md`, and every provisional value in the spec either confirmed or changed.

## Later (not v0.1)

Encryption at rest (v0.2), Windows, shared multi-agent stores, replication, a FUSE mount for inspection, the KV-cache extension.

## Open decisions to revisit after benchmarks

From the spec's Decisions table:

- Is a 30-minute idle cap right?
- Is the 0.5 importance boost right?
- float16 vs int8 embeddings.
- A local helper model vs the agent's main model.
- Do pointers earn their cost with a good embedding model?
- `meaning_weight` per model.
