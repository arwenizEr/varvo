# Silt Architecture

How to build an implementation of `SPEC.md`. The spec says *what* is on disk and *what* each operation must do. This file says *how* the program is put together. If they disagree, the spec wins.

## The big picture

```
            agent / app
                 │  write, recall, detail, cache_get, replay, delete
                 ▼
 ┌──────────────── Store (library, in the agent's process) ─────────────────┐
 │  API layer ── trust checks, class rules, input limits                    │
 │      │                                                                   │
 │  Embedder (pluggable)        Helper model (pluggable: gist, judge)       │
 │      │                                                                   │
 │  Router ── centroids in RAM ── locator (ids, words, cache keys, sessions)│
 │      │                                                                   │
 │  Cluster writers (one thread per shard of clusters)                      │
 │      │   append records, group commit, access queue                      │
 │  Recall engine ── parallel sequential reads, BM25, fusion, scoring       │
 │  Journal ── multi-file changes (rewrite, split, merge, delete, drain)    │
 │  Sleep worker ── fade, merge, expire, split, compact, repair pointers    │
 │  Inbox drainer ── applies guests' queued writes every group commit       │
 │  Platform layer ── F_FULLFSYNC / fdatasync, F_RDADVISE / fadvise, flock  │
 └──────────────────────────────────────────────────────────────────────────┘
                 │
                 ▼
   <store>/  MANIFEST  centroids.silt  locator.silt  focus.silt  clock.silt
             clusters/cNNNNNNNN/sNNNNNNNN.silt + index.silt
             journal/  archive/  inbox/  tmp/
```

Silt is a **library**, not a server. It runs inside the agent's process. Other programs on the same machine open the same store as **guests** (see "Several programs").

## Components

### 1. Format layer (`format/`)

Pure functions, no I/O. They encode and decode every byte layout in the spec.

- Common header (40 B), version record header (160 B), small records (48 B: access, note, tombstone, pointer), tagged body fields, index/centroids/focus/clock/locator/journal/inbox/archive files.
- CRC32C over the exact byte ranges in the spec. Padding must be zero.
- `scan_segment(bytes)` returns valid records, stopping at the first torn or bad record (the torn-write rule).
- Unknown optional tags (≥ 0x4000) are kept and skipped. Unknown critical tags (< 0x4000) make the record unreadable.

This layer is the easiest to test and the most important to get right. Build it first.

### 2. Platform layer (`os_io/`)

The only code that makes system calls that differ between macOS and Linux.

| Function | macOS | Linux |
| --- | --- | --- |
| `durable_sync(fd)` | `fcntl(F_FULLFSYNC)` | `fdatasync` |
| `sync_dir(path)` | open dir + `F_FULLFSYNC` | open dir + `fsync` |
| `prefetch(fd, off, len)` | `F_RDADVISE` | `posix_fadvise(WILLNEED)` |
| `uncached(fd)` | `F_NOCACHE` | `posix_fadvise(DONTNEED)` |
| `lock_exclusive / try_lock` | `flock` | `flock` |
| `atomic_replace(tmp, final)` | write, sync, `rename`, sync both dirs | same |

**Note on macOS:** `F_FULLFSYNC` is much slower than `fsync` because it flushes the drive's own cache. That is why group commit is the default. Measuring it is Phase 2 of the plan.

### 3. Store files and recovery (`store/`)

- **Open:** read and check `MANIFEST` (fall back to `MANIFEST.bak`), clean `tmp/`, replay the journal, recover each cluster's open segment, load centroids and the locator (rebuild either if missing or bad), load the clock.
- **Cluster:** owns its folder, its `LOCK`, one open segment and its index. It appends records with `pwrite` at the end, and seals at `seal_bytes`.
- **Rebuilds:** index from segments, centroids from headers, locator from indexes and archive. Write these first. They are also the repair tools.

### 4. Router

- **Centroids** for all clusters live in RAM: a dense `f32` matrix, a few MB even at 1M memories.
- **Write routing:** nearest centroid = home. If the second-nearest is within `boundary_margin` (0.01), also write a pointer there.
- **Recall routing:** the top `probe` (24) centroids, plus the clusters the locator lists for exact terms in the cue (names, numbers, codes).
- The centroid of a cluster is updated in RAM as a running mean on every write and saved during sleep.

### 5. Writers and group commit

- **Thread per shard.** Clusters are split into N shards (N = CPU cores, default). Each shard thread owns its clusters' locks and open segments, so no two threads write one cluster. This is the spec's "one writer per cluster".
- Writes go to the owning shard's queue. The shard appends at once, so readers can see the record. It acknowledges after the next group commit (every `group_commit_ms` = 100 ms): one `durable_sync` per dirty segment, then all waiting callers return.
- **Access records** from recalls go into the same queues. They are not waited on, and losing them in a crash is allowed, so they never start a group commit of their own: they become durable with the next acknowledged write to their cluster, or at a flush.
- The agent never blocks on a fsync unless it asks for a durable write. Then it waits at most about 100 ms.

### 6. Recall engine

1. Embed the cue (caller-supplied embedder).
2. The router picks clusters.
3. Read each chosen cluster's live segments **in parallel, one sequential `pread` each**. Use only the embeddings at first: the index gives record offsets, so bodies are read only for the final top K.
4. Follow matching pointers to their home records.
5. **Meaning ranking:** score = cosine + 0.3 × σ(Bₑ + 5.5).
6. **Keyword ranking:** BM25 over the per-cluster term lists for the same clusters, plus locator hits.
7. **Fuse** with weighted reciprocal rank fusion: `meaning_weight` (0.7 default) for meaning, the rest for keywords. On LoCoMo with bge-small, fusion found 62% of answer turns, against 52% for BM25 and 59% for meaning alone.
8. Return the top K with trust levels. Queue access records, update `focus`, and send a prefetch hint for the next clusters.

Recall never writes to a segment and never takes a file lock. It copies each cluster's index data under a short in-RAM read lock and reads files without it; writers never fsync while holding that lock.

### 7. Journal

Write-ahead log for anything touching more than one file: a contradicting rewrite (new version + archive), splits, merges, compaction, delete, guest drains, model change.

- Entries carry the full bytes they will append (APPEND), or the file they replace (REPLACE_FILE), and end with COMMIT.
- Order: write the entries → durable_sync the journal → apply → mark applied.
- On open, committed but unapplied transactions are re-applied (all steps are idempotent). Uncommitted ones are dropped.
- A rewrite runs as a job on its cluster's shard thread, so no other append can take the journaled offset. One store-wide lock covers the journal and the archive for the length of a transaction; rewrites are rare, so they simply queue behind each other.

### 8. Strength and clock

- The **agent clock** lives in `clock.silt`. Each use adds `min(wall gap, 30 min)`. It never runs backward.
- Strength Bₑ is computed from the header alone (count, first time, 3 latest times) with Petrov's hybrid formula, plus 0.5 × importance.
- Level thresholds −5.1 / −5.9 / −6.6 give level 1 (trimmed), 2 (gist) and 3 (merged).

### 9. Sleep worker

Runs when the agent is idle, one cluster at a time, inside that cluster's shard thread so it never fights a writer. Steps, in order: flush access records → fade → merge (same trust only) → expire caches → split above 1,024 → merge clusters below 64 → compact segments under half live → repair pointers → atomic-replace the index, centroids and locator.

Gisting and merging call the **helper model** (small local model by default). Batch the calls, and never hold the store lock while waiting for a model.

### 10. Rewrite on surprise

Input: memory M and new information C.

- Fast path: same text or cosine distance < 0.02 → consistent.
- Otherwise a judge model returns exactly one of consistent / adds / contradicts.
- **The store, not the judge, applies trust.** Contradicts with C.trust ≥ M.trust → new version through the journal. Lower trust → a note marking the conflict.

### 11. Several programs: owner and guests

- The first program to lock `<store>/OWNER` is the **owner**. It is the only one that writes clusters, runs sleep and the journal.
- **Guests** read files directly with no locks. They embed their own writes, append them to `inbox/<guest id>.silt` and fsync. The write is then durable. Guests also search their own inbox, so they see their own writes at once.
- The owner **drains** inboxes at every group commit in one journal transaction, with a DRAIN entry and a `.mark` file, so nothing is applied twice.
- If the owner dies, the OS releases its lock, and the next guest takes over after recovery.
- Nobody blocks anybody. Other programs see a guest's write after at most about 0.1 s.

## Data flow examples

**Write "User prefers tea" (trust 3):**
API checks size and class → embed → router: home c00000412, a second cluster within margin → shard thread appends the version record to c00000412 and a pointer to c00000077 → the next group commit fsyncs both → the caller gets the id → the locator and running centroid are updated in RAM.

**Recall "what does the user drink?":**
embed → 12 nearest clusters + locator hits for "drink" → parallel reads → meaning and BM25 rankings → fused → top 10 returned with trust → access records queued → focus updated.

**Contradiction "User now prefers coffee" (trust 3):**
recall finds M → the judge says contradicts → C.trust 3 ≥ M.trust 3 → journal transaction: append the new version (prev_version_id = M), archive M's old version, COMMIT → apply.

## Why these choices

| Choice | Reason |
| --- | --- |
| Balanced k-means clusters, not LSH | LSH split 84% of same-topic pairs at 12 bits. On real sentences, clusters found 91% of the true top 10 against LSH's 26–30% |
| Probe 24 clusters | With bge-small on 221k sentences, 12 found 84% and 24 found 91% of the true top 10 (word vectors had reached 91% at 12) |
| Pack files per cluster, not one file per memory | Small blobs are faster and smaller in one file (SQLite measurements); one recall becomes one sequential read |
| Keyword index required | BM25 beat meaning search on LoCoMo with both word vectors and a trained model |
| Split at 1,024 | Cut the slowest 1% of recalls at 1M memories from 50 to 35 ms |
| Pointer margin 0.01 | 0.02 gave 32% more records for under 1 point of recall |
| Group commit 100 ms | 13× faster than a fsync per write on Linux; expected to matter more with F_FULLFSYNC |
| Agent clock | A store left alone for months comes back as it was |
| Library + inbox guests | Many programs at once without a server, without blocking the agent |

### Why no mmap

Databases that relied on `mmap` hit correctness and stall problems: page faults block threads, and errors arrive as signals (Crotty, Leis & Pavlo, CIDR 2022). Silt uses `pread`/`pwrite` and lets the OS page cache do the caching, steered with prefetch hints.

## Not in v0.1

KV cache, replication across machines, encryption at rest (v0.2), Windows, shared multi-agent stores, a FUSE mount for inspection.
