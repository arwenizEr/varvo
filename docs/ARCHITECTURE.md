# Varvo Architecture

How Varvo is put together: its components, threads, data flow and design choices.

Parts marked **(not built yet)** are designed but not in the code.

## The big picture

```
            agent / app
                 │  write, recall, rewrite_on_surprise, sleep
                 ▼
 ┌──────────────── Store (library, in the agent's process) ─────────────────┐
 │  API layer ── input limits, trust rules, class rules                     │
 │      │                                                                   │
 │  Embedder (yours)            Helper models (yours: Gister, Judge)        │
 │      │                                                                   │
 │  Router ── centroids in RAM ── locator (ids, words, cache keys)         │
 │      │                                                                   │
 │  Shard writers (one thread per shard of clusters)                        │
 │      │   append records, group commit, access records                    │
 │  Recall engine ── vectors files or segment reads, strength, BM25, fusion │
 │  Journal + archive ── rewrites, fades, merges, compaction, split, merge  │
 │  Sleep ── fade, merge, expire, split, merge clusters, compact, pointers  │
 │  Platform layer ── F_FULLFSYNC / fdatasync, F_RDADVISE / fadvise, flock  │
 └──────────────────────────────────────────────────────────────────────────┘
                 │
                 ▼
   <store>/  MANIFEST(.bak)  centroids.vv  locator.vv  places.vv  words.vv  focus.vv  clock.vv  purge.vv  checked.vv  OWNER  inbox/
             clusters/cNNNNNNNN/sNNNNNNNN.vv + cache.vv (index, vectors, terms)
             journal/  archive/  tmp/  tokens/tNNNNNNNN.vv (a reranker's token vectors, a cache)  kv/k<memory id>.vv, kv/p<key hash>.vv (a reader's KV caches)
```

Varvo is a **library**, not a server. It runs inside the agent's process. The caller supplies embeddings, and optionally helper models for shortening, merging and judging.

## Components

### 1. Format layer (`format/`)

Pure functions, no I/O. They encode and decode every byte layout of the format.

- Common header (40 B), version record header (160 B), small records (48 B: access, note, tombstone, pointer; a pointer may be followed by a copy of its memory's embedding, and a bare one reads it from its home), tagged body fields (a text of 128 bytes or more stored as one zstd frame, level 1, when that saves an eighth: half the bytes on SciFact, 3 µs to read back; `format::packed_text`, which `files_holding` also uses to look for a purged text), embeddings (float16, int8 + scale). New stores rotate every embedding before storing it (random signs, a permutation and a Hadamard transform per block of 128, from the seed in `MANIFEST`), and rotate each cue the same way at recall: one function, `Store::stored_space`, at the four ways in (write, bulk write, rewrite on surprise, recall), plus the model change's re-embedding.
- Segment header and seal footer; index, centroids and clock files; journal entries; archive blocks (zstd).
- CRC32C over the exact byte ranges of each layout. Padding must be zero.
- `scan_segment` returns the valid records by the torn-write rule. At a bad record it looks ahead, on 8-byte boundaries, for a valid frame: with none, the bad record starts a torn tail (a crash's unfinished write) and reading stops; with one, the bad record is damage, listed in `Scan.damaged`, and reading resumes there. A record whose checksums pass but whose content is invalid makes the segment an error.
- Unknown optional body tags (≥ 0x4000) are kept. Unknown critical tags (< 0x4000) make the record unreadable.

### 2. Platform layer (`os_io`)

The only code that makes system calls that differ between macOS and Linux.

| Function | macOS | Linux |
| --- | --- | --- |
| `durable_sync(file)` | `fcntl(F_FULLFSYNC)` | `fdatasync` |
| `sync_dir(path)` | open dir + `F_FULLFSYNC` | open dir + `fsync` |
| `uncached(file)` | `F_NOCACHE` | `posix_fadvise(DONTNEED)` |
| `try_lock(file)` | `flock` | `flock` |
| `atomic_replace(tmp_dir, final, bytes)` | write, sync, `rename`, sync both dirs | same |
| `replace_unflushed(tmp_dir, final, bytes)` | write, `fsync`, `rename`; the caller flushes later | write, `fdatasync`, `rename` |
| `durable_sync_all(files)` | `fsync` each, one `F_FULLFSYNC` | `fdatasync` each |

`F_FULLFSYNC` flushes the drive's own cache and is much slower than `fsync` (293 against 34,611 writes/s per write on an M1). That is why writes are grouped; see BENCHMARKS.md.

### 3. Store files and recovery (`store`, `journal`)

Opening a store, in order:

1. Take `<store>/LOCK` (one writing program at a time).
2. Read `MANIFEST`, falling back to `MANIFEST.bak` and repairing whichever is bad.
3. Replay the journal: redo committed transactions that were not applied, delete what uncommitted ones created, then delete the journal files.
4. Clean `tmp/`.
5. Open each cluster, several at once on threads (each reads only its own folder): load its index, then read its segments only past what the index covers (`os_io::read_once_tail`, a header and a tail; the bytes before were durable when the index was saved, and a segment grown by small appends is scattered on disk, so reading it whole made a cold open of 221k memories take 22 s). Cut a torn tail off its open segment (only a tail with nothing valid after it); copy any damaged stretch it read past to `damaged/` and list it in the cluster's report (`Store::damaged`). Rebuild the index from whole segments if it is missing, damaged, ahead of the data, or points into a retired segment. The locator catches up the same way, past what it covered; as while running, its file is rewritten only once the records past it are worth it (`segments.cache_rewrite_share`), so a few access records left by a recall don't rewrite it at every open.
6. Load the centroids (rebuilt if missing) and the agent clock (restarted from the newest record if lost).
7. Find the archive's valid end; start one writer thread per shard.

Indexes, centroids and the clock are caches. They are written by atomic replace at the end of each sleep and on close.

### 4. Router

- Each cluster keeps its centroid in RAM as a running mean of its live memories.
- **Write routing:** the nearest centroid is the memory's home. A pointer record goes to one more cluster, picked among the 8 nearest by SOAR's rule (`memory::spill_pick`): the one whose offset from the memory runs most across the home's. The bulk load picks it for every row in parallel (`spill_assign`), and pointer repair at sleep uses the same function, so the two agree. Stores without `spill_weight` keep the `boundary_margin` rule.
- **Bulk load:** `write_many` into an empty store first splits the memories into clusters of about `target_records` by spherical k-means.
- **Recall routing:** the `probe` nearest centroids (16 by default).
- The next cluster number never goes below `MANIFEST`'s `clusters.next_no`, so a retired number is never handed out again.

### 5. Writers and group commit

- **Thread per shard.** Cluster `n` belongs to shard `n % cores`. Only that thread appends to the cluster: one writer per cluster.
- `Store::append` and `Store::write` queue a record and return a `Pending`. The shard appends at once, so readers can see the record, and resolves the `Pending` after the next group commit: one `durable_sync_all` over its dirty open segments (on macOS a plain fsync each and one drive flush; on Linux `fdatasync` each). Writes nobody waits on are committed at most `group_commit_ms` (100 ms by default) after the first of them. Waiting on a `Pending` sends its shard a hurry job, queued behind the appends it waits for: the shard first takes every job already queued, then commits at once. So one writer waiting on each write pays one sync (3.5 ms on an M1, 0.4 ms on Linux in Docker) instead of the rest of a window, and writers on other threads, whose appends queued during that sync, share the next one: 8 threads waiting on each write reach 2,093 writes/s on the M1 and 10,660 on Linux, at about one sync per eight writes. Before, every hurried commit waited for the window, which capped them at 71 and 74. The `Pending` holds the shard's channel weakly, so an unresolved one never keeps a closed store's writer alive.
- A cluster's three caches (index, vectors, terms) are sections of one `cache.vv`, written in one atomic replace, so they always describe the same records. Recall opens it once per cluster (`ClusterCache`) and reads each section from that handle: at 100k memories, 3 opens fewer per cluster, 48 per recall. A damaged vectors or terms section marks the cluster, and the next save writes the file again.
- A cluster's index entries are not held in RAM (`entries::Entries`). Scans of a cluster (recall, sleep, compaction) read the index section of its `cache.vv` whole through the page cache. One memory's entry (a write, a use, a lookup) comes from a binary search over the file's sorted entries. A new memory reads nothing, as in the locator: its id is later than the file's last, read at the first search and kept until the file is written again. A guest, whose owner may rewrite the file under it, finds an entry the file gained only once it has caught up to that record, at its next refresh. RAM holds only the entries changed since the file was written, and writing the caches clears them. After a reopen, "every memory needs its pointers checked" is one flag, not a list of every id.
- The locator's word lists live in `words.vv`, in the same hashed layout as `terms.vv` (cluster numbers as varint gaps, 8-byte slots up to three quarters full; the older layouts still read) and read through one shared lookup (`store::hashed_list`). Recall opens it once per cue. RAM holds only the words noted since it was written, or all of them right after a rebuild (`words_all`), when the next save replaces the file instead of adding to it.
- **Open holds no store-wide structure:** it checks `words.vv` and `places.vv` whole but streamed (`locator::words_check`, `locator::places_head`), holding a 4-byte digest of each of `words.vv`'s slots (allocated once, from its header) and a 1 MiB buffer of rows, and it scans the clusters' indexes for pinned memories and the newest time one cluster at a time. A save that finds a row or list damaged since rebuilds the locator from the records instead of failing.
- The locator's per-memory map lives in `places.vv`: fixed 36-byte rows sorted by id, each checksummed, found by binary search (`locator::file_place`). RAM holds only the memories noted since it was written, in a tree (a rebuild or a compaction notes them in no id order, and a sorted table shifted its rows for each), merged into the file's rows by one sort at save. A new memory reads nothing: its id is later than the file's last, which is kept when the file is opened or written. If a row fails to read while a record is noted, the locator is marked and the next save rebuilds it from the records instead of merging.
- Replaying records cluster by cluster is not their write order, so after catching up or rebuilding, each memory replayed takes its home and pointer from the clusters' indexes (`locator::settle`). Before this, a rebuilt locator lost the pointer of a memory that had moved or whose pointer was added back.
- New segments and seal footers are made durable outside the cluster's lock, so a reader never waits for a writer's fsync.
- Each open segment remembers how far this process has fsynced it. A group commit or a transaction's pre-journal fsync is skipped for a segment with nothing appended since. The pause before sleep's maintenance has just made every append durable, so the transactions after it no longer fsync the same files again. A segment opened at startup counts as not yet fsynced.
- **Uses** from recall (or from `used`) are sent to the cluster's writer, which counts each one in the index at once (so strength sees it) and holds it in a per-cluster buffer. The buffer is written as access records in a batch, per memory its three newest uses with the oldest carrying the rest as a count, without applying them again: at flush and close, before a maintenance pause or a rewrite, and once it holds more than 4,096 memories. Losing them in a crash is allowed, so they never start a group commit of their own; they become durable with the next commit of their cluster, or at a flush.
- If a committed transaction fails to apply, the store refuses every further write until it is reopened and recovery has finished it.

### 6. Recall engine

1. The router picks the `probe` nearest clusters.
2. The clusters are shared, in order, among worker threads: the cores divided by the recalls running in the process at that moment (`memory::Running`), so concurrent readers don't each start one per core; with one worker, the caller's thread reads them and nothing is spawned. On an M1 with 100k memories, 8 reader threads went from 746 to 809 searches a second, and p99 from 29 to 20 ms (with the index section decoded into a table sized up front). For each, its index is copied under a short read lock, then the first of these that applies:
   - **vectors file**: one read of the vectors section of `cache.vv`, which holds every live entry's embedding and norm as of the last sleep or close, in the records' int8, or with `recall.vector_bits` 4 in four bits (`format::int4`, scanned by `dot_i4`); then, after the clusters are merged, the best `recall.rescore` candidates are scored again from their own records' embeddings (`Store::rescore`, reading only the embedding; a bare pointer's from its home's record, through the home's files and entries already open when this recall read that cluster too, as for a pointer hit's text), and so is every hit, so a reported similarity is always exact. A cache rebuild takes a bare pointer's row from its home's record too, and a bare pointer still in a segment's tail (a write's pointer, or a crash between sleep's appends and its save) is scored from its home, unless this recall reads that home too, where the memory is scored anyway. A new version of a memory (`Store::rewrite`) appends a fresh bare pointer where the memory has one, so the saved row, built from the old version, no longer counts. A row counts only if the index entry still points at its record; entries written since are taken from their segments, each read once. The worker then reads every text keyword search may need from the cluster (the memories holding a cue term that is not in over half of them), so on a cold disk these small reads run in parallel across clusters. The hits' texts are read one record at a time, and a record that compaction moved is read where it is now;
   - **whole segments**, read without the lock, when the file is missing, damaged, or for another cluster or model, or when cue terms would need more than 64 texts from the cluster that are neither counted in its terms file nor in the segment tails the vectors read brought in (texts written since the last save are in those tails, so they cost nothing).

   Varvo keeps no vectors in RAM of its own: what stays in memory is the OS page cache's choice, as for every other file. Sleep's scans and the rebuilds on open read segments with the don't-cache hint (`os_io::read_once`), so they don't push the vectors files out.
3. **Meaning ranking:** similarity + `strength_weight` × σ(Bₑ + `strength_offset`); the weight is 0 by default, so similarity alone unless a store sets one. A memory read only through a pointer gets its strength from its home cluster, looked up only if it could still reach the top k.
4. **Keyword ranking:** BM25 over the clusters' keyword lists. Each cue word's list is looked up in the terms section of the cluster's `cache.vv` (one 4 KB slot block and one list read, through the page cache) and joined with the words of versions indexed since; a listed memory counts only while its index entry still points at the listed version, so the answer is exact even for a guest reading a file the owner rewrote. If the file is missing or damaged, the cluster's current versions are read instead, and the cluster is marked so the next sleep or close writes the file again. No cluster's word lists stay in RAM. The file also keeps each listed version's token count and each word's occurrences, so those memories are ranked without reading their text. A list stores each memory as two varints, its gap from the previous entry number and its occurrences, usually two bytes against eight in the older fixed layout (file type 11, still read), and the slots may be three quarters full. A slot is 8 bytes, the word's hash's low 32 bits and its list's offset (file type 20; 16-byte slots with the list's length in 17, still read): each list starts with its own varint length, so the lookup reads the first 128 bytes, which hold most lists whole, and reads again only for a longer one. A hash match counts only if the list's word is the same bytes; only memories written since the file need their text. Each worker reads the texts that hold a cue word and keeps only their length and cue-word counts; the main thread does the arithmetic, and only the hits returned read their text again.
5. **Fusion:** weighted reciprocal rank fusion; `meaning_weight` (0.7) for meaning, the rest for keywords.
6. A memory merged into another (level 3, empty text, a link) is replaced by the merged memory; each memory appears once.
7. One access record is queued per returned memory, unless `strength.recall_counts` is off; then only `used(ids)`, a detail read and a confirming update queue one.

If compaction or a split retired a segment or cluster after the copy, the reader copies the index again, or skips a cluster that no longer exists.

A cue term held by at most `recall.exact_term_clusters` clusters (a name, a number, a code) adds the clusters the locator lists for it. A filter naming a file's kind (`image`) adds the `probe` nearest clusters holding that kind's `kind:` term, also from the locator's words: a text cue's nearest clusters hold texts. Returned memories go into focus.

Maps keyed by memory id use a cheap hash with a per-process key (ids are UUIDv7, so their last 8 bytes are random). SipHash, the default, was a fifth of recall's time.

**No prefetch hints.** Asking the disk for every picked cluster's whole `cache.vv` at once (`F_RDADVISE` / `WILLNEED`) before the workers start was measured and dropped (2026-12-28, 221k memories, cold disk image): cold recall went from 19.2 to 20.9 ms at 12 clusters and from 25.0 to 28.7 ms at 24, and warm recall from 2.41 to 2.60 ms. The hint also fetches the keyword sections recall mostly skips, and the workers already read their clusters in parallel.

### 7. Journal and archive

A write-ahead log for any change that touches more than one file: rewrites, fades, merges, compaction, cluster splits and merges.

- Order: sync the open segments involved → BEGIN, the steps, COMMIT → sync the journal → apply → sync → APPLIED. Inputs (for example record sizes) are checked before COMMIT.
- APPEND entries carry the record's full bytes; ARCHIVE entries carry the whole compressed block, so redo never depends on the compressor.
- Recovery refuses journal paths outside the store.
- One store-wide lock covers the journal and the archive for the length of a transaction.
- The archive holds zstd blocks of records as they were in their segment, versions without their embedding: archived versions are only fetched by id, never by meaning. A journal file is replaced once it is fully applied and larger than `seal_bytes`.

### 8. Locator and focus

- The **locator**: each memory's home, pointer cluster and archived versions (with their level; on disk in `places.vv`), each term's clusters (on disk in `words.vv`), each cache key's memory. A session is not in it: each version with a session has the term `session:<n>`, taken from its header, in its cluster's terms and in `words.vv`, and `replay` finds it like an exact word (`Store::with_term`). Every append and every archive block updates it as it is written.
- It is saved with the other caches, with how far it had read each cluster and the archive. On open it reads only what came after; if its file is lost it reads every segment and the archive.
- It powers `current`, `recall_detail`, `cache_get`, `answer_get`, `get_state`, `replay` and exact terms in recall. `answer_get` then checks each cited source's current version, one locator lookup per source.
- **Context assembly** (`lookups::assemble_context`) puts every pinned memory still live in focus, in id order, as `[trust N] text` lines, then packs recall's hits into the rest of the budget. A pinned-class write is pinned in focus at once, not only at the next open. The stable part's bytes depend only on the pinned memories' versions, so the prompt prefix stays cacheable.
- **Focus** holds up to `focus.max_entries` memories; recall adds what it returns, and the weakest entries that are not pinned are dropped. Each member is scored once per recall, its entry read through one open per home cluster, and its home comes from a small map of what recall last saw (`focus_homes`, at most the focus size), so ranking focus reads no `places.vv` row. Pinned-class memories are added back on open.

### 9. Strength and clock

- The **agent clock** moves only while the store is used: each use adds the wall gap, at most `idle_cap_seconds`. It never runs backward.
- Strength is ACT-R base-level activation from the header alone (use count, creation time, three latest uses), with Petrov's approximation, plus `importance_boost` × importance. Creation counts as the first use.
- Level thresholds (−5.1 / −5.9 / −6.6) give level 1 (trimmed), 2 (gist) and 3 (merged).

### 10. Sleep

`Store::sleep(gister)` runs these steps:

1. Flush queued access records.
2. **Expire:** a `cache` memory past `expires_at` gets a tombstone; all of them share one group commit.
3. **Fade:** only with a gister whose `fades()` is true; the built-in `Keep` (the Python and MCP default) skips fading and merging. Due fades are gathered from every cluster that qualifies, then, for a model helper (`is_model()`), sorted most-used first and admitted while their input fits `helper_model.max_tokens_per_sleep`; one turned away makes the merges wait too (`Budget` in `sleep.rs`). A `normal` or `episode` memory whose strength crossed a threshold gets a shorter version (level 1 or 2). The helper writes them first; then the fades go into journal transactions of at most `sleep.max_per_pause` (1,000), clusters in order, each under its own pause, with the old versions archived (one commit and one sync per file a transaction touches). `keep` strings always survive. A cluster's fades wait for `sleep.fade_batch` (8) due memories, or until one is `sleep.fade_slack` below the first threshold past its level: each cluster changed costs a sync of its segment, so a sleep touches fewer clusters. The check runs before the helper is asked, so waiting costs no model call.
4. **Plan merges** (writers still running): gists below the third threshold are grouped by trust and `merge_similarity`, and the helper writes each group's text.
5. **Pause the writers, one step or one bounded unit at a time** (appends queue; recall keeps running; one pause at a time; writes queued during a pause are made durable before the next). Before 2026-11-25 one pause covered all of this, and a durable write could wait the whole sleep (12 s on a 100k store); now it waits for one unit, at most about a second. A record queued for a cluster that a split or merge retired meanwhile is sent on to its memory's home, from the locator, or for a new memory to the nearest cluster; a stray spill pointer is dropped (a missing one is harmless):
   - purge what was deleted since the last sleep (see Delete below);
   - apply every merge plan that is still current, in transactions of at most `sleep.max_per_pause`: one merged memory, a final empty version per member, members' gists archived;
   - split clusters above `split_at` by k-means, and merge clusters below `merge_below` into their nearest neighbour, one cluster per pause (the sizes are checked first without a pause, so clusters that stay as they are cost nothing);
   - compact segments under `compact_below`, one segment per pause, in clusters written to since the last sleep (elsewhere nothing changed): sealed segments, and the open one once it is at least `compact_open_bytes` (sealed first);
   - repair pointers: memories indexed since the last sleep get pointers computed (after an open, those past each cluster's point in `checked.vv`, which sleep deletes before it changes a cluster and writes after the pointers are applied; with no point, or one checked under another `boundary_margin` or `spill_weight`, all of them); the plan runs its clusters on several threads and puts their results back in cluster order; a pointer is looked up in its home only if that home has had anything appended since its check, or has memories to check, since no memory can otherwise have left it, and so does every memory of the 9 clusters nearest each cluster this sleep's splits and merges created or removed (`check_neighbours`): their candidate clusters changed; a split or merge also marks, in their homes, the memories whose pointers the removed cluster held, since those pointers go with it (`recheck_pointed`); every existing pointer is checked against its home. The check reads with the writers running (`pointer_plan`). It works one cluster at a time and holds only that cluster's work: the cluster's pointers, each checked against its memory's home (retired if the memory is gone there or, when checked, no longer wants a pointer here), and the cluster's checked memories, each looking up whether the pointer it wants exists. Nothing store-wide is kept: a checked memory's pointer is decided from both ends, at the cost of ranking centroids twice for it. The plan is small changes per cluster, never records or vectors; each cluster's records are built and appended in its own pause (`apply_pointers`), reading each new pointer's memory back from its home and skipping one whose version has moved since; a pointer goes in bare, without a copy of the embedding, when this sleep's save rewrites that cluster's cache (`Cluster::cache_due`), since its vectors row is then built from the home's record at once; elsewhere it keeps the copy, as a bare pointer is too small to bring a rewrite on and one left in a tail would cost recall a read of its home (a write's pointer is bare all the same: writes since the last save are few); the appended files are made durable together (`os_io::durable_sync_all`: on macOS an `fsync` each, then one `F_FULLFSYNC` that flushes the drive's cache for all of them) before `checked.vv` is written, and only the changed-since marks it saw are cleared, so a memory written meanwhile is checked next time. A pointer planned from a view a write has since changed is harmless, and the next sleep repairs it;
   - write the caches that are worth writing, one cluster per pause, then the store-wide files in one more (a pause first makes every append durable, so no cache covers a record a crash could lose): a cluster's `cache.vv` (index, vectors and terms in one replace; the cluster caches of one save are flushed to the drive together, one `F_FULLFSYNC` on macOS, before `centroids.vv` is written: a power cut before that can leave one torn, its checksum fails, and open reads that cluster's segments instead; once written, the words held in RAM since are dropped) and its centroid together, once the bytes written to it since they were saved reach `segments.cache_rewrite_share` (0.25) of its segments, or after a compaction retired one of its segments; and, once the bytes waiting in clusters the share rule leaves alone pass `segments.cache_unsaved_mb` (16) over the whole store, the clusters with the largest share of new data until that sum is below half; the locator by the share rule over the whole store. Each rewrite is paid for by that much new data, so cache writes stay a fixed multiple of the data rather than growing with the store. In between, an index catches up on open from the records after its covered point, and recall reads the records newer than a vectors file from the tail of their segments. The clock is always written. `centroids.vv` and focus are read first and left alone when unchanged: reading a few KB costs far less than a replace's fsyncs (10 to 15 ms each on a Mac).

Helper models never run while the writers are paused. Their output is checked: an empty or longer result falls back to plain truncation, or for merges to joining the gists.

Delete: `delete` appends tombstones (home, and pointer cluster), which hides the memory at once and adds it to its cluster's `doomed` set. On open, a deleted memory is doomed again while its index entry still points at a version. The first step of maintenance is the purge, with the writers paused:
1. read every segment for records of the doomed memories and for current versions whose `sources` name one; tombstone those, and repeat until none is found;
2. tombstone any live pointer to them;
3. rewrite each archive file that holds one of their versions (REPLACE_FILE), then reopen the archive;
4. force-compact every segment that holds their records;
5. delete every journal file, since APPEND and ARCHIVE entries carry record bytes;
6. rebuild the locator from the segments and the archive, so their words leave the term list.

Model change (`change_model`, owner only, no guests open):
1. Write `embedding.next` to `MANIFEST`.
2. With no lock held, re-embed every current version with the caller's model.
3. Pause the writers. Purge deletes, gather every cluster again, and re-embed whatever changed since step 2.
4. k-means into clusters of about `target_records`, written as new cluster folders under `clusters.next/` and fsynced.
5. One transaction:
   - archive the old clusters' replaced versions;
   - SWITCH_CLUSTERS (`clusters/` → `clusters.old/`, `clusters.next/` → `clusters/`, remove `clusters.old/`);
   - REPLACE_FILE `MANIFEST` and `MANIFEST.bak` (new model, no `next`);
   - RETIRE the locator and centroids.
6. Reopen: indexes, centroids and locator are rebuilt, and the next sleep adds pointers.

On open, after recovery, a change that did not commit is abandoned: `clusters.next/` removed, `embedding.next` cleared.

### 11. Rewrite on surprise

Input: memory M and new information C.

- Fast path: the same text, or cosine distance below `fast_threshold` → consistent (an access record).
- Otherwise the `Judge` returns exactly one of consistent / adds / contradicts.
- **The store, not the judge, applies trust.** Contradicts with C.trust ≥ M.trust → a new version through the journal, the old one archived. Lower trust → a conflict note. Adds → a note.

### 12. Several programs: owner and guests

- **Owner:** the program holding the `<store>/OWNER` lock. `open` insists on it; `join` takes it if free.
- **Guest:** every other program that calls `join`.
  - It loads the clusters and the locator read-only: no torn tail cut, no segment opened for writing.
  - Its writes go to `inbox/<guest id>.vv`, which it holds locked; every acknowledged write is fsynced. It queues no pointers.
  - Its uses (recall hits, lookups) are counted in RAM and queued at its next refresh, flush or close, as the owner's writer does: per memory its three newest, the oldest carrying the rest as a count. Like the owner's, they may be lost in a crash.
  - Its view catches up at most once per group commit, reading each cluster's records past `covered_through` and new archive blocks. When clusters or segments have come or gone it reloads everything. Only new versions, pointers and tombstones make it re-read the indexes to settle homes and pointers; uses alone don't.
  - Recall also scores its own versions that the owner has not applied yet, as one more cluster. They drop out once its `.mark` passes them.
  - If the folder can't be written (creating `OWNER` fails with a permission or read-only error), the guest has no inbox: it reads, and every write fails. It changes no file, and a stale `MANIFEST.bak` is left unrepaired.
- **Drain:** a thread in the owner, run every group commit.
  - It reads what is new in each inbox, from its `.mark` up to the first record that fails its checks.
  - A queued rewrite passes the same `may_replace` test as the owner's own (trust rules 1, 3 and 7, in `surprise.rs`), against the version current at drain time; one that fails becomes a conflict note.
  - With the writers paused, it applies everything in **one** journal transaction: appends into each record's cluster, archive copies for rewrites, one DRAIN entry and one REPLACE_FILE of the `.mark` per inbox.
  - A crash leaves either nothing applied with the mark unmoved, or everything applied with the mark moved, so nothing is applied twice.
  - Once an inbox is drained and its lock is free (its guest has gone), it is deleted, then its `.mark`.
- **Takeover:** `take_over` takes the free `OWNER` lock and reopens as owner: recovery, then draining every inbox.

### 12j. Watching for changes

`watch.rs`. `Store::changes` reads the segments, which already hold every change, and writes nothing. A `Watch` keeps, per cluster, the segment and offset it read up to, plus what it reported: versions by id, notes and tombstones by (memory, time, CRC32C of the record).
- **Kinds:** a version with sources is a merge; with no previous version, a new memory; at a level above 0, a fade; otherwise a replace. A note is a conflict or a note by its flag; a full tombstone is a delete. Uses and pointers are not changes.
- **No repeats:** a compaction, split or merge copies records unchanged, so a copy is recognised by its identity and skipped. A cluster whose read segment was retired is read again from its start.
- **No misses:** a guest's write drained late lands past the watcher's offset. A record still being written stops the read until the next call.
- **Saved place:** `Watch::encode` writes `VVWATCH1`, the counts and entries little-endian, and a CRC32C; `decode` refuses anything else. The Python `varvo.watch` saves it atomically (temporary file, fsync, rename).

### 12e. Exact text

`unique.rs`. `store::terms_of` and the terms section give every version with text the derived term `text:` + 16 bytes of SHA-256 of its normalized text, so `find_text` is an exact-term lookup through `with_term` that counts no use. `write_unique` applies the trust rules to what it finds; `embedding_for` returns the found embedding rotated back into the caller's space (`Rotation::invert`).

### 12a. The brief

`brief.rs`. Scopes and briefs are keyword terms (`scope:<s>`, `brief:<s>`), found through `with_term` like sessions and entities, so neither costs RAM. A regeneration is a journaled rewrite of the brief's memory, the way `put_state` rewrites a state. Staleness is read from the brief's `sources` versions and the scope members' `created_at`.

### 12d. Snapshots

`snapshot.rs`. The consistent point is a flush, a drain of the inboxes, then one pause (`pause_shards`) to read each source-of-truth file's length and inode. The writers resume but the pause's maintenance lock is kept for the copy, so no sleep step replaces or retires a listed file meanwhile. Copies use `os_io::uncached` reads a megabyte at a time; a file with the same inode and a longer length only gets its new bytes. `SNAPSHOT` is written last.

### 12b. The tool cache

`toolcache.rs`, over the same `cache` memories and cache keys as `cache_get`. The key is a SHA-256 of the tool, its listed version, the normalized arguments and the environment. Validators (path, size, mtime) live in the provenance JSON and are `stat`ed on every hit. Tags are `tag:` keyword terms, found through `with_term` like entities and sessions. A put first notes the call's previous result, then deletes it once the new one is durable.

Anchors reuse the same list: `file_anchors` writes it, `files_changed` checks it. Recall checks a hit's anchors only when its provenance names some (a substring test before any JSON parse), so a store without anchors pays nothing, and one with them pays a `stat` per anchored hit returned, never per memory scanned.

### 12h. The token-vector cache

`tokens.rs`. A late-interaction reranker (ColBERT and the like) scores a hit by MaxSim over its text's token vectors, and embedding 30 texts at each recall took 3.5 s on a laptop CPU. `Store::token_vectors` and `Store::keep_token_vectors` let it keep them: int8 with one scale per token (int8 kept SciFact's rerank quality; 4-bit, 1-bit and dropping tokens lost a lot), keyed by memory and version, so a faded or rewritten memory misses and is embedded again. Recall never reads these files, so its speed and hot files are untouched.

- **Generations.** New vectors wait in RAM (one mutex) and are written as one file, `tokens/tNNNNNNNN.vv`, at `tokens.batch_mb`, at sleep and at close: written whole by atomic replace, sealed like any cache in an encrypted store, never changed after. A lookup takes the newest generation holding the memory, by binary search over its sorted 48-byte entries, then reads one record; every entry and record has its own CRC32C, so a damaged one is a miss, never wrong numbers.
- **Disk is never at risk.** Each write first checks the budget (`tokens.cache_mb`) and the free-space floor (the larger of `tokens.free_floor_percent` of the disk and `tokens.free_floor_mb`, `os_io::space`), and drops the batch if either would be crossed. Sleep deletes the oldest generations while free space is below the floor, which frees space without writing any. Over the budget it drops the weakest memories (strength, with importance) to 80% and rewrites; it rewrites a generation mostly dead and merges small ones. A rewrite reads one generation at a time and writes files of at most `tokens.generation_mb`, so RAM stays bounded too, and each of its writes checks the floor again.
- **Deletes.** The purge rewrites the generations holding a deleted memory, and drops its unwritten vectors, before the delete is finished.
- Only the owner writes; guests read. The Python `late_interaction` reranker uses it once `Memory` hands it the store: the binding passes each hit's (memory, version) to a reranker whose `with_ids` is true.

### 12i. KV caches

`kv.rs`. A reader that keeps a model's KV for a memory's text loads it on the next recall instead of reading the text again: on a 7B model on an M1, reading ten ~430-token passages took 33 s to the first token, loading their saved 16-bit KV and joining it 2.0 s, with the same answers on EventQA. `Store::kv_put` and `Store::kv_get` keep opaque bytes (the caller serializes, for example with safetensors or szp), one file per memory, `kv/k<memory id>.vv`, written whole by atomic replace and sealed like any cache in an encrypted store. A file holds the memory's version and the first 8 bytes of the SHA-256 of the caller's key (the model and the prompt's start), so a rewritten memory, another model or another prompt is a miss; a CRC32C over the file makes a damaged one a miss too. A get also checks that the memory is live at that version, so a deleted memory's KV is never read while its file waits for the purge. A prompt's fixed start (the system prompt, which every memory's KV follows) is kept the same way by `kv_put_start` and `kv_get_start`, in `kv/p<SHA-256 of the key>.vv` with zero ids: it belongs to no memory, so the purge leaves it, and a hit sets its modification time, so sleep, when space is wanted, drops the starts unused longest before any memory's file. On the 7B, a 3,195-token system prompt with ten stored passages reached the first token after 0.76 s instead of 23.5 s in a new process. `varvo.kv_mlx` (MLX, Apple Silicon) and `varvo.kv_torch` (PyTorch: CPU, CUDA or MPS, so Linux too) join the same way and pack the same file layout; `varvo.kv_mlx` packs its KV as safetensors bytes, under MLX's names for quantized tensors, so szp's 8-bit codecs can pair codes, scales and biases when the caller asks for `compress="szp"` (16% fewer bytes, about 0.1 s more to the first token for ten passages).

- **Budget.** A put is refused past `kv.cache_mb` (the folder's sizes are summed per put) or when it would leave less free space than the token cache's floor. At sleep, with the writers paused, files of memories no longer live go; then, weakest first by strength with importance, files go while the disk is below the floor or the folder is past 80% of the budget, down to 80%: puts stop at the budget, so this keeps room for new ones and the strongest stay.
- **Deletes.** The purge deletes the file before the delete is finished: the KV encodes the text.
- Only the owner writes; guests read. Recall never reads these files.

### 12c. The meter

`meter.rs`. Each `Store` gets a program id at open and counts in RAM (one mutex over a small map), with no I/O on the hot path. It writes `meter/<program id>.json` by atomic replace at flush, sleep, `meter()`, close and drop, and holds an `flock` on `meter/<program id>.lock` while it runs. The owner's sleep folds every file whose lock it can take into `meter/folded.json` (write first, then delete, with the folded ids listed so a crash between can't double-count). Counting never fails an operation: if `meter/` can't be written, the store works uncounted. Recall and sleep times go into fixed histogram buckets kept as ordinary counters (`recall_us_le_1000`, ...), so they sum across programs like the rest; `meter::prometheus` turns the sum into Prometheus text, with cumulative buckets, at read time.

### 12g. Encryption

`crypto.rs` holds what encryption at rest needs, wired into every file a store writes. `Store::create_encrypted`, `open_with_key`, `join_with_key` and `change_key` are the public way in. The Python binding takes `passphrase=` or `key=`; the MCP server and `varvo` read `VARVO_PASSPHRASE` or `VARVO_KEY_FILE`, and `varvo verify` and `log` decode files with `store::unlock_keys` and `read_cache_with`. Each holds the secret zeroed on drop, only for the call:
- **Keys:** `Keys::create`, `open` and `rewrap` wrap and unwrap the data key (Argon2id from a passphrase, or an outside key), and HKDF derives the record key and per-file page keys.
- **Sealing:** `seal_record` and `open_record` handle `RCE1` records, `seal_block` and `open_block` archive blocks, and `PageCipher` cache files, whole or one read at a time.
- **Key hygiene:** the data key is zeroed when the keys are dropped. `Key` and `Keys` print as `Key(..)` and `Keys(..)`, never the secret.
- **Opening:** `unlock` turns the manifest's `encryption` and the caller's `Key` into the store's `Keys` once, before recovery, so a wrong key changes nothing. A guest taking over and the reopen after a model change reuse the keys they hold, so a passphrase is stretched once per open. `create_encrypted` opens with the keys it just made.

- **The store's context:** `Ctx` holds the keys of an encrypted store. Every read goes through `ctx.frame`, `ctx.parse`, `ctx.scan` or `ctx.plain`, and every write through `ctx.encode` or `ctx.seal` (`format::seal_with`, which seals the plain record unpadded). A guest gets a copy of the keys and seals what it queues. Code that needs a field straight from stored bytes (a kind, a version id) reads it from `ctx.plain`, never from the raw bytes.
- **Headers:** segments, inboxes, journals and archives an encrypted store creates set flag bit 7. Recovery takes the flag from the journal's own header for the archive it recreates.
- **The archive:** a moved version is opened, its embedding stripped, and its plain record put in a block; the whole block is sealed once.
- **Cache files:** every cache file goes through `cachefile.rs`. `Ctx::replace_cache` seals a file in pages as it writes it; `cachefile::read` and `read_once` give back a whole plain file; `CacheFile` reads pieces at plain offsets, decrypting only the pages a read touches, with one `pread` for them all. The page key comes from the file's path in the store. In a plain store `CacheFile::open` is just an open, so plain stores pay nothing. A plain cache file in an encrypted store is still read: both kinds coexist while encryption is turned on.
- **Encrypting a plain store:** `encrypt.rs`, `Store::encrypt_into`, copies it into a new folder after the owner's open and close (recovery, inboxes drained), holding the owner lock throughout. Each segment's records are framed, sealed in order under the new record key, and given a new seal footer if the segment was sealed; each archive block is decompressed and sealed again; `focus.vv` and `clock.vv` are sealed through `cachefile`; the meter is copied. `MANIFEST` goes last, so a folder without one is plainly unfinished. The copy is then opened, which rebuilds its caches, and must hold as many memories.
- **Migrating a Silt store:** `migrate.rs`, `Store::migrate`, copies a store in the format's first name into a new folder under the source's owner lock, without opening it as a store: its `MANIFEST` is read by `Manifest::from_silt_bytes`. It refuses what only Silt's recovery could finish (journal transactions recovery would redo or undo, an inbox, an offloaded archive). Each segment is copied in place with the new magic and both header CRCs recomputed; each record is opened under the `silt.` keys if encrypted, a keyed fact's or an answer's `cache_key` is recomputed when it matches the `silt.` one, and the record is sealed again under the `varvo.` keys at the same length, so offsets don't move. Archive blocks are copied (plain) or opened and sealed again (encrypted); `focus` and `clock` get the new magic and file CRC. `Keys` carry their label prefix (`relabelled`), so one data key serves both. States and tool results keep Silt's keys: `get_state` and `tool_get` look up the `varvo.` key, then the `silt.` one, and a put writes the new one. `MANIFEST` goes last, then the copy is opened, which rebuilds its caches.
- **Decrypted pages:** the page cache holds only ciphertext, so `cachefile::Pages`, one per store inside its `Keys`, holds up to `recall.decrypted_pages_mb` of decrypted pages, keyed by the file's salt and page number. Eviction is CLOCK: a hit takes a read lock and marks the page, so recall's threads don't queue on it. A read takes held pages from it, reads each run of missing pages in one `pread`, and copies each page's part straight into the caller's buffer.
- **Tests:** the hidden `test-encrypt` feature makes every store a test creates encrypted with a fixed key, so the whole suite, crash tests included, runs against encrypted stores. Tests that read files themselves use `store::test_keys`. Never for real use.

### 12f. The C ABI

`crates/varvo-ffi`, built as a static library, a shared library and an rlib. A `VarvoStore` boxes a `Store`; each `extern "C"` function checks every pointer for NULL and every string for UTF-8, maps errors to -1 or NULL and a per-thread message, and hands out recall results it owns until `varvo_hits_free`. Its tests compile `examples/basic.c` and `examples/encrypted.c` against the static library with the system C compiler and run them. A key comes in as a passphrase string or 32 bytes, copied into a zeroed-on-drop buffer for the call.

### 13. The `varvo` command

`crates/varvo-cli` is a thin binary over the public API: `info`, `ls`, `search`, `show` and `export` open the store with `Store::join` and read through `Store::memories` and `current`; `verify` never opens the store, so it changes nothing, and runs the format decoders over every file. The cold archive (`cold.rs`) keeps any archive file but the newest elsewhere. A read goes through `cold::path`: the file itself, or for a stub a copy fetched through the store's `ColdArchive` (set per store, or process-wide before open), checked against the stub, and kept in `tmp/` for the session. The locator's catch-up, `read_archive` and Delete's `archive_without` all read through it. Delete fetches only the cold files the locator says hold a removed version, and after its journaled rewrite drops their copies and stubs. `varvo archive-offload` uses the CLI's `s3::Cold`, which reads a location as a path or an `s3://` URL, so every command can fetch. `varvo snapshot ... s3://...` and `varvo restore` (`s3.rs`) push a local snapshot folder to S3 and back: SigV4 signing over `ureq`, objects named by their content (so a push uploads only what changed and never alters an object the last `SNAPSHOT` names; stale ones go after the new `SNAPSHOT`), and a `WRITER` object replaced only with `If-Match` on the ETag this copy last saw (kept in its staging folder), so an older copy can't push over a newer one. It reports a segment's torn tail (a crash's unfinished write) as harmless and its damaged stretches (`Scan.damaged`, a bad record with good ones after it) as damage.

### 14. Python package and MCP server

`crates/varvo-py` builds the `varvo` Python package with maturin: the Rust binding is `varvo._native`, re-exported by `varvo/__init__.py`. The package's `mcp_server` module is `varvo-mcp`. It is a stdio MCP server (the official `mcp` SDK's FastMCP), with its tools in a small `Memory` class over one store. It embeds text with fastembed and checks the store's model through `Store.model()` before it opens it. Tool calls are serialized by a lock, so each tool sees the store as the last one left it. The binding itself shares the store behind a read-write lock and lets go of the GIL while it waits on the disk, so Python threads can call it at once. `remember` flushes before it answers, so a memory is reported only once it is durable. The `source` argument maps to source kind and trust (agent 1/2, tool 2/1, web 3/0); there is no user source, since the model can't vouch for the user. `update` is rewrite on surprise with the agent as the judge: it passes its own verdict (correction or addition), and the store applies the trust rules, so outside content that contradicts a memory becomes a conflict note instead of a separate memory that competes in recall. The server opens the store with `Store.join`, so a second server runs as a guest, and its `sleep` defers to the owner. `varvo/importers.py` brings memories from other tools (Mem0, ChatGPT and Claude exports, plain records) through `Store.write`, embedding with the caller's function in batches of 256 and keeping the source, original id and time in the provenance. Both extra dependencies are optional (`pip install varvo[mcp]`), so the benchmarks and the plain binding need neither.

### 15. Node package

`crates/varvo-node` builds a native Node module with napi-rs (`npm run build`), with `index.js`, its loader, and `index.d.ts`, the TypeScript types, both generated from the Rust code. A `Store` holds an `Arc` of the core store, so `sleep` can run as an `AsyncTask` on the libuv pool while the main thread goes on; every other call runs on the caller's thread, as recall takes milliseconds. Like the Python binding, it keeps each write's `Pending` until `flush`, and holds a key only for the call that uses it, zeroed after. It is not in the workspace's default members, so `cargo test` needs no Node.

### 16. Framework adapters

`adapters/` holds small Python packages over `varvo`, one per framework. `langchain-varvo` is a LangChain `VectorStore`: each document is one memory, its LangChain id kept as an entity term (`lc:` and the id's bytes in hex, so ids that differ only in case stay apart) and its metadata in the provenance JSON. Adding an id that is there deletes the old memory first, so ids upsert. It is tested with LangChain's own `VectorStoreIntegrationTests`. `llama-index-vector-stores-varvo` (the module `llama_index.vector_stores.varvo`, in LlamaIndex's namespace) is a `BasePydanticVectorStore` the same way: node id and source document id as entity terms, the node as LlamaIndex's node dict in the provenance. Its metadata filters run over eight times `k` candidates, since Varvo's own filters don't know LlamaIndex metadata. Both packages also hold a chat history (`VarvoChatMessageHistory`, `VarvoChatStore`): a conversation is a Varvo session, numbered by a hash of its id, each message an episode memory in it with the message's own serialized form in its provenance; `replay` returns them in order, and the user's messages are trusted above the model's. The LlamaIndex store keeps its list of keys as a named state, updated by compare-and-swap.

## Data flow examples

**Write "User prefers tea" (trust 3):**
checks (sizes, trust, provenance) → router: home c00000412, spill cluster c00000077 → the shard thread appends the version record to c00000412 and a pointer to c00000077 → the next group commit fsyncs them → the `Pending` resolves.

**Recall "what does the user drink?":**
24 nearest clusters → parallel reads → meaning (with strength) and BM25 rankings → fused → top 10 with trust → access records queued.

**Contradiction "User now prefers coffee" (trust 3):**
the judge says contradicts → C.trust 3 ≥ M.trust 3 → journal transaction on M's shard thread: append the new version (prev_version_id = M's), archive M's old version, COMMIT → apply.

## Why these choices

| Choice | Reason |
| --- | --- |
| Balanced k-means clusters, not LSH | LSH split 84% of same-topic pairs at 12 bits. On real sentences, clusters found 91% of the true top 10 against LSH's 26–30% |
| Probe 16 clusters, every memory spilled | With bge-small on 221k sentences, spill pointers find 93.0% of the true top 10 at 16 clusters and 95.5% at 24, against 90.4% at 24 before; the vectors files grow by half |
| Pack files per cluster, not one file per memory | Small blobs are faster and smaller in one file (SQLite measurements); one recall becomes one sequential read |
| Keyword index required | On LoCoMo, fusing BM25 with meaning beats either alone |
| Split at 1,024 | Cut the slowest 1% of recalls at 1M memories from 50 to 35 ms |
| Pointer margin 0.01 | 0.02 gave 32% more records for under 1 point of recall |
| Group commit 100 ms, at once when waited on | On an M1, about 97,000 grouped writes/s against 294/s with a durable sync per write; a waited-on write commits at once, with whatever is queued |
| Agent clock | A store left alone for months comes back as it was |
| Helper models planned outside the pause | A slow model never holds up the agent's writes |

### Why no mmap

Databases that relied on `mmap` hit correctness and stall problems: page faults block threads, and errors arrive as signals (Crotty, Leis & Pavlo, CIDR 2022). Varvo uses `pread`/`pwrite` and lets the OS page cache do the caching.

## Not in v0.1

Keeping the model's KV cache per memory is being studied, with no component yet. Replication across machines, Windows, a FUSE mount for inspection.
