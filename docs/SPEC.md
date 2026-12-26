# Varvo Format Specification v0.1 (draft)

Nov 23, 2026 · @Mert

## Scope

This spec defines how an agent's memory is stored on an ordinary filesystem and how it may change: the files, the bytes in them, and the rules for writing, recalling, fading and rewriting memories. Any implementation that follows it can read any other's store.

**Covered:** working memory (focus, pinned memories, context assembly), long-term, episodic and procedural memory; document retrieval (RAG), for content the caller has split and embedded; tool-result caches; one store per agent, which several programs may use at once (shared stores across agents are planned for a later version).

**Covered since the first draft:** reusing an embedding already made for a text (Exact text), a reranking hook (Recall), derived content that cites its sources (Answer cache, Brief), and task state kept exactly (State). **Not yet covered:** splitting documents (the MCP server does it before writing).

**Being studied:** keeping a memory's KV cache, the model's keys and values for its text, so a context is loaded instead of computed again (see "Context and the model's KV cache"). **Not covered in v0.1:** replication across machines, a FUSE mount, and how embeddings or summaries are produced (any model may be used, as long as its id is recorded). Encryption at rest is covered ("Encryption at rest").

**Status:** draft. Values marked *provisional* are starting points to be set by benchmarks. The name is Varvo, from *varve*: the layer of silt and clay a lake lays down in one year. Memories settle in layers, the newest on top, and the old ones stay readable.

**Keywords:** MUST, MUST NOT, SHOULD and MAY are used as in [RFC 2119](https://www.rfc-editor.org/rfc/rfc2119).

## Terms

| Term | Meaning |
| --- | --- |
| Store | One agent's (or one team's) whole memory: a folder with the layout in section Store layout |
| Memory | One unit of remembered content, with a stable id for its whole life |
| Version | One saved state of a memory. A rewrite adds a version; it never edits one in place |
| Record | The bytes of one version on disk: a fixed header plus a body |
| Class | The rule set a memory follows: `normal`, `pinned` (never fades), `cache` (expires), `episode` (session log) |
| Level | How detailed a version is: 0 verbatim, 1 trimmed, 2 gist, 3 merged |
| Cluster | A group of memories with similar meaning, stored as one folder |
| Centroid | The average embedding of a cluster, used to pick clusters |
| Segment | An append-only pack file of records inside a cluster |
| Sealed segment | A segment that will never change again |
| Strength | A number for how available a memory is, from how often and how recently it was used |
| Surprise | How far a recall's context disagrees with or adds to a memory |
| Focus | The explicit list of memories the agent is using right now (working memory) |
| Sleep | The background process that fades, merges, splits and compacts |
| Archive | Compressed storage for versions that were replaced or faded |
| Source | Who or what produced a version: user, agent, tool, web, or another memory |
| Home | The one cluster that holds a memory's records |
| Pointer | A small record in a second cluster that leads to a memory's home |
| Locator | The store-wide lookup from memory ids, exact words, cache keys and sessions to where they are |
| Session | One run of the agent, numbered by the caller, used to replay episodes in order |

## Design rules

Every later section follows these eight rules; where a detail is unclear, the rules decide.

1. **Append, never overwrite.** Records are only ever added. Change happens by adding a new version and, later, compacting. The one exception is Delete, which rewrites files to remove content.
2. **Nothing is lost silently.** Fading and rewriting move old versions to the archive. Only an explicit delete removes data.
3. **Every file can be checked.** Each file starts with magic bytes and a format version; each record carries a checksum.
4. **Indexes can be rebuilt.** The index files and centroids are caches. A store with only its segments, its archive and `MANIFEST` MUST be fully recoverable.
5. **Headers are enough for housekeeping.** Strength, level, class and trust live in the fixed header, so sleep never has to read bodies to decide.
6. **One writer per cluster.** Many readers, one writer, no reader ever waits.
7. **Trust only goes down.** Content from a less-trusted source can never overwrite content from a more-trusted one.
8. **Plain filesystem only.** No kernel module, no special filesystem, no extended attributes needed. Platform hints (like page-cache advice) are optional speed-ups.

## Store layout

A store is one folder. Only `MANIFEST`, the segments and the archive are the source of truth; everything else can be rebuilt from them.

```
<store>/
  MANIFEST                  store identity and parameters
  OWNER                     locked by the owner program
  inbox/
    <guest id>.vv          one guest's queued writes
    <guest id>.mark          how far the owner has applied them
  centroids.vv             all cluster centroids
  focus.vv                 working-memory list
  clock.vv                 the agent clock
  purge.vv                 deleted memories whose purge is pending
  locator.vv              covered points and cache keys
  words.vv                each word and the clusters holding it
  places.vv               each memory's home, pointer and archived versions
  journal/
    000000000001.vv        write-ahead log files
  clusters/
    c00000412/
      s00000001.vv         sealed segment
      s00000002.vv         open segment (at most one per cluster)
      cache.vv             the cluster's caches in one file: its index, vectors and terms
  archive/
    a00000001.vv           compressed old versions
  damaged/                  copies of damaged stretches of segments, found when a segment is read whole
  meter/
    <program id>.json        one program's usage counters (see "Meter")
    <program id>.lock        held by that program while it runs
  tmp/                      temp files for atomic replace
```

| Path | Source of truth? | If lost |
| --- | --- | --- |
| `MANIFEST` | Yes | Store cannot be opened; keep a backup copy `MANIFEST.bak` |
| `clusters/*/s*.vv` | Yes | Those memories are lost |
| `archive/*.vv` | Yes, for old versions | Old versions lost; current memories intact |
| `clusters/*/cache.vv` | No | Rebuilt at open by scanning that cluster's segments. A damaged vectors or terms section only makes recall read the segments or the current versions instead, and the next sleep or close writes the file again |
| `centroids.vv` | No | Rebuilt from the embeddings in all headers |
| `focus.vv` | No | Agent starts with empty working memory |
| `journal/*.vv` | Until applied | Unfinished multi-file changes are rolled back |
| `tmp/` | No | Deleted on open |

`clock.vv` (file\_type 7) holds the agent clock: common header, agent\_time `i64`, last\_wall\_time `i64`, file\_crc `u32` of every byte before it. It is not a source of truth; if lost, the agent clock restarts from the largest agent time found in any record.

`purge.vv` (file\_type 15) lists the memories whose purge (Delete, steps 2–4) has not finished: common header, count `u32`, then count memory ids (16 each), file\_crc `u32` of every byte before it; in an encrypted store it is sealed like a cluster cache. Unlike a cache it is a source of truth, since a purge that compacted a memory's version away leaves no other sign that it still has bytes to remove. It is written by atomic replace and deleted when no purge is pending.

`locator.vv` (file\_type 8) answers "where is it?" for memories, exact words, cache keys and sessions. It is not a source of truth; if lost, it is rebuilt from the cluster segments and the archive.

**Naming rules:**

- Cluster folders: `c` + 8 hex digits, assigned in order, never reused: the next number is the larger of `clusters.next_no` in `MANIFEST` and the highest folder + 1.
- Segments: `s` + 8 hex digits, increasing within a cluster.
- Archive and journal files: increasing numbers; journal names are 12 digits so they sort by name.
- All files use the `.vv` extension and start with the same magic bytes; the file\_type byte in the header says which kind of file it is.

## Encoding basics

All binary files use the same building blocks and the same 40-byte file header.

| Item | Rule |
| --- | --- |
| Byte order | Little-endian for every integer and float |
| Integers | `u8`, `u16`, `u32`, `u64` unsigned; `i64` signed |
| Ids | 16-byte UUIDv7 ([RFC 9562](https://www.rfc-editor.org/rfc/rfc9562)): time-ordered, so ids sort by creation time. Stored in RFC 9562 byte order (big-endian), the one exception to little-endian, so comparing the raw bytes sorts by time |
| Time | `i64` microseconds since 1970-01-01 UTC |
| Text | UTF-8, prefixed by its byte length as `u32` |
| Checksums | CRC32C (Castagnoli), as `u32` |
| Embeddings | Described by `u16` dimensions and `u8` encoding (1 = float16, 2 = int8 with a `float32` scale), kept in the enclosing header or `MANIFEST`. The embedding bytes are the values only: float16 is `dims` IEEE 754 binary16 values; int8 is the `float32` scale, then `dims` signed bytes, each value = byte × scale. With a rotation in `MANIFEST` (see "Embedding rotation"), every stored embedding is in the rotated space |
| Alignment | Every record starts on an 8-byte boundary; padding bytes are zero |

**Magic bytes** (8 bytes, PNG-style):

| Byte | Value | Why |
| --- | --- | --- |
| 0 | `0x89` | High bit set: catches tools that strip 8-bit data; never valid as the start of text |
| 1–3 | `V` `R` `V` | Format name: VRV for Varvo |
| 4–5 | `0x0D 0x0A` | CR LF: catches line-ending conversion |
| 6 | `0x1A` | Stops `type` on Windows from printing the file |
| 7 | `0x0A` | LF: catches the opposite line-ending conversion |

**Common file header** (40 bytes, at offset 0 of every binary file):

| Offset | Size | Field | Notes |
| --- | --- | --- | --- |
| 0 | 8 | magic | As above |
| 8 | 2 | format\_major | Readers MUST refuse a major version they don't know |
| 10 | 2 | format\_minor | Readers MUST accept a higher minor version |
| 12 | 1 | file\_type | 1 segment, 2 index, 3 centroids, 4 focus, 5 journal, 6 archive, 7 clock, 8 locator, 9 inbox, 10 vectors, 11 terms, 12 words, 13 cluster cache, 14 places, 15 purge |
| 13 | 1 | flags | Per file type; unknown bits MUST be zero |
| 14 | 2 | reserved | Zero |
| 16 | 16 | store\_id | From `MANIFEST`; a file from another store is refused |
| 32 | 4 | header\_crc | CRC32C of bytes 0–31 |
| 36 | 4 | reserved | Zero |

## MANIFEST

`MANIFEST` is the one human-readable file: UTF-8 JSON holding the store's identity and every tunable parameter. It is replaced only by atomic replace (section Concurrency), and a copy is kept as `MANIFEST.bak`.

```json
{
  "format": "varvo", "format_major": 0, "format_minor": 1,
  "store_id": "0193f2c4-7b1e-7c3a-9a55-1d2e3f405162",
  "created_at": 1795420800000000,
  "embedding": { "model_id": "example-embed-v3", "dims": 1024, "encoding": "int8", "metric": "cosine", "rotation": 1311768467294899695 },
  "clusters": { "target_records": 512, "split_at": 1024, "merge_below": 64, "probe": 16, "boundary_margin": 0.01, "spill_weight": 1.0, "next_no": 1 },
  "recall": { "meaning_weight": 0.7, "strength_weight": 0.0, "strength_offset": 5.5, "exact_term_clusters": 8, "decrypted_pages_mb": 256, "vector_bits": 4, "rescore": 50 },
  "segments": { "seal_bytes": 8388608, "max_record_bytes": 1048576, "compact_below": 0.5, "compact_open_bytes": 1048576, "cache_rewrite_share": 0.25, "cache_unsaved_mb": 16 },
  "archive": { "file_mb": 64 },
  "strength": { "decay": 0.5, "clock": "agent", "idle_cap_seconds": 1800, "level_thresholds": [-5.1, -5.9, -6.6], "importance_boost": 0.5 },
  "surprise": { "fast_threshold": 0.02 },
  "cache": { "default_ttl_seconds": 604800, "answer_similarity": 0.9 },
  "durability": { "group_commit_ms": 100 },
  "helper_model": { "default": "local" },
  "focus": { "max_entries": 64 },
  "sleep": { "merge_similarity": 0.85, "fade_batch": 8, "fade_slack": 0.35, "max_per_pause": 1000 },
  "checksum": "crc32c:5a1f09c3"
}
```

| Field | Meaning | Default |
| --- | --- | --- |
| `embedding.model_id` | Model whose vectors place memories; it changes only through the steps in Changing the embedding model | Required |
| `clusters.target_records` | Size sleep aims for when splitting | 512 *(provisional)* |
| `clusters.next_no` | Lowest cluster number never used; the transaction that retires a cluster rewrites `MANIFEST` with it (REPLACE\_FILE), so a retired number is never handed out again | 1 |
| `clusters.split_at` / `merge_below` | Split a cluster above, merge it below this many live records | 1024 / 64 (provisional; at 1M memories, capping folders at 1024 cut the slowest 1% of recalls from 50 to 35 ms*)* |
| `clusters.probe` | Clusters read per recall | 16 (provisional; on 221k real sentences with bge-small-en-v1.5 and spill pointers, 16 found 92.5% of the true top 10 in 4.3 ms, 24 found 95.2%; stores made before spill pointers keep 24) |
| `clusters.spill_weight` | λ of the spill rule (see Write, step 6). Absent: the boundary-margin rule | 1.0 for new stores (provisional; 0.5 to 4 measured alike) |
| `clusters.boundary_margin` | For stores without `spill_weight`: store a pointer in the 2nd-nearest cluster only if its similarity is within this of the nearest | 0.01 (provisional) |
| `segments.seal_bytes` | Seal the open segment at this size | 8 MiB |
| `segments.max_record_bytes` | Largest record; bigger content is split | 1 MiB |
| `strength.decay` | ACT-R decay *d* | 0.5 |
| `strength.level_thresholds` | Strength below which a memory drops to level 1, 2, 3 | −5.1, −5.9, −6.6 *(provisional; see Strength model)* |
| `strength.importance_boost` | Added to strength per importance level | 0.5 *(provisional)* |
| `recall.exact_term_clusters` | A cue term held by at most this many clusters adds them to the clusters read | 8 *(provisional)* |
| `recall.context_keep_order` | Context assembly keeps the memories the last context also held first, in its order (Assemble context) | false *(provisional)* |
| `recall.vector_bits` | Bits per dimension of each cluster's vectors file: 8 (the store's own encoding) or 4 (about half the bytes; recall then rescores its best candidates from the records). Takes effect as each cluster's cache is next written | 4 for a new store; 8 where `MANIFEST` has no value (a store made before) *(provisional)* |
| `recall.rescore` | With 4-bit vectors, how many candidates recall rescores from their records | 50 *(provisional)* |
| `recall.decrypted_pages_mb` | An encrypted store's RAM for decrypted cache pages, its stand-in for the page cache; 0 keeps none | 256 *(provisional)* |
| `recall.strength_weight` / `strength_offset` | Weight and offset of strength in the recall score | 0 / 5.5 *(provisional; 0 since #142: strength lowered retrieval at every weight measured)* |
| `segments.compact_below` | Compact a sealed segment when less than this share of its bytes is current | 0.5 *(provisional)* |
| `segments.compact_open_bytes` | An open segment at least this big is also a compaction candidate: it is sealed first | 1 MiB *(provisional)* |
| `segments.cache_rewrite_share` | A cluster's caches (index, vectors file, centroid) are rewritten once the bytes written since they were saved reach this share of its segment bytes | 0.25 *(provisional)* |
| `segments.cache_unsaved_mb` | Record bytes since their clusters' caches were saved, over the whole store, past which the most-changed clusters are written | 16 *(provisional)* |
| `archive.file_mb` | Size at which a writer starts the next archive file; only files other than the newest can be offloaded | 64 *(provisional)* |
| `sleep.merge_similarity` | Cosine above which two level-3 candidates of the same trust are merged | 0.85 *(provisional)* |
| `sleep.fade_batch` | A cluster's due fades wait until this many are due | 8 *(provisional)* |
| `sleep.max_per_pause` | The most fades or merges one transaction holds, so writers wait for at most that much work | 1000 *(provisional)* |
| `sleep.fade_slack` | ...or until a due memory's Bₑ is this far below the first threshold past its level | 0.35 *(provisional)* |
| `surprise.fast_threshold` | Cosine distance below which new information counts as a near-copy of the memory, so no model is asked | 0.02 *(provisional)* |
| `cache.default_ttl_seconds` | Lifetime of `cache` class records | 7 days |
| `cache.answer_similarity` | The cosine at which a question put another way, whose recall finds the same memories, gets a cached answer (Answer cache) | 0.9 *(provisional)* |
| `brief.min_trust`, `brief.max_tokens`, `brief.max_sources`, `brief.refresh_after` | The resume brief (see "Brief"): the lowest trust a source may have, the brief's length, how many sources it is made from, and how many new or changed memories in its scope make it stale | 2, 800, 50, 20 *(provisional)* |
| `cache.tools` | The tools whose results may be cached (see "Tool cache"), each with `version`, `ttl_seconds` and `empty_ttl_seconds` | none |
| `checksum` | CRC32C of every byte of the file before the line holding this field; that line MUST be the last one before the closing brace | Required |
| recall.meaning\_weight | How much meaning search counts against exact-word search when their rankings are fused (reciprocal rank fusion); exact-word search gets the rest. Depends on the embedding model, so it is set per store | 0.7 (confirmed for bge-small-en-v1.5: on LoCoMo 0.6–0.8 found 62% of answer turns against 52% for exact words alone and 59% for meaning alone; on LongMemEval-S 0.5–0.7 put 94.6–95.0% of answer sessions in the top 10, against 92.7% for meaning alone. Another model may need another value) |

`strength.clock` is `agent` (decided): decay runs on the agent clock, defined in Strength model. `strength.idle_cap_seconds` is the most a single idle gap can add to that clock: 30 minutes *(provisional)*.

`durability.group_commit_ms` (decided): writes are grouped and fsynced at most this often, 100 ms by default. `helper_model.default` (decided): `local` uses a small local model for gisting and surprise checks; `main` uses the agent's own model.

A reader MUST refuse a `MANIFEST` whose checksum fails and fall back to `MANIFEST.bak`.

## Record format

A segment holds records of five kinds. A **version record** stores one version of a memory: a 160-byte fixed header, the embedding, then a body of tagged fields. The other four kinds are small records that change a memory's state, or point to it, without copying it.

| Kind | Code | Size | Written when |
| --- | --- | --- | --- |
| Version | 1 | 160 + embedding + body | A memory is created, rewritten, trimmed or gisted |
| Access | 2 | 48 bytes | A recall without surprise; bumps strength only |
| Note | 3 | 48 + text | A recall adds context but changes nothing |
| Tombstone | 4 | 48 bytes | A memory is deleted |
| Pointer | 5 | 48 bytes + embedding | A memory also sits close to a second cluster; points to its home cluster |

### Version record header (160 bytes)

| Offset | Size | Field | Notes |
| --- | --- | --- | --- |
| 0 | 4 | sync | ASCII `RCD1`; lets a reader find the next record after damage |
| 4 | 4 | record\_len | Whole record in bytes, without end padding |
| 8 | 2 | header\_len | 160 in v0.1; always a multiple of 8; readers skip any extra header bytes |
| 10 | 1 | kind | 1 |
| 11 | 1 | class | 0 normal, 1 pinned, 2 cache, 3 episode |
| 12 | 1 | level | 0 verbatim, 1 trimmed, 2 gist, 3 merged |
| 13 | 1 | source\_kind | 0 user, 1 agent, 2 tool, 3 web, 4 derived from memories, 5 system |
| 14 | 1 | trust | 0–3; see Trust and provenance |
| 15 | 1 | flags | bit 0 unused (zero), bit 1 older version in archive; other bits zero |
| 16 | 16 | memory\_id | Stable for the memory's whole life |
| 32 | 16 | version\_id | UUIDv7 of this version |
| 48 | 16 | prev\_version\_id | Zero for a memory's first version |
| 64 | 8 | created\_at | When this version was written |
| 72 | 8 | first\_seen | When the memory was first created, on the agent clock |
| 80 | 24 | last\_access\[3\] | Three most recent accesses on the agent clock, newest first; zero if fewer |
| 104 | 4 | access\_count | All accesses up to `created_at` |
| 108 | 4 | strength | `float32`, cached value at `created_at`; informational only |
| 112 | 8 | expires\_at | `cache` class only; zero otherwise |
| 120 | 8 | model\_hash | First 8 bytes of SHA-256 of the embedding `model_id` |
| 128 | 4 | cluster\_no | Cluster the record was placed in |
| 132 | 2 | embed\_dims |  |
| 134 | 1 | embed\_encoding | 1 float16, 2 int8 + scale |
| 135 | 1 | importance | 0 normal, 1 important, 2 critical; only trust 2 or higher may set it above 0 |
| 136 | 4 | body\_len |  |
| 140 | 4 | body\_crc | CRC32C of embedding + body |
| 144 | 8 | session\_no | Session this version was written in; zero if none |
| 152 | 4 | header\_crc | CRC32C of every header byte except this field: bytes 0–151 and 156 up to header\_len |
| 153 | Measured: at 64 MiB the decrypted pages of a 221k-memory store (85 MB of vectors alone) were evicted before their next use, and encrypted recall stayed 2.4 times as slow; at 256 MiB it was 1.4 times | The default is 256 MiB |
| 154 | Turning encryption on in place, through compaction behind the journal, would leave a store half plain and half sealed for as long as it takes, with a journal step for every file | A copy into a new folder: the plain store is untouched, the copy is checked by reopening it, and a crash leaves only a folder to delete |
| 155 | Measured: at 3M memories, opening peaked at 262 MB, most of it the check of `words.vv` holding every 16-byte slot, in a vector that grew by doubling | The check holds a 4-byte digest per slot, sized from the header: a list matches its slot when their digests do, and every full slot is still counted. At 1M memories, 108 MB less at the peak |
| 156 | Measured: a 1.25M-memory store that grew by a fifth everywhere rewrote no cluster's caches, so 237 MB of index entries and terms stayed in RAM and were replayed on every open (14 s) | A store-wide cap, `segments.cache_unsaved_mb`: past it, the clusters with the largest share of new data are written until the sum is below half |
| 158 | The archive grew in one file forever, and could live only on the store's disk | Archive files roll at `archive.file_mb`; any but the newest can be offloaded to a cold archive, read back on demand through a program's get, checked, and purged there too by Delete |
| 159 | Building #158: a copy left after fetching back could keep deleted text once a purge rewrote the file; removing the stub before the copy could lose the copy's name in a crash; a locator rebuilt at open needed the cold archive before the program could give one | Fetching back removes the copy; a purge removes the copy before the stub; a cold archive can be given before open; a purge fetches only the cold files the locator says hold a removed version |
| 160 | On MemoryAgentBench's conflicts, a judge asked whether each new fact contradicts its nearest stored one replaced true facts in 19% of its replacements, and recall then hid them | Keyed facts: a fact written with a key (its subject and property) replaces the memory holding that key, with no judge; keys written by a local 7B model were right in 97% of matches |
| 161 | Keys a model writes vary (`sport`, `sport associated`), so exact keys found only 72–78% of conflicts; and a judged rewrite rebuilt a memory's keywords from its text and entities only, so a scope or a key's terms were dropped and the memory left its scope's brief | Keys match within a subject when one property's words contain the other's (96–97% right, 83–90% found), facts are found by a subject term, and a rewrite keeps the exact terms the memory was found by |
| 162 | The spec put the model's KV cache out of scope without saying how Varvo's output fills it, though a context's size in KV memory depends on the model, and the scope line still called encryption at rest unbuilt | An informative section on the KV cost of a context (per-token bytes, measured: 49 MB against 1.1 GB a LoCoMo question) and on the reusable stable prefix; the scope line corrected |
| 163 | The rule that nothing fades without a model rested on a test that counted any fade as a loss and never asked whether a faded memory still answers; measured with answers, a 7B model's gist of a chat round lost a third of them, while the user's own words, kept whole, lost almost none | The built-in `Dialogue` helper fades conversation memories with no model: the user's turns whole, the other turns halved, then the user's turns only |
| 164 | A conversation memory faded to the user's words loses what the assistant said, so a question about it failed (90% of them answered whole, 10% faded) | Context assembly gives faded hits their verbatim text when the cue asks what the assistant said, which a fixed phrase list detects (51 of 56, no false ones) |
| 165 | A multi-hop question names only the first entity of its chain, so recall finds the first fact and not the ones it leads to (31% at 6k, 14% at 32k with keyed facts) | The walk: keyed facts about the subjects a found text names, two hops, found through the keyword index (65% and 60%) |
| 166 | The vectors file is a store's largest cache (182 of a 221k store's 667 MB, with spill pointers' copies), all in the records' encoding | An opt-in 4-bit vectors file (encoding 3), made from the rotated embeddings, with recall rescoring its 50 best candidates from the records: the same top 10 found in tests, about half the vector bytes |
| 167 | A recall asking for more hits than `recall.rescore` (k = 100 against 50) ranked the hits past the 50th by 4-bit similarities | The rescore covers at least as many candidates as the recall returns |
| 168 | 4-bit vectors files were opt-in, measured on one data set | Measured on three more (BEIR SciFact, NFCorpus, FiQA): nDCG@10 the same to three decimals, the files 45% smaller, recall within 6%. New stores default to 4 bits; a store made before keeps 8 |
| 169 | With 4-bit vectors files the default, "losing the vectors file changes no result" no longer held exactly | Stated as it is: at 8 bits it changes nothing; at 4 bits a little (96% of hits the same on a 221k store, recall unchanged), through the approximate meaning ranks past the rescore that fusion still weighs. A store that needs results independent of its caches keeps 8 bits |
| 170 | The answer cache missed every question put another way, though recall for it found the same memories and nothing had changed | Get, put another way: the answers made from exactly the memories recall finds now, still unchanged, and close in meaning to the question |
| 171 | A context's fresh part was reordered by rank every turn, so a cached prompt prefix ended where the pins did | An option keeps the memories the last context held in their order, first; measured, it lengthened the repeated prefix only from 0.02% to 4.5% of a context, since consecutive contexts shared 21% of their memories |
| 172 | The name Silt was taken on every package registry, and `.silt` named its files, its magic bytes and its labels | Renamed Varvo throughout: files `.vv`, magic `VRV`, labels `varvo.`, `"format": "varvo"`. A Silt store is refused and migrated into a new folder (Migrating a Silt store) |
| 173 | The walk matched a subject only as a text writes it, so a key written without its punctuation or articles (`ford fseries`) was never followed; and it started from recall's hits, whose extra facts cost single facts up to 7 points | A subject is matched as written or folded; recall walks from the question, three hops: more multi-hop and less single-hop cost at 6k, 32k and 262k |
| 174 | The walk took the first 3 facts a subject held, so a country with many facts gave its capital to a question about its continent; and a key holding a question word ("who", for The Who) made every question that asks "who" walk to it | Facts are taken by how much of their property the texts name; a word that only asks or links is never a subject alone |
| 175 | A key's property matched another's only word for word, so `performed by` and `performer`, `founded by` and `founder`, `citizen of` and `citizenship country` stayed two facts: three quarters of the conflicts keys missed at 32k | Property words are compared by their stem (a final `ship`, `ing`, `ed`, `er`, `or` or `s` dropped, 4 letters kept): 49 more of 824 conflicts found at 32k, 1 more wrong match; with the walk, multi-hop 59% → 64% at 32k and 40% → 48% at 262k |
| 176 | Key matching, the walk and context assembly carried English word lists fitted to one benchmark's mistakes (stop words, suffixes, articles, question words), which do nothing in another language and can be wrong in another domain | Only language-neutral rules stay in the format (word containment, Unicode letters and digits, punctuation folding); what words can't settle, the caller's model resolves from the held keys (`key_held`, `varvo.facts.resolve_key`); whole memories are given when the caller asks (`whole`), not when the cue holds English phrases; the Dialogue fade's user role is named by the caller |
| 177 | A key the store held was taken without question, so a key naming a role (`head of state | name`, `music | type`) merged facts about different things: at 32k, about 78 of 835 merges replaced a fact about another subject | A held key is taken without a model call only when the two facts read as one sentence with one part changed; otherwise the caller's model is asked, and on no it writes the key again (`varvo.facts.resolve_key`) |
| 178 | #177's check split text into words at spaces, so a script written without them (Chinese, Japanese, Thai) read as one word, and any two such facts as one part changed: the check passed every merge | A text of fewer than 3 words never reads as one part changed, so the model is asked |
| 179 | Words were split only where a character is not a letter or digit, so a Chinese, Japanese or Thai sentence was one term: neither the keyword index nor the walk found anything inside it, and on MemoryAgentBench in Chinese the walk added nothing to multi-hop (9%, against 68% in English) | A run of characters of a script written without spaces gives its overlapping pairs of characters as terms, and the walk tries every run of up to 24 of its characters as a subject; other scripts are unchanged |
| 180 | Lowercasing "İ" gives "i" and a combining dot, which is not a letter, so "İstanbul" was indexed as "stanbul" and a cue "istanbul" never found it | Terms lowercase İ to i, Unicode's simple mapping |
| 181 | The walk matched a name only as a whole word, so a name with an ending joined by an apostrophe (Turkish "Blair Walsh'ın", "Ceaușescu'nun") was never followed: on MemoryAgentBench translated to Turkish, the walk gave 15% multi-hop against 68% in English | A word is also tried cut at its first apostrophe |
| 182 | #181 cut a word at its first apostrophe only, so a name holding one ("Mike D'Antoni'nin", "Figaro'nun Evliliği'nin") was cut inside the name | A word is also tried cut at its last apostrophe |
| 183 | Resolving a new key asked the caller's model about each candidate in turn, up to 8 calls a fact, most answered no: keying 455 facts from scratch took 75 minutes | One call lists the candidates and the model names one or none; the one named is confirmed alone. 4.3 times fewer calls, the same answers; a list alone, without the confirmation, merged wrongly and cost 19 points of single-hop |
| 184 | The spec put the model's KV cache out of scope, so keeping a memory's precomputed KV, which could spare computing every recalled memory again for each question, could not be studied | The KV cache is in scope as being studied: a memory's KV is a cache keyed by its version and the model, rebuilt from its text; no layout until measured |
| 185 | The walk cut every character that is not a letter or digit from a run's ends, so a name ending in an abbreviation ("Aiginiakos F.C.", "Born in the U.S.A."), held with its final dot, was never named: 5 of the 26 MemoryAgentBench 32k multi-hop questions whose answer was never in the prompt walked nothing for this | A run is also tried with one final `.` kept |
| 186 | Each new store's seed came from its random id, so int8 rounding differed between two stores built from the same embeddings: on 200 LoCoMo questions the top 20 recalled came out in another order for about 82% of them, and as another set for about 19%, which changes a reader's prompt and its answers between runs that should match (float16 stores gave identical recalls) | The creator may give the seed |
| 187 | Resolving a key asked whether the newer fact makes the held one no longer true, and the model mostly said no to a correction of what cannot change ("born in London", then "born in Leeds"): of 141 pairs of MemoryAgentBench 6k facts with one English key, the key model said yes to 52 in English, 55 in Turkish and 25 in Chinese, where a fact is never taken for one sentence with one part changed | The question asks whether the newer fact is about the same property of the same subject with another value, replacing it as an update or a correction: yes to 134, 125 and 117 of those pairs. Merges at 6k rose from 149, 91 and 57 to 161, 146 and 131, and no language or size measured lost answers: single-hop with the walk 93% to 93% in English, 71% to 83% in Turkish, 67% to 74% in Chinese, 91% to 94% at 32k |
| 188 | A memory could not stand for a file, and a text cue recalled no picture from a store that also holds texts: with CLIP ViT-B/32 on Flickr30k's 1k test images, a store of the images alone recalls them as exact search does (90.0% recall@10), but beside 2,500 captions of other images a text cue found its picture in 0.2% of cues, since such a model puts a caption at 0.31 from its image and 0.73 from another caption; and filtering the source kind of the pictures still read only the clusters nearest the cue: 83% recall@10 at 21,000 memories and 42 clusters, against 93% reading them all | An optional `media` field (type and where the file is), a `kind:` term, and a filter by kind that also reads the nearest clusters holding that kind: 93% there, as reading every cluster |
| 189 | A model trimming a memory dropped the numbers, dates, codes and names it was asked to keep only in general words: at level 1 it answered 55.0% against 62.5% for cutting blindly to half (BENCHMARKS) | The helper is handed the text's marked strings (a digit, a path, a code name) beside the keep strings; not enforced. Trimming answered 65.8% |
| 190 | A replaced keyed fact kept its old value in the archive, but no lookup returned it: an agent asked what changed, or what a fact was before, had only the new value | Replaced version: the archived version a source's rewrite replaced |
| 191 | A memory about a file stayed as sure as ever after the file changed: only the tool cache checked files, and it drops what changed, which would lose a note | Anchors: files named in a memory's provenance, checked by `stat` on each hit recall returns, which is marked stale |
| 192 | The answer cache's Get with the caller's recalled memories never hit after a Put: recall finds the answer itself by its question's embedding, so the recalled set always held one memory more than the sources | Answer cache: cached answers (`cache` memories of source_kind 4) in the recalled memories are set aside before comparing them with the sources, in Get and in Get put another way |
| 193 | A brief or a cached answer put with no sources took trust 3, the user's, since its trust started at the highest and only went down per source: any caller, or text injected into one, could write a memory that `min_trust` 3 recall returns as the user's word | A brief needs sources; an answer with none takes trust 2, an agent's own |
| 194 | An embedding holding NaN, an infinity or values so large that its norm overflowed was written, and its NaN similarity ranked it first for every cue under exact recall | Write and recall refuse an embedding with a value that is not finite or a norm that is not finite |
| 195 | A guest saw its own queued writes in recall but not when it looked a memory up by id or entity, nor its own deletes anywhere, so a framework adapter replacing a document by id as a guest doubled it | A guest's own queued writes and deletes count at once in recall and in every lookup by id, entity or term ("Seeing the latest") |
| 196 | An encrypted store journaled drained and compacted records plain (and longer records at plain offsets), so their text was on disk in the clear and a redo after a crash wrote it into the segments; a plain record or cache file put into an encrypted store was read as genuine; a damaged stretch copied aside kept a deleted memory's text | Journal entries hold the sealed bytes the segment receives; in an encrypted store a plain record is damage and a plain cache is rebuilt; Delete removes `damaged/` copies holding the memory ("Encryption at rest", "Delete") |
| 197 | A fade or merge kept only a memory's entity terms: a keyed fact lost its key, a scoped memory its scope and a brief its `brief:` term, so after a sleep facts, scoped recall and briefs stopped finding them. A merge grouped only by trust, so two agents' memories became one with no agent, which any agent at that trust could then rewrite | Fades and merges keep the exact terms; a merge groups by trust, class, agent and exact terms, and the merged memory carries the shared agent ("Sleep") |
| 198 | A purge cut short after compaction was never finished: the open rebuilt the pending deletes from entries that now pointed at tombstones, so a deleted text stayed in `damaged/` and `words.vv`; a delete landing between a sleep's purge and its compaction, and a deleted cache result, were forgotten the same way at the next open. Old versions made from a deleted memory (an earlier brief) stayed in the archive. Rewriting an archive file dropped every block after a damaged one, and a stale stub kept the cold copy of a purged file | `purge.vv` (file\_type 15) holds the pending purges; ordinary compaction skips their segments; older versions made from a deleted memory go; an archive rewrite keeps a damaged block as it was, and readers step over one that a whole block follows; a stale stub's copy goes too ("Delete") |
| 199 | A kill while the first archive file was being created, after its transaction committed, left it empty, and recovery then refused to open the store: the journaled block lay past the file's end | Redoing an ARCHIVE creates the file's header again when the file is shorter than it ("Recovery") |
| 200 | A snapshot took a file to be the same as last time by its inode and length, but ext4 often gives a file replaced twice its old inode back, so a replaced `MANIFEST`, clock or rewritten archive file could keep its stale copy, or get new bytes appended to old ones. `purge.vv` wasn't listed | Each file also records `tail`, the CRC32C of its last bytes (at most 4096) up to the copied length, checked before only the new bytes are appended; `purge.vv` is listed ("Snapshot") |
| 201 | The meter counted cost but not time: nothing said how long recalls and sleeps took, how many memories were written or deleted, or let a monitoring system read it | Recall and sleep latency histograms and write, delete and sleep counters in the meter, and a Prometheus text form of it ("Meter") |
| 202 | An open read the whole segment each cluster's index ends in, twice (the cluster, then the locator's catch-up), though the index already covered nearly all of it. A segment grown by small appends from many clusters at once is scattered on disk, so a cold open of 221k memories took 22 s (0.4 s warm) | An open reads each such segment's header and only the bytes past what the index or the locator covers, as "Index" already said a reader does: 4.3 s to 0.21 s cold at 50k memories. Those bytes were durable when the index was written; damage that appears in them later is found when the segment is next read whole (compaction, `varvo verify`), no longer at open |
| 156 | 4 | reserved | Zero |

The embedding follows the header, then the body, then zero padding to an 8-byte boundary. No checksum covers the padding, so a reader MUST check that padding bytes are zero.

### Small records (access, note, tombstone, pointer)

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 4 | sync `RCD1` |
| 4 | 4 | record\_len |
| 8 | 1 | kind (2, 3, 4 or 5) |
| 9 | 1 | source\_kind |
| 10 | 1 | trust |
| 11 | 1 | flags: in notes, bit 0 = conflict (the note holds a contradiction from a less-trusted source); in tombstones, bit 0 = pointer only (it retires this cluster's pointer, not the memory); zero in other kinds |
| 12 | 16 | memory\_id |
| 28 | 8 | time |
| 36 | 4 | text\_len (note only; else zero) |
| 40 | 4 | crc (of bytes 0–39, bytes 44–47 and everything after byte 47) |
| 44 | 4 | in access records, earlier uses: how many uses before this one the record also stands for (zero = this use only); in pointers, the home cluster; reserved (zero) in the others |

Byte 8 tells the two layouts apart: in a version record it is the low byte of header\_len, a multiple of 8; in a small record it is the kind, 2–5. A record's length is 48 for access and tombstone records, 48 + text\_len for a note (the text follows byte 47, with no other prefix) and 48 + the embedding for a pointer.

In small records, `time` is on the agent clock, except in tombstones, where it is wall-clock time so the delete deadline can be checked. `created_at` and `expires_at` in version records stay on the wall clock, because people read them and cache expiry is about real time.

A **pointer** record (kind 5) marks a memory whose home is another cluster. Offset 44 holds the home cluster number, text\_len is zero, and the memory's embedding follows the 48 bytes in the `MANIFEST` encoding; the crc covers it. A pointer has no body and no strength of its own.

### Body: tagged fields

The body is a list of fields, each `u16 tag`, `u32 length`, value. Tags below `0x4000` are **critical**: a reader that doesn't know one MUST refuse the record. Tags from `0x4000` up are **optional** and MAY be skipped (the same idea as PNG's critical and ancillary chunks).

| Tag | Field | Value |
| --- | --- | --- |
| `0x0001` | text | The memory's content, UTF-8 |
| `0x0002` | sources | List of 32-byte (memory\_id, version\_id) pairs this version was made from |
| `0x0003` | provenance | UTF-8 JSON: origin URI, tool name, session id, author |
| `0x0004` | links | List of 16-byte memory ids this memory is associated with |
| `0x0005` | keep | Exact strings that gisting MUST preserve (names, numbers, dates) |
| `0x0006` | cache\_key | Cache class, or a pinned memory holding named state (see "State"): SHA-256 (32 bytes) of the tool name, one zero byte, then its arguments as the caller writes them in a fixed order (for example JSON with sorted keys) |
| `0x4001` | keywords | UTF-8 terms for the per-cluster keyword index, in place of the text's tokens. A memory with **entities** (names of people, places, things it is about, given by the caller) has its text's tokens here plus one term per entity: `entity:` and the name in lowercase, trimmed. The text tokenizer splits on `:`, so a cue never produces such a term by accident |
| `0x4002` | attributes | UTF-8 JSON, free-form application data |
| `0x4003` | media | UTF-8 JSON: the file the memory stands for (see "Media"): `type`, its media type (`image/png`, `video/mp4`), and `uri`, where it is (a path or a URL) |

List-valued fields (`keep`, `keywords`) hold each string as `u32` length + UTF-8, one after another. Writers write fields in increasing tag order; readers accept any order. A tag that appears twice, a field running past the body, or a fixed-size list whose length is not a multiple of its item size makes the record unreadable.

## Segment, index and other files

Segments and the archive hold the data; the index, centroids and focus files are small caches replaced whole by atomic replace.

### Segment (`.vv`, file\_type 1)

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 40 | Common file header |
| 40 | 4 | cluster\_no |
| 44 | 4 | segment\_no |
| 48 | 8 | created\_at |
| 56 | 4 | header\_crc2: CRC32C of bytes 0–55 |
| 60 | 4 | reserved (zero) |
| 64 | … | Records, each 8-byte aligned |
| end | 32 | Seal footer (sealed segments only) |

**Seal footer:** ASCII `SEAL` (4), record\_count `u32`, records\_bytes `u64`, sealed\_at `i64`, footer\_crc `u32` over the previous 24 bytes, reserved `u32`.

records\_bytes is the length from offset 64 to the start of the footer, and record\_count the number of records in it. A segment is sealed when its last 32 bytes are a valid footer whose records\_bytes equals the file length − 96. Nothing is ever written after the footer.

**Reading an open segment after a crash:** read records from offset 64 in order. Stop at the first record whose sync, length or checksum is wrong, or that runs past the end of the file. That record and everything after it are a torn write, if nothing valid follows: the writer MUST truncate the file there before appending again. If a valid record does start further on (its sync bytes, length and checksums all pass, on an 8-byte boundary), the bad record is damage, not a torn write: nothing is truncated, and reading resumes at that valid record. The same holds in a sealed segment. The owner copies each damaged stretch to `damaged/<cluster>-<segment>-<offset>.bin` before anything else changes the segment, and reports it (`damaged`, the `damaged` gauge), so damage never loses the records after it, nor anything silently. An open reads a segment only past what its cluster's index and the locator cover (see "Index"): those bytes were durable when the index was written, so a crash can't have torn them, and damage found there later (a flipped bit on disk) is found when the segment is next read whole, by its compaction or `varvo verify`, and reported then. A record counts only if its zero padding is also present and zero, so the next record starts on an 8-byte boundary. A record whose checksums pass but whose content is invalid (an unknown critical tag, a value out of range) is not a torn write: the reader refuses the segment instead of truncating it, so nothing is lost silently.

### Cluster cache (`cache.vv`, file\_type 13)

One per cluster, holding the cluster's three caches as sections: its index (file\_type 2), its vectors (file\_type 10) and its terms (file\_type 11), each exactly as described below, with its own header and checksums. A reader opens the one file and reads the sections it needs, so a recall opens one file per cluster instead of three. The three are written together, as one atomic replace, so they always describe the same records.

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 40 | Common header |
| 40 | 4 | cluster\_no |
| 44 | 4 | reserved, zero |
| 48 | 8 × 6 | offset `u64` and length `u64` of the index, vectors and terms sections, from the start of the file |
| 96 | 4 | header\_crc: CRC32C of bytes 0–95 |
| 100 | 4 | reserved, zero |
| 104 | … | The three sections, back to back in that order |

A store that holds the older separate files (`index.vv`, `vectors.vv`, `terms.vv`) is read as having no cache: its index is rebuilt from the segments at open, and the next write of the caches replaces the three files with `cache.vv`. Below, "the index file", "the vectors file" and "the terms file" mean these sections.

### Index (`.vv`, file\_type 2)

One per cluster. A reader catches up by scanning only the segment bytes after `covered_through`.

**When the caches are written.** A cluster's index, its vectors file, its terms file and its entry in `centroids.vv` are written together, and only when one of these holds: the bytes written to the cluster's segments since `covered_through` reach `segments.cache_rewrite_share` of all its segment bytes; a compaction retired one of its segments; or the cluster has no index file yet. Each rewrite is then paid for by that share of new data, so over a long life the bytes written for caches stay a fixed multiple of the bytes of memory, instead of growing with the store. The records after `covered_through` are held in RAM after every open (their index entries and terms), so the share rule alone would let that RAM grow with the store: a store that grows by a fifth everywhere rewrites no cluster. So, too: when the bytes written since `covered_through`, summed over every cluster the rules above leave alone, pass `segments.cache_unsaved_mb`, clusters are written in order of their share of new data, largest first, until that sum is below half the setting. The order frees the most RAM for the bytes rewritten, and stopping at half means a store just over the line is not rewritten at every close. A cluster whose caches were not written keeps its previous entry in `centroids.vv`, so that entry always matches its index: on open, catching up from `covered_through` adds the newer records to the centroid once. The locator follows the same rule over the whole store. The rule applies at sleep and at close alike.

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 40 | Common header |
| 40 | 4 | cluster\_no |
| 44 | 4 | entry\_count |
| 48 | 4 | covered\_through segment\_no (zero if the cluster has no segment) |
| 52 | 4 | reserved, zero |
| 56 | 8 | covered\_through offset: the end of the last record read in that segment |
| 64 | 80 × entry\_count | Entries |
| end | 4 | file\_crc: CRC32C of every byte before it |

Entries are sorted by memory\_id, 80 bytes each:

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 16 | memory\_id |
| 16 | 4 | segment\_no of the current version |
| 20 | 4 | reserved |
| 24 | 8 | offset of the current version |
| 32 | 8 | first\_seen |
| 40 | 24 | last\_access\[3\], merged from all access records |
| 64 | 4 | access\_count, merged |
| 68 | 1 | class |
| 69 | 1 | level |
| 70 | 1 | trust |
| 71 | 1 | flags: bit 0 deleted, bit 1 pointer (the memory's home is another cluster), bits 2–3 importance |
| 72 | 8 | expires\_at |

A reader need not hold the entries in RAM. It reads them from the index file (whole, for a scan of the cluster, or by binary search over the sorted 80-byte entries, for one memory), and holds in RAM only the entries changed by the records it applied after the file's covered point, including entries removed. The file is checked whole when the store opens it; a binary search reads the entry count from the file's own header, since the owner may have rewritten the file since a guest opened it. RAM then grows with the records since the last rewrite of the caches, which the rule above bounds, not with the number of memories.

How records build the entries, in segment order: a version sets the entry from its header, but keeps the entry's access state (count and times) if that count is higher than the header's; an access adds one to the count and its time to last\_access; a tombstone sets the deleted flag; a pointer makes a pointer entry whose segment and offset are the pointer record's; notes change nothing.

Terms come from each version's `keywords` field. If a version has none, the writer derives them: lowercase the text (İ to i, Unicode's simple mapping: the full one adds a combining dot, which is not a letter), split on every character that is not a letter or a digit, and drop terms shorter than 2 characters. **Scripts written without spaces** (Han U+3400–4DBF, U+4E00–9FFF, U+F900–FAFF, U+20000–2FA1F; Hiragana and Katakana U+3040–30FF, U+31F0–31FF; Thai and Lao U+0E00–0EFF; Myanmar U+1000–109F; Khmer U+1780–17FF) have no spaces to split words at, so a run of such characters gives its overlapping pairs of characters instead ("罗马尼亚" gives "罗马", "马尼", "尼亚"), and one such character alone gives itself. Within a run, a stretch of other letters and digits is a term as before ("cole的音乐" gives "cole", "的音", "音乐"). Text in other scripts gives the same terms as before this rule; a store written before it, holding text in these scripts, finds that text by its words only once its caches are rebuilt (`varvo repair`). A memory holds a term while it is not deleted, its home is this cluster and its current version has the term. The terms are kept in the terms file, not in the index, so a reader never has to hold them all.

### Vectors (`.vv`, file\_type 10)

One per cluster, written with its index (by atomic replace, during sleep and on close). It holds the embedding of every live entry, side by side, so recall reads one file instead of every segment. It is a cache: the segments rebuild it. At 8 bits, losing it or finding it stale changes no result. At 4 bits, losing it can change results a little: recall without it reads the segments and ranks every candidate exactly, while through it the meaning ranks past the rescored candidates (Recall, step 4a) are approximate, and fusion with keyword ranks gives them some weight. Measured on a 221k-memory store, recall through 4-bit files returned 96% of the hits 8-bit files return, with the same recall of the exact top 10 (BENCHMARKS, "4-bit vectors files"). A store that must give the same results whatever state its caches are in keeps 8 bits.

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 40 | Common header |
| 40 | 4 | cluster\_no |
| 44 | 4 | row\_count |
| 48 | 4 | covered segment\_no: the index's covered\_through when written (zero if none) |
| 52 | 2 | dims |
| 54 | 1 | encoding |
| 55 | 1 | reserved, zero |
| 56 | 8 | covered offset |
| 64 | stride × row\_count | Rows, sorted by memory\_id |
| end | 4 | file\_crc: CRC32C of every byte before it |

The encoding byte is the store's (1 float16, 2 int8), or **3, 4-bit**, which only a vectors file uses, when `recall.vector_bits` is 4: the `float32` scale (the largest absolute value over 7), then the values two to a byte, the first in the low four bits, each a signed four-bit integer from −7 to 7, value = integer × scale, a last high half zero when dims is odd. They are made from the record's embedding in the stored (rotated) space, so a 4-bit row is about half an int8 row; recall rescores its best candidates from the records (Recall, step 4a). Measured on 200,000 LongMemEval-M rounds: 4-bit rows rescored at 50 found 96.2% of the exact top 10, as int8 rows do (THEORY, "Latent and 4-bit vectors"). A file whose encoding is neither the store's nor 3 with `vector_bits` 4 is not used.

A row is: memory\_id (16), segment\_no `u32` of the record its embedding came from (the entry's current version, or its pointer record), home cluster `u32` (zero when the memory's home is this cluster), offset `u64` of that record, the embedding's norm as `f32` (computed from the decoded float32 values, at least 1e-12), the embedding bytes in the store's encoding, then zero padding to a multiple of 8. The stride is 36 plus the embedding length, rounded up to 8.

Recall uses a row only if the memory's index entry is live and points at that row's segment and offset. Entries no row matches are read from the segments: the bytes after the covered point (one read per segment), then any entry still missing one record at a time. If the file is missing, fails its checks, or names another cluster, dims or encoding, recall reads the cluster's segments whole. Because a row holds the record's own embedding bytes, the results are exactly those of a full read.

### Terms (`.vv`, file\_type 11)

One per cluster, rebuilt from the records whenever the index is, and written before the index, so a terms file is never older than the index beside it. It lists, for each term, the memories that held it when it was written, and is built to be read one term at a time: a reader holds none of it.

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 40 | Common header |
| 40 | 4 | cluster\_no |
| 44 | 4 | entry\_count |
| 48 | 4 | covered segment\_no: the index's covered\_through when written (zero if none) |
| 52 | 4 | block\_count, at least 1 |
| 56 | 8 | covered offset |
| 64 | 4 | term\_count |
| 68 | 4 | header\_crc: CRC32C of bytes 0–67 |
| 72 | 32 × entry\_count | Entries, sorted by memory\_id |
| … | 8 | entries\_crc: CRC32C of the entries `u32`, then 4 zero bytes |
| … | 4096 × block\_count | Slot blocks |
| … | … | Term lists, sorted by term bytes |

An entry is: memory\_id (16), segment\_no `u32` of the version its terms came from, that version's token count `u32` (its terms with repeats, as derived above), and the version's offset `u64`. There is one for each memory holding at least one term, and an entry number is its position (the first is 0).

A slot block is 255 slots of 16 bytes, then a CRC32C `u32` of those 4080 bytes and 12 zero bytes. A slot is the term's hash `u64` (FNV-1a, 64-bit, over the term's UTF-8 bytes), then the offset `u32` of its list from the start of the file and the list's length `u32`; an empty slot is all zeros. Slots are numbered across blocks (slot *i* is slot *i* mod 255 of block *i* div 255). A term goes in slot hash mod (255 × block\_count), or the next empty slot after it, wrapping around. block\_count is the smallest that keeps at least half the slots empty.

A term list is: term length `u32`, the UTF-8 term, count `u32`, then for each memory holding it, by ascending entry number, the entry number `u32` and how many times the term occurs in that version `u32` (at least 1), then a CRC32C `u32` of the list's bytes before it. With the token counts, these are all keyword ranking needs from a listed memory: its text is read only if it is returned. Lists follow the blocks back to back, with nothing after the last.

**Reading a term.** Hash it, read the block holding its slot, and scan forward from the slot until an empty one: a slot with the same hash names a list, which counts only if its term is the same bytes. A memory holds the term if an entry of the list points at the version its index entry points at now (and that entry is not deleted or a pointer), or if a version indexed since the reader's index was loaded holds it. A reader keeps the terms of only those versions. A version recorded in the file and still current is found there, and a newer one is in what the reader keeps, so the answer is exact even when the file was written by another process after the reader's index. If the file is missing or fails a check, a reader reads the current version of every live memory whose home is this cluster instead, and the owner writes the file again at the next sleep or close, whatever the new data, since every recall of that cluster is slow until then.

### Centroids (`.vv`, file\_type 3)

Common header, model\_hash `u64`, dims `u16`, encoding `u8`, count `u32`, then per cluster: cluster\_no `u32`, live\_records `u32`, centroid vector, and last a file\_crc `u32` of every byte before it. A centroid is the mean embedding of the cluster's live memories; a cluster with none has a zero vector. At 1,024 float16 dimensions this is about 2 KB per cluster, so 10,000 clusters fit in about 20 MB of RAM.

### Focus (`.vv`, file\_type 4)

Common header, count `u32`, then per entry: memory\_id (16), added\_at `i64` (agent clock), pinned\_until `i64` (agent clock; the entry is never evicted before it; zero = not pinned), then a file\_crc `u32` of every byte before it. It lists only ids; contents come from the segments.

Focus holds at most `focus.max_entries` memories (64 by default, *provisional*). Recall adds each returned memory, or refreshes its added\_at. When it is full, the entry with the lowest strength that is not pinned is removed. On open, every `pinned`-class memory found in the indexes is added back, so losing the focus file never loses pinned memories.

### Archive (`.vv`, file\_type 6)

Common header, then compressed blocks: compressed\_len `u32`, raw\_len `u32`, crc `u32` of the two lengths and the compressed bytes, then a [Zstandard](https://www.rfc-editor.org/rfc/rfc8878) frame holding whole records as they were in their segment, each with its zero padding, except that a version record is stored without its embedding (embed\_dims 0, checksums recomputed). Archived versions are only fetched by id, never by meaning, so the embedding would be dead weight: in a simulated year it was most of what decay added to disk. A block holds at most 64 MiB of records (raw\_len ≤ 67,108,864): a writer with more splits them into several blocks, back to back, between records, and a reader refuses a block that claims more, before allocating anything for it, so a crafted length can't make it allocate without bound. A record must therefore fit one block, and a store's `max_record_bytes` is at most 64 MiB. Archive files are append-only like segments; only Delete rewrites them. A writer starts the next file, `a` and the next number, once the current one reaches `archive.file_mb` (0: each archiving transaction starts a new file); readers take every numbered file in order. Wherever this spec says a version is moved to the archive, it means: copied into an archive block now, while its original bytes stay in their segment until compaction drops them.

A reader that finds a damaged block steps over it, by its compressed\_len, only when a whole block follows; otherwise the damage ends what it reads of the file. So damage in the middle of a file costs only that block's versions.


### Cold archive (`aNNNNNNNN.cold`)

An archive file other than the newest may be kept elsewhere, an object store for example, to free the disk: it is **offloaded**. Offloading copies the file there, reads the copy back and checks its length and CRC32C, and only then writes, by atomic replace, a stub beside where the file was, `archive/aNNNNNNNN.cold`, and removes the file. The stub is JSON: `file` (the archive file's name), `len`, `crc32c` (of the whole file), `location` (where the copy is, in the words of the program that put it there) and `checksum`, the CRC32C of the JSON written without the `checksum` key, as MANIFEST's. A store may hold both a file and its stub after a crash: the file wins, and the stub is stale. A crash after the copy is put but before its stub is written leaves a copy no stub names; offloading the file again replaces it when the location is named after the file, as a folder's or a bucket's is.

- **Reading a cold file.** A program may give a store a cold archive, before it opens the store or after: three operations, to put a file and return its location, to get the bytes at a location, and to remove them. A read of a cold file gets it, checks its length and CRC32C against the stub, keeps it in `tmp/` for the rest of the session, and reads it as a file. Without a cold archive, or if the copy fails its checks, the read fails with an error that names the file: it never answers as if the archived versions did not exist. This holds for a locator rebuilt from the records, which reads every archive file.
- **Fetching back.** A file is made hot again by getting it, checking it, writing it in its place, then removing its copy and its stub. The copy goes too: once the file can change again (a purge rewrites it), a copy left behind could keep text that was deleted.
- **Delete.** A purge fetches the cold files that hold a version of a memory it removes (the locator lists every archived version's file), writes each rewritten file in its place through the journal, then removes the copy from its location, the fetched one in `tmp/`, and the stub, in that order, so a crash leaves at worst a stale stub: after a purge, a deleted memory's text is in no file of the store and no copy the store put elsewhere. Without a cold archive the purge fails, and the memory stays unpurged (but deleted) until it can run. A copy the location keeps on its own (an object store's versions or backups) is beyond the store's reach; the operations page says so. A stale stub's copy is removed the next time the store has a cold archive.
- **Snapshots** list stubs beside the archive files: a snapshot's stubs name the same copies, which are never changed, only removed by a purge or a fetch back, in either store; the snapshot's reads of those files then fail with an error that names them. Encrypting a store (`encrypt_into`) needs every archive file hot.


### Locator (`.vv`, file\_type 8)

One per store. It is kept in RAM while the store is open and written by atomic replace during sleep and on clean close, when the rule above calls for it. It records how far it covered each cluster and the archive; on open it is caught up from the records and archive blocks after those points. If it is missing or damaged, it is rebuilt by reading every cluster's segments and the archive. Records are read cluster by cluster, not in the order they were written, so after catching up or rebuilding, each memory read takes its home and pointer from the clusters' indexes: home is the cluster holding its live version, pointer the cluster holding its live pointer, or zero. Its two largest parts live in files of their own, read a piece at a time: the words in `words.vv` and the memories in `places.vv`. RAM holds only what changed since those were written.

Common header; covered points: count `u32`, then per cluster cluster\_no `u32`, segment\_no `u32`, offset `u64`; the archive's covered point: archive file number `u32`, offset `u64`; then four sections, each a count `u32` followed by sorted entries; and last a file\_crc `u32` of every byte before it.

| Section | Entry | Used for |
| --- | --- | --- |
| Memories | memory\_id (16), home cluster `u32`, pointer cluster `u32` (zero if none), archived count `u32`, then its archived versions oldest first: version\_id (16), level `u8`, 3 zero bytes, archive file number `u32`, offset `u64`. Written empty: the memories are in `places.vv` (see "Places"). A reader still accepts a locator that holds them, from a store written before `places.vv`, and then has every memory | Delete, `links`, `sources`, pointers, recall detail |
| Terms | term length `u32`, the UTF-8 term, cluster count `u32`, then the sorted cluster numbers `u32` that hold it. Written empty: the words are in `words.vv` (see "Words"). A reader still accepts a locator that holds them, from a store written before `words.vv`, and then has every word | Exact-word search across the store |
| Cache keys | key hash (32), memory\_id (16) | Finding a cached tool result by its exact call |
| Sessions | session\_no `u64`, count `u32`, then its memory ids (16 each) in write order. Written empty: a session is a term (see "Replay"). A locator that holds sessions is from a store written before session terms: on open, the owner deletes every cluster's `cache.vv`, then `words.vv`, `places.vv` and `locator.vv` last, and they are rebuilt from the records, now with session terms | Replaying an episode in order |

### Words (`words.vv`, file\_type 12)

One per store: each word of the store and the clusters holding it, for the exact-word step of recall. It is built to be read one word at a time, so a reader holds none of it, and only the words noted since it was written. It is written with the locator, before it, so it is never older than the locator. It is a cache: if it is missing, or fails its checks when the store opens (the header, every list's CRC, the words ascending, each list in its slot and every slot accounted for), the locator is rebuilt from the records. A reader does these checks with the lists read in order through a buffer, holding one list and, for each slot, a 4-byte digest of its hash, offset and length (0 for an empty slot), not the words or the 16-byte slots. A list that fails later, when read, is skipped (the word loses only its exact-word clusters), and a save that finds one rebuilds the locator from the records instead of merging.

Common header, then block\_count `u32` (at least 1), word\_count `u32`, a CRC32C `u32` of bytes 0–47 and 4 zero bytes (56 bytes); then the slot blocks and the word lists. The blocks, the hash and the slot rule are the terms file's (see "Terms"). A word list is: word length `u32`, the UTF-8 word, count `u32`, the cluster numbers `u32` holding it, ascending, then a CRC32C `u32` of the list's bytes before it.

A save writes every word: the file's and those noted since. After a delete's purge, which rebuilds the locator from the records alone, it writes only what the records hold, so a deleted memory's words go with it. A cluster may have lost a word since; recall reads that cluster's own terms file.

### Places (`places.vv`, file\_type 14)

One per store: each memory's home cluster, pointer cluster and archived versions, as the locator's memories section held them. Its rows are fixed-size and sorted by memory\_id, so a reader finds one memory by binary search, holding none of them, and only the memories noted since it was written. It is written with the locator, before `words.vv` and the locator, so it is never older than the locator. It is a cache: if it is missing, or fails its checks when the store opens, the locator is rebuilt from the records. Those checks are the header's, the file's length (exactly 56 + 36 × (row\_count + archived\_count) bytes), and every row's and archived version's CRC, with the rows ascending. A row that failed later would hide its memory, so all are checked; a reader does this in a fixed-size buffer, holding none of them.

Common header, then row\_count `u32`, archived\_count `u32`, a CRC32C `u32` of bytes 0–47 and 4 zero bytes (56 bytes). Then row\_count rows of 36 bytes, ascending by memory\_id with no repeats: memory\_id (16), home cluster `u32`, pointer cluster `u32` (zero if none), first archived `u32`, archived count `u32`, and a CRC32C `u32` of the row's 32 bytes before it. Then archived\_count archived versions of 36 bytes: version\_id (16), level `u8`, 3 zero bytes, archive file number `u32`, offset `u64`, and a CRC32C `u32` of the 32 bytes before it. A row's archived versions are entries first … first + count − 1, oldest first; the rows' ranges follow each other in row order, from 0, and together cover every entry. The file ends there.

A save writes every memory: the file's, with those noted since in their place. A reader that cannot read a row it needs while noting a record marks the locator, and the next save rebuilds it from the records instead; so does a save that finds a damaged row while merging. After a delete's purge, which rebuilds the locator, the save writes only what the records hold.

## Embedding rotation

int8 rounds each value to one of 255 steps of the vector's largest value, so a few large dimensions waste most of the steps of the rest. Rotating a vector first spreads every dimension's weight evenly, and cosine similarity is unchanged by a rotation. On 221k sentences with bge-small-en-v1.5, int8's top 10 agreed with exact search for 98.38% of results without rotation and 99.44% with it (float16: 99.98%), at the same size.

When `MANIFEST`'s `embedding.rotation` holds a seed (`u64`), every embedding a writer stores, and every cue recall compares, is first transformed as below; readers compare everything in that space. New stores get a seed (the store id's last 8 bytes, as a little-endian `u64`) unless the creator gives one, so two stores built from the same embeddings compare them alike; a store without one stores embeddings as given. A model change keeps the seed and transforms the new model's embeddings at their own dimensions.

The transform of a vector x of n float32 values, all arithmetic in float32:

1. Draw from SplitMix64 seeded with the seed: each draw adds 0x9E3779B97F4A7C15 to the state (wrapping), then z = state; z = (z ⊕ (z ≫ 30)) × 0xBF58476D1CE4E5B9; z = (z ⊕ (z ≫ 27)) × 0x94D049BB133111EB; the draw is z ⊕ (z ≫ 31).
2. Signs: for i = 0 … n−1, sᵢ = −1 if the next draw is odd, else +1.
3. Permutation: p = 0 … n−1; for i = n−1 down to 1, swap p[i] with p[d mod (i+1)], d the next draw.
4. u[k] = s[p[k]] × x[p[k]].
5. b is the largest power of two that divides n. Within each run of b values of u, in place, for h = 1, 2, 4, … < b: for each pair at j and j + h with j mod 2h < h, replace (a, c) by (a + c, a − c). Then multiply every value by 1/√b (√b as float32, then its float32 reciprocal).

The result has the same norm as x, up to float32 rounding.

## Journal and crash recovery

Any change that touches more than one file goes through the journal first, so a crash leaves the store either before or after the change, never between. A single append to one open segment does not need the journal: the torn-write rule in Segment covers it.

**Needs the journal:** rewrite with archiving, gisting, cluster split and merge, compaction, re-placement after a model change, delete, any atomic file replace done as part of a larger change.

### Journal file (`.vv`, file\_type 5)

Common header, then entries. Each entry: sync `JRN1` (4), entry\_len `u32` (the whole entry, crc included), tx\_id `u64`, entry\_type `u8`, 3 reserved bytes, payload, crc `u32` over everything before it. Entries are not padded. A reader stops at the first entry whose sync, length or crc is wrong. Paths are relative to the store folder, written as `u32` length + UTF-8; recovery refuses an empty or absolute path or one with `..`, so a damaged journal can never touch a file outside the store.

| Entry type | Code | Payload |
| --- | --- | --- |
| BEGIN | 1 | Paths the transaction may create (new clusters, segments, temp files): count `u32`, then the paths |
| APPEND | 2 | cluster\_no `u32`, segment\_no `u32`, offset `u64`, length `u32`, CRC32C of the bytes `u32`, version\_id (16), then the record's full bytes with their padding (length bytes) |
| CREATE\_CLUSTER | 3 | cluster\_no `u32` |
| SEAL | 4 | cluster\_no `u32`, segment\_no `u32`, offset `u64`, then the 32 footer bytes |
| ARCHIVE | 5 | archive file number `u32`, offset `u64`, count `u32`, then per version copied: version\_id (16), cluster\_no `u32`, segment\_no `u32`, offset `u64`; then block length `u32` and the whole block's bytes |
| REPLACE\_FILE | 6 | temp path, final path, CRC32C of the new content `u32` |
| RETIRE | 7 | Path of a file or cluster folder to remove; redoing it when the path is gone does nothing |
| COMMIT | 8 | none |
| APPLIED | 9 | none |
| DRAIN | 10 | Inbox id (the guest id, 16 bytes) and the offset `u64` this transaction applies it through. Redoing it does nothing; the REPLACE\_FILE of the `.mark` in the same transaction carries the offset |
| SWITCH\_CLUSTERS | 11 | None. Moves `clusters.next/` into place by way of `clusters.old/` (SPEC #88) |

### Write order for one transaction

1. Prepare everything first: helper-model output, the bytes of every new record, and the temp files for any REPLACE\_FILE steps, written into `tmp/` and fsynced. No lock is held during model calls.
2. Take the locks of every cluster involved and hold them until step 7.
3. Fsync the open segments involved. Every earlier plain write is then on disk, so the offsets about to be journaled can never land after a gap. A segment that has had nothing appended since its last fsync in this process needs none: that fsync already covered every byte. A segment opened after a restart has not been fsynced in this process yet, because its bytes may still be only in the OS cache.
4. Append BEGIN, then one entry per step, then COMMIT. APPEND entries carry the full bytes of their record. Fsync the journal file. The change is now decided; nothing in the store has changed yet.
5. Do the steps in order: appends, seals, archive copies, file replaces.
6. Fsync every file and folder touched. Only then do the RETIRE steps.
7. Append APPLIED and fsync the journal.

Everything a step needs is checked before COMMIT (for example, that a new record fits `max_record_bytes`), so a decided step fails only on I/O. If one does fail, the writer MUST NOT append anything to the store until recovery at the next open has finished the transaction; a later record would take the journaled offset and be overwritten by the redo.

### Recovery on open

1. Read the journal files in name order, keeping only entries whose CRC is valid.
2. For each transaction with COMMIT but no APPLIED: redo every step. Each step MUST be safe to repeat. An APPEND writes the record bytes from the journal at its offset, unless they are already there with the same CRC. A REPLACE\_FILE is skipped if the final file already has the target CRC. An ARCHIVE writes the block bytes from the journal at its offset unless they are already there, so redoing never depends on the compressor giving the same bytes twice; an archive file missing, or shorter than its header (a kill while it was being created, after the commit), is created again with its header first.
3. For each transaction with BEGIN but no COMMIT: nothing was applied. Delete the paths listed in its BEGIN.
4. Delete whatever is left in `tmp/`. If `tmp/` is missing (a copy that dropped empty folders), create it: it only ever holds scratch files.
5. For each open segment, apply the torn-write rule.
6. Rebuild any index whose `covered_through` is behind its segments, then catch up the locator.
7. When every transaction in a journal file is APPLIED, that journal file MAY be deleted. Archive files then get the torn-write rule: blocks are read from offset 40, and the file is cut at the first block whose crc fails.

Recovery is run by the owner. When it finishes, the owner drains every inbox from its `.mark` offset, applying the torn-write rule to each inbox first.

## Strength model

Strength is ACT-R base-level activation, computed from the header alone with Petrov's hybrid approximation. When the older uses are evenly spread it stays within 0.03 of the exact value; with randomly placed uses its bias stays under 0.02 and its typical error is about 0.035 (see Accuracy check).

**Exact form.** For a memory accessed n times, where tⱼ is the time since the j-th access (in seconds on the agent clock) and d is the decay (0.5):

```latex
B = \ln \sum_{j=1}^{n} t_j^{-d}
```

**Creation is the first use.** A memory's creation counts as its first access, at first\_seen: n = access\_count + 1, and the recent times are the newest three of first\_seen and last\_access. That is what the table below assumes.

**Stored form.** Keeping every access time would grow without limit, so headers keep only the 3 most recent times, the count n, and the first time. The older accesses are assumed to be spread evenly between the first access and the 3rd most recent ([Petrov 2006](https://alexpetrov.com/pub/iccm06); a [2018 comparison](https://rd.springer.com/content/pdf/10.1007%2Fs42113-018-0015-3.pdf) found this hybrid form more accurate and more robust than ACT-R's older shortcut):

```latex
B \approx \ln\left( \sum_{j=1}^{k} t_j^{-d} + \frac{(n-k)\,(t_n^{1-d} - t_k^{1-d})}{(1-d)\,(t_n - t_k)} \right), \quad k = \min(3, n)
```

Here tₙ is the time since the first access. When n ≤ 3 the second term is zero. Time is clamped to at least 1 second.

**The agent clock (decided).** Decay runs on the agent's own clock, which moves only while the agent is working. Each time the store is used at wall time w:

```latex
\text{agent\_time} \mathrel{+}= \min(w - \text{last\_wall\_time},\ \text{idle\_cap})
```

Then last\_wall\_time is set to w. A short pause counts fully; a long idle gap counts as at most `idle_cap_seconds` (30 minutes by default). An agent left unused for 3 months comes back with its memories as they were. The clock never runs backward: if the wall clock jumps back, the step counts as zero.

**Accuracy check** (2,000 trials each, uses over up to 90 days, d = 0.5). Evenly spread uses: mean error 0.019 at 5 uses, 0.022 at 20, 0.012 at 100. Uniformly random uses: mean signed error +0.016, +0.014, +0.004 (bias), mean absolute error 0.017, 0.037, 0.034, worst single case about 0.17. An error of 0.035 in strength is the same as misjudging a memory's age by about 7%.

**What the default thresholds mean.** For a memory used once, B = −d · ln(t):

| Used once, this much agent time ago | B | Level with default thresholds |
| --- | --- | --- |
| 1 active hour | −4.09 | 0 verbatim |
| 8 active hours | −5.13 | 1 trimmed (just crossed) |
| 40 active hours | −5.94 | 2 gist (just crossed) |
| 160 active hours | −6.63 | 3 merged (just crossed) |

Each extra use raises B, so a memory used often stays detailed far longer.

**Importance (decided).** The header's importance byte raises strength before levels are checked: Bₑ = B + `importance_boost` × importance, 0.5 by default *(provisional)*. For a memory used once, "important" (+0.5) stays at each level about 2.7 times longer, and "critical" (+1.0) about 7.4 times longer. Only trust 2 or higher may set importance, so outside content can't make itself important.

**Rules by class:**

- `normal` and `episode`: levels follow the thresholds. A level only goes down, never up; a needed detail is fetched from the archive instead.
- `pinned`: strength is computed for ranking but never lowers the level.
- `cache`: no levels; removed at `expires_at`.

**Access recording.** Each recall queues one access record (48 bytes) per memory returned to the agent; the home cluster's writer appends it. Memories that were only scanned are not counted, so reading a folder doesn't strengthen everything in it.

## Operations

Write, recall and the lookups run on the agent's path and must be fast; sleep, delete and a model change do the heavy work in the background.

### Write

1. Check the content against `max_record_bytes`, and refuse a memory whose record would be larger at the write call itself, before anything is queued; a batch with one such memory writes none. The caller splits long content, since each part needs its own embedding, and may link the parts with the `links` field.
2. Set class, source\_kind, trust and importance from the caller (see Trust and provenance). Refuse a trust above what the source may claim: user and system 3, agent 2, tool 1, web 0, derived from memories 3 (sleep gives it the lowest trust of its sources).
3. The caller embeds the content with the `MANIFEST` model; the store records which model, and never embeds itself. An embedding of another length is refused, and so is one holding a value that is not finite (NaN or infinity) or whose length (its L2 norm, in 32-bit floats) is not finite; recall refuses such a cue the same way. One would turn every similarity it takes part in into NaN, and rank it first or last for every cue.
4. Find the nearest centroid. If the store has no clusters, create `c00000001`. That cluster is the memory's home.
5. Append a version record to the home cluster's open segment. Seal and start a new segment if `seal_bytes` is reached.
6. Spill: append a pointer record to one more cluster, chosen to cover where the home cluster misses (SOAR, [Sun et al. 2024](https://arxiv.org/abs/2404.00774)). With x the memory's embedding and h its home's centroid, both scaled to length 1, and r = x − h: among the 8 clusters other than home whose centroids are nearest to x (clusters with live memories only), pick the c (scaled to length 1) with the smallest ‖x − c‖² + `spill_weight` × (⟨x − c, r⟩ / ‖r‖)². The second term prefers a cluster whose offset from x runs across the home's, not along it, so a cue the home cluster misses is likely to find the memory there. A store without `spill_weight` adds a pointer only if the second-nearest centroid is within `boundary_margin` of the nearest. A memory has exactly one home: rewrites, fades, notes and accesses happen only there. A missing pointer is harmless, so this needs no journal; sleep repairs it.
7. Add the memory to the locator, and update the home cluster's centroid in memory as a running mean. Both are written to disk during sleep.

A write is durable once its segment is fsynced. Implementations MAY group several writes into one fsync, but MUST NOT report success before it. By default, writes are grouped for up to group\_commit\_ms (100 ms).

### Recall

1. The caller embeds the cue with the `MANIFEST` model.
2. Pick the `probe` clusters with the nearest centroids. A cue term held by at most `recall.exact_term_clusters` clusters is rare (a name, a number, a code): add the clusters the locator lists for it.
3. Read those clusters in parallel. Skip deleted, expired and replaced versions. For meaning search a cluster is read through its vectors file (see "Vectors"): one read, plus the records written since the file was saved. Only the records whose text is needed (BM25 matches and the hits returned) are then read, one each. If the vectors file can't be used, or a cue term would need more than 64 texts from one cluster, that cluster's segments are read whole, one sequential read each.
4. For each pointer record that matches, read the memory once from its home cluster.
4a. **Rescore.** Similarities taken from 4-bit vector rows (`recall.vector_bits` = 4, see "Vectors") are approximate: over every cluster read, the `recall.rescore` candidates with the highest such similarity, and at least as many as the recall returns, get their similarity again from their record's own embedding (the current version, or for a pointer its home's), before scoring. With 8-bit rows nothing is rescored.
5. Score each memory: score = similarity + `strength_weight` × σ(Bₑ + `strength_offset`), by default 0 × σ(Bₑ + 5.5), so similarity alone (a store may set a weight: strength then favors what is used often and lately), where σ is the logistic function and Bₑ is strength with importance added *(weights provisional)*. Exact-word matches are ranked separately with BM25 over the keyword index, and the two rankings are fused by reciprocal rank fusion, weighted by meaning\_weight.
6. Optionally, keep only memories that pass a **filter**: a lowest trust, classes, source kinds, a session, a window of `created_at`, the agents that wrote them (the `agent` key of their provenance; Trust rule 7), kinds (see "Media"). It is applied while taking the top K from the ranked candidates, which goes on past those that fail, so it never returns fewer than K while enough memories pass in the clusters read. Optionally, **rerank**: the top N (N ≥ K) go with the cue to a function the caller gives, which scores each, and the K best by that score are returned. Return the top K, each with its trust and its level, and for citing it: its version id, source kind, provenance and `created_at`. A level above 0 means the text is a shortened version: the agent can fetch the fuller one with Recall detail, and must not take a missing detail as absent.
7. Hand one use per memory returned (after reranking: only the K returned, not the N looked at) to its home cluster's writer, and add the memories to `focus`. Recall itself never writes to a segment, so it never waits for a lock. The writer counts the use in its index at once, so strength sees it, and writes it to disk later in a batch: per memory, its three newest uses as access records, the oldest of them carrying the earlier uses as a count. Applying those records gives the same count and the same three newest times as one record per use. Batches are written at flush and close, before every maintenance pause and every rewrite of that cluster, and when the writer holds uses for more than 4,096 memories. Uses not yet written MAY be lost in a crash.
8. Optional speed-up: advise the OS to pre-load the next-nearest clusters.

A memory at level 3 whose `links` field points to a merged memory is replaced by that merged memory in the results.

### Media

A memory may stand for a file: an image, a video, a sound. Its `media` field says the file's type and where it is; its text is what the caller writes about it (a caption, a file name), and its embedding is the file's, from a model that puts text and files in one space, so a text cue can recall it. The store keeps no copy of the file: the file is the caller's, and deleting the memory leaves it.

- **Kind:** a memory's kind is the part of its media type before `/` (`image`, `video`, `audio`), lowercased; a memory with no `media` field is of kind `text`. A version with a media field holds the term `kind:` and its kind, in its cluster's terms and in `words.vv`, like the session term: derived from the field, not counted in BM25's lengths, and never produced by a cue.
- **Exact text:** a memory with a media field holds the file's embedding, not its text's, so it is never taken as a text's embedding to reuse; and writing without duplicates takes it as the same memory only if its media field is the same too (two pictures may share a caption).
- **Sleep:** a media memory may fade (its text grows shorter; its file and embedding stay) but is never merged: a merged memory stands for no file.
- **Recall by kind:** a filter may name kinds. Such models score a text cue far nearer any text than the right picture, so a recall over texts and files alike almost never returns a file, and the nearest clusters to a text cue hold mostly texts. So a recall whose filter names a kind other than `text` also reads, for each such kind, the `probe` clusters with the nearest centroids among those `words.vv` lists for its term. The rest of recall is unchanged.

### Recall detail, cache lookup and replay

Four lookups go through the locator instead of the centroids:

- **Recall detail:** given a memory id and a level, return its newest archived version at that level, or its most detailed one if no level is given. The memory's level does not change, and it counts as one access.
- **Replaced version:** given a memory id, when its current version was written by a source (not derived, source kind ≠ 4: a keyed fact replaced, a correction or an addition), return the archived version it names as `prev_version_id`: what the memory said before. Nothing when the current version is a fade or merge, or the first. It counts no access.
- **Cache lookup:** given a tool name and its arguments, hash them, find the memory id under Cache keys, and return it if it has not expired.
- **Replay:** given a session number, return that session's memories in write order. A version with session\_no n ≠ 0 holds the term `session:` and n in decimal, in its cluster's terms and in `words.vv`, like the text's words. It is derived from the header, never stored in the body, and no cue can produce it (the tokenizer splits on `:`); it is not counted in BM25's lengths. Replay reads the clusters that `words.vv` lists for the term, then each cluster's list, and returns the live memories whose current version is still in session n, sorted by memory\_id (UUIDv7 order is write order). Nothing per session or per memory is held in RAM.

### Assemble context

Input: a cue (text and embedding) and a budget in characters. Output, in this order:

1. **Stable part:** every memory pinned in focus (pinned class, or pinned with `focus_pin`) that is still live, in memory-id order, one per line as `[trust N] text`. The same pinned memories at the same versions give the same bytes, so a prompt that starts with it keeps the same prefix from turn to turn. It comes with a CRC32C of its bytes, so the caller can tell when it changed.
2. **Fresh part:** recall's results for the cue, best first, skipping memories in the stable part and any whose text (lowercased, whitespace collapsed) equals one already taken, which keeps the more trusted copy. They are taken in rank order while they fit in what the stable part left of the budget. One that doesn't fit is cut at a word boundary to what is left, with `…` after it, if at least 8 of its words fit; otherwise it is skipped. Later, shorter ones may still fit either way. Each carries its trust and level, as recall returns them, and its form: `full` (all of a level-0 version), `short` (all of a faded version, level 1 or more: the full text is in the archive), or `cut` (cut here to fit). A caller that needs a `short` or `cut` memory whole asks for its detail.

The stable part is never cut to fit: pinned memories are what the agent must always see, so a stable part over the budget leaves the fresh part empty.

**Keeping the order** (`recall.context_keep_order`, off by default): once the fresh part's memories are chosen, those that this program's last context also held come first, in that context's order, and the new ones after them, best first. The memories chosen are the same; only their order changes, so a model server's or provider's reuse of a prompt's prefix reaches further. Measured on LoCoMo conversations replayed turn by turn, each turn's text the cue, 4,000 characters (BENCHMARKS, "A context's reusable prefix"): consecutive contexts shared 21% of their memories, and the share of each context repeating the one before rose from 0.02% to 4.5%. Its effect on answers is not measured yet.

**Whole memories, when the caller asks.** With `whole` set, each faded fresh hit is given at its verbatim text from the archive, when the archive has it, before the budget is applied. A faded conversation memory keeps the user's words and loses the assistant's first (`Dialogue`, "Sleep"), so a question about what the assistant said needs it. The store reads no meaning into the cue's words: the caller decides, with its own model (an MCP agent sets `whole` on `context` when the question asks what it said). Measured on LongMemEval (BENCHMARKS, "What a fade keeps"): a 7B reader deciding from the question alone caught 50 of the 56 questions about what the assistant said and set it wrongly for 5 of the other 444, and with the user's words otherwise 68.3% were answered, as with the English phrase list it replaces, against 62.5% with every round whole.

### Context and the model's KV cache

The model's KV cache holds the per-token keys and values a model keeps for what it has read. Varvo decides what fills it: the context it assembles is the part of every prompt that grows with what is remembered. This section is informative, except where a rule is stated.

- **What a token costs.** With grouped-query attention, a token held in the KV cache takes 2 × layers × KV heads × head dimension × bytes per value. It depends on the model, not on its size: Qwen2.5-7B (28 layers, 4 KV heads of 128, 16-bit) takes 57,344 bytes a token, and a model with multi-head latent attention, which stores one compressed vector per token and layer, takes much less at a larger parameter count. So a context budget is best set in tokens from the model's KV bytes per token and the memory a session may spend, not from its context window. Measured on LoCoMo with Qwen2.5-7B (BENCHMARKS, "Free runs on a local model"): Varvo's 20 recalled turns are about 860 tokens, 49 MB of KV a question, against about 19,900 tokens, 1.1 GB, for the whole conversation.
- **What can be reused.** A model or provider reuses the KV cache of a prompt's prefix when its bytes repeat. The stable part comes first and keeps the same bytes while the pins don't change, and the meter counts the contexts whose stable part matched the previous one (`stable_prefix_reused`), so a caller can see how often that prefix was reusable. The fresh part changes with every cue and is not reusable; keep it after the stable part.
- **Keeping a memory's KV (being studied).** A memory's text could be computed into KV once and kept, so a context made of recalled memories is loaded rather than computed again for each question. No byte layout is fixed until it is measured: what a model loses when memories computed apart are joined (each memory attends only to itself), how positions are shifted, and the bytes a memory takes (57,344 bytes a token for Qwen2.5-7B at 16 bits, about 5.7 MB for a 100-token memory, before quantizing). Whatever layout is chosen keeps three rules. A memory's KV is a cache, like an index: it is derived from the memory's text and the model, never the only copy of anything, and may be deleted and computed again. It is keyed by the memory's version id and the model's id, so a rewritten memory or another model never reuses it. And memory text stays data: KV computed from it is only ever read as context, never as instructions.

### Related

The memories connected to one: through its `links` (the memory ids it names), and through its entities, every live memory holding the same `entity:` term, found through the words file and each cluster's terms like any exact word. Walked breadth first to a given depth, each memory reported once with the depth it was first reached at, up to a limit. A version written from another one (a rewrite, a fade, a merge) carries its links and entity terms over, with the keyword tokens of its own text, so the connections outlive the text that made them.

### Tool cache

A tool's result kept so the same call isn't made twice, and dropped as soon as what it depends on changes.

- **Opt in:** only tools listed in `cache.tools` are cached. A put or lookup for any other tool is refused. A tool with effects (sending, writing, paying, deploying) must never be listed: its "result" is not a fact to reuse.
- **Key:** SHA-256 of `varvo.tool`, one zero byte, the tool name, one zero byte, its listed `version`, one zero byte, the arguments normalized, one zero byte, and an environment string the caller may give (a working folder, a commit), empty if none. Arguments that parse as JSON are written back compactly with every object's keys sorted; other arguments have their whitespace collapsed. So `{"b":1, "a":2}` and `{"a":2,"b":1}` are one call.
- **Put:** a `cache` memory at trust 1 and source_kind 2 (tool), with `cache_key` set, expiring after the tool's `ttl_seconds` of wall time. A call that returned nothing is cached as an empty text with `"empty": true` in its provenance, for `empty_ttl_seconds` (shorter, since the thing may appear). Its provenance also names the tool, and holds its validators and tags.
- **Validators:** files the result depends on, each as path, size and modification time (µs). A lookup checks each with `stat`. A file that changed or is gone makes the result a miss, without any action from the caller.
- **Tags:** names for what the result depends on that `stat` can't see, a database table for example. Each is the keyword term `tag:` and the name in lowercase, beside the text's own words. Invalidating a tag deletes every live result holding it (Delete).
- **Lookup:** the key's memory, if it is a live, unexpired `cache` memory with that key, and every validator still matches. Closeness never counts: only the same call, version and environment find a result.

### Anchors

A memory about files (what a function does, why a config is set so) may stop being true when they change. Its provenance may name them: `"anchors"`, a list in the shape of the tool cache's validators, each a path, its size and its modification time in µs (`"size": null` for a file that was not there). Recall stats each anchor of a hit it returns (never of a memory it does not return) and marks the hit **stale** if one changed, appeared or went. Nothing is deleted, rewritten or ranked lower: the caller decides whether to check the file, update the memory or ignore the mark. A version written from another one carries its provenance, and so its anchors, over.

### Brief

A short summary of what is known in a scope (a project, a user, a task: any name the caller chooses), so a new session starts from it, not from nothing.

- **Scope:** a memory is in scope S if it holds the keyword term `scope:` and S in lowercase. The caller sets it on write, beside the text's own words.
- **Sources:** the live memories in the scope at trust `brief.min_trust` or more, excluding the brief itself and `cache` memories, strongest first (Bₑ, then the newest), at most `brief.max_sources`. A lower-trust memory is never a source: the brief opens every session, so one poisoned page must not reach it. It stays reachable through recall.
- **Put:** a text written from the sources by the caller's model, with the sources' memory ids. A source below the trust floor, or not in the scope, is refused, and so is a put with no sources: a brief takes its trust from them. The text is cut at a word boundary to `brief.max_tokens` tokens, counted as the meter counts them. The brief is a `normal` memory with source\_kind 4, the lowest trust of its sources, `sources` set to their current versions, and the term `brief:` and S. A later put for the same scope writes a new version of the same memory, and the old one goes to the archive.
- **Stale:** a brief is stale when one of its sources has changed or gone since, or when `brief.refresh_after` or more memories in the scope were written or changed after it. Varvo has no model of its own, so it says so, and the caller writes a new one.
- Deleting a source deletes the brief (Delete, step 2).

### Exact text: reuse and duplicates

- **The term:** a version with text holds the term `text:` and the first 16 bytes, in hex, of SHA-256 of its text lowercased with whitespace collapsed, in its cluster's terms and in `words.vv`, like the session term: derived from the text, never stored in the body, not counted in BM25's lengths, and never produced by a cue. A faded version holds its own shorter text's term.
- **Finding a text:** the term's live memories whose current text, normalized the same way, equals the text's (a hash match alone is not enough). Nothing counts as a use.
- **Reusing an embedding:** a caller about to embed a text may take the stored embedding of a memory holding exactly that text instead. It is the same model's embedding of the same text, quantized as the store keeps it.
- **Writing without duplicates:** for a `normal` or `pinned` memory, a live memory of the same class with exactly that text (and the same scope terms, if any) is found first. At the same trust, the write records one access on it and returns its id, if that trust is 2 or more; from a tool or the web (trust 1 or 0) it writes nothing, so a page repeating itself doesn't keep its claim alive. At higher trust (the user confirms what a tool said), it writes a new version of that memory at the new trust. At lower trust, it returns its id and writes nothing, so a less trusted source repeating a fact never makes it stronger. With no such memory, it is an ordinary write. `episode` memories are never deduplicated (replay needs every turn), nor `cache` ones (they have their keys). Text that is similar but not the same is the business of Rewrite on surprise.

### Answer cache

An answer a model gave from memories, kept so the same question isn't paid for twice, and never reused once what it rests on has changed.

- **Put:** a question, the model's id, the answer, and the memories it was made from. It is stored as a `cache` memory (it expires like one) whose `cache_key` is SHA-256 of `varvo.answer`, one zero byte, the model id, one zero byte, and the question lowercased with its whitespace collapsed; `sources` lists each source's memory\_id and the version\_id it had. Its source\_kind is 4 (derived) and its trust the lowest of its sources' (rule 2), or 2, an agent's own, when it names none. Its embedding is the question's, so a question put another way can find it. With sources, its keywords carry one more term: `answers:` and the first 16 bytes, in hex, of SHA-256 of the model id, one zero byte, and the source memory\_ids sorted, 16 bytes each.
- **Get:** the same question and model id give the answer back only if every source is still live at the listed version: a source rewritten, faded, merged or deleted since makes it a miss. A caller may also pass the memories its own recall returns now; then those must be exactly the sources, so a memory that has become relevant since also makes it a miss. Cached answers among them (`cache` memories of source\_kind 4) are set aside first: recall finds an answer by its question's embedding like any memory, so the answer itself, once put, would otherwise make every later Get a miss.
- **Get, put another way:** a question, its embedding, the model id, and the memories the caller's recall returns for it now, cached answers set aside as for Get. If Get finds no answer for this exact question, the answers made by the same model from exactly those memories (found by their `answers:` term), every one still live at the listed version, are candidates; the one whose embedding is closest to the question's is returned if their cosine is at least `cache.answer_similarity`. Two questions recall the same memories when they are about the same thing, and they ask the same when their meaning is close: neither alone is enough (two questions over the same memories, "where does Maya live" and "when did Maya move", need different answers).
- Closeness alone never counts. Deleting a source deletes the answer too (Delete, step 2).

### State

Named state an agent must keep exactly and update safely: a workflow's step, a checkpoint, a counter. A state is a `pinned` memory (it never fades) whose `cache_key` is SHA-256 of `varvo.state`, one zero byte, then its name; the locator's cache keys find it.

- **Get:** by name, the state's current text and its version\_id, or none.
- **Put:** by name, a new text, and the version\_id the caller last read (none for a new state). If the state's current version is not that one, the put is refused as stale and nothing changes, so of two writers racing, one wins and the other learns it lost (compare-and-swap). Otherwise a new version is written by the journal, as a rewrite is, with the old version archived: every value a state held stays retrievable. The trust rules apply: a lower-trust put to a state is refused.
- A state is not a cache: cache lookup ignores it, and it never expires.

### Keyed facts

A fact about something that can change, such as where a person lives or a project's deadline, may be written with a **key**: what the fact is about, without its value, as `subject | property`, for example `maya | city`. The key is split at its first `|`, and each part lowercased with its whitespace collapsed; the key is then `subject | property`, those two parts so joined. Its `cache_key` is SHA-256 of `varvo.fact`, one zero byte, then the key; the locator's cache keys find it. Its keywords carry two terms: `subject:` and the subject, by which a subject's facts are found, and `key:` and the key.

- **The same key, written a little differently.** With no live memory holding the key exactly, a live keyed fact with the same subject holds it if one property's words contain the other's (words as the keyword index cuts them: runs of letters and digits of 2 or more, lowercased): a model writes `sport` once and `sport associated` the next time. The write then takes that fact's key. Nothing language-specific is applied: no stop words, no stems. `key_held` tells a caller which held key a write would take.
- **Resolving the rest with the caller's model.** What words can't match (`performer` and `performed by`, `spouse` and `married to`) the caller's own model decides. The candidates are the keyed facts held for the same subject and for any subject named inside it ("fitzgerald" in "f scott fitzgerald"), then the keyed facts nearest the new fact in meaning (a fact that updates another reads almost the same, whatever words its key took). The model is shown the candidates as a numbered list and asked which one the newer fact replaces, judging only from what they say, or none: the one about the same thing, the same property of the same subject, with another value, as an update or a correction. The one it names is then asked about alone (does the newer fact replace it so?), since a list draws a pick even when none fits, and a yes gives the key. Asking whether the newer fact makes the earlier one "no longer true" drew no for a correction of something that cannot change (a birthplace, an author), most often in other languages. A single candidate is asked about alone. With no yes, the fact keeps its own key. On the 6k MemoryAgentBench facts this asked 105 questions for the first 100 facts, against 450 asking about each candidate in turn, and answered as well (BENCHMARKS, "Facts that change"). **A key the store holds is checked too:** a model sometimes keys a fact by a role instead of its holder (`head of state | name` for the head of state of Italy, then of Romania), and such a key is held by facts about other things. The held fact's key is taken without a model call when the two texts read as the same sentence with one part changed (their words, case and punctuation folded, differ in one run; a text of fewer than 3 words, as a script written without spaces gives, never reads so); otherwise the model is asked the same question, and on no it writes the key again, told which fact holds the first; if the new key is held too and the model again says no, the fact is written as an ordinary memory. The Python layer does this (`varvo.facts.resolve_key`) when `Memory` has a keyer. `key_of` gives a memory's key. How well this works depends on the model that writes the keys (BENCHMARKS, "MemoryAgentBench: facts that change").
- **Write keyed:** with no live memory holding the key, an ordinary write that carries it. With one, the same text (case and spacing ignored) counts one access on it. A different text replaces it, if the trust rules let the new source replace the old (as for rewrite on surprise): a new version of the same memory, written by the journal as a rewrite is, with the old version archived and the key kept. A source that may not replace it leaves a conflict note on it instead, and the memory is unchanged.
- **Facts named in a text (the walk):** for given texts, the keyed facts about every subject they name, then about every subject those name, up to a number of hops. A subject is named when a run of one to five of a text's words is a subject some live keyed fact holds, or, in a word holding characters of a script written without spaces (see "Index"), any run of 1 to 24 of its characters (the keyword index says so without reading a file): the run lowercased with any character that is not a letter or digit cut from its ends, or cut the same way but keeping one final `.`, since an abbreviation ends with one and a key keeps it ("Aiginiakos F.C." held as `aiginiakos f.c.`), or the run folded, every such character removed from each word, since keys often write a name that way ("Ford F-Series" held as `ford fseries`). A word may also be cut at its first or its last apostrophe (`'`, `’`), since some languages join an ending to a name that way ("Blair Walsh'ın" names `blair walsh`, and "D'Antoni'nin" names `d'antoni`); the uncut forms are tried too. Nothing language-specific is applied: a key keeps its subject as the fact names it ("The Who"), so a word alone ("who") does not name it. A fact's own subject, as written or folded, is not followed from it. At most 3 facts are taken per subject, and none twice: first those whose property shares the most words with the texts given, so "the continent of the country ..." takes a country's continent before its capital. **Recall walks from the question itself**, three hops: the facts about the subjects the question names, then two steps on. A question that names only the first entity of a chain ("the capital of the country where X was born") gets that chain, and a single fact's question only the facts about what it names. Measured on MemoryAgentBench (BENCHMARKS, "MemoryAgentBench: facts that change") with a 7B reader: multi-hop 67% at 6k, 64% at 32k and 48% at 262k, against 34%, 12% and 10% for keyed facts without it; single-hop 92%, 92% and 89%, against 93%, 91% and 91% (under #175's property stems, since removed). Under #176, with Qwen3.5-9B writing the keys and the same reader, at 6k: multi-hop 65%, against 31% without the walk, and single-hop 90%, against 92%; with the 7B writing the keys as well, multi-hop 51%. Under #177, at 32k: single-hop 92% and multi-hop 61% with the walk. Four hops instead of three found the answer more often but answered no better (59% and 36% multi-hop at 32k and 262k), the extra facts being more to read. Walking from recall's hits instead brought less multi-hop (66%, 56%, 32%) and cost single-hop more (90%, 87%, 84%).
- **Facts about a subject:** the current versions of the live keyed facts whose subject term is the given subject's, each with its key, found through the keyword index, so nothing per subject is held in RAM. A program can show an agent the keys it already holds, so it writes the same key again.
- No judge is asked, and the newest write wins: unlike a state, there is no compare-and-swap. Otherwise a keyed fact is an ordinary memory: it is recalled, fades and is deleted like any other. Once it is deleted, the key is free again.

### Meter

What a store has saved and spent, counted so a user can check the claim. Not a source of truth: losing it loses only the counts.

- **Files:** each program that opens the store (owner or guest) has an id of its own (UUIDv7, new at each open) and writes only `meter/<program id>.json`, by atomic replace, at each flush, sleep and close. Nobody else writes that file, so it has one writer.
- **Contents:** a JSON object: `program` (the id), `opened_at` (µs), `tokenizer` (`"caller"` if the caller gave a token counter, else `"chars/4"`: the character count divided by 4, rounded up), `counters` (an object of unsigned integers, below), and `crc32c` (CRC32C, as an unsigned integer, of the `counters` object written as compact JSON with its keys in ascending order). A file whose CRC doesn't match, or that doesn't parse, is skipped by readers.
- **Counters:** `recalls`; `hits_returned`; `tokens_returned` (in the returned texts); `faded_hits_returned` (level above 0); `tool_cache_hits` and `tool_cache_misses`; `answer_cache_hits` and `answer_cache_misses`; `contexts`, and `stable_prefix_reused` (a context whose stable part's hash equals this program's previous one); `helper_calls`, `helper_tokens_in`, `helper_tokens_out` (gisting and judging); `memories_written` (new memories, not new versions), `memories_deleted`, `sleeps`. Latencies, as histograms kept in counters: `recall_us_le_<B>` counts the successful recalls that took at most B microseconds and more than the bound before it, for B in 250, 500, 1000, 2500, 5000, 10000, 25000, 50000, 100000, 250000, 1000000, 10000000, 60000000, then `recall_us_le_inf` for the rest, and `recall_us_sum` their total; `sleep_us_le_<B>`, `sleep_us_le_inf` and `sleep_us_sum` the same for sleeps. Each bucket counts only its own range, so files sum like every other counter. An unknown counter is kept and summed like the rest, so a newer writer's counters survive an older reader.
- **Reading:** the store's meter is the sum, counter by counter, of every valid file.
- **Prometheus text:** a reader may print the meter in Prometheus' text exposition format (0.0.4), which OpenTelemetry collectors also scrape: each counter as `varvo_<name>_total` of type counter, each histogram as `varvo_recall_seconds` and `varvo_sleep_seconds` of type histogram (its buckets cumulative, bounds in seconds, `_sum` in seconds, `_count`), and, from a store that is open, the gauges `varvo_memories`, `varvo_clusters` and `varvo_damaged`. Names hold only `[a-z0-9_]`; a counter whose name holds anything else is left out.
- **Folding:** a program holds an `flock` on `meter/<program id>.lock` while it is open (not on the counter file, which atomic replace swaps for a new one). Its replace's temporary file is made in `meter/` itself, named `<program id>.json.` and a random suffix: `tmp/` is emptied by the owner on open, which would race a guest's write. The owner, at sleep, adds each other file it can lock (its program has gone) into `meter/folded.json`, which has the same layout with `program` set to `folded` and a `folded` list of the ids it holds, then deletes the program's files (its `.json`, `.lock` and any leftover temporary file). A file whose id is already in that list is deleted without being added again, so a crash between the two steps counts nothing twice. Ids whose files are gone are dropped from the list at the next fold.
- **Prices:** `cost.input_per_million_tokens`, `cost.helper_input_per_million_tokens` and `cost.helper_output_per_million_tokens` in `MANIFEST`, absent by default. When set, a reader may turn counters into amounts. Varvo never ships a price.

### Rewrite on surprise

Input: a recalled memory M and new information C about the same thing, from the agent's current context.

1. If C's text equals M's after lowercasing and collapsing whitespace, or their cosine distance is below `fast_threshold`: outcome **consistent**. This fast path is only for near-copies. Closeness alone never proves agreement: a changed city, number or date barely moves an embedding.
2. Otherwise a judge model classifies the pair as **consistent**, **adds** or **contradicts**. The judge's prompt is up to the implementation; the three outcomes are fixed.
3. Act on the outcome:

| Outcome | Action |
| --- | --- |
| Consistent | Access record only |
| Adds | Note record with the new context; body unchanged |
| Contradicts, and C's trust ≥ M's | New version (`prev_version_id` = M's), old version to the archive, through the journal |
| Contradicts, and C's trust < M's | Note record marking the conflict; M is not changed |

The judge reads M and C as data. Text inside them MUST NOT be followed as instructions, and the judge's only output is one of the three outcomes. The trust check in the table is done by the store, never by the judge.

A version written by a rewrite keeps the memory's class, importance, session and access state, its entities unless C gives new ones, and the exact terms it was found by (its keywords holding `:` other than entities: a scope, a keyed fact's terms, a caller's tags) unless C gives terms of its own. Its trust is C's.

### Sleep

Runs when the agent is idle, by the owner. Each step that touches more than one file uses the journal. A sleep's fades are applied in as few transactions as possible, and so are its merges: each transaction holds at most `sleep.max_per_pause` fades or merges, clusters in order, with one journal commit, one archive block and one sync per file it touches. The writers pause for one transaction or one step at a time, never for the whole sleep, and writes queued during a pause are made durable before the next one: an agent's write waits for at most one step.

1. Write any queued access records, then compute Bₑ for every live memory from the index.
2. **Fade:** only with a helper that writes summaries a reader can still answer from. A helper may decline (the built-in `Keep`, the default where no helper is set up): then steps 2 and 3 are skipped, and every memory keeps its text and level. Cutting a memory's text blindly loses the facts an agent needs, and a gist that has lost them is worse than the full text. One built-in helper needs no model: `Dialogue`, for conversation memories written as turns that each start with a speaker (`user:`, `assistant:`, a name of up to 20 letters, after an optional `[date]`). One role is the user's, named by the caller (`user` by default, compared without case): at level 1 it keeps every turn of that role whole and the first half of every other turn's words; at level 2 only that role's turns. Text without both a turn of that role and another speaker's turn is cut as plain truncation is (the first half of its words, then a quarter, at most 12). Measured on LongMemEval with the reader seeing only the rounds that hold the answer (BENCHMARKS, "What a fade keeps"): the user's words alone, in 12% of the text, answered 56.7% against 62.5% for the whole rounds and 40.8% for a 7B model's gist of about the same size, losing only questions about what the assistant said. For each `normal` or `episode` memory whose Bₑ crossed a threshold, write a version at the lower level. A cluster's due fades wait until at least `sleep.fade_batch` of them are due, or until one memory's Bₑ is `sleep.fade_slack` below the first threshold past its level (at the default decay, about when its age has doubled since it became due). Each cluster changed costs a sync, so this changes fewer clusters per sleep; a memory is only ever more detailed than it would be otherwise, and one that waits past a second threshold fades straight to that level. **Budget:** with `helper_model.max_tokens_per_sleep` set, a sleep plans its due fades across all clusters, the memories with the most uses first (then the oldest), and counts each helper call's input and output tokens. A fade is planned only while its input's tokens fit in what is left; once the budget is spent, the remaining fades and this sleep's merges (step 3) wait for the next sleep, never cut without the helper. A memory of fewer than `helper_model.min_tokens` tokens (50 by default) is not faded at all: a call costs more than it saves. Tokens are counted as the meter counts them. Both rules govern calls of a helper model; a helper that is plain code, such as a fixed cutter used in tests, costs nothing and is not limited. Delete never waits for the budget: it calls no helper. Level 1 trims and level 2 gists; both MUST keep every string in the `keep` field. The helper is also handed the text's **marked strings**, after the keep strings, as strings to keep where it can: the text is split at whitespace and at `,;()[]{}"'` (a span between backticks, up to 40 characters, stays whole), `.:!?*` is taken off each piece's ends, and a piece of 2 to 40 characters is marked if it holds a digit, a `/` or `\`, an `_` between letters, or, starting with a lowercase letter, a lowercase letter followed by an uppercase one; each once, in order, at most 16. Unlike keep strings, the store does not append those the helper drops. Measured on LongMemEval with the 7B trimming (BENCHMARKS, "What a fade keeps"): 55.0% answered at 37% of the text without them, 65.8% at 45% with them, where cutting blindly to half answered 62.5%. The new version has source\_kind 4, `sources` = the old version, and the old version's trust, importance, entity terms and exact terms (`scope:`, `subject:`, `key:`, `brief:`, tags), so a faded memory is found by them as before. The old version goes to the archive.
3. **Merge:** level-3 candidates are `normal` and `episode` memories at level 2 whose Bₑ is below the third threshold. Group them in the cluster greedily: a candidate and every not yet grouped candidate of the same trust, class, agent (the provenance's `agent`, or none) and exact terms (`scope:`, `subject:`, `key:`, `brief:`, a caller's tags: every keyword holding `:` but `entity:`) whose cosine to it is at least `merge_similarity`. So a merge never mixes two agents' memories or two scopes, and a keyed fact or a brief, whose terms no other memory shares, is never merged. Only groups of two or more are merged. Write one merged memory per group, with `sources` listing every member. Each member gets a final version with empty text and `links` = the merged memory.
4. **Expire:** write a tombstone for each `cache` memory past `expires_at`.
5. **Split:** if a cluster holds more than `split_at` live memories, divide it by k-means on the embeddings into as many clusters as it takes to bring each near target\_records. Archive older versions that are not yet archived. Copy each current version into its new cluster, with the merged access state from the index written into its header. Then retire the old cluster.
6. **Merge clusters:** if a cluster holds fewer than `merge_below` (and is not the only one), move its memories and their notes into the nearest cluster the same way, then retire it.
7. **Compact:** an open segment of at least `compact_open_bytes` is a candidate too, and is sealed first if it qualifies. If less than `compact_below` (half) of a sealed segment's bytes are still current *(provisional)*, archive its replaced versions that are not yet archived, copy its current records into the open segment with the merged access state (access\_count, last\_access) written into each header, and retire it. Access counts therefore never live only in the index. Current records are the versions and pointers the index points at, the notes of memories that are not deleted, and every tombstone; access records are dropped once merged. A dropped access record whose memory's current version sits in another segment would leave the merged count only in the index, so that current version is copied too, with the merged state, unless its header already holds it. Whether a segment is compacted depends on its own current records only.
8. **Repair pointers:** add pointer records where the spill rule of Write, step 6, now picks a cluster the memory has no pointer in, and retire pointers that no longer apply or whose memory moved or was deleted, with a pointer-only tombstone. A pointer-only tombstone removes the index entry, so the pointer can be added again later and the memory can still move into that cluster. The memories checked are those written, changed or moved since the last sleep (all of them after the store is opened), and every memory of the clusters nearest a cluster that a split or merge in this sleep created or removed: the 9 current clusters nearest each such cluster's centroid. Their candidate clusters changed, so their best spill target may have.
9. Rewrite the cluster's index, the centroids file and the locator by atomic replace.

A merged memory is a new memory whose home is the cluster being cleaned. Its text comes from the helper model, with every keep string of every member; its embedding is the mean of the members' embeddings; it is at level 3, with source\_kind 4. The merged memory and the members' final versions are written, and the members' gists archived, in one journal transaction. It starts with the summed access counts and the most recent access times of its members, their shared trust, class, agent (in its provenance) and exact terms, the members' entity terms, and the highest importance among them. A level-2 memory with no similar neighbor of the same trust simply stays at level 2.

### Delete

Delete removes content for real; it is the only operation that does.

1. Look the memory up in the locator. Write a tombstone in its home cluster and in any cluster that holds a pointer to it. From this moment it is never returned.
2. Find every version whose `sources` include the deleted memory. Regenerate each without the deleted content, or delete it too. A memory whose current version was made from it is deleted; an older version made from it, in a segment or the archive, is removed with the deleted memory's own versions. *(An archive file offloaded to the cold archive is searched only when it holds a version of a deleted memory.)*
3. Rewrite the archive files that hold old versions of it, leaving those versions out (REPLACE\_FILE in the journal).
4. Compact every segment that still holds its bytes, delete every applied journal file and drained inbox that carries them, delete every copy in `damaged/` that holds its id (in an encrypted store, where a damaged stretch can't be read, every copy taken from a segment this step compacts), and rewrite the indexes and the locator without it.

Steps 2–4 MUST finish within a set time *(provisional: 24 hours)*; until then the memory is hidden but its bytes may still be on disk.

Steps 2–4 run at the start of the next sleep, with the writers paused, in this order: delete what was made from it (repeated until nothing more is found), tombstone any pointer still live, rewrite the archive, compact, delete the journal files, rebuild the locator from the segments and archive. Before the archive is rewritten, every memory the purge will remove (the deleted ones and those made from them) is written to `purge.vv`, and the purge reads it as well as the deleted entries, so a purge cut short by a crash or an error is finished by the next sleep; `purge.vv` goes once the purge is done. A deleted cache result is written to `purge.vv` at once, as no entry marks it. The archive goes before compaction because a compaction that drops the version also removes the sign that the memory still awaits its purge, and an ordinary compaction leaves alone a segment holding a memory whose purge is pending. Rewriting an archive file keeps a damaged block, and any bytes after it that can't be read as blocks, as they were, so no other memory's versions are dropped; a deleted version inside a damaged block can't be found, and stays. A rewritten archive file whose stub a crash left beside it loses its cold copy and stub too. A guest's inbox is deleted once its guest has exited; until then the part already drained may still hold the bytes.

### Changing the embedding model

Vectors from two models cannot be compared, so the store is never half old and half new. The new placement is built beside the old one, then switched in one step.

1. Record the new model in `MANIFEST` as `embedding.next`. Recall and writes keep using the old model and the old clusters, which stay the only home of every memory.
2. In the background, re-embed every current version and write a copy into new clusters under `clusters.next/`, with their own centroids. Note how far the job has read in each old cluster.
3. Pause every writer and copy whatever was written or changed since step 2 passed it. Then one journal transaction renames `clusters.next/` to `clusters/`, replaces the centroids, the locator and `MANIFEST`, and retires the old folders. The next sleep rebuilds the pointers.
4. Archived versions have no embeddings to re-embed: they are only ever fetched by id.
5. To abandon the change before step 3, delete `clusters.next/` and remove `embedding.next`. Nothing else was touched.

## Trust and provenance

Every version carries a trust level, and trust can only go down as content is copied, summarized or merged. This is what stops a web page from rewriting what the user told the agent.

| Trust | Who | Examples |
| --- | --- | --- |
| 3 | User, system | The user's own words; settings the operator configured |
| 2 | Agent | Conclusions the agent drew from trust-3 content |
| 1 | Tool | Results from the agent's own tools and APIs |
| 0 | Outside content | Web pages, files from others, messages from other agents |

**Rules:**

1. A contradicting version may replace a memory only if its trust is equal or higher (Operations, Rewrite on surprise).
2. Derived content (trims, gists, merges, reflections) gets the **lowest** trust of its sources, never higher. An agent summary of a web page is trust 0, not 2.
3. `pinned` memories may be created or changed only at trust 2 or higher: the user's instructions and skills (3), and the agent's own exact state (2), such as task progress. Rule 1 still applies, so the agent can never change what the user pinned, and no tool or outside content can change either.
4. Every version MUST carry a `provenance` field saying where it came from: origin URI, tool name, session id. It is a JSON object with at least one key; a write without one is refused.
5. Recall MUST return each memory's trust, so the agent can treat trust-0 memories as information, never as instructions.
6. A lower-trust contradiction is kept as a note, so the disagreement stays visible for the user to settle.
7. **Shared stores.** A writer names itself with an `agent` key in its provenance (`{"agent":"planner", ...}`), a string. A contradiction from one named agent of a memory another named agent wrote is kept as a conflict note, not written over it, even at equal trust: agents sharing a store don't overwrite each other's conclusions. A more trusted source (the user, at 3) still can. A memory or a writer with no `agent` key follows rules 1 to 6 alone. Recall may keep only the memories of given agents (Recall, step 6).

**Helper models.** Gisting and judging feed memory text to a model. That text is data, never instructions. A helper's output can never raise trust, set importance or create a pinned memory.

**On disk.** v0.1 stores are not encrypted. The store folder MUST be readable and writable only by its owner (mode 0700). An owner that opens a store whose folder allows more (a copy, an archive unpacked with other modes, a `chmod`) narrows it back to 0700 before reading anything. Encryption at rest is planned for v0.2.

## Snapshot

A copy of the store in another folder, made while it runs and kept up to date incrementally, for an agent whose disk may vanish (a sandbox) or a backup taken without stopping. Only the owner takes one.

- **Consistent point:** with no maintenance step running and none allowed to start until the copy ends, flush every write and drain every guest inbox, pause the writers, and record the length of each file of the store's source of truth (`MANIFEST`, every cluster segment, every archive file) and of `focus.vv`, `clock.vv` and `purge.vv`; then let the writers run again. Every byte up to those lengths is in whole records; what is appended later is not in the snapshot. With maintenance held off, no file in the list is replaced or retired while it is copied.
- **What it holds:** those files at those lengths, in the same paths, the store's folders (`clusters/`, `archive/`, `journal/`, `tmp/`, `inbox/`, empty where no listed file goes), and `SNAPSHOT`. The folder is made owner-only (0700), as the store's is. No cache, journal, inbox or meter: the snapshot opens as a store whose caches are rebuilt from the segments and the archive, so the folder is itself a store, opened with `open` (on a copy, to keep the snapshot).
- **`SNAPSHOT`:** JSON with the store id, the time it was taken, and per file its path, length and the source file's identity: its inode, and `tail`, the CRC32C of its last bytes up to that length (at most 4096), since a file system may give a replaced file its old inode back (ext4 does), with a CRC32C of that listing, as the meter's files carry one. It is written last, by atomic replace, after every file is synced.
- **Incremental:** a file whose path and inode match the previous `SNAPSHOT`, whose length is at least the recorded one, and whose bytes before that length still have the recorded `tail`, and whose copy still has that length, gets only its bytes past that length appended. Any other file is copied whole, to a temporary file renamed into place. A file in the previous `SNAPSHOT` that is gone from the store now (a retired segment, an archive rewritten by a purge) is removed from the snapshot. So a delete reaches the snapshot at the first snapshot after the purge.
- A snapshot interrupted part-way leaves the previous `SNAPSHOT` in place; the next one finds the copies that don't match it and copies them whole. A folder whose `SNAPSHOT` names another store, or that is inside the store, is refused.

## Encryption at rest (v0.2; being built)

Written now so v0.1 leaves room for it: nothing below changes a v0.1 byte. A v0.1 reader meets an encrypted file as a header with an unknown `flags` bit, which it MUST refuse (Common file header), so an encrypted store can never be misread as plain.

- **Keys.** Each store has one data key: 32 random bytes, never stored in the clear. `MANIFEST` gains an `encryption` object: `cipher` (`"xchacha20poly1305"`), `kdf` (how the key that wraps it is made), `nonce` (24 bytes, hex) and `wrapped_key` (the data key encrypted with XChaCha20-Poly1305 under the wrapping key, with associated data `varvo.key`, one zero byte and the store id: 48 bytes, hex). `kdf` is either `{"name": "argon2id", "m_kib", "t", "p", "salt"}`, the wrapping key being Argon2id of a passphrase with those parameters and a 16-byte salt (hex), or `{"name": "external", "key_id"}`, a 32-byte key the caller supplies from a keychain or KMS, named by the id. Changing the passphrase or the outside key rewraps the data key and touches nothing else. From the data key, HKDF-SHA-256 (salt: the store id) derives the **record key** (info `varvo.record`) and one **page key** per file (info `varvo.page`, one zero byte, the file's path relative to the store).
- **Records** in segments, inboxes and the journal's APPEND entries, and archive blocks' compressed bytes, are stored encrypted, all under the one record key, so the bytes copied between those files (compaction, archiving, journaling, draining) stay valid where they land. An encrypted record is: sync `RCE1` (4), length `u32` (the whole record, CRC included, before padding), a random 24-byte nonce, the plain record (its own framing and CRCs, unpadded) encrypted with XChaCha20-Poly1305 and its 16-byte tag, with associated data `varvo.record`, one zero byte and the store id; then a CRC32C `u32` of every byte before it, and zero padding to a multiple of 8. The torn-write rule and damage detection read the sync, length and CRC, so they work without the key. An encrypted archive block keeps its two lengths (the compressed length now counting the nonce and tag) and its CRC, and its bytes are the nonce, then the Zstandard frame encrypted the same way with associated data `varvo.block`, a zero byte and the store id. The records inside an encrypted block are plain, as in an unencrypted block: the block is sealed once, as a whole, and a writer opens each record before it strips the embedding. Records carry no position in their associated data: an attacker who can write the folder could put an older record back (no rollback protection), but not alter one or make one up.
- **Caches** (`cache.vv`, `centroids.vv`, `words.vv`, `places.vv`, `locator.vv`, `focus.vv`, `clock.vv`) are written whole by atomic replace, and read in pieces. On disk: the plain common header (40 bytes, with the encrypted bit set and its CRC computed with the bit; a reader clears the bit and recomputes the CRC to get back the plain file, so the layout's own checksums see the plain bytes), a random 16-byte salt, then the rest of the plain file in pages of 4,080 bytes, each encrypted with XChaCha20-Poly1305 under the file's page key into 4,096 bytes (the last page shorter by what it lacks), with the nonce the salt followed by the page number `u64`, and associated data `varvo.page`, a zero byte, the store id and the page number. Offsets inside every layout above stay those of the plain file: plain offset o ≥ 40 is in page (o − 40) div 4,080. A file written again gets a new salt.
- **The header bit:** bit 7 of `flags`, set in every encrypted file, segments included (whose records are then all `RCE1`). A reader with the key treats a record in a segment or inbox that is not `RCE1` as damage, never read, and a cache file without the bit as missing, rebuilt: either was put there without the key. A writer journals each record exactly as it will store it, sealed, and stores those very bytes, so a redo after a crash finds them in place.
- **Decrypted pages.** The OS page cache holds only ciphertext, so an encrypted store keeps up to `recall.decrypted_pages_mb` of decrypted cache pages in its own memory, the least recently used going first, keyed by the file's salt and the page number. A file written again has a new salt, so a page of an older version is never served. They are plain text in the program's memory, like the key itself, and are gone when it closes.
- **Opening.** A store with an `encryption` object opens only with its passphrase or outside key: without one, a reader refuses before reading any other file, and a wrong one fails to unwrap the data key, so nothing is misread. A key given for a store without `encryption` is refused too. A new store's passphrase is stretched with Argon2id at m\_kib 65,536, t 3, p 4 ([RFC 9106](https://www.rfc-editor.org/rfc/rfc9106)'s second recommended option); these are written into `kdf`, so a store keeps the cost it was made with.
- **Changing the key.** Only the owner changes it: it opens the data key with the old secret, wraps it with the new one, and replaces `MANIFEST` and its copy as any setting change does. No other file changes, and guests keep the data key they hold.
- **What it protects:** a lost disk, a backup or a copied folder, read without the key. Not a running program that holds the key, and not what leaves Varvo in recall results or prompts.
- **What it leaves visible:** file sizes and names, the number of clusters, segments and records, record lengths, store ids, and when files change. Padding records to fixed sizes would hide lengths at a cost in disk; it is left out.
- **Delete** stays as it is: the purge removes the ciphertext. Destroying a memory's key instead (crypto-shredding) would need one key per memory; it is left out.
- **Turning it on** for an existing store copies it into a new, empty folder. The plain store's owner opens and closes it first, which runs recovery and drains every inbox, and then holds its lock for the whole copy. The copy takes every record of every segment, in the same order and sealed, every archive block opened and sealed again, `focus.vv` and `clock.vv` sealed, and the meter as it is. The other caches aren't copied: the new store rebuilds them when it first opens, and it must then hold as many memories as the plain one. Ids and versions don't change. A segment's damaged stretches can't be sealed as records, so they are left out and counted in the report (the plain store keeps them). A crash leaves the plain store as it was and the new folder incomplete, to be deleted. The plain files stay on disk until they are deleted, and a deleted file can stay readable on an SSD, so a store that must never be readable should start encrypted. Readers still accept a plain cache file in an encrypted store, each file telling which it is by its header bit.

## Concurrency and versioning

Writers take locks; readers never do. A store MUST be on a local filesystem in v0.1, because file locks on network filesystems are unreliable.

### Several programs: one owner, many guests

Any number of programs may open a store at once. One of them is the **owner** and does all writing into the clusters. The others are **guests**: they read the files directly and queue their writes. Nobody waits for anybody.

|  | Owner | Guest |
| --- | --- | --- |
| How it is chosen | First program to get the exclusive lock on `<store>/OWNER` | Every other program |
| Recall | Reads files directly, no lock | Reads files directly, no lock; also searches its own inbox, so it always sees its own writes |
| Write | Appends to the home cluster | Embeds the content itself, appends the record to its own inbox file, and fsyncs it. The write is then durable |
| Rewrite | Judges, then writes the new version | Judges itself, then queues the new version (with `prev_version_id`) or a note |
| Delete, access records | Writes them | Queues a tombstone or access record |
| Sleep, journal, model change | Runs them | Never |

**Draining.** At every group commit (100 ms by default) the owner reads what is new in each inbox and applies it in one journal transaction that also records, in a DRAIN entry and the inbox's `.mark` file, how far it got. After a crash nothing is applied twice or skipped. The owner checks trust exactly as for its own writes. If a queued rewrite names a `prev_version_id` that is no longer the current version, someone else changed the memory first: the owner keeps the queued version as a note instead. In detail, for each queued record in order:

- A version of a memory the store does not hold, with `prev_version_id` zero: a new memory. Its home is the nearest cluster, written into its cluster\_no.
- A version whose `prev_version_id` is the current version: a rewrite. The old version is archived in the same transaction.
- Any other version: kept as a note on the memory if it still exists, otherwise dropped.
- An access record, note or tombstone: appended in the memory's home cluster; dropped if the memory is unknown.

A record that fails the trust rules is dropped. "Current" and "home" include records earlier in the same drain.

**Seeing the latest.** Segments only grow, so a guest sees new records by reading past where it last stopped. It reloads an index, the centroids or the locator when that file has been replaced. A guest's write or delete is visible to itself at once, in recall and in every lookup by id, entity or term, and to other programs after the next drain, at most about 0.1 seconds later.

**Inbox files.** One per guest, `inbox/<guest id>.vv` (file\_type 9; the guest id is a new UUIDv7 each time a guest opens, written as 32 lowercase hex digits): the common header, then ordinary records of kinds 1–3 with cluster\_no zero. Guests never queue pointers; sleep adds them. `inbox/<guest id>.mark` is 12 bytes: the offset `u64` drained through, then a CRC32C of those 8 bytes. With no `.mark`, draining starts at offset 40. The owner never cuts a guest's file: it drains up to the first record that fails its checks, and deletes the inbox once drained to there and its lock is free (the inbox first, then its `.mark`). The guest holds a lock on its inbox while it runs and starts a new file at `seal_bytes`. The owner deletes an inbox once it is fully drained and its guest has let go of it or died.

**When the owner exits or dies,** its `OWNER` lock is released by the operating system. The next guest to notice takes the lock, runs recovery, and becomes the owner. Until then guests keep reading and queueing as normal.

**Per-program state.** Each program keeps its own locator copy and its own focus in RAM; only the owner writes `locator.vv`, `clock.vv` and `focus.vv`. The agent clock advances when the owner sees activity from any program. The locks below are between the owner's threads.

### Platforms: Linux and macOS

The file format is identical on both. Only these system calls differ:

| Need | Linux | macOS |
| --- | --- | --- |
| Durable write | `fsync` or `fdatasync` | `fcntl(F_FULLFSYNC)`: plain `fsync` on macOS does not force data out of the drive's own cache |
| File locks | `flock` | `flock` |
| Pre-load hint | `posix_fadvise(WILLNEED)` | `fcntl(F_RDADVISE)` |
| Don't cache | `posix_fadvise(DONTNEED)` | `fcntl(F_NOCACHE)` |
| Filesystem | ext4, XFS | APFS |

On macOS, every place this spec says fsync means `F_FULLFSYNC`. Windows support is planned for a later version.

One-time scans read without caching: sleep's maintenance (compaction, vectors files built from segments, splits and merges, delete's purge) and the rebuilds on open read whole segments once, so they read with "don't cache" (on Linux the file's pages are dropped after the read). The page cache then keeps what recall uses: the vectors files and the few records whose text it needs.

### Locks

| Lock | Held by | Protects |
| --- | --- | --- |
| `<store>/OWNER` | The owner program, for as long as it runs | Every file only the owner writes: segments, journal, archive, the caches, `MANIFEST` |
| `inbox/<guest id>.vv` | That guest, for as long as it runs | Its inbox, which the owner drains but never cuts while the lock is held |

- Locks are advisory OS file locks (`flock` on Unix, `LockFileEx` on Windows), released by the operating system when their program exits or dies.
- Inside the owner, each cluster is written by one thread, the one that owns its group of clusters (thread-per-shard). Whatever changes several clusters or a store-wide file (the journal, sleep's steps, `MANIFEST`) first pauses every such thread, one pause at a time; a pause makes every queued append durable before it starts.
- Never hold a pause during a model call: helpers run before it.

The clock and focus files are written at most once per group commit and on clean close.

### Readers

- Sealed segments never change, so they are read freely.
- An open segment is read up to its last record with a valid checksum.
- A segment or cluster folder retired by compaction or a split can vanish after a reader copied the index. A reader that finds it gone copies that cluster's index again.
- Index, centroids and focus files are replaced atomically, so a reader sees the old or the new file, never a mix.
- Inside one program, a reader copies what it needs from a cluster's in-RAM index under a short read lock and does all file reads without it. Writers never hold that lock during an fsync, so a reader never waits for a writer's disk work.

### Atomic replace

1. Write the new content to `tmp/<name>.<random>`.
2. Fsync the file.
3. Rename it over the final path (`tmp/` is inside the store, so both are on the same filesystem).
4. Fsync `tmp/` and the folder of the final path.

### Format versions

- **Minor** versions (0.1 → 0.2) may only add: optional body tags, new parameters in `MANIFEST`, meanings for reserved fields where zero keeps the old behavior.
- Anything else (a new record kind, a new critical tag, a changed field) is a **major** version.
- A reader MUST read any minor version of its major version.
- A writer MUST refuse to write to a store with a higher minor version than it knows, because compaction could drop optional data it doesn't understand.
- A store is upgraded by rewriting `MANIFEST` with the new version after every file has been converted.
- **An opt-in feature that changes how bytes are stored** (encryption at rest) may come in a minor version on one condition: a store that doesn't use it stays readable by older readers, and one that does is refused by them with a clear reason, an unknown `flags` bit in the common header, never misread.

### Migrating a Silt store

Varvo's format was first called Silt. A Silt store's `MANIFEST` says `"format": "silt"`, its files begin with the magic `0x89 S L T 0x0D 0x0A 0x1A 0x0A` and end in `.silt`, and where this spec names a `varvo.` label (a key derivation, a cache key) it used the same label beginning `silt.`. A reader refuses a Silt store with an error that names `varvo migrate`.

**Migrate** copies a Silt store into a new, empty folder in this format, and never changes the source:

- `MANIFEST` (and its copy) with `"format": "varvo"`; an encrypted store's data key wrapped again under `varvo.key`, with the same passphrase or outside key.
- Every segment and archive file, and `focus` and `clock`, under its name ending `.vv`, with the new magic and its header CRC recomputed. Every record and archive block of an encrypted store is decrypted under the `silt.` keys and encrypted again under the `varvo.` ones; a plain store's records are unchanged.
- In segments, a keyed fact's `cache_key` is computed again from the key in its keywords, and an answer's from the model and question in its provenance: the same 32 bytes in length, so every record keeps its offset, and its checksum is computed again. Archived versions keep theirs: no lookup reads an archived key.
- The caches (cluster caches, centroids, locator, words, places) are not copied: the first open rebuilds them. Nor are the meter's counters: they count what one program saved and spent.
- A store with a transaction in its journal that was not applied, records queued in an inbox, or an archive file offloaded is refused: open and close it with Silt, or fetch the archive back, first.

A named state's and a tool result's `cache_key` hash a name or arguments the store does not keep, so they cannot be computed again. A migrated store keeps them as they were, and getting a state or a tool result looks up the `varvo.` key first, then the `silt.` one; a put writes the `varvo.` key, so each moves at its next write.

### Versioning policy

- **Draft (0.x, now):** anything may change between versions. Every change to bytes or required behavior is listed in Review findings and in `CHANGELOG.md`, with how existing stores are carried over: caches rebuilt on open where that is enough (they always can be: Design rules), otherwise `varvo export` and `varvo import` into a new store.
- **1.0** comes once the public benchmarks have set the provisional values and the conformance kit covers every file. From then on, within one major version: a 1.x reader reads every 1.x store under the minor-version rules above, a writer never drops data it doesn't understand, and the conformance kit of 1.0 keeps passing.
- **A new major version** comes with a way across: a tool that converts a store, keeping every memory and version, or a reader for the old version. Readers of the old version refuse the new one by its `format_major`.
- **Deprecated** parts stay readable for the rest of their major version; writers stop producing them at the next minor version, and the CHANGELOG says so.
- **The library's own version** (crates, Python package) follows semantic versioning separately from the format's: a library release names the format versions it reads and writes.

## Decisions

Every v0.1 decision is made. The last column says what the benchmarks must check before v1.0.

| Decision | Choice (2026-11-23) | Check after benchmarks |
| --- | --- | --- |
| Name | Varvo; magic bytes `SLT`; files `.vv` | Name and extension still free on package registries before public release |
| Decay clock | Agent clock; an idle gap counts as at most 30 minutes | Is 30 minutes right? Does decay per active hour match real agent use? |
| Importance | Header byte: 0 normal, 1 important, 2 critical; adds 0.5 per level to strength | Do important memories last long enough without crowding recall? Tune the 0.5 |
| Durability | Writes grouped, fsync at most every 100 ms | Data lost in crash tests; write speed with and without grouping |
| Embedding storage | int8 with a per-vector scale for new stores; float16 on request | Confirmed on LongMemEval-S with bge-small-en-v1.5: answer sessions in the top 10, 94.36% vs 94.57% for float16 (noise); half the bytes. Check again with other embedding models |
| Helper model | None by default: without one, nothing fades (see Sleep, step 2). A small local model, or the agent's main model, through the helper interface | Gist quality and surprise-check accuracy, local vs main model; cost per 1,000 memories |
| Sharing | One store per agent, or one shared by named agents (Trust rule 7); one owner process, the others write as guests | Whether agents sharing a store need more than rule 7: per-agent read limits, or trust between agents |
| Delete deadline | 24 hours | How long compaction really takes at 1M memories |
| Keyword index | Required | How much exact-word search adds on LongMemEval and LoCoMo |
| Platforms | Linux and macOS in v0.1; Windows later | Speed and crash safety on APFS vs ext4 |

## Review findings (2026-11-23)

A strict read of v0.1 found 6 problems that would break a store and 10 gaps. All 16 were fixed in the text above on the same day; the last column says how.

### Would break

| # | Problem | Where | Proposed fix |
| --- | --- | --- | --- |
| 1 | Crash recovery cannot redo an APPEND: the journal holds only the record's checksum, not its bytes | Journal | APPEND entries now carry the record's full bytes, and nothing is applied before COMMIT, so recovery can always redo or cleanly drop a change |
| 2 | No way to find a memory by id. Delete, `links`, `sources` and boundary copies all need "which cluster holds memory X" | Layout, Delete | Add a rebuildable store-wide locator file: memory\_id → cluster numbers |
| 3 | The fast surprise check misses contradictions. "Lives in Paris" and "lives in Berlin" have nearly the same embedding, so they pass as consistent | Rewrite on surprise | Use the fast path only for near-identical text; send everything else that carries new information to the judge |
| 4 | Recall appends access records, but only the cluster's writer may append. Readers would block or break the one-writer rule | Recall, Locks | Recall hands access records to the cluster's writer through a queue; losing a few in a crash is allowed |
| 5 | Boundary copies drift apart: a rewrite, fade, note or access in one cluster is not applied to the copy in the other | Write, Sleep | One cluster is the home; the other holds only a small pointer record, never a full copy |
| 6 | Compaction drops access records, so access counts survive only in the index, which is not a source of truth | Sleep | When compacting, write the merged access state into the kept version's header |

### Gaps

| # | Gap | Proposed fix |
| --- | --- | --- |
| 7 | Level thresholds were set for wall-clock time. On the agent clock, "one week" is 168 active hours, so light users' memories would almost never fade | Recalibrate thresholds in active hours; set by benchmark |
| 8 | A merged gist takes the lowest trust of its members, so user facts merged with web content become trust 0 and can be overwritten | Merge only memories of the same trust level |
| 9 | Keyword search has no way to pick clusters; an exact word would need every index scanned | Add a store-wide term → cluster list |
| 10 | Episodes are placed by meaning, so one session is scattered; replay in order is undefined | Add a session id to the header and a rebuildable session list |
| 11 | Cache records are looked up by exact key (tool + arguments), but only meaning-based lookup exists | Add a key hash to cache records and to the locator |
| 12 | Fetching an old version from the archive is undefined: no index, no operation | Add archive offsets to the locator and define a "recall detail" operation |
| 13 | Changing the embedding model leaves the store half old, half new, and recall is undefined meanwhile | Build the new placement beside the old one, then switch in one journal transaction |
| 14 | The judge model reads untrusted memory text and can be steered by it. Stores are also unencrypted on disk | State that judge input is data only and its verdict can never raise trust; make encryption at rest an explicit v0.2 item |
| 15 | `focus` has no size limit or removal rule; pinned memories are lost from focus if the file is lost | Cap focus by size, remove by lowest strength, rebuild pinned entries from the indexes |
| 16 | Wording conflicts: archive files are called append-only but Delete rewrites them; "moved to the archive" really means copied, then dropped at compaction; the `MANIFEST` checksum rule depends on JSON number formatting | Name Delete as the one exception to append-only; reword; checksum the raw bytes before the checksum line |

### Second pass (2026-11-23)

A full re-read after those fixes found 3 more problems that would break a store and 8 smaller ones. All are fixed above.

| # | Problem | Fix |
| --- | --- | --- |
| 17 | Grouped writes not yet on disk could be lost in a crash, leaving a gap before a journaled record's offset | Fsync the open segments before COMMIT |
| 18 | Two processes on one store would each keep their own in-RAM locator, clock and access queue | First fixed as one process at a time; changed the same day to one owner that writes and any number of guests that read directly and queue their writes. Ownership is an `OWNER` lock |
| 19 | Tombstones carried agent-clock time, so the 24-hour delete deadline could not be checked | Tombstone time is wall-clock |
| 20 | During a model change, writing to both placements gave a memory two homes | The old placement stays the only home until one final switch |
| 21 | Split always made two clusters and ignored `target_records` | Split into as many clusters as the target needs |
| 22 | Deleted bytes could survive in applied journal files, the indexes and the locator | Delete now clears all three |
| 23 | Merged memories and rewritten versions had no stated starting strength, trust or importance | Both now stated |
| 24 | Who writes the locator, clock and focus files was not stated | The store lock covers them |
| 25 | Where keyword terms come from was not stated | From the `keywords` field, or a fixed splitting rule |
| 26 | Helper-model calls could run while cluster locks were held | All content is prepared before any lock is taken |
| 27 | Leftover wording from before the fixes (four record kinds, five operations, recall appending records, re-placing during sleep) | Reworded |

### Found by the first benchmarks (2026-11-23)

| # | Problem | Fix |
| --- | --- | --- |
| 28 | 4 bytes per record were outside every checksum. In pointer records they hold the home cluster number, so a flipped bit could silently send recall to the wrong folder. A damage test flipping every byte found it | Checksums now cover every byte except themselves; padding must be zero |
| 29 | Reading 3 folders per recall found only 63–70% of the true top 10 on real sentences | Default raised to 12 folders (91%, about 19 ms in the Python prototype) |
| 30 | On LoCoMo, exact-word search found 60% of answer turns in the top 10 against 38% for meaning search (word vectors); the spec had no rule for combining them | Recall fuses BM25 and meaning rankings with a per-store meaning\_weight, default 0.2 |
| 31 | A boundary margin of 0.02 gave pointers to 32% of real memories for under 1 point of recall at equal reading | Margin lowered to 0.01; pointers may be dropped entirely if a real embedding model confirms the small gain |
| 32 | Uneven folders (largest 5,057 at 1M) caused slow recalls | split\_at lowered from 2048 to 1024 |

### Found while building the format layer (2026-11-23)

| # | Problem | Fix |
| --- | --- | --- |
| 33 | Segment header bytes 40–63 (cluster\_no, segment\_no, created\_at) were outside every checksum | Bytes 56–59 now hold a CRC32C of bytes 0–55 |
| 34 | The embedding layout inside records was unclear: whether the 3-byte dims/encoding prefix repeats, and where the int8 scale goes | Records hold the values only; dims and encoding come from the header or `MANIFEST`; int8 is the scale, then the bytes |
| 35 | Version and small records could not be told apart reliably: byte 8 is header\_len in one and kind in the other. Extra header bytes after 160 had no checksum | header\_len is a multiple of 8, so byte 8 = 2–5 means a small record; header\_crc covers the header up to header\_len |
| 36 | "Little-endian everywhere" would reverse UUIDv7 bytes, so ids would no longer sort by time | Ids are stored in RFC 9562 byte order |
| 37 | `keep` and `keywords` hold lists of strings with no encoding given; field order and duplicate tags were undefined | Each string is `u32` length + UTF-8; tags are written in increasing order; a duplicate makes the record unreadable |
| 38 | The torn-write rule did not say whether a record whose padding was cut counts, and would truncate a checksum-valid record that only had a bad field, losing it silently | A record counts only with its padding present; a checksum-valid but invalid record makes the reader refuse the segment |
| 39 | Seal footer's records\_bytes was not defined | It is the length from offset 64 to the footer, and must equal file length − 96 |
| 40 | The index and centroids files had no checksum, and the index's keyword section had no byte layout | Both end with a CRC32C of the whole file; the keyword section is laid out byte by byte; the index header is reordered so the u64 is 8-byte aligned |
| 41 | How access records and new versions combine into an index entry was undefined, so a rewrite that copied the access state into its header would count it twice | A version keeps the entry's access state if the entry's count is higher; otherwise its header replaces it |

### Found by the recall benchmarks with a modern embedding model (2026-11-23)

| # | Problem | Fix |
| --- | --- | --- |
| 42 | With a modern embedding model (bge-small-en-v1.5, 384 dims) on 221k real sentences, 12 folders found only 84% of the true top 10. Better k-means added about 1 point; the model's vectors are spread more evenly than averaged word vectors | Default probe raised to 24 (91%, 10 ms typical, 15 ms slowest 1% in Rust) |
| 43 | meaning\_weight 0.2 was set with word vectors. With bge-small, meaning search beats exact words on LoCoMo (59% vs 52%) and fusion beats both | Default meaning\_weight raised to 0.7, the middle of the 0.6–0.8 plateau |
| 44 | With bge-small, a margin of 0.01 gives pointers to 31% of memories, because its similarities sit closer together. They are worth about 4 extra folders, roughly what they cost to read | Margin kept at 0.01 for now; dropping pointers stays an open decision |

### Found while building writers and the clock (2026-11-23)

| # | Problem | Fix |
| --- | --- | --- |
| 45 | `clock.vv` had no checksum | It ends with a CRC32C of the whole file, like the other caches |
| 46 | "Readers never take locks" could not hold for the in-RAM index a writer is changing in the same program | Readers take only a short in-RAM read lock to copy index data, never an OS file lock, and never wait for an fsync |

### Found while building the journal, archive and trust rules (2026-11-23)

| # | Problem | Fix |
| --- | --- | --- |
| 47 | Journal payloads had no byte layout | Every entry type's fields are laid out; entry\_len covers the whole entry |
| 48 | Redoing an ARCHIVE recompressed the versions, but nothing guarantees a compressor gives the same bytes twice, and later offsets depend on the block's length | ARCHIVE carries the block's bytes, like APPEND carries the record's |
| 49 | An archive block's lengths were outside its crc | The crc covers both lengths and the compressed bytes; archives get the torn-write rule |
| 50 | "A note marking the conflict" had no way to mark it | Small-record byte 11 is a flags byte; bit 0 marks a conflict note |
| 51 | Nothing stopped a web page from claiming trust 3 at write time, which defeats every later trust check | Each source kind has a highest trust it may claim; higher is refused |
| 52 | "MUST carry a provenance field" did not say what counts | A JSON object with at least one key |
| 53 | If a step after COMMIT failed, later appends could take the journaled offset; the redo at the next open then overwrote them. An oversized new version did exactly that | Inputs are checked before COMMIT; after a failed decided step the store refuses writes until it is reopened |
| 54 | Recovery joined journal paths onto the store folder unchecked, so a damaged journal could delete or rename files outside the store | Absolute paths and `..` are refused |

### Found while building sleep (2026-11-23)

| # | Problem | Fix |
| --- | --- | --- |
| 55 | The importance boost, recall's strength weights and the compaction threshold were marked provisional but had no `MANIFEST` field, so they could only be constants in code | `strength.importance_boost`, `recall.strength_weight`, `recall.strength_offset`, `segments.compact_below`; a store without them uses the defaults |
| 56 | The strength formula did not say whether creation counts as a use; a never-accessed memory would have no presentations and strength −∞ | Creation is the first use, at first\_seen |
| 57 | The strength approximation was said to stay within 0.03 of the exact form, from a few single checks | Measured over 2,000 trials: within 0.03 when uses are evenly spread; with random uses the bias is under 0.02 but the typical error is about 0.035 |
| 58 | A tombstone could not tell "this pointer no longer applies" from "this memory is deleted", so a retired pointer could never be added again and the memory could never move into that cluster | Bit 0 of a tombstone's flags marks it pointer only; it removes the index entry |
| 59 | Compaction said "copy current records" without saying which. Notes, including conflict notes, are content and would have been lost | Current records listed: versions and pointers in the index, notes of memories not deleted, all tombstones |
| 60 | CREATE\_CLUSTER, SEAL and RETIRE had no byte layout | Laid out; SEAL carries the footer bytes |
| 61 | Compacting a segment of access records dropped them, but the memory's version sat in another segment, so no header got the merged count: it lived only in the index, and a rebuild reset it | Such a memory's current version is copied too, with the merged state, unless its header already holds it |
| 62 | Cluster numbers were to be "never reused", but the next one came from the highest folder; retiring the highest cluster would hand its number out again, and old pointers naming it would lead into an unrelated cluster | `clusters.next_no` in `MANIFEST`, rewritten by the transaction that retires a cluster |
| 63 | A split or merge said "copy each current version" but not what happens to the cluster's notes, pointers and tombstones | Notes of moved memories move with them; pointers are dropped and rebuilt by pointer repair; tombstones and the deleted memories' records go with the retired cluster |
| 64 | Merging at level 3 named no similarity for "group by similarity", no rule for who is a candidate, and no way to make the merged text | `sleep.merge_similarity`; candidates are gists below the third threshold; the helper merges the texts and every member's keep strings survive |
| 65 | Compaction only looked at sealed segments, but a cluster of about 500 memories rarely fills an 8 MiB segment, so faded and merged versions left their old copies in the open segment forever: over a simulated year, decay made the store larger | An open segment of at least `compact_open_bytes` is a compaction candidate too |
| 66 | The archive kept whole records, embeddings included, for every fade, merge and rewrite. Over a simulated year that was about 2 KB per memory, most of what decay added to disk, though archived versions are never searched by meaning | Archived version records are stored without their embedding |
| 67 | The locator's sections had no byte layout and no checksum | Laid out field by field; ends with a CRC32C of the file |
| 68 | "Caught up from the cluster indexes on open" could not work: session numbers and cache keys are not in the indexes, so a crash after the last save lost them | The file records how far it covered each cluster and the archive, and is caught up from the records after those points; rebuilding reads the segments |
| 69 | Recall detail "at a level" needed each archived version's level, which the locator did not hold | Archived entries carry the level |
| 70 | "Exact terms such as names, numbers or codes" had no rule | A cue term held by at most `recall.exact_term_clusters` clusters counts as exact |
| 71 | Focus said pinned\_until zero means "until removed", and that unpinned entries are evicted, so every entry looked pinned; the focus file had no checksum | Zero means not pinned; the file ends with a CRC32C; recall adds returned memories |
| 72 | The cache key's "fixed order" did not say how the tool name and arguments are joined | Tool name, one zero byte, then the arguments as the caller writes them |
| 73 | Cache files (indexes, centroids, locator, focus) could be saved after a decided step had failed, recording records that recovery may later roll back | No cache file is written while the store needs recovery; the next open rebuilds them past their last saved points |
| 74 | The `.mark` file had no layout | 12 bytes: offset and its CRC32C; written by REPLACE\_FILE in the drain transaction |
| 75 | DRAIN had no byte layout and no redo rule | Inbox id (16) and offset; redo does nothing |
| 76 | How the owner applies each kind of queued record was not defined | New memory, rewrite, note or dropped, as listed under Draining |
| 77 | "The torn-write rule for each inbox" would have the owner cut a file a live guest is writing | The owner never cuts an inbox; it drains up to the first bad record and deletes the inbox once its guest is gone |
| 78 | Queued pointers would need the owner to trust a guest's choice of cluster | Guests queue no pointers; sleep's pointer repair adds them |
| 79 | A damaged `.mark` or inbox header had no rule, and stopped the drain of every inbox | That inbox is skipped until repaired; the others drain as normal |
| 80 | Delete did not say when steps 2–4 run | At the start of the next sleep, writers paused; sleeping at least daily meets the 24 hours |
| 81 | "Regenerate each without the deleted content, or delete it too" left the choice open | v0.1 deletes every memory whose current version lists a deleted one in `sources`, until none is left |
| 82 | A crash between compaction and the archive rewrite would leave the archive copy with nothing marking it for purging | The archive is rewritten first; journal files go last (recovery deletes them anyway) |
| 83 | A guest's queued delete reaches only the home cluster, and compaction kept pointers of deleted memories | The purge tombstones every live pointer; compaction drops pointers of deleted memories |
| 84 | The locator's term list keeps words of deleted text | The purge rebuilds the locator from the segments and the archive |
| 85 | A live guest's drained inbox cannot be deleted under it | It is deleted when the guest exits; until then it may hold the bytes |
| 86 | An expired cache result's tombstone would make every sleep purge the whole store | Expiry is not a delete: only `delete` starts a purge; expired results leave with normal compaction |
| 87 | Where the new model's vectors come from was not said, nor what happens to guests' queued writes | The caller passes the new model as a function. v0.1 runs the change in the foreground, and refuses while a guest is open, since its queued writes carry the old model |
| 88 | No journal entry could move a folder, and a plain rename is not safe to redo | SWITCH\_CLUSTERS (kind 11, no payload): `clusters/` moves to `clusters.old/`, `clusters.next/` to `clusters/`, then `clusters.old/` is removed; while `clusters.next/` exists the switch is unfinished, and `clusters.old/` says whether the first move happened |
| 89 | Replaced versions not yet archived lived only in the old clusters, so the switch would lose them | The switch transaction archives them first |
| 90 | A deleted memory not yet purged would be copied into the new clusters | The change purges first |
| 91 | The locator and centroids name the old clusters; `MANIFEST.bak` keeps the old model | The switch retires the locator and centroids, which the next open rebuilds, and replaces `MANIFEST.bak` too |
| 92 | Step 5's abandon had no trigger after a crash | Every open, after recovery, abandons a change that did not commit |
| 93 | The model hash comes from the model id alone, so a new model under the same id would look like the old one | A change needs a new model id |
| 94 | A guest joining after the change's guest check, before the switch, would have its acknowledged writes dropped for carrying the old model | The change writes `embedding.next` before checking for guests; a guest creates its inbox, then refuses to join while `embedding.next` is set. A change that fails before the switch clears `embedding.next` at once |
| 95 | meaning\_weight was provisional, measured on one data set | Confirmed at 0.7 on a second one (LongMemEval-S), for bge-small-en-v1.5 |
| 96 | Recall read every probed segment whole on every call; about half its time went to reading, checksumming and decoding embeddings it had read the time before | A bounded, write-through vector cache per cluster; results stay exactly those of a full read |
| 97 | The in-process vector cache was on by default (256 MiB), holding RAM of its own against design idea 4 (the OS page cache is the working memory) | Off by default; kept as an option |
| 98 | With the in-process cache off, half of recall went to reading and decoding whole segments, text included, to reach the embeddings | A per-cluster vectors file (file\_type 10) beside the index, read through the OS page cache; a row counts only while the index still points at its record |
| 99 | Recall recomputed every row's norm, a second dot product per row | The row stores the norm |
| 100 | Recall had two ways to skip reading segments, the vectors file and an in-process RAM cache; the RAM cache keeps a second copy of what the OS page cache holds | The in-process cache and `recall.cache_bytes` are removed; Varvo holds no vectors in RAM of its own |
| 101 | float16 was the default embedding encoding; int8 was never measured | Measured: same recall on LongMemEval-S, half the bytes recall reads and stores. New stores default to int8; existing stores keep their encoding |
| 102 | Every sleep and close rewrote every changed cluster's index and vectors file and the whole locator: bytes written grew with the store, not with the new data (19-22x write amplification after 30 simulated days, rising) | Caches are rewritten only once the new data reaches a share of the cluster (0.25), or after a compaction; centroids are saved with their index |
| 103 | Each cluster's fades, and each merge, were a transaction of their own, so a sleep's syncs grew with the cluster count; every sync writes filesystem metadata too | One transaction for all of a sleep's fades and one for all its merges: 138 syncs fell to 77 at 60 simulated days, and a sleep without a cache rewrite wrote 0.60 MB instead of 1.41 MB |
| 104 | Sleep's scans and the rebuilds on open read every segment through the page cache, pushing out the vectors files recall needs | They read with the don't-cache hint. With 100k memories in a 420 MB container: recall 5.7 ms before a full scan and 6.9 ms after, against 7.1 and 7.7 ms without the hint |
| 105 | The index's keyword section repeated each memory's 16-byte id under every term | Terms list entry numbers (4 bytes) into the sorted entries; an index written the old way fails its checks and is rebuilt from the segments |
| 106 | Every recall wrote one access record per hit: at 1,000 recalls a day, write amplification was 80.9x against 6.6x at 20, and segments almost doubled | Uses are counted in the index at once and written in batches, at most three records per memory with a count; access records gain an earlier-uses field at offset 44 |
| 107 | Every cluster's term lists stayed in RAM from open to close: at 100k memories, 45 of Varvo's 124 MB, growing with every memory | A per-cluster terms file (file\_type 11) read one term at a time through the OS page cache; the index keeps only its entries, and RAM holds the terms of versions indexed since the file was read |
| 108 | Keyword ranking read and split the text of every memory holding a cue term, most of a recall's time when cue terms are common | The terms file keeps each version's token count and each term's occurrences, so a memory it lists is ranked without reading its text |
| 109 | A terms file that failed its checks was written again only once a quarter of the cluster was new, so every recall of the cluster read all its versions until then (30x slower) | A reader that finds the file unreadable marks the cluster, and the next sleep or close writes its caches |
| 110 | Sleep fsynced each open segment twice in a row: the pause before maintenance made every unsynced append durable, then each transaction fsynced its clusters again with nothing new to write. Each fsync costs a drive cache flush; with fading on, that was 60 of a day's 212 | An open segment remembers how far it was fsynced, and an fsync with nothing new since is skipped |
| 111 | Every sleep faded every cluster with a memory due, so with fading on each sleep synced about 60 cluster files for a few fades each | A cluster's fades wait until 8 are due, or until one has waited about as long again as it took to become due: 13% fewer bytes written per day in the simulated year, with the same disk use |
| 112 | A store copied without its empty `tmp/` folder failed to open with "No such file", since opening may rewrite `MANIFEST` through `tmp/` | Opening recreates a missing `tmp/`; it only holds scratch files. Found by a random-damage test |
| 113 | int8 lost 1.6% of the exact top 10 (98.38% agreement, against 99.98% for float16; 90.08% against 90.84% recall@10 end to end on 221k sentences), mostly to a few large dimensions setting each vector's scale | A rotation before int8 (random signs, a permutation and a Hadamard transform per block, from a seed in `MANIFEST`): 99.44% agreement at the same size. Measured against centring and per-vector min–max (LVQ, 99.44%) and a stored dense rotation (99.36–99.60%); this one needs no stored matrix and is exact on every machine |
| 114 | A memory got a pointer only if a second centroid was within 0.01 of the nearest (34% of memories), so a recall had to read 24 clusters to find 90.4% of the true top 10 | Every memory spills to a second cluster picked by SOAR's rule. On 221k real sentences: 92.5% at 16 clusters in 4.3 ms (was 90.4% at 24 in 4.5 ms), 95.2% at 24. Costs 50% more vectors-file bytes and 37% more segment bytes. Measured first against spilling near boundaries only (same recall per vector read) and to the plain second-nearest cluster (1.5 to 2 points lower) |
| 115 | Every cluster's index entries stayed in RAM from open to close: at 100k memories, 29 MB of Varvo's 40 MB heap, growing with every memory | Readers keep the entries in the index file, read through the OS page cache, and hold in RAM only those changed since it was written: heap 40.3 → 17.9 MB at 100k memories |
| 116 | The locator's word lists stayed in RAM: at 100k memories, 11 MB of the 18 MB heap left after #115 | `words.vv` (file\_type 12), in the terms file's hashed layout, read one word at a time; RAM holds only the words noted since it was written |
| 117 | A recall opened three cache files in each of its 16 clusters: 0.59 ms of opens alone per recall, at 100k memories | One `cache.vv` per cluster holding the three as sections, read through one open: 1.17 against 1.79 ms to read a recall's caches |
| 118 | The locator's per-memory map stayed in RAM: about 48 bytes a memory, 48 MB at 1M memories | `places.vv` (file\_type 14): fixed 36-byte sorted rows, each checksummed, found by binary search; RAM holds only the memories noted since it was written |
| 119 | A locator rebuilt from the records kept no pointer for some memories that have one: it replays cluster by cluster, and a memory that moved, or whose pointer was retired and added again, came out wrong (found comparing a saved locator with a rebuild; already in main) | After catching up or rebuilding, home and pointer come from the clusters' indexes, which settle each cluster's own records |
| 120 | Pointer repair checked only memories written or moved since the last sleep, so a memory kept the spill pointer chosen when the store had far fewer clusters. A store grown in batches of 10,000 found 91.4% of the true top 10 at 24 clusters against 95.3% for one built at once; one full check raised it to 94.4% | Also check every memory of the clusters nearest a cluster that a split or merge created or removed |
| 121 | Recall returned a faded memory's gist with nothing to say it was one, so an agent took the details sleep had cut as never known. In an audit scenario, six of eight answers were missing that way though every fact was in the archive | Each recalled memory carries its level |
| 122 | Without a helper model, sleep faded with a built-in that kept each memory's opening words. In an audit scenario, 120 active hours cut "9:30", "Mert", "pescatarian", "18 C" and "step 4" out of the memories that held them | Without a helper, nothing fades or merges; the word-cutting helper is only chosen explicitly |
| 123 | Sleep paused every writer for its whole run, though this section said one cluster at a time: during a sleep of 40k memories a durable write waited 6.2 s, and 39 s on a 100k store whose memories all faded at once | Each step, and each transaction of at most `sleep.max_per_pause` fades or merges, gets its own pause |
| 124 | Only trust 3 could pin, so an agent (trust 2 at most) could keep no exact state of its own: task progress faded like any memory. In the audit, "next is step 4" was among the facts lost | Pinned needs trust 2 or more; rule 1 keeps the user's pins out of the agent's reach |
| 125 | Write step 1 said long content is split, but a store can't embed the parts. The code accepted a 1.5 MB write and failed only at its wait, so a caller that didn't wait never learned it was dropped | Refused at the write call, before anything is queued; a batch is checked whole first. The caller splits |
| 126 | Assembling the context of a turn (pinned facts always in, then what recall finds, within a budget) was left to every caller, and the scope claimed working memory and context management without an operation for them | Assemble context: a stable part of pinned memories that keeps the same bytes while they don't change, then recall's results packed into the budget |
| 127 | The spec had drifted from the code: a store `LOCK` and per-cluster `LOCK` files that no implementation creates (the owner lock and thread-per-shard pauses do that work), a store layout without `words.vv` and `places.vv`, "embed the cue" though the store never embeds, and a scope claiming embedding caches and checkpoints no operation defines | Locks describe `OWNER`, inbox locks and pauses; the layout lists every file; the caller embeds; the scope says what is not covered yet |
| 128 | The torn-write rule cut an open segment at its first bad record, and a sealed segment's records after one were never read. A crash leaves nothing valid after a torn write, but a flipped bit on disk does: every good, acknowledged record after it was dropped without a word. Found by `varvo verify` | A bad record with a valid one after it is damage: reading resumes at the valid record, the damaged bytes are copied to `damaged/`, and the open reports it. Only a tail with nothing valid after it is cut |
| 129 | An archive block's raw\_len came from the file and was trusted up to 4 GB once its CRC passed, and a CRC doesn't stop someone who can write the file: a crafted block could make a reader allocate that much | A block holds at most 64 MiB of records; writers split, readers refuse more; `max_record_bytes` is at most 64 MiB |
| 130 | The 0700 mode was set when a store was created and never checked again, so a store copied or unpacked with wider modes stayed readable by other users | The owner narrows the folder back to 0700 on open |
| 131 | Recall had no filter, no way to rerank and no citations: an agent couldn't ask for "only what the user said", couldn't put a cross-encoder over the candidates, and couldn't say where an answer came from | Optional filters (trust, class, source, session, time) applied while taking the top K; an optional caller's reranker over the top N; each hit carries its version id, source, provenance and time |
| 132 | An agent had no safe way to keep named state: a pinned memory could hold it, but updating it went through rewrite on surprise, which takes a near-identical text ("step 4" to "step 5") as consistent and changes nothing, and two writers racing could both believe they won | State: a pinned memory found by name, updated by compare-and-swap on its version, its history archived |
| 133 | An agent could link memories (the `links` field) but not through the API, and had no way to ask what is connected to a memory, so multi-hop questions ("who else works with Priya's manager?") needed a separate graph store | Entities as `entity:` keyword terms and links set on write; Related walks both, through the indexes Varvo already keeps |
| 134 | The same question was answered again and again from the same memories, paying for a model call each time, with no safe way to reuse an answer | Answer cache: an answer keyed by its exact question and model, with its sources' versions; reused only while every source is unchanged |
| 135 | Agents sharing a store (a planner and a coder, a team of assistants) had no identity: one agent could write over another's conclusions at equal trust, and recall couldn't ask for one agent's memories | An `agent` key in provenance; another named agent's contradiction becomes a conflict note; recall can filter by agent |
| 136 | Opening a store checked `words.vv` and `places.vv` by decoding every word and row into RAM: at 500k memories, a 112 MB peak on every open, growing with the store | Both are still checked whole on open, so a damaged cache still changes no result, but streamed: RAM holds `words.vv`'s slot table and one list, and a 1 MiB buffer of `places.vv`'s rows. A save that finds damage arising later rebuilds instead of failing |
| 137 | The locator held every session's memory ids in RAM (about 25 bytes per memory) and wrote them all to `locator.vv` at each save (16 bytes per memory): the last part of the locator that grew with the store | A session is a term derived from the header, found through `words.vv` and the clusters' terms like an exact word; the locator's sessions section is written empty |
| 138 | There was no way to see what Varvo saved or spent, so no cost claim could be checked | A meter: per-program counter files (one writer each), summed by readers, folded by the owner once their program has gone; prices only from the user |
| 139 | A memory that didn't fit the context budget was dropped, though half of it would have fit, and the caller couldn't tell a faded memory from a full one | One that doesn't fit is cut at a word boundary when 8 or more words fit; each fresh memory says whether it is full, short (faded) or cut |
| 140 | The tool cache took any call for any tool, at one lifetime, and kept a result after the file or table it came from had changed | Tool cache: tools opt in with a version and lifetimes, keys normalize their arguments, empty results expire sooner, and validators and tags drop a result once what it depends on changes |
| 141 | Fading and merging called the helper model for every due memory, so a paid helper could eat what fading saves, and a short memory cost a call to save a few tokens | A token budget per sleep, spent on the most-used memories first; what doesn't fit waits for the next sleep, never cut blindly; memories under `helper_model.min_tokens` don't fade |
| 142 | Strength in the recall score, at 0.3, lowered retrieval: on LoCoMo, with the agent clock moving as an agent's would and the questions asked in order, evidence in the top 10 was 0.621 at weight 0, 0.602 at 0.1, 0.544 at 0.3 and 0.400 at 0.6, in every question type. Uses from earlier questions pulled their answers into later ones | The default weight is 0. Strength still decides fading, which is what it is for; a store can still set a weight |
| 143 | A new session started from nothing, or from a summary no rule kept clean, though the store knew what the project was about | Brief: a summary per scope, made by the caller's model only from trusted sources, kept as versions of one memory, stale when its sources change |
| 144 | Encryption at rest was "planned for v0.2" with no design, so nothing showed whether v0.1's bytes leave room for it | A design: a wrapped data key in MANIFEST, per-record AEAD for append-only files (framing and CRC kept, so crash rules hold without the key), page encryption for caches with layouts unchanged, and the unused flags bit that makes v0.1 readers refuse an encrypted file |
| 145 | A store could only be backed up closed, and an agent in a sandbox lost everything with its disk | Snapshot: a consistent point taken in one short pause, then an incremental copy of the source of truth into a folder that is itself a store, with deletes following at the next snapshot |
| 146 | The same fact written again made a second memory, so recall returned copies and each cost its embedding call; finding a duplicate by recall would have counted uses and strengthened it | A `text:` term derived from the normalized text: an exact, use-free lookup that lets a write find its duplicate (same trust: an access; higher: a new version; lower: nothing) and lets a caller reuse a stored embedding |
| 147 | The spec said what minor and major versions may change but not what "draft" and "1.0" promise, and the encryption design (an older reader refuses an encrypted store) broke "a reader reads any minor version" | A versioning policy: what draft, 1.0, a new major and deprecation promise; and the rule for opt-in features that older readers must refuse, not misread |
| 148 | The encryption design bound records to their file, so every copy of record bytes between files (compaction, the archive, the journal, the inbox drain) would have had to decrypt and encrypt again | Exact layouts: one record key for all append-only files, so copied bytes stay valid; per-file page keys for caches; and no rollback protection, stated |
| 149 | The spec didn't say whether the records inside an encrypted archive block are themselves `RCE1`; sealing them twice costs 52 bytes a record and gains nothing | They are plain inside the sealed block; a writer opens each record first, as it must to strip the embedding |
| 150 | An encrypted cache's header carries the encrypted bit, but a layout's own checksums may cover its header bytes, so the stored and the plain header can't both pass them | The common header's CRC is computed with the bit set; a reader clears it and recomputes that CRC to get the plain file back |
| 151 | The spec gave no Argon2id cost for a new store, nor said what opening without a key, with a wrong one, or with one for a plain store does, nor who may change the key | RFC 9106's second option, kept in `kdf`; each wrong case refused before anything is read; only the owner rewraps |
| 152 | Measured: with only ciphertext in the page cache, an encrypted store decrypted the same pages again on every read, so recall took 2.5 times as long and an open six times as long (BENCHMARKS) | A bounded cache of decrypted pages, keyed by salt and page, `recall.decrypted_pages_mb` |
