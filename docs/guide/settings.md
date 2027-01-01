# Settings

Every setting lives in the store's `MANIFEST`, a JSON file with a checksum on its last line, with a copy in `MANIFEST.bak`. Values marked *provisional* are starting points that benchmarks may still change.

## Changing settings

For a new store, change the fields before creating it:

```rust
let mut m = Manifest::new("bge-small-en-v1.5", 384, varvo_core::format::new_id(), 0);
m.clusters.probe = 32;                 // read more clusters per recall
m.durability.group_commit_ms = 10;     // acknowledge writes sooner
let store = Store::create(path, &m)?;
```

For an existing store, use `varvo set` while no program has it open. It changes one setting by its dotted path, checks that the result is a valid manifest, and rewrites `MANIFEST` and its checksum. (Editing `MANIFEST` by hand breaks the checksum, and the store won't open.)

```bash
varvo set ~/.varvo/memory recall.meaning_weight 0.5
varvo set ~/.varvo/memory cost.input_per_million_tokens 3.0
varvo set ~/.varvo/memory cache.tools.search '{"version": "1", "ttl_seconds": 3600}'
```

The same from code: `Store::set_setting(path, "recall.meaning_weight", "0.5")` in Rust, `varvo.Store.set_setting(path, ...)` in Python. The store's identity (`format`, `store_id`, `created_at`, `embedding`) and its `encryption` can't be set this way; change an encrypted store's key with `Store::change_key`. Or load, change and save the manifest yourself:

```rust
let mut m = Manifest::load(path).map_err(varvo_core::Error::Manifest)?;
m.recall.meaning_weight = 0.5;
m.save(path)?;
```

Don't change `embedding` or `store_id` this way: memories were placed with that model. To move to another embedding model, use `change_model`.

## Identity

| Setting | Meaning |
| --- | --- |
| `format`, `format_major`, `format_minor` | `varvo`, 0, 3. The first open by a version that knows minor 3 (compressed text) sets it to 3. A store from a newer minor version is refused |
| `store_id` | The store's UUID; every file carries it, and a file from another store is refused |
| `created_at` | When the store was made, in microseconds |
| `embedding.model_id` | The model whose vectors place memories |
| `embedding.dims` | Embedding dimensions; every write must match |
| `embedding.next` | Present only while `change_model` runs: the model it moves to. A store opened with it set, after a crash, drops the unfinished change |
| `embedding.encoding` | `int8` (default for new stores: a per-vector scale and one byte per dimension) or `float16`. With the rotation below, int8 scores 90.64% recall@10 against exact search on 221k sentences, against 90.84% for float16 and 90.08% for int8 without it, at half float16's bytes. Fixed when the store is created |
| `embedding.rotation` | A seed, set for every new store: each embedding is rotated before it is stored, and each recall cue before it is compared, which spreads a few large dimensions over all of them so int8 loses less. Results rank as without it. Absent in stores made before it existed, which keep storing embeddings as given. Fixed when the store is created: by default from the store's random id, so two int8 stores of the same embeddings rank near-ties differently; give the same seed (Python `rotation_seed`, Node `rotationSeed`, Rust `manifest.embedding.rotation`) to make them recall alike |
| `embedding.metric` | `cosine` |
| `checksum` | CRC32C of everything before its line; written by `save` |

## Clusters

| Setting | Default | Meaning |
| --- | --- | --- |
| `clusters.target_records` | 512 *(provisional)* | Cluster size that bulk loads and splits aim for |
| `clusters.split_at` | 1024 *(provisional)* | Sleep splits a cluster with more live memories than this |
| `clusters.merge_below` | 64 *(provisional)* | Sleep merges a cluster with fewer into its nearest neighbour |
| `clusters.probe` | 16 *(provisional)* | Clusters read per recall. More finds more and takes longer: on 221k real sentences, 12 found 90.7% of the true top 10, 16 found 93.0% (4.8 ms), 24 found 95.5% (6.5 ms). Stores made before spill pointers keep 24 |
| `clusters.spill_weight` | 1.0 *(provisional)* | Every memory gets a pointer in a second cluster, picked among the 8 nearest by SOAR's rule; this weighs how strongly the rule prefers a cluster lying across from the home. 0.5 to 4 measured alike. Absent in stores made before spill pointers, which keep the margin rule below |
| `clusters.boundary_margin` | 0.01 *(provisional)* | Only for stores without `spill_weight`: a memory gets a pointer in its second-nearest cluster if that cluster's similarity is within this of the nearest |
| `clusters.next_no` | 1 | The lowest cluster number never used; written by the store, not by you |

## Recall

| Setting | Default | Meaning |
| --- | --- | --- |
| `recall.meaning_weight` | 0.7 | Balance of meaning against exact words: 1 is meaning only, 0 is words only. Confirmed for bge-small-en-v1.5 on LoCoMo and LongMemEval; another embedding model may need another value |
| `recall.strength_weight` | 0 *(provisional)* | How much a memory's strength adds to its meaning score; 0 ranks by similarity alone. It was 0.3 until measured: on LoCoMo every weight above 0 found less of the evidence (0.62 at 0, 0.54 at 0.3), because uses from earlier questions pulled their answers into later ones. Strength still decides fading. Stores made before keep 0.3 until you `varvo set <store> recall.strength_weight 0` |
| `recall.strength_offset` | 5.5 *(provisional)* | Shifts strength before it is squashed into 0–1 |
| `recall.exact_term_clusters` | 8 *(provisional)* | A cue word held by at most this many clusters (a name, a number, a code) adds those clusters to the ones read; 0 turns this off |
| `cache.answer_similarity` | 0.9 *(provisional)* | How close in meaning (cosine of the questions' embeddings) a question put another way must be to get a cached answer, besides recalling exactly its unchanged sources (`answer_get_like`) |
| `recall.context_keep_order` | false *(provisional)* | Context assembly puts the memories this program's last context also held first, in their earlier order, so a model's cached prompt prefix reaches further. On LoCoMo the repeated share of a context rose from 0.02% to 4.5%: consecutive contexts share few memories, so the stable part (pins) is still where most reuse comes from. Its effect on answers is not measured |
| `recall.vector_bits` | 4 for a new store, 8 for one made before *(provisional)* | Bits per dimension in each cluster's vectors file, the cache recall scans: 4, or 8 (the records' own int8). At 4 the file is about half the size (a 221k-memory store's 184 MB became 101 MB), so the page cache holds twice as many clusters, and recall rescores its best candidates exactly from their records. Measured on that store and three BEIR sets: the same quality (nDCG@10 the same to three decimals) and nearly the same speed. Choose 8 if results must not depend on the state of the caches: at 4 a missing or damaged cache file can change a few hits (about 4 in 100 on the 221k store). Takes effect as each cluster's cache is next written; `varvo repair` rewrites them all now |
| `recall.rescore` | 50 *(provisional)* | With 4-bit vectors, how many candidates recall rescores from their records (at least as many as it returns). 20 was faster by little and lost 4 points of recall; more than 50 found nothing more |
| `recall.decrypted_pages_mb` | 256 *(provisional)* | Encrypted stores only: how much RAM holds decrypted pages of the cache files, the least recently used going first. The OS page cache holds only ciphertext, so without it every read decrypts again. Raise it to keep more of a large store fast; 0 keeps none |

## Files

| Setting | Default | Meaning |
| --- | --- | --- |
| `segments.seal_bytes` | 8 MiB | A segment file is closed and a new one started at this size; journal files roll over at it too |
| `segments.max_record_bytes` | 1 MiB | The largest record; bigger writes fail with `TooLarge`. At most 64 MiB, so a record fits one archive block; `create` refuses more |
| `segments.compact_below` | 0.5 *(provisional)* | Sleep compacts a closed segment when less than this share of it is current |
| `segments.compact_open_bytes` | 1 MiB *(provisional)* | The open segment is also compacted, sealed first, once it is at least this big. Small clusters rarely fill a segment, so without this their old versions would stay forever |
| `segments.cache_rewrite_share` | 0.25 *(provisional)* | A cluster's `cache.vv` (its index, vectors and terms) is rewritten (at sleep or close) only once the data written to it since they were saved reaches this share of its segments. Lower means fresher caches and more disk writes; higher means fewer writes and a little more reading on open and recall |
| `archive.file_mb` | 64 *(provisional)* | The archive is split into files of this size; every one but the newest can be offloaded ([Offloading the archive](operations.md#offloading-the-archive)). 0 starts a file per archiving step, for tests. Takes effect at the next open |
| `segments.cache_unsaved_mb` | 16 *(provisional)* | The records written since their clusters' caches were saved stay in RAM after every open (about 4 times their bytes). Once they pass this many MB over the whole store, the clusters with the largest share of new data are written too, until half remains. Lower it to keep less in RAM; raise it to rewrite less often |

## Strength and fading

| Setting | Default | Meaning |
| --- | --- | --- |
| `strength.decay` | 0.5 | ACT-R decay: how fast unused memories weaken |
| `strength.clock` | `agent` | Decay runs on the agent clock, which moves only while the store is used |
| `strength.idle_cap_seconds` | 1800 *(provisional)* | The most one idle gap adds to the agent clock |
| `strength.level_thresholds` | −5.1, −5.9, −6.6 *(provisional)* | Below these a memory fades to level 1 (trimmed) and 2 (gist), and becomes a merge candidate (3). Used once, a memory reaches them after about 8, 40 and 160 active hours |
| `strength.importance_boost` | 0.5 *(provisional)* | Added to strength per importance level, so important memories stay detailed longer |
| `strength.recall_counts` | true | Whether each hit recall returns counts as a use of it. `false`: only `used(ids)`, `recall_detail` and an update that confirms a memory count, so strength (and fading) follows what the agent actually used rather than everything it was shown |
| `sleep.merge_similarity` | 0.85 *(provisional)* | Cosine above which two old gists of the same trust are merged |
| `sleep.fade_batch` | 8 *(provisional)* | A cluster's memories that are due to fade wait until this many are due, so a sleep changes (and syncs) fewer cluster files. Set 1 to fade every memory at the first sleep after it is due |
| `sleep.max_per_pause` | 1000 *(provisional)* | The most fades or merges one transaction holds. The writers pause for one transaction at a time, so this bounds how long an agent's write can wait during a sleep. Lower waits less but syncs more often |
| `sleep.fade_slack` | 0.35 *(provisional)* | ...but none waits once its strength is this far below the threshold it crossed (about until its age has doubled since it became due). Lower fades sooner; higher waits longer |

## Token-vector cache

A late-interaction reranker (ColBERT and the like, see [Concepts](concepts.md#one-vector-per-memory)) keeps the token vectors it computes in the store's `tokens/` folder, so the next recall reads them instead of embedding the texts again. It is a cache: deleting `tokens/` loses nothing. It never takes your disk: it stays within its budget, writes nothing once free space falls below the floor, and below the floor each sleep deletes its oldest files until there is room again.

| Setting | Default | Meaning |
| --- | --- | --- |
| `tokens.cache_mb` | 1024 | The most the cache holds, in MB. Past it, sleep drops the weakest memories' vectors (strength, as fading uses it) down to 80%. 0 turns the cache off |
| `tokens.free_floor_percent`, `tokens.free_floor_mb` | 5, 2048 | The free space the cache always leaves on its disk: the larger of the two. Below it nothing is written, and sleep deletes the oldest cache files |
| `tokens.batch_mb` | 4 *(provisional)* | New vectors wait in RAM until this many MB, then are written as one file (also at sleep and close) |
| `tokens.generation_mb` | 64 *(provisional)* | The largest file sleep's merges write. Sleep reads one file at a time, so this bounds the RAM it takes |

```bash
varvo set my-store tokens.cache_mb 4096
```

## KV caches

A reader can keep a model's KV cache for each memory in the store's `kv/` folder (`kv_put`, see the [API](api.md)), so the next turn that recalls the memory loads it instead of reading its text again. One file per memory. It is a cache: deleting `kv/` loses nothing. It keeps the token cache's free-space floor (`tokens.free_floor_percent`, `tokens.free_floor_mb`): nothing is written below it, and below it each sleep deletes the weakest memories' files until there is room.

| Setting | Default | Meaning |
| --- | --- | --- |
| `kv.cache_mb` | 4096 | The most the KV files hold, in MB. A put that would pass it is refused; past 80% of it, sleep drops files down to 80%, which leaves room for new ones: first the prompt starts (`kv_put_start`) unused longest, then the weakest memories'. 0 turns it off |

```bash
varvo set my-store kv.cache_mb 16384
```

## Other

| Setting | Default | Meaning |
| --- | --- | --- |
| `surprise.fast_threshold` | 0.02 *(provisional)* | Cosine distance below which new information counts as a near-copy, without asking the judge |
| `cache.default_ttl_seconds` | 604800 (7 days) | Lifetime of `cache` memories, on the wall clock |
| `brief.min_trust` | 2 *(provisional)* | The lowest trust a brief's source may have, so no web page or tool output reaches the summary every session opens with |
| `brief.max_tokens`, `brief.max_sources`, `brief.refresh_after` | 800, 50, 20 *(provisional)* | A brief's length; how many memories it is made from; how many new or changed memories in its scope make it stale |
| `cache.tools.<name>` | none | A tool whose results the tool cache may keep: `version` (part of the key, so a new version misses), `ttl_seconds`, and `empty_ttl_seconds` (default 300) for a call that found nothing. Never list a tool with effects |
| `durability.group_commit_ms` | 100 | How long a write nobody waits on may stay unsynced. A write you wait on (`write_many`, or `wait()` on a pending write) is synced at once, together with every write queued by then, so one writer waiting on each write gets about one sync's latency, and many writers at once share syncs. 0 syncs each write as it comes |
| `helper_model.default` | `local` | Recorded for helper models; not used by the code yet (you pass the helper to `sleep`) |
| `helper_model.max_tokens_per_sleep` | none (no limit) | Tokens (input and output) one sleep may spend on helper-model calls. Fades are planned with the most-used memories first; once the budget is spent, the remaining fades and the merges wait for the next sleep. Nothing is cut without the model. Set it when the helper is a paid model |
| `helper_model.min_tokens` | 50 | A memory shorter than this is never sent to the helper model, so it doesn't fade: a call would cost more than it saves. Doesn't apply to a helper that is plain code |
| `cost.input_per_million_tokens` | none | Your price for prompt input tokens (set it with `varvo set`). With it, the meter turns `tokens_returned` into an estimate of what recall's results cost in prompts. Varvo never ships a price |
| `cost.helper_input_per_million_tokens`, `cost.helper_output_per_million_tokens` | none | Your helper model's prices, for the meter's `helper_cost` |
| `focus.max_entries` | 64 *(provisional)* | Size of the working-memory list; above it, the weakest entry that is not pinned is dropped |
