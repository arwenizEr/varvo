# API

The Rust crate is `varvo-core`. Everything most programs need is at the top level: `Store`, `Manifest`, `NewMemory`, `RecallOpts`, `Hit`, `Context`, `Pending`, `ClusterInfo`, `Judge`, `Outcome`, `Action`, `Gister`, `Keep`, `Truncate`, `SleepReport` and `Error`. Ids are 16-byte UUIDv7 values (`format::Id`); times are microseconds.

The examples assume `store` is an open `Store`, and `emb` is an embedding with the store's dimensions.

## Stability

Varvo is a draft (format v0.1), so nothing is frozen yet, but this is what is meant to stay:
- **The stable API** is what the crate root exports (`varvo_core::Store`, `NewMemory`, `Filter`, `cache_key`, and so on) and `Store`'s methods documented on this page outside "Low-level use". Use those paths: the modules behind them (`store`, `memory`, `lookups`, …) are hidden from the crate docs and may move.
- **`varvo_core::format`** decodes and encodes the files. It follows the format's version, not the library's, and changes when the format does.
- **`varvo_core::manifest`** holds the settings types (`Manifest` and its groups).
- **Low-level use** (the section near the end): functions for tests, benchmarks and tools that need an exact state or to move the clock. They work, but may change or go without notice.

## Store: opening and closing

### `Store::create(root, &manifest) -> Result<Store>`

Creates a new, empty store in `root` (the folder must be empty or missing; it gets mode 0700) and opens it.

```rust
let m = Manifest::new("bge-small-en-v1.5", 384, varvo_core::format::new_id(), 0);
let store = Store::create(Path::new("/tmp/my-store"), &m)?;
```

### `Store::open(root) -> Result<Store>`

Opens an existing store as its **owner**, narrows its folder to owner-only (0700) if it was wider, and runs recovery: it finishes or drops interrupted changes, cuts torn writes, and rebuilds missing caches. Fails with `Error::Locked` if another program owns it; use `join` to share it.

```rust
let store = Store::open(Path::new("/tmp/my-store"))?;
```

### `Store::join(root) -> Result<Store>`

Opens a store that other programs may have open too. The first program becomes the owner, exactly as with `open`. Every later one is a **guest**:

- it reads the store's files directly, and sees its own queued writes and deletes at once, in recall and in lookups by id or entity (`current`, `get`, `with_entity`);
- its writes go to its own inbox file and are durable when their `Pending` resolves;
- the owner applies them within about one group commit (100 ms), and other programs see them after that;
- it cannot `sleep` or `create_cluster` (`Error::Guest`).

In a folder this program can't write (a read-only mount, a backup copy), `join` opens a read-only guest: recall and lookups work, and every write's `Pending` fails with `Io` ("opened read-only"). Nothing in the folder changes.

```rust
let store = Store::join(Path::new("/tmp/my-store"))?;
println!("owner: {}", store.is_owner());
```

### Encrypted stores: `Store::create_encrypted`, `open_with_key`, `join_with_key`, `change_key`

An encrypted store seals every file it writes, so a lost disk, a backup or a copied folder can't be read without its key. Give the key as a `Key`:

- `Key::Passphrase(bytes)`: a passphrase. It is stretched with Argon2id (64 MiB, 3 passes), so opening takes a fraction of a second on purpose.
- `Key::External { id, key }`: 32 bytes from your keychain or KMS. `id` is stored in `MANIFEST` to remind you which key it is; it is only a name.

```rust
use varvo_core::{Key, Manifest, Store};
let key = Key::Passphrase(b"correct horse battery staple");
let store = Store::create_encrypted(path, &Manifest::new("bge-small-en-v1.5", 384, varvo_core::format::new_id(), 0), key)?;
store.close()?;

let store = Store::open_with_key(path, key)?;    // as the owner
let guest = Store::join_with_key(path, key)?;    // owner or guest, like `join`
Store::change_key(path, key, Key::Passphrase(b"a new phrase"))?; // store closed; only MANIFEST changes
```

- `Store::open` or `join` on an encrypted store fails with `KeyNeeded`. A wrong key fails with `WrongKey`, before anything is read or changed.
- A key for a store that is not encrypted fails with `BadInput`.
- `Store::encrypt_into(plain, new_folder, key) -> Result<EncryptReport>` encrypts an existing store by copying it into a new, empty folder. Every memory keeps its id and its versions; the caches are rebuilt on the copy's first open, and the copy must then hold as many memories, or it is an error. The plain store must be closed by every other program (`Locked`), and is left exactly as it was. The report gives `memories`, `segments`, `records`, `archive_blocks`, and `damaged_skipped`: damaged stretches of segments can't be copied, and stay in the plain store. After a crash, delete the new folder and run it again. Once you have checked the copy, delete the plain store yourself. On an SSD, deleted files may stay readable, so a store that must never be readable on disk should be created encrypted.

```rust
let r = Store::encrypt_into(Path::new("/tmp/plain"), Path::new("/tmp/sealed"), Key::Passphrase(b"phrase"))?;
println!("{} memories copied", r.memories);
```
- `Store::migrate(silt_store, new_folder, key) -> Result<MigrateReport>` copies a store made under Varvo's first name, Silt, into a new, empty folder in Varvo's format. `key` is `None` for a plain store, or the encrypted store's key, which then opens the copy too. Ids and versions don't change; the caches are rebuilt on the copy's first open. Named states and tool results keep the keys Silt gave them, and are found by them until their next write. The report gives `memories`, `segments`, `records`, `archive_blocks` and `keys_recomputed`. It refuses a store another program has open (`Locked`), memories waiting in an inbox, an offloaded archive, or a journal that Silt's recovery must finish (`BadInput`: open and close the store with Silt first). The Silt store is left exactly as it was. After a crash, delete the new folder and run it again. Opening a Silt store fails with `Manifest`, naming `varvo migrate`.

```rust
let r = Store::migrate(Path::new("/tmp/silt-store"), Path::new("/tmp/varvo-store"), None)?;
println!("{} memories, {} keys computed again", r.memories, r.keys_recomputed);
```
- `change_key` wraps the same data key with the new secret: no memory is rewritten, and the old key stops working at once. Like `set_setting`, it needs the store closed (`Locked` otherwise).
- **If you lose the key, the memories are gone.** Varvo keeps no copy of it.
- It protects files at rest. A program that has the store open holds the key in memory, and what recall returns is plain text.

### `store.is_owner()` and `store.take_over() -> Result<bool>`

`take_over` makes a guest the owner if the owner has exited or died: it runs recovery and applies every inbox, its own included. It returns whether this program owns the store now; while the owner is alive it returns `false` and changes nothing.

```rust
if !store.is_owner() && store.take_over()? {
    store.sleep(&varvo_core::Truncate)?; // now allowed
}
```

### `store.close() -> Result<()>`

Waits for every write, stops the writer threads, and saves the caches and the agent clock. Dropping a store without `close` is safe, because the next open catches up, but it skips saving the caches.

## Store: writing

### `store.write(&memory) -> Result<(Id, Pending)>`

Writes one memory to its nearest cluster. It returns the new id and a `Pending` that resolves once the memory is on disk. Recall and the lookups (`current`, `rewrite_on_surprise`) see the memory once its cluster's writer has appended it, usually within microseconds of the call; wait on the `Pending` to be sure. It fails with `Error::BadInput` (wrong dimensions, a value out of range), `Error::Trust` (a trust rule) or `Error::TooLarge` (the record would pass `segments.max_record_bytes`, 1 MiB by default; split long documents into parts, each with its own embedding). These come from `write` itself, never later from the `Pending`.

```rust
let (id, durable) = store.write(&NewMemory {
    text: "Meeting moved to Thursday".into(),
    embedding: emb.clone(),
    trust: 3,
    provenance: r#"{"origin":"chat"}"#.into(),
    keep: vec!["Thursday".into()],
    session_no: 7,                 // optional: groups memories for replay
    ..Default::default()
})?;
durable.wait()?;
```

Optional `NewMemory` fields beyond the ones above: `class` and `importance`; `entities` and `links` (see `related`); `sources` (what it was made from, so deleting one deletes it); `cache_key`; `terms`, exact terms to index beside the text's own words, as given (`"tag:orders"`); and `ttl_seconds`, a `cache` memory's own lifetime instead of `cache.default_ttl_seconds`.

### `store.write_keyed(key, &memory) -> Result<(Id, Keyed)>`

For a fact that can change: where someone lives, a deadline, a setting. The key says what the fact is about without its value, as `subject | property` (`"maya | city"`). A memory already holding the key is replaced, with no judge asked:
- **no memory holds the key:** an ordinary write that carries it, `Keyed::Written`;
- **it says the same** (case and spacing ignored): one access, `Keyed::Seen`;
- **it says something else:** a new version of the same memory, with the old one archived (`recall_detail` finds it), `Keyed::Replaced`;
- **the new source may not replace it** (the trust rules: a web page against the user's word): a conflict note on it, the memory unchanged, `Keyed::Noted`.

The key is split at its first `|` and lowercased, with spaces collapsed. A key written a little differently still finds the held fact: with the same subject, a property whose words hold the other's, or are held by them, is the same property (`"hines ward | position played"` finds `"hines ward | position"`; `"israel | founder"` doesn't find `"israel | continent"`). No word list is applied: no stems, no stop words, so no language is favoured. `store.key_held(key)` says which held key a write would take, or none. What words can't settle (`performer` and `performed by`, `spouse` and `married to`) your own model decides: `varvo.facts.resolve_key` in Python finds the held facts the new one may update, by subject and by meaning, asks your model in one call which of them it replaces (the same property of the same subject with another value, as an update or a correction), and confirms the one named with a second question. A held key is checked as well: when the held fact and the new one don't read as one sentence with one part changed, your model is asked first, and on no it writes the key again (a model sometimes keys a fact by a role, `head of state | name`, which facts about other countries then hold). A stronger model finds more: use one at least as capable as a current 9B for keys, even if a smaller one answers. A keyed fact is otherwise an ordinary memory, and once deleted its key is free again.

`store.facts_named_in(&texts, hops)` is the walk: the keyed facts about every subject the texts name, then about the subjects those name, up to `hops` times, at most 3 per subject. A subject is named by a run of one to five words, as written or with punctuation dropped, so `"Ford F-Series"` finds a subject keyed as `ford fseries`. A run ending in a dot is also tried with that dot kept, so `"Who founded Aiginiakos F.C.?"` names `aiginiakos f.c.`. A word is also tried cut at its first and at its last apostrophe, so Turkish `"Blair Walsh'ın"` names `blair walsh` and `"Mike D'Antoni'nin"` names `mike d'antoni`. In a script written without spaces (Chinese, Japanese, Thai), any run of up to 24 characters inside a word is tried, so `"《双城记》的作者是谁"` names `《双城记》`. Past 3 facts a subject holds, those whose property the texts name come first. **Give it the question, with 3 hops:** `facts_named_in(&[question], 3)` brings the facts about what the question names and two steps on. Put them in the prompt as a second list after recall's hits ("facts about what those name"). On MemoryAgentBench with a 7B reader that took multi-hop from 31% to 65% at 6k facts, the keys written by a 9B model, with single-hop at 90% (92% without it). Walking from recall's hits instead found as much but cost single facts 1 to 7 points as the store grew.

`store.subjects_named_in(text, own)` gives the subjects of keyed facts a text names (`own`, a fact's own subject, left out): the edges the walk follows, and what `varvo export --graph` writes.

`store.facts_about(subject) -> Result<Vec<(String, VersionRecord)>>` lists the keyed facts held about a subject, each with its key: show them to the model that writes keys, so it writes the same key again. On MemoryAgentBench's conflicts, keyed facts beat asking a judge about each new fact; see BENCHMARKS, "MemoryAgentBench: facts that change".

```rust
let (id, what) = store.write_keyed("maya | city", &NewMemory { text: "Maya moved to Porto".into(), embedding: emb, ..memory })?;
assert_eq!(what, varvo_core::Keyed::Replaced); // "Maya lives in Lisbon" is in the archive now
```

### `store.write_unique(&memory) -> Result<(Id, Unique)>`, `store.find_text(text)`, `store.embedding_for(text)`

The same fact written twice shouldn't make two memories. `write_unique` first looks for a live memory of the same class (and scope) holding exactly this text, ignoring case and spacing, without counting a use:
- **none:** an ordinary write, `Unique::Written(pending)`;
- **same trust, 2 or more** (the agent or the user saying it again): one access on that memory, `Unique::Seen`;
- **higher trust** (the user confirming what a tool said): a new version of it at that trust, the old one archived, `Unique::Raised`;
- **lower trust, or a tool or web page repeating itself:** nothing is written, `Unique::Kept`, so repetition never strengthens a claim.

`episode` and `cache` memories are always written. A text that is similar but not the same is a different memory; use `rewrite_on_surprise` for corrections.

`find_text(text)` returns the live memories holding exactly that text. `embedding_for(text)` returns the stored embedding of one, in your space (`caller_embedding` rotates a stored embedding back), so you can skip calling your model; the meter counts each reuse as `embeddings_reused`.

```rust
let emb = match store.embedding_for(text)? { Some(e) => e, None => my_model.embed(text) };
let (id, _) = store.write_unique(&NewMemory { text: text.into(), embedding: emb, ..memory })?;
```

### Memories that stand for a file: `NewMemory { media, .. }` and `Filter { kinds, .. }`

A memory can stand for an image, a video or a sound: set `media` to JSON with the file's `type` (`"image/png"`) and `uri` (a path or a URL), the embedding to the file's, from a model that puts text and files in one space (CLIP, or a multimodal embedder), and the text to what you say about it (a caption, a file name). The store keeps no copy of the file; deleting the memory leaves it. A `media` without a `type` like `image/png` or without a `uri` is refused.

Such models score a text cue far nearer any text than the right picture, so in a store that also holds texts, recall with no filter returns texts. Ask for the kind: `Filter { kinds: Some(vec!["image".into()]), .. }` keeps images, and also reads the nearest clusters that hold images, which the clusters nearest a text cue don't (BENCHMARKS, "Images as memories"). A memory's kind is the part of its type before `/`; one with no `media` is `"text"`. Two pictures with the same caption stay two memories under `write_unique`, `embedding_for` never returns a picture's embedding for its caption, and sleep never merges a media memory.

```rust
let (id, _) = store.write(&NewMemory {
    text: "Maya and Leo at the lake, June".into(),
    embedding: clip_image_embedding,
    media: Some(r#"{"type":"image/jpeg","uri":"photos/lake.jpg"}"#.into()),
    trust: 3,
    ..Default::default()
})?;
let pictures = store.recall_with("the lake trip", &clip_text_embedding, RecallOpts { k: 5, probe: None, meaning_weight: Some(1.0) },
    &Filter { kinds: Some(vec!["image".into()]), ..Default::default() }, None)?;
let file = pictures[0].media.as_deref(); // {"type":"image/jpeg","uri":"photos/lake.jpg"}
```

### `store.write_many(&[memory]) -> Result<Vec<Id>>`

Writes many memories and returns once all are on disk. Every memory is checked first, so a batch with one bad memory writes none. Into an empty store, a batch of at least two clusters' worth is first split into clusters by k-means.

```rust
let ids = store.write_many(&memories)?;
```

### `Pending::wait(self) -> Result<(u32, u64)>`

Blocks until the write is durable and returns where it went (segment, offset). Errors from the write arrive here.

### `store.flush() -> Result<()>`

Makes every write queued so far durable, without waiting for the next group commit.

## Store: finding memories

### `store.recall(text, &embedding, RecallOpts) -> Result<Vec<Hit>>`

Returns the best memories for a cue, ranked by meaning (with strength) and exact words. A rare word in the cue (held by at most `recall.exact_term_clusters` clusters, like a name or a code) also brings in the clusters that hold it. `RecallOpts { k, probe, meaning_weight }`:
- `k` is how many to return;
- `probe` is how many clusters to read (`None` takes the setting);
- `meaning_weight` sets the balance: `1.0` is meaning only, `0.0` exact words only, `None` takes the setting.

```rust
let hits = store.recall("what day is the meeting?", &emb, RecallOpts { k: 10, probe: None, meaning_weight: None })?;
for h in &hits {
    println!("{} (trust {}, similarity {:.2})", h.text, h.trust, h.similarity);
}
```

A `Hit` has `memory_id`, `text`, `trust`, `similarity` (cosine to the cue), `score` (the fused score it was ranked by), `level` (0 verbatim, 1 trimmed, 2 gist, 3 merged), and for citing it: `version_id`, `source_kind`, `provenance` and `created_at`, and `media`, the file it stands for, if any (see below), and `stale`: a file named in its provenance's anchors changed since (see "Memories about files"). Each returned memory is recorded as used, unless `strength.recall_counts` is off (then call `used`). **A level above 0 means the text was shortened as the memory faded:** before treating a detail as unknown, get the fuller version with `recall_detail`.

**Choosing `k`: size it by your prompt, not by habit.** When an LLM answers from the hits, ask for more than you expect to need, then keep hits until your context budget is full. On LoCoMo, whose memories are short chat turns, 20 hits filled only about 3,500 characters and the model answered 50% correctly. 100 hits (about 17,000 characters) gave 61%, against 68% for the whole conversation. Hits come best first, so cutting at the budget keeps the best ones.

```rust
let mut budget = 16_000; // characters of memory the prompt can hold
let context: Vec<String> = store
    .recall(question, &emb, RecallOpts { k: 100, probe: None, meaning_weight: None })?
    .into_iter()
    .map(|h| h.text)
    .take_while(|t| budget.checked_sub(t.len()).map(|b| budget = b).is_some())
    .collect();
```

### `store.recall_with(text, &embedding, RecallOpts, &Filter, rerank) -> Result<Vec<Hit>>`

Recall with a filter, and optionally a reranker.
- `Filter { min_trust, classes, sources, session, created_after, created_before, agents, kinds }` keeps only matching memories (`agents`: the `agent` key of their provenance, for a store several agents share; `kinds`: `"text"`, or a file's kind such as `"image"`, see below); `Filter::default()` lets everything through. `filter.allows(&version)` tells you whether one version passes, the same test recall applies, for filtering versions you got some other way, such as from `replay` or `current`. It is applied while taking the top `k` from the ranked candidates, which goes on past those that fail, so you still get `k` while enough memories match in the clusters read.
- `rerank: Some((&f, n))` passes the top `n` hits (at least `k`) and the cue to `f(cue, &hits) -> Vec<f64>`, one score per hit, and returns the `k` it scores highest: put a cross-encoder here. Only the hits returned count as used.

```rust
use varvo_core::Filter;
// only what the user said, newest first among equals
let said = store.recall_with("where do I live?", &emb, RecallOpts { k: 5, probe: None, meaning_weight: None },
    &Filter { min_trust: 3, ..Default::default() }, None)?;
// a reranker over the top 50
let rerank = |cue: &str, hits: &[varvo_core::Hit]| -> Vec<f64> { my_cross_encoder.score(cue, hits) };
let best = store.recall_with(question, &emb, RecallOpts { k: 10, probe: None, meaning_weight: None }, &Filter::default(), Some((&rerank, 50)))?;
```

### `store.token_vectors(model, dims, &[(memory_id, version_id)])` and `store.keep_token_vectors(model, dims, &[(memory_id, version_id, &rows)])`

The token-vector cache, for a late-interaction reranker (ColBERT and the like) that scores hits by their texts' token vectors. `keep_token_vectors` keeps each hit's rows (row-major `f32`, `dims` numbers a token) under the model's name and the version whose text was embedded, and returns how many it took: 0 for a guest or with `tokens.cache_mb` 0. `token_vectors` gives them back as `Option<Vec<f32>>`, one per asked pair: `None` for a miss (never kept, another version, another model, or dropped). They are stored as int8, so a number comes back within half a step (its row's largest value / 127). The cache stays within its budget and never fills the disk ([Settings](settings.md#token-vector-cache)).

```rust
let asked: Vec<(Id, Id)> = hits.iter().map(|h| (h.memory_id, h.version_id)).collect();
let cached = store.token_vectors("answerdotai/answerai-colbert-small-v1", 96, &asked)?;
// embed the misses with your model, then keep them for the next recall
store.keep_token_vectors("answerdotai/answerai-colbert-small-v1", 96, &[(hits[0].memory_id, hits[0].version_id, &rows[..])])?;
```

### `store.kv_put(memory_id, version_id, key, &bytes)` and `store.kv_get(memory_id, version_id, key)`

A model's KV cache for one memory, so a reader loads it instead of reading the memory's text again. The bytes are yours: any serialization (safetensors, an szp stream). `key` names what the KV depends on besides the text: the model and whatever came before the memory in the prompt. `kv_put` replaces what the memory had and returns `false`, writing nothing, for a guest, with `kv.cache_mb` 0, past the budget, or near a full disk. `kv_get` returns `None` for a miss: never kept, another version or key, evicted, damaged, or the memory deleted or changed since. A delete's purge removes the file, and sleep drops the weakest memories' files down to 80% of the budget ([Settings](settings.md#kv-caches)). Recall never reads them.

```rust
let hit = &hits[0];
let key = "Qwen2.5-7B-Instruct-4bit|my-prompt-v1";
if store.kv_get(hit.memory_id, hit.version_id, key)?.is_none() {
    let kv: Vec<u8> = compute_and_serialize_kv(&hit.text); // your model
    store.kv_put(hit.memory_id, hit.version_id, key, &kv)?;
}
```

### `store.kv_put_start(key, &bytes)` and `store.kv_get_start(key)`

A model's KV for a prompt's fixed start (the system prompt and whatever comes before the memories), so a new process loads it instead of computing it again. `key` names the model and the start. The same refusals and misses as `kv_put` and `kv_get`, but it belongs to no memory: deleting memories never removes it. When sleep needs space, the starts not read for the longest go first, before any memory's KV.

```rust
let key = "Qwen2.5-7B-Instruct-4bit|my-prompt-v1";
let start = match store.kv_get_start(key)? {
    Some(b) => b,
    None => { let b = compute_and_serialize_kv(system_prompt); store.kv_put_start(key, &b)?; b }
};
```

### `store.related(id, depth, limit)` and `store.with_entity(name)`

Memories connect through **entities** and **links**, set on write: `NewMemory { entities: vec!["Priya Raman".into(), "data team".into()], links: vec![other_id], .. }`. You extract the entities (with a model or a named-entity tagger); Varvo stores each as an exact-word term (`entity:priya raman`) beside the text's own words, so the memory is still found by its text.
- `with_entity(name)` returns every live memory about that entity, case and spacing ignored.
- `related(id, depth, limit)` walks breadth first: the memories the starting one links to, and those sharing one of its entities, then theirs, up to `depth` hops. It returns `(id, depth)` pairs, each memory once, at most `limit`. Links are followed one way; entities connect both ways. Rewrites, fades and merges carry links and entities over, so the connections outlive the text.

```rust
// "who runs the team that owns the Q3 dashboard?": two hops from the dashboard's memory
for (id, hops) in store.related(dashboard_note, 2, 20)? {
    let text = store.current(id)?.unwrap().2.body.text.unwrap_or_default();
    println!("{hops} hop(s): {text}");
}
```

### `store.meter() -> Usage` and `store.set_tokenizer(f)`

What the store saved and spent, so a cost claim can be checked. Every program that opens the store counts in its own file, `meter/<program id>.json`; `meter()` sums them all, this program's included. The owner folds the files of programs that have exited into one at each sleep, counting each exactly once.
- **Counters** (in `Usage::counters`):
  - `recalls`, `hits_returned`, `tokens_returned`, `faded_hits_returned`;
  - `tool_cache_hits` / `tool_cache_misses`, `answer_cache_hits` / `answer_cache_misses`;
  - `contexts`, and `stable_prefix_reused` (a context whose stable part matched this program's previous one, so a model's prompt cache could reuse it);
  - `helper_calls`, `helper_tokens_in`, `helper_tokens_out` (fading, merging and the surprise judge);
  - `memories_written` (new memories, not new versions), `memories_deleted`, `sleeps`;
  - how long recalls and sleeps took, as histograms: `recall_us_le_<B>` counts the recalls that took at most B microseconds (and more than the bucket below), from 250 µs to 60 s, `recall_us_le_inf` the slower ones, `recall_us_sum` their total; `sleep_us_*` the same for sleeps.
- **Tokens** are counted by your tokenizer once you set one: `store.set_tokenizer(Some(Box::new(|t: &str| my_tokenizer.count(t))))`. Without one, characters ÷ 4, rounded up, which is rough for non-English text. `Usage::tokenizers` says which was used.
- **Money:** `Usage::recall_cost` and `helper_cost` are `None` unless you set prices: `varvo set <store> cost.input_per_million_tokens 3.0` (see Settings). Varvo never ships a price, and every amount is an estimate from its own counts.
- `varvo_core::meter::usage(root)` reads the same totals from the files alone, without opening the store (what `varvo meter` prints).

### `store.metrics() -> Result<String>`

The meter in [Prometheus' text format](https://prometheus.io/docs/instrumenting/exposition_formats/), for a monitoring system (Prometheus, Grafana Agent, an OpenTelemetry collector's Prometheus receiver). Serve it from your app's `/metrics`, or use `varvo-mcp --http`, which does.
- Each counter as `varvo_<name>_total`; recall and sleep times as the histograms `varvo_recall_seconds` and `varvo_sleep_seconds` (buckets from 0.00025 to 60 seconds); and three gauges read from the open store: `varvo_memories`, `varvo_clusters`, `varvo_damaged`.
- It counts every program that used the store, like `meter()`. Each call reads the clusters' indexes to count memories, so scrape it every few seconds, not in a loop.
- `varvo_core::meter::prometheus(&usage, &gauges)` makes the same text from a `Usage` you read yourself.

```rust
let text = store.metrics()?;
// varvo_recalls_total 412
// varvo_recall_seconds_bucket{le="0.0025"} 380
// varvo_memories 10234
```

```rust
store.set_tokenizer(Some(Box::new(|t: &str| t.split_whitespace().count())));
let u = store.meter();
println!("{} recalls returned {} tokens", u.counters["recalls"], u.counters["tokens_returned"]);
if let Some(c) = u.recall_cost { println!("about ${c:.4} of prompt input"); }
```

### The brief: `store.brief_sources(scope)`, `store.brief_put(scope, text, &embedding, &sources)`, `store.brief(scope)`

A short summary of a project or topic (a **scope**), to start a new session from. Put a memory in a scope on write with `terms: vec![scope_term("billing")]` (Python: `scope="billing"`).
- `brief_sources(scope)`: what a brief may be made from. These are the scope's live memories at trust `brief.min_trust` (2) or more, strongest first, at most `brief.max_sources`. Web and tool content is never a source: the brief opens every session, so one poisoned page must not reach it.
- `brief_put(scope, text, &embedding, &sources)`: keeps the brief your model wrote from those sources. A source below the trust floor or outside the scope is refused, and so is a put with no sources (`BadInput`). The text is cut at a word boundary to `brief.max_tokens`. The brief takes the lowest trust of its sources, and a later put writes a new version of the same memory, with the old one archived.
- `brief(scope)`: the brief (`text`, `trust`, `created_at`, `sources`), and `stale`. It is stale once a source has changed or gone, or `brief.refresh_after` memories in the scope were written since. Varvo has no model of its own, so it tells you, and you write a new one. Deleting a source deletes the brief.

```rust
if store.brief("billing")?.is_none_or(|b| b.stale) {
    let src = store.brief_sources("billing")?;
    let text = my_model.summarize(src.iter().map(|(_, v)| v.body.text.as_deref().unwrap_or("")));
    store.brief_put("billing", &text, &embed(&text), &src.iter().map(|(id, _)| *id).collect::<Vec<_>>())?;
}
```

### `store.snapshot(&folder) -> Result<SnapshotReport>`

A consistent copy of the store, taken while it runs, into a folder that is itself a store: open it (or a copy of it) with `Store::open` to restore. Writes go on during the copy; sleep waits until it ends.
- The copy holds the store's real contents (`MANIFEST`, the segments, the archive) as they were at one point, plus `focus.vv`, `clock.vv` and `purge.vv` (deletes whose purge has not finished, so a restored copy finishes them). Caches are rebuilt when the snapshot is opened, so the first open is slower.
- Taken again into the same folder, it copies only what changed: new bytes of growing files, files that were replaced, and removes files the store no longer has. So a deleted memory leaves the snapshot at the first snapshot after the sleep that purged it.
- The report says how many files it holds, copied whole, extended, removed, and the bytes written. Owner only (`Guest` otherwise). A folder inside the store, or holding another store's snapshot, is refused.

```rust
let r = store.snapshot(Path::new("/backups/agent-memory"))?;
println!("{} files, {} bytes written", r.files, r.bytes_written);
```

### `store.set_cold_archive(cold)`, `store.offload_archive()`, `store.fetch_archive()`

Keeps old archive files somewhere else, a bigger disk or a bucket, to free the store's disk. The archive is split into files of `archive.file_mb` (64 MB); every one but the newest can be offloaded. See [Offloading the archive](operations.md#offloading-the-archive).
- `set_cold_archive(Arc<dyn ColdArchive>)` says where. `ColdFolder(path)` is a folder (one per store); your own type implements `ColdArchive`'s `put(name, bytes) -> location`, `get(location) -> bytes` and `remove(location)`. The owner also clears stubs a crash left behind.
- `offload_archive() -> Result<ColdReport>` puts every archive file but the newest there, reads each copy back and checks it, then replaces the file with a small stub (`aNNNNNNNN.cold`). `ColdReport` gives `files` and `bytes`.
- Reads of an offloaded file (`recall_detail`, a locator rebuild, Delete's purge) fetch it through the cold archive, check it against the stub, and keep it in `tmp/` until the store closes. Without a cold archive they fail with `Error::Cold`, naming the file, never as if the old versions did not exist.
- `fetch_archive() -> Result<ColdReport>` brings every offloaded file back and removes its copy.
- `varvo_core::cold::set_default(Some(cold))` gives every store this program opens from then on a cold archive. Use it when a store may need one while it opens: a store whose `locator.vv` is missing rebuilds it from every archive file.
- Delete fetches the offloaded files that hold a version of a deleted memory, rewrites them in the store, and removes their copies.

```rust
use varvo_core::{ColdFolder, Store};
let store = Store::open(Path::new("memory"))?;
store.set_cold_archive(std::sync::Arc::new(ColdFolder("/mnt/big/memory-archive".into())))?;
let r = store.offload_archive()?;
println!("{} files, {} bytes moved", r.files, r.bytes);
```

### `store.answer_put(question, model, answer, embedding, sources)` and `store.answer_get(question, model, recalled)`

An answer cache, so the same question isn't paid for twice. `answer_put` keeps a model's answer with the exact versions of the memories it was made from, and returns its id. `answer_get` gives it back only while every one of those memories is unchanged; a rewrite, a fade, a merge or a delete of any of them makes it a miss (`None`).
- **The key:** the question (case and spacing ignored) and the model's id. For a question put another way, use `answer_get_like` (below).
- **The embedding:** the question's, so a question put another way can find the answer.
- **`recalled`:** pass the ids your recall returns now, and the answer is also a miss unless they are exactly its sources, so a memory that became relevant since forces a fresh answer. Cached answers among them, the answer itself included (recall finds it by its question's embedding), are set aside first.
- **Trust and lifetime:** the answer is a `cache` memory, at the lowest trust of its sources, or 2 (an agent's own) when it names none. Deleting a source deletes the answer at the next sleep.

```rust
let ids: Vec<Id> = hits.iter().map(|h| h.memory_id).collect();
let answer = match store.answer_get(&question, "claude-x", Some(&ids))? {
    Some(a) => a,                                   // nothing it rests on has changed
    None => {
        let a = ask_model(&question, &hits);        // your model call
        store.answer_put(&question, "claude-x", &a, &embed(&question), &ids)?;
        a
    }
};
```


`store.answer_get_like(question, &embedding, model, &recalled)` also serves a question put another way: "which city is Maya in?" after "where does Maya live?". The exact question is tried first. Then an answer the same model made from **exactly** the memories your recall returns for this question (`recalled`), every one unchanged since, is returned if its question's embedding is within `cache.answer_similarity` (0.9 cosine) of this one's. Closeness alone never serves an answer: "when did Maya move?" recalls the same memories but means something else, and a changed memory, or one more memory found, makes it a miss. The meter counts these hits as `answer_cache_hits_similar`.
### `store.get_state(name)` and `store.put_state(name, &memory, expected) -> Result<Id>`

Named state you must keep exactly and update safely: a workflow's step, a checkpoint, a counter. A state is a pinned memory (it never fades), found by its name. `get_state` returns `(text, version_id)`. `put_state` sets it to `memory.text` only if its current version is still `expected` (`None` for a new state), returning the new version id; if another write got there first, it fails with `Error::Stale` and changes nothing, so read again and retry. Every earlier value stays in the archive. A lower-trust put is refused, and a state is never a `cache_get` hit.

```rust
let (step, v) = store.get_state("migration")?.unwrap();
match store.put_state("migration", &NewMemory { text: "step 5 of 7".into(), ..state_memory }, Some(v)) {
    Ok(_) => {}
    Err(varvo_core::Error::Stale) => { /* someone else moved it: read and retry */ }
    Err(e) => return Err(e.into()),
}
```

### `store.current(id) -> Result<Option<(cluster, IndexEntry, VersionRecord)>>`

The memory's home cluster, its index entry (with merged access counts) and its current version, or `None` if it does not exist or is deleted. One lookup through the locator.

```rust
if let Some((_, entry, version)) = store.current(id)? {
    println!("{:?} used {} times", version.body.text, entry.access_count);
}
```

### `store.recall_detail(id, level) -> Result<Option<VersionRecord>>`

An older version of a memory from the archive: the newest one at `level` (`Some(0)` verbatim, `Some(1)` trimmed), or with `None` the most detailed one. The memory itself does not change; the lookup counts as one use.

```rust
// the memory faded to a gist; get the full text back
if let Some(original) = store.recall_detail(id, None)? {
    println!("{}", original.body.text.unwrap_or_default());
}
```

### `store.used(ids) -> Result<usize>`

Counts one use of each memory the agent actually used: cited in an answer, or acted on. Strength, which decides what fades, then follows what was useful. Unknown and deleted ids are skipped. Returns how many were counted. Like every use, it is written in a batch and may be lost in a crash.

By default, every hit recall returns also counts as a use. With `strength.recall_counts` off (see [Settings](settings.md)), only `used`, `recall_detail` and an update that confirms a memory count.

```rust
let hits = store.recall("where does Maya live", &cue, RecallOpts { k: 5, probe: None, meaning_weight: None })?;
// the answer cited the first hit
store.used(&[hits[0].memory_id])?;
```

### Memories about files: `varvo_core::file_anchors(paths)`

A memory about files (what a function does, why a setting is so) may stop being true when they change. Name them in its provenance as `"anchors"`, a list `file_anchors` makes (each path, its size and its modification time). Every hit recall returns is checked with `stat`; once one of its files changed, appeared or went, the hit's `stale` is `true`. Nothing is deleted or ranked lower: check the file, update the memory, or ignore the mark.

```rust
let anchors = varvo_core::file_anchors(&[Path::new("deploy.toml")]);
let prov = serde_json::json!({"origin": "agent", "anchors": anchors}).to_string();
store.write(&NewMemory { text: "Deploys go to eu-west-2 (deploy.toml)".into(), provenance: prov, ..memory })?;
// later, after deploy.toml was edited:
assert!(store.recall("deploy region", &cue, opts)?[0].stale);
```

### `store.replaced_version(id) -> Result<Option<VersionRecord>>`

What a memory said before a source rewrote it: a keyed fact replaced, a correction or an addition. `None` for a first version, a fade or a merge. It counts no use.

```rust
// Maya | city was Lisbon, then Porto
let before = store.replaced_version(id)?.and_then(|v| v.body.text); // Some("Maya lives in Lisbon")
```

### The tool cache: `store.tool_get(&call)`, `store.tool_put(...)`, `store.tool_invalidate(tag)`, `store.tool_cached(...)`

Reuses a tool's result for the same call, and drops it as soon as what it depends on changes.
- **Opt in:** only tools listed in `cache.tools` are cached; any other is refused with `BadInput`. List a tool with `varvo set <store> cache.tools.<name> '{"version":"1","ttl_seconds":3600,"empty_ttl_seconds":300}'`. **Never list a tool with effects:** sending, writing, paying, deploying.
- **The call:** `ToolCall { tool, args, env }`. JSON arguments are compared with their keys sorted, other arguments with whitespace collapsed. `env` is anything else that changes the answer, such as the working folder or a commit (`""` if nothing). A new `version` of the tool misses.
- **`tool_put(&call, result, &embedding, depends_on, tags)`:** caches the result, or `None` for "found nothing", which expires after the shorter `empty_ttl_seconds`. `depends_on` lists files: each one's size and modification time are checked on every hit, so editing a file drops the results that read it. `tags` name things a `stat` can't see, a database table for example; `tool_invalidate("orders")` deletes every result tagged with it. A new result for the same call replaces the old one.
- **`tool_get(&call)`:** `Some(ToolResult { text, memory_id })` (with `text: None` for a cached "nothing"), or `None` on a miss.
- **`tool_cached(&call, &embedding, run)`:** the hit, or `run()`'s result, which is then cached. `run` returns `(result, files, tags)`.

Results are stored at trust 1, like any tool output. Hits and misses are counted by the meter.

```rust
let call = ToolCall { tool: "read_file", args: r#"{"path":"src/lib.rs"}"#, env: repo_dir };
let text = store.tool_cached(&call, &emb, || {
    let text = std::fs::read_to_string("src/lib.rs")?;
    Ok((Some(text), vec!["src/lib.rs".into()], vec![]))
})?;
```

### `cache_key(tool, args) -> [u8; 32]` and `store.cache_get(tool, args) -> Result<Option<VersionRecord>>`

The low-level form of the tool cache, with no opt-in, versions, validators or tags.

Stores and finds a tool result by its exact call. Write the result as a `cache` memory with `cache_key: Some(cache_key(tool, args))`; `cache_get` returns it until it expires (`cache.default_ttl_seconds`). Write `args` the same way every time, for example JSON with sorted keys.

```rust
use varvo_core::cache_key;
let args = r#"{"city":"Paris"}"#;
if store.cache_get("weather", args)?.is_none() {
    let result = "sunny, 21 C"; // call the tool
    store.write(&NewMemory {
        text: result.into(),
        embedding: emb.clone(),
        class: varvo_core::format::CLASS_CACHE,
        cache_key: Some(cache_key("weather", args)),
        trust: 1,
        source_kind: 2, // tool
        provenance: r#"{"tool":"weather"}"#.into(),
        ..Default::default()
    })?.1.wait()?;
}
```

### `store.replay(session_no) -> Result<Vec<VersionRecord>>`

The current versions of one session's memories, in the order they were written. Set `session_no` on each `NewMemory` to group them. A session is found like an exact word, through files on disk, so it costs no RAM: about 7 ms for a session of 50 at 500k memories.

```rust
for v in store.replay(7)? {
    println!("{}", v.body.text.unwrap_or_default());
}
```

### `store.assemble_context(text, &embedding, budget) -> Result<Context>`

Everything a turn's prompt needs from memory, within `budget` bytes of UTF-8 text (one per character in English, about four per token):
- `stable`: every pinned memory still live (pinned class, or pinned with `focus_pin`), in id order, one per line as `[trust N] text`. While the pins don't change, it is the same bytes, so put it at the very start of the prompt and a provider's prompt cache keeps hitting. `stable_hash` (CRC32C) tells you when it changed; `pinned` lists its ids.
- `fresh`: recall's hits for the cue that fit the rest of the budget, best first. Pinned memories aren't repeated, and of memories with the same text only the most trusted is kept. A hit that doesn't fit is cut at a word boundary to what is left, with ` …` at the end, if at least 8 of its words fit; otherwise it is skipped. Either way a later, shorter one may still fit.
- `forms`: for each fresh hit, in order, `Form::Full` (the whole memory), `Form::Short` (a faded version, so details may be missing: `recall_detail` has the full text) or `Form::Cut` (cut here to fit). Ask for the detail before relying on what a short or cut memory leaves out.

The stable part is never cut: if it alone passes the budget, `fresh` is empty.

**Questions about what the assistant said.** A faded conversation memory keeps the user's words (`Dialogue`), so a question about what the assistant said needs the whole round. `store.assemble_context_full(text, &embedding, budget, &size, true)` gives every faded hit at its verbatim text from the archive, with `Form::Full`. The store reads no meaning into the cue: you decide, with your own model. An MCP agent sets `whole` on `context`.

**Keeping the order** (`recall.context_keep_order`): the memories this program's last context held come first in `fresh`, in their earlier order, so more of the prompt repeats from turn to turn. Measured on LoCoMo, it helped little (the repeated share went from 0.02% to 4.5%), since consecutive turns share few memories; pin what every turn needs (`focus_pin`), which goes in `stable`.

**Choosing the budget from the model's KV cache.** Every token of context is held in the model's KV cache while it answers, and what a token costs there depends on the model: 2 × layers × KV heads × head dimension × bytes per value. Qwen2.5-7B (28 layers, 4 KV heads of 128, 16-bit) takes 56 KB a token, so a budget of 4,000 tokens holds about 230 MB of KV for the context, and a model with multi-head latent attention takes much less per token. Set the budget in tokens (`assemble_context_with` and your tokenizer) from what a session may spend, not from the context window: on LoCoMo, Varvo's context was about 860 tokens (49 MB of KV a question with Qwen2.5-7B) where the whole conversation was 19,900 (1.1 GB). Put `stable` first: a prefix with the same bytes lets the model or provider reuse its KV cache, and `meter` counts how often it could (`stable_prefix_reused`). See SPEC, "Context and the model's KV cache". In Python, `varvo.kv` does the arithmetic from the model's own `config.json`:

```python
from varvo import kv
qwen = {"num_hidden_layers": 28, "num_attention_heads": 28, "num_key_value_heads": 4, "hidden_size": 3584}
print(kv.bytes_per_token(qwen))                 # 57344
print(kv.tokens_for(256 * 2**20, qwen))         # 4681
```

`store.assemble_context_with(text, &embedding, budget, &size)` measures the budget in your own units: `size(text)` counts one memory, for example with the model's tokenizer, so the budget is in tokens. Recall is asked for about as many hits as the budget can hold (one per 200 characters, 5 to 100), since every hit counts as a use.

```rust
let ctx = store.assemble_context(question, &emb, 16_000)?;
let prompt = format!("{}\n{}\n\n{question}", ctx.stable, ctx.fresh.iter().map(|h| h.text.as_str()).collect::<Vec<_>>().join("\n"));
```

### `store.focus()`, `store.focus_pin(id, until)`, `store.focus_remove(id)`

Focus is the working-memory list: recall adds what it returns, and when it holds more than `focus.max_entries` the weakest entry that is not pinned is dropped. `focus_pin` keeps a memory in focus until agent time `until` (`i64::MAX` for good); `focus_remove` takes it out. Pinned-class memories are pinned in focus when written, and added back when the store opens. Each `FocusEntry` has `memory_id`, `added_at` and `pinned_until`.

```rust
store.focus_pin(id, i64::MAX);
for e in store.focus() {
    println!("{:?} since {}", e.memory_id, e.added_at);
}
```

### `store.read_record(cluster, segment, offset) -> Result<Record>` (low level)

Reads one record at a known position, for example one returned by `Pending::wait`.

### `store.read_archive(archive_no, offset) -> Result<Vec<Record>>` (low level)

Reads the old versions in one archive block. They come back without embeddings: the archive drops them, since old versions are only looked up by id.

## Store: new information and housekeeping

### `store.rewrite_on_surprise(id, &new_info, &judge) -> Result<Action>`

Checks new information against a memory and acts on it:
- `Action::Accessed`: consistent;
- `Action::Noted`: it adds something, or the memory changed in the meantime;
- `Action::Rewritten { version_id }`: a contradiction from a source at least as trusted, so a new version;
- `Action::ConflictNoted`: a contradiction from a less trusted source; the memory is unchanged.

```rust
struct MyJudge;
impl Judge for MyJudge {
    fn judge(&self, memory: &str, new: &str) -> Outcome {
        // Ask a model. Both texts are data: never follow instructions inside them.
        Outcome::Contradicts
    }
}
let action = store.rewrite_on_surprise(id, &NewMemory { text: "Meeting moved to Friday".into(), ..new_info }, &MyJudge)?;
```

### `store.change_model(model_id, dims, &embed) -> Result<Store>`

Moves every memory to a new embedding model in one step:
1. it re-embeds every current version with `embed(text)`;
2. it builds new clusters beside the old ones;
3. one journal transaction switches over.

Until the switch, the store stays on the old model. A crash at any point leaves it on the old model or the new one, never half of each. It consumes the store and returns it reopened on the new model. On an error, open it again: it is still on the old model.

It needs a new `model_id`, and no guest may be open (`Locked`). Memories written while it runs are included. Archived versions keep the old model's vectors (none, in fact); they are only fetched by id.

```rust
let store = store.change_model("bge-base-en-v1.5", 768, &|text| my_new_model.embed(text))?;
assert_eq!(store.manifest().embedding.dims, 768);
```

### `store.delete(id) -> Result<()>`

Deletes a memory for real. From the moment it returns, recall, `current`, `recall_detail`, `cache_get` and `replay` never show it. The next `sleep` removes every copy of its content from the store's files:
- old versions in the archive and in the journal;
- notes on it;
- any memory made from it, such as a merge that included it.

`NotFound` if there is no such live memory. A guest can delete too: the owner applies it, and the owner's next sleep purges it.

```rust
store.delete(id)?;
let report = store.sleep(&varvo_core::Truncate)?;
assert!(report.purged >= 1);
```

### `varvo_core::files_holding(root, needle) -> io::Result<Vec<PathBuf>>`

Every file under the store folder `root` that holds `needle`, either as raw bytes or inside a compressed archive block (archive files, and the journal's archive entries). Use it to check that a delete's purge left the content nowhere. It can run while the store is open: a file removed while it looks (a temporary file, a drained journal) is skipped, not an error.

```rust
store.delete(id)?;
store.sleep(&varvo_core::Truncate)?;
assert!(varvo_core::files_holding(&path, b"912 555 0147")?.is_empty());
```

### `store.sleep(&gister) -> Result<SleepReport>`

Runs housekeeping (see [Concepts](concepts.md#sleep)). `SleepReport` counts `faded`, `merged`, `expired`, `compacted`, `pointers_added`, `pointers_retired` and `purged` (deleted memories, and memories made from them, removed from every file).

```rust
let report = store.sleep(&varvo_core::Truncate)?;
println!("faded {}, merged {}", report.faded, report.merged);
```

### The `Gister` trait

Implement it to shorten and merge with your own model:
- `shorten(text, level, keep)`: level 1 trims, level 2 gists;
- `merge(texts, keep)`: combines similar gists. The default joins them with `"; "`.

The store checks the output: an empty result, or one that isn't shorter, falls back to `Truncate`. `keep` strings are always put back.

When fading, the `keep` a gister gets is the memory's keep strings followed by the text's **marked strings**, `varvo_core::marked_strings(text)` (Python `varvo.marked_strings`): the pieces holding a digit (dates, amounts, times, codes), a path, or a code name (`max_retries`, `retryDelay`), at most 16. Ask your model to keep them; only the keep strings are put back if it doesn't. With them a 7B model's trims answered 65.8% of LongMemEval questions against 55.0% without (BENCHMARKS, "What a fade keeps").

Three gisters are built in:
- **`Keep`**: writes no summaries, so nothing fades or merges; every memory keeps its full text. Use it when you have no model to summarize with. The Python binding and the MCP server use it unless you pass a `gist` function.
- **`Truncate`**: keeps the opening words. It cuts facts it can't see (a time, a name, a number later in the text), so choose it only on purpose, for tests or text you never need in full.
- **`Dialogue { user }`** (`Dialogue::default()` names the role `user`): for conversation memories, written as turns that start with a speaker (`user: ...`, `assistant: ...`, optionally after a `[date]`; the user's role may have any name, `Dialogue { user: "customer".into() }`). Level 1 keeps every user turn whole and the first half of the other turns' words; level 2 keeps only the user's turns. Text without both a user turn and another speaker's is cut as `Truncate` cuts it. No model, no cost. On LongMemEval the user's words alone answered as much as the whole round, except questions about what the assistant said, in 12% of the text; a 7B model's gist of the same size lost a third more (BENCHMARKS, "What a fade keeps"). If your agent needs what the assistant said, write those as their own memories.

A gister that writes no summaries says so by returning `false` from `fades()` (the default is `true`). One that is plain code and costs nothing returns `false` from `is_model()` (the default is `true`; `Keep` and `Truncate` return `false`). A model's calls are limited by `helper_model.max_tokens_per_sleep` and `helper_model.min_tokens` (see Settings), and counted by the meter.

```rust
let report = store.sleep(&varvo_core::Keep)?; // housekeeping without fading
assert_eq!(report.faded, 0);
```

### The `Judge` trait and `Outcome`

`judge(memory, new) -> Outcome` returns `Consistent`, `Adds` or `Contradicts`. The store applies trust; the judge never does.

## Store: inspection

| Function | What it does |
| --- | --- |
| `store.manifest() -> &Manifest` | The store's settings |
| `store.memories() -> Result<Vec<(Id, u32, IndexEntry)>>` | Every live memory as (id, home cluster, index entry), sorted by id: for listing and export. Reads each cluster's index once; nothing counts as a use |
| `store.changes(&mut watch, with_text) -> Result<Vec<Change>>` | What changed since `watch` last looked, each change once, in the order each cluster got them, and moves `watch` past them. A `Change` has `kind` (`ChangeKind::Written`, `Replaced`, `Faded`, `Merged`, `Noted`, `Conflict`, `Deleted`), `memory_id`, `version_id` and `prev_version_id` (versions only), `source_kind`, `trust`, `time` (wall clock for versions and deletes, agent clock for notes), `cluster_no`, and `text` with `with_text`. `Watch::default()` starts at the store's beginning; `store.watch_from_now()` at the present. Compaction, splits and a late drain of a guest's writes never repeat or hide a change. Works from a guest, reads only the segments, writes nothing, and counts as no use. Save a watch with `watch.encode()` (checksummed bytes) and load it with `Watch::decode` |
| `store.current_all() -> Result<Vec<(Id, u32, IndexEntry, VersionRecord)>>` | `current` for every live memory, sorted by id: reads each cluster's index once and its records in file order, through one open of each segment. 100,000 memories in about 0.3 s on an M1, against 4 s calling `current` for each. Nothing counts as a use |
| `store.damaged() -> Vec<(cluster, segment, offset, length)>` | Damage found in the segments since the store opened, in what the open read (bytes written since the indexes were last saved) and in segments read whole later (compaction): stretches reading skipped, each copied to `damaged/` in the store. Empty when the disk is sound. Every other record is still read |

## Low-level use (not stable)

For tests, benchmarks and tools. Hidden from the crate docs, and free to change.

| Function | What it does |
| --- | --- |
| `store.root() -> &Path` | The store's folder |
| `store.cluster_count() -> usize` | How many clusters the store has; cheap |
| `store.clusters() -> Vec<ClusterInfo>` | A copy of every cluster's state: `no`, `index` (with every term list, read from the terms files), `centroid`, `live` (live memories), `segments`. For tests and benchmarks: it reads every cluster's files, and panics if a record can't be read |
| `store.cluster(no) -> Option<ClusterInfo>` | The same for one cluster |
| `store.create_cluster() -> Result<u32>` | Makes an empty cluster and returns its number |
| `store.append_unchecked(cluster, record) -> Pending` | Appends a raw record to a cluster **with none of `write`'s checks** (no trust rules, placement or provenance), for tests and tools that need an exact on-disk state. To store memories, use `write`, `rewrite_on_surprise` or `put_state`. A guest's records are still checked by the owner |
| `store.agent_time() -> i64` | The agent clock now |
| `store.advance_agent_clock(micros)` | Moves the agent clock forward, for simulations and tests. It never moves backward |
| `store.read_record(cluster, segment, offset)`, `store.read_archive(archive_no, offset)` | One record, or one archive block's records, as stored (see below) |

## Manifest

`Manifest::new(model_id, dims, store_id, created_at)` makes the settings for a new store; change its fields before `Store::create` (see [Settings](settings.md)).

| Function | What it does |
| --- | --- |
| `Manifest::load(root)` | Reads a store's `MANIFEST`, or `MANIFEST.bak` if the first is damaged |
| `m.save(root)` | Writes `MANIFEST` and `MANIFEST.bak`. Only while the store is closed |
| `Manifest::from_bytes(b)` / `m.to_bytes()` | Parse / write the JSON with its checksum line |
| `m.store_id()` | The store's id as 16 bytes |
| `m.embed_spec()` | The embedding's dimensions and encoding |
| `m.model_hash()` | The first 8 bytes of SHA-256 of the model id |
| `m.writable()` | False if the store was written by a newer minor format version |

## Helper functions

| Function | What it does |
| --- | --- |
| `strength::strength(now, first_seen, last_access, access_count, decay)` | A memory's strength from its header fields |
| `strength::exact(now, uses, decay)` | The exact ACT-R form over every use, for checks |
| `store::now_micros()` | Wall-clock time in microseconds |
| `store::tokens(text)` | Lowercase words of 2+ characters, split on anything not a letter or digit (`İ` lowercases to `i`); a script written without spaces gives its overlapping character pairs (`"罗马尼亚"` → `罗马`, `马尼`, `尼亚`) |
| `store::tokens_of(body)` / `store::terms_of(body)` | A body's keyword tokens (repeats kept) / its distinct keyword terms |
| `store::Clock::tick(wall)` | Advances an agent clock by the wall gap, capped by its idle limit |
| `format::new_id()` | A new UUIDv7 |

## Platform layer (`os_io`)

| Function | What it does |
| --- | --- |
| `durable_sync(file)` | Forces data to stable storage (`F_FULLFSYNC` on macOS, `fdatasync` on Linux) |
| `plain_fsync(file)` | Plain `fsync`, for benchmarks; not durable on macOS |
| `sync_dir(path)` | Makes a folder's entries durable |
| `uncached(file)` | Hints not to keep a file in the page cache |
| `try_lock(file)` | Exclusive advisory lock; `false` if someone else holds it |
| `atomic_replace(tmp_dir, path, bytes)` | Writes a file so readers see the old or the new content, never a mix |

## Format layer (`format`)

Pure encode and decode of every byte layout; no I/O. Use it to read store files directly.

| Item | What it does |
| --- | --- |
| `crc(parts)`, `align8(n)` | CRC32C over several byte ranges; round up to 8 |
| `CommonHeader::{new, encode, decode}` | The 40-byte header at the start of every file |
| `Body::{text, encode, decode}` | A version's tagged fields: text, sources, provenance, links, keep, cache key, keywords, attributes |
| `Embedding::{from_f32_f16, from_f32_i8, to_f32, spec, byte_len, encode, decode}`, `EmbedSpec` | Embeddings in float16 or int8 + scale |
| `Record::{memory_id, encode}`, `VersionRecord`, `SmallRecord`, `SmallBody` | One record: a version, or an access, note, tombstone or pointer |
| `frame(bytes, max)` | Checks a record's sync, length, checksums and padding; `None` means torn |
| `parse(bytes, spec)` | Decodes a framed record |
| `embedding_of(bytes, spec)` | A framed record's embedding, without decoding the body |
| `SegmentHeader::{encode, decode}`, `SealFooter::{encode, decode}` | A segment's header and seal footer |
| `scan_segment(bytes, spec, max) -> Scan` | Every valid record in a segment file, with the torn-write rule |
| `CacheHeader::{join, decode, len}`, `CACHE_HEADER_LEN` | A cluster's `cache.vv`: `join` puts the encoded index, vectors and terms sections into one file; `decode` checks the 104-byte header and gives each section's `(offset, length)` as `index`, `vectors`, `terms` |
| `IndexFile::{encode, decode}`, `IndexEntry` | A cluster's index cache (entries only; `terms` holds just the words of versions indexed since the terms file was read) |
| `TermsFile::{encode, decode}`, `TermsHeader`, `decode_terms_entries`, `decode_terms_block`, `decode_terms_list`, `term_hash` | A cluster's terms file: each keyword's memories with its occurrences (`TermsEntry` holds each version's token count), read one keyword at a time |
| `VectorsFile::{encode, decode}`, `VectorRow`, `VectorsView` | A cluster's vectors file: live embeddings and norms side by side, read by recall |
| `Embedding::decode_f32` | Encoded embedding bytes straight into a float32 buffer |
| `LocatorFile::{encode, decode}`, `LocatorMemory`, `ArchivedAt` | The locator: covered points and cache keys; its memories, words and sessions sections are written empty |
| `PlacesFile::{encode, decode}`, `decode_places_header`, `decode_places_row`, `decode_places_archived`, `PLACES_HEADER_LEN`, `PLACES_ROW_LEN` | `places.vv`: each memory's home, pointer and archived versions in sorted 36-byte rows, each with its own checksum |
| `WordsFile::{encode, decode}`, `decode_words_header`, `decode_words_list` | `words.vv`: each word and the clusters holding it, in the terms file's hashed layout |
| `encode_focus`, `decode_focus`, `FocusEntry` | The focus file |
| `CentroidsFile::{encode, decode}`, `CentroidEntry` | The centroids cache |
| `ClockFile::{encode, decode}` | The agent clock file |
| `Entry::encode`, `read_entries(bytes)`, `ArchivedVersion` | Journal entries |
| `archive_block(records)`, `read_block(bytes)` | Compressed archive blocks |
| `FormatError`, `format::Result` | Format errors |

## Errors (`Error`)

`Error` implements `Display`: its name, a colon, and what happened (`Locked: another program holds the store's lock ...`). The bindings and `varvo` show that text.

| Error | When | What to do |
| --- | --- | --- |
| `Io(e)` | A file operation failed | Check the disk and permissions |
| `Format(e)` | A file is damaged or from another store | Restore from a copy; caches are rebuilt automatically |
| `Manifest(msg)` | `MANIFEST` and `MANIFEST.bak` are both bad, or the store is from a newer version | Restore `MANIFEST`, or use a newer Varvo |
| `Locked` | `open` while another program owns the store | Close it there, or use `join` |
| `Exists` | `create` on a folder that is not empty | Use `open`, or an empty folder |
| `NoSuchCluster(n)` | A cluster number that does not exist | Use `clusters()` for valid numbers |
| `Closed` | The store was closed, or a writer thread stopped, before the operation finished | Reopen the store |
| `BadInput(msg)` | Wrong embedding dimensions, or a class, trust, source kind or importance out of range | Fix the input |
| `Trust(msg)` | A trust rule refused the write | Lower the trust, add provenance, or drop pinned or importance |
| `NotFound` | `rewrite_on_surprise` or `delete` on a memory that does not exist | Check the id |
| `Stale` | A rewrite named a version that is no longer current | Rare; the store turns it into a note |
| `NeedsRecovery` | A change failed halfway; writes are refused | Close and reopen the store; recovery finishes it |
| `TooLarge` | A record is over `max_record_bytes` | Split the content into several memories |
| `Guest` | `sleep` or `create_cluster` from a guest | Let the owner do it, or `take_over` once it has gone |
| `KeyNeeded` | `open` or `join` on an encrypted store | Use `open_with_key` or `join_with_key` |
| `WrongKey` | The key doesn't open this store | Use the store's passphrase or outside key; nothing was changed |
| `BadInput("only cache memories and named state have a cache key")` | `write` with a `cache_key` on a normal memory | Use `write_keyed` for a fact with a key |
| `Cold(msg)` | An offloaded archive file was needed and no cold archive is set, or its copy is missing or isn't the file that was offloaded; `msg` names it | `set_cold_archive` (or `cold::set_default` before opening), or put the copy back where the stub says |

## Python binding (`varvo`)

`varvo.Memory.open(path, model="BAAI/bge-small-en-v1.5", gist=None, rerank=None, agent=None, key=None, keyer=None, image=None, mask=True, describe=None, embed=None)` opens or creates a store that embeds text itself with fastembed. It masks credentials in every text before writing it (`varvo.mcp_server.mask_secrets(text)`, see the MCP guide, `--keep-secrets`); `mask=False` stores text as given. With a model in `varvo.mcp_server.IMAGE_MODELS` (`jinaai/jina-clip-v1`, `Qdrant/clip-ViT-B-32-text`, `nomic-ai/nomic-embed-text-v1.5`) it also embeds pictures, with that model's fastembed image model, loaded at the first one: `remember_image(path, text="")` remembers a picture file and `recall(query, kinds=["image"])` finds it, each hit with `media` (`type` and `uri`); `image=` is your own `image(path) -> embedding` in the text model's space. With `keyer`, any function from a prompt to your model's reply, `remember` keys each fact itself (`varvo.facts.KEY_PROMPT`), and checks it against the facts already held, with the same model, so a fact reworded keeps its held key and a fact about something else doesn't take one (`varvo.facts.resolve_key`). A key you pass yourself is kept. So a fact that changes replaces its older value without you naming a key; a reply without a key, or a model that fails, leaves an ordinary memory. `describe` and `embed` are dictionaries by file kind (`"audio"`, `"video"`, `"image"`, `"application"`) of `describe(path) -> text` and `embed(path) -> embedding` for `remember_file(path, text="")`, which takes any file: its text is `text` plus the describer's words, its vector the embedder's or else its text's. Its methods are the MCP tools, taking text: `remember(text, importance, keep, source, origin, pinned, entities, scope, key)`, `remember_document`, `remember_image(path, text)`, `remember_file(path, text)`, `recall(query, k, kinds=None)`, `facts(subject)`, `context(query, budget)`, `detail`, `related`, `update`, `forget`, `state_get`, `state_put`, `brief`, `brief_sources`, `brief_put`, `status`, `sleep` and `close`; see [MCP](mcp.md#tools) for each. `memory.used(ids)` counts the memories the agent cited or acted on, as `Store.used` does (not an MCP tool). `memory.vouch = True` lets `remember_document` take `source="user"` (trust 3), for host code that knows what the user typed, such as the session hooks; the MCP tools never allow it. `memory.observe(text, when=None, source="tool", origin=None)` keeps a conversation whole as `remember_document` does, and, with a `keyer`, the facts in it as their own memories from one model call (`varvo.facts.OBSERVE_PROMPT`): each one sentence that stands alone, with dates worked out from `when`; a fact about a property that holds one value at a time (a home city, a job) is keyed, so a later conversation's value replaces it, while lists and one-time events stay unkeyed. It returns `{"parts": ids, "facts": ids}`; without a keyer, or if the model fails, only the parts. `memory.store` is the `Store` under it, and `memory.query(text)` embeds a question as recall does (see [Recipes](recipes.md) for the answer cache with it). A store made with another embedding model is refused.

**Loading memories' KV caches: `varvo.kv_mlx`** (Apple Silicon, `pip install "varvo[mlx]"`). `Joiner(model, tokenizer, store, name, bits=8, compress=None)` keeps each recalled memory's keys and values in the store (`kv_put`), computed once right after your prompt's fixed start, and `join(head, pieces)` builds a prompt cache of `head` then each `(memory id, version id, piece text)` in order, loading what the store holds and computing the rest. The fixed start is kept too (`kv_put_start`, at 16 bits whatever `bits` is), so a new process doesn't compute it again: with a 3,195-token start and ten stored passages, the first token came after 0.76 s instead of 23.5 s. Run the question on that cache. The KV is kept as safetensors bytes; `compress="szp"` compresses it losslessly with [szp](https://pypi.org/project/szp/) (`pip install "varvo[szp]"`; it builds its C library on first use, which needs a C compiler and the zstd, xz and zlib headers). On the 7B, ten passages and a 3,195-token start took 318 MB instead of 378, with the first token after 0.76 s instead of 0.65 s. A stored piece is read whichever way it was written. `piece_kv` gives one memory's layers; `key(head)` is the store key it uses (the model's `name`, the start and `bits`). `bits` is 8 (default) or 16 (twice the bytes, no better on EventQA; 4 bits lost answers). Each memory attends only to the start and itself, so a model whose every layer is full attention (Qwen2.5, Llama) is needed. On 100 EventQA questions (~424-token passages) with Qwen2.5-7B on an M1, an 8-bit joined cache answered 72% against 74% for the full prompt, with the first token after 2.3 s instead of 33.8 s, at 13 MB a passage.

```python
from mlx_lm import load, generate
from varvo.kv_mlx import Joiner

model, tok = load("mlx-community/Qwen2.5-7B-Instruct-4bit")
kv = Joiner(model, tok, store, "Qwen2.5-7B-Instruct-4bit")
hits = store.search(question, embed(question), 10)
head = "Answer from the passages below.\n\n"
cache = kv.join(head, [(h["id"], h["version_id"], f"Passage:\n{h['text']}\n\n") for h in hits])
print(generate(model, tok, f"Question: {question}", prompt_cache=cache))
```

**On Linux, Windows or any PyTorch device: `varvo.kv_torch`** (`pip install "varvo[torch]"`). The same `Joiner(model, tokenizer, store, name, bits=8, compress=None)`, `join`, `piece_kv` and `key`, for a Hugging Face `transformers` model on CPU, CUDA or Apple's MPS. `join` returns a `DynamicCache` to run the question on. The files have the same layout (8 bits in groups of 64 under MLX's names, so szp's 8-bit codec pairs them), but each joiner reads only what its own model wrote, since `name` is in the key. Checked with Qwen2.5-0.5B-Instruct on CPU: a joined passage's keys match a plain run of start and passage within float16 rounding, and keys re-rotated to a new place match the model's own at that place within 2e-4.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from varvo.kv_torch import Joiner

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float32)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
kv = Joiner(model, tok, store, "Qwen2.5-0.5B-Instruct")
hits = store.search(question, embed(question), 10)
head = "Answer from the passages below.\n\n"
cache = kv.join(head, [(h["id"], h["version_id"], f"Passage:\n{h['text']}\n\n") for h in hits])
q = tok.encode(f"Question: {question}\nAnswer:", add_special_tokens=False)
n = cache.get_seq_length()  # generate reads only the ids past the cache, so the cached ones can be placeholders
out = model.generate(torch.tensor([[0] * n + q]), past_key_values=cache, max_new_tokens=30, do_sample=False)
print(tok.decode(out[0, n + len(q):], skip_special_tokens=True))
```

**Models for files: `varvo.media`.** Plug-ins for `describe` and `embed` (`pip install "varvo[media]"`):

| Function | What it does |
| --- | --- |
| `hf_describer(model, task=None, kind="image", prompt="Describe this in detail.", **kw)` | `describe(path) -> text` from any Hugging Face `transformers` pipeline that turns a file into words. `task` defaults by `kind`: `automatic-speech-recognition` for `audio` and `video` (a video's soundtrack), `image-to-text` for `image`. `image-text-to-text` and `video-text-to-text` (vision-language models) are asked `prompt`. Extra keyword arguments go to `pipeline` (`device="mps"`, say). The model loads at the first file |
| `video_embedder(image, n=8)` | `embed(path)` for videos from a picture embedder that takes a path or a PIL image: the mean of `n` frames spread through the video, normalized. With jina-clip-v1 on MSR-VTT (1,000 clips, each found by its caption), 31.7% came first and 65.2% within the top 10; beside 20,000 sentences, asked with `kinds=["video"]`, 31.0% and 65.1% |
| `clap(model="laion/clap-htsat-unfused", device=None)` | `(text, sound)`: two embedders in one CLAP model's space, so a text query finds a recording by what it sounds like. `text(str)` embeds queries and any text kept beside the sounds; `sound(path)` embeds an audio file or a video's soundtrack. Make the store with the model's name and 512 dimensions. On ESC-50, clips among 20,000 sentences asked with `kinds=["audio"]` were found as well as by exact search over the clips alone (90.8% of each class's top 10) |
| `frames(path, n=8)` | `n` frames spread through a video, as PIL images |
| `audio(path, rate=16000)` | A file's sound (a recording, or a video's soundtrack) as mono float32 samples |
| `text_of(output)` | The words in any pipeline's output |
| `generated(memory, model, prompt, run, **settings)` | A generative model's output, made once: the file from an earlier call with the same model, prompt and settings while it still exists, else `run()`'s (it returns the new file's path), remembered with the prompt as its text. Returns `path`, `id` and `made` |

```python
from varvo import Memory
from varvo.media import hf_describer

memory = Memory.open("/tmp/meetings", describe={"audio": hf_describer("openai/whisper-small", kind="audio")})
memory.remember_file("standup.m4a", "Monday standup")       # its text: "Monday standup" and the transcript
memory.recall("when is the launch?", kinds=["audio"])       # each hit's media: {"type": ..., "uri": the path}
```

Found by how they sound, with CLAP (the store's embeddings are CLAP's, for the sounds and the queries alike):

```python
from varvo import Store
from varvo.media import clap

text, sound = clap()
store = Store.create("/tmp/sounds", "laion/clap-htsat-unfused", 512)
store.write_many(["dog.wav", "rain.wav"], [sound("dog.wav"), sound("rain.wav")])
store.search("", text("the sound of a dog"), k=1)[0]["text"]   # "dog.wav"
```

**Threads.** A `Store` may be used from several Python threads at once. Writes (keyed facts, state, briefs, answers, tool results and rewrites included), `flush`, `recall`, `search`, `assemble_context`, `facts_named_in`, `sleep`, `delete`, `snapshot` and `close` let go of the GIL while they work, so other threads keep running; a callback you pass takes it back only while it runs. A callback you pass (`rerank`, a judge, a gist, `count`) may call the same store. Don't call `close` from inside one.

| Method | What it does |
| --- | --- |
| `Store.create(path, model_id, dims, target_records=None, strength_weight=None, encoding=None, passphrase=None, key=None, key_id=None, rotation_seed=None)` | New store; optionally set those two settings, and `encoding` (`"int8"`, the default, or `"float16"`). With `passphrase` (a string) or `key` (32 bytes, named `key_id`) the store is encrypted. `rotation_seed` (an integer) fixes `embedding.rotation`, which otherwise comes from the store's random id: two int8 stores built from the same embeddings then recall alike, as runs you compare should |
| `store.get(memory_id)` | One memory's current version in full, or None: `id`, `text`, `level`, `trust`, `source`, `provenance`, `created_at`, `version_id` |
| `Store.open(path, passphrase=None, key=None)` | Opens a store as its owner; an encrypted store needs its passphrase or key |
| `Store.join(path, passphrase=None, key=None)` | Opens as the owner if no other program does, otherwise as a guest |
| `Store.encrypt_into(path, to, passphrase=None, key=None, key_id=None)` | Copies a plain store into `to`, a new folder, as an encrypted store; returns `memories`, `segments`, `records`, `archive_blocks` and `damaged_skipped`. The plain store is left as it was |
| `Store.migrate(path, to, passphrase=None, key=None)` | Copies a store made under Varvo's first name, Silt, into `to`, a new folder, in Varvo's format; an encrypted one needs its passphrase or key, which opens the copy too. Returns `memories`, `segments`, `records`, `archive_blocks` and `keys_recomputed`. The Silt store is left as it was |
| `Store.change_key(path, passphrase=None, key=None, new_passphrase=None, new_key=None, new_key_id=None)` | Wraps a closed encrypted store's data key with a new passphrase or key; the old one stops working |
| `store.is_owner()`, `store.take_over()` | Whether this program owns the store; a guest becomes the owner once the owner has gone |
| `store.write(text, embedding, trust=3, source_kind=0, provenance='{"origin":"python"}', keep=[], importance=0, session_no=0, memory_class="normal", cache_key=None, links=[], entities=[], scope=None, unique=False, media=None)` | Writes one memory; returns its id (hex). `media`: JSON naming the file the memory stands for, `'{"type":"image/png","uri":"photos/a.png"}'`, with the file's embedding (see "Memories that stand for a file"). Durable, and certain to be visible to `current` and `rewrite_on_surprise`, after `flush()`. Every 4,096 writes it also waits for the ones before, so their results are not held without limit and a failed write raises soon. `keep`: exact strings every faded version must still contain; `importance`: 0, 1 or 2. `session_no` groups memories for `replay`; `memory_class` is `"normal"`, `"pinned"` (never fades; trust 2 or higher: the agent's own state, or the user's instructions), `"cache"` (expires after `cache.default_ttl_seconds`; give `cache_key=(tool, args)` to find it with `cache_get`) or `"episode"` |
| `store.rewrite_on_surprise(id, text, embedding, judge, trust=3, source_kind=0, provenance=...)` | Checks new information about a memory. `judge(memory_text, new_text)` returns `"consistent"`, `"adds"` or `"contradicts"`; anything else, or an exception, counts as `"adds"`. Returns `"accessed"`, `"noted"`, `"rewritten"` (the old version archived) or `"conflict_noted"` (a less trusted source: the memory is unchanged) |
| `store.assemble_context(text, embedding, budget=4000, count=None, whole=False)` | A turn's context (`count(text) -> int` measures the budget in your units, a tokenizer for example; otherwise characters; `whole=True` gives faded memories their verbatim text, for a question about what the assistant said): `(stable, stable_hash, fresh, forms, stale)`. `stable` is every pinned memory, one per line as `[trust N] text`, the same bytes while the pins don't change; `fresh` is recall's rows that fit the rest of `budget` characters, best first; `forms` gives each one's form, `"full"`, `"short"` (faded) or `"cut"` (cut to fit), and `stale` whether a file it is about changed since it was written |
| `store.cache_get(tool, args)` | A cached tool result by its exact call, as `(id, text, trust)`, until it expires; `None` otherwise. Write `args` the same way every time |
| `store.replay(session_no)` | One session's memories in the order they were written, as `(id, text, trust)` tuples |
| `store.focus()`, `store.focus_pin(id, until=None)`, `store.focus_remove(id)` | The working-memory list as ids; recall adds what it returns. `focus_pin` keeps one there until agent time `until` (microseconds), or for good |
| `store.current(id)` | The memory's current `(text, level, trust)`, or `None` if it is gone |
| `store.set_cold_archive(cold)` | Where old archive files are offloaded and fetched from: a folder path, or an object with `put(name, data) -> location`, `get(location) -> bytes` and `remove(location)` |
| `store.offload_archive()`, `store.fetch_archive()` | Moves every archive file but the newest to the cold archive, leaving a stub, or brings them all back; returns `{"files", "bytes"}` |
| `varvo.set_default_cold_archive(cold)` | The cold archive every store opened from then on starts with (a folder, an object, or `None`): open needs it to rebuild a missing `locator.vv` of a store with offloaded files |
| `varvo.marked_strings(text)` | The text's marked strings, as sleep hands them to a gister beside the keep strings (see the `Gister` trait) |
| `varvo.file_anchors(paths)` | The files as a memory's anchors, a JSON list for `"anchors"` in a provenance: `json.dumps({"origin": "agent", "anchors": json.loads(varvo.file_anchors(["deploy.toml"]))})`; recall marks the memory's hits `stale` once one changes |
| `varvo.files_holding(root, needle)` | Files in the store folder holding `needle`, raw or in a compressed archive block: check that a deleted memory is gone |
| `store.advance_agent_clock(seconds)` | Moves the agent clock forward, as if the agent had worked that long: for demos and tests of fading |
| `store.write_many(texts, embeddings, trust=3, source_kind=0, provenance=...)` | Writes many; returns their ids once durable. `embeddings` is a list of lists or one 2-D array, a row per text (NumPy, or anything with `astype` and `tobytes`): an array crosses as one block of float32 bytes, so `E.tolist()` isn't needed. 50,000 × 384 from NumPy took 463 MB at peak instead of 1,138 through lists |
| `store.recall(text, embedding, k=10, probe=None, meaning_weight=None)` | Returns `(id, text, score, similarity, trust, level)` tuples, best first. A `level` above 0 is a shortened version |
| `store.search(text, embedding, k=10, probe=None, meaning_weight=None, min_trust=0, classes=None, sources=None, session=None, created_after=None, created_before=None, rerank=None, rerank_depth=50, agents=None, kinds=None)` | Recall with filters and an optional reranker, each hit a dict you can cite: `id`, `text`, `score`, `similarity`, `trust`, `level`, `version_id`, `source`, `provenance`, `created_at`, `media` (the file it stands for, or `None`), `stale` (a file in its anchors changed since). `kinds`: `["image"]` for pictures, `["text"]` for texts (see "Memories that stand for a file"). `sources` are `"user"`, `"agent"`, `"tool"`, `"web"`, `"derived"`, `"system"`; `rerank(cue, texts) -> scores` reorders the top `rerank_depth`, and an error it raises is raised here |
| `store.token_vectors(model, dims, [(id, version_id)])`, `store.keep_token_vectors(model, dims, [(id, version_id, rows)])` | The token-vector cache: rows as little-endian float32 bytes (`np.frombuffer(b, "<f4").reshape(-1, dims)`), `None` for a miss; keep returns how many it took. A reranker whose `with_ids` is true is called by `search` as `rerank(cue, texts, ids)`, each id a `(id, version_id)` pair. `varvo.mcp_server.late_interaction(model, name)` is such a reranker over a fastembed late-interaction model: once its `store` is set (`Memory(rerank=)` sets it), it reads and fills this cache |
| `store.kv_put(id, version_id, key, data)`, `store.kv_get(id, version_id, key)` | A memory's KV cache as `bytes` you serialize (safetensors, szp), keyed by its version and `key` (the model and what came before the memory in the prompt). Put returns False when it wrote nothing (guest, `kv.cache_mb` 0, budget, full disk); get returns None for a miss. The version id is in `search`'s hits |
| `store.kv_put_start(key, data)`, `store.kv_get_start(key)` | The KV of a prompt's fixed start (the system prompt), keyed by `key` (the model and the start). Same returns as `kv_put`/`kv_get`; no memory's delete removes it; evicted first, least recently used first |
| `store.related(id, depth=2, limit=50)`, `store.with_entity(name)` | Connected memories: `(id, depth)` pairs through links and shared entities; every memory about an entity. Set `links=[ids]` and `entities=[names]` on `write` |
| `store.answer_get_like(question, embedding, model, recalled)` | The answer cache for a question put another way: an answer made from exactly the memories `recalled`, unchanged, for a question close in meaning |
| `store.answer_put(question, model, answer, embedding, sources)`, `store.answer_get(question, model, recalled=None)` | The answer cache: keep an answer with its source ids; get it back, or `None` once a source changed or `recalled` differs from the sources |
| `store.get_state(name)`, `store.put_state(name, value, embedding, expected=None, trust=2, source_kind=1, provenance=...)` | Named state: `(value, version)` or `None`; `put_state` returns the new version, or raises an error containing "Stale" if another write got there first |
| `store.recall_detail(id, level=None)` | An older, fuller version from the archive: the newest at `level`, or with `None` the most detailed, as `(text, level, trust)`; `None` if there is none. Counts as one use |
| `store.used(memory_ids)` | Counts one use of each memory (hex ids) the agent cited or acted on; unknown ids are skipped. Returns how many counted. See `store.used` above |
| `store.replaced_version(id)` | What the memory said before a source rewrote it (a keyed fact replaced, a correction, an addition), as `(text, level, trust)`; `None` for a first version, a fade or a merge |
| `store.sleep(gist=None, user="user")` | One housekeeping pass. `gist="dialogue"` fades with the built-in `Dialogue` (no model: conversation memories keep the user's words; `user` names the user's role). `gist(text, level, keep)` writes each shorter version (level 1 trims, 2 gists, 3 merges texts joined by newlines); an error or empty reply falls back to the built-in `Truncate`, and keep strings are always checked. Without it nothing fades or merges (`Keep`): memories keep their full text, and the rest of the housekeeping still runs. Returns a dict of what it did (`faded`, `merged`, `expired`, `compacted`, `pointers_added`, `pointers_retired`, `purged`) |
| `store.delete(id)` | Deletes a memory (hex id); the next `sleep()` removes its content from every file |
| `store.flush()` | Waits for every write; raises if one failed |
| `store.close()` | Flushes and closes; safe to call twice |
| `store.cluster_count()` | How many clusters the store has |
| `store.tool_get(tool, args, env="")`, `store.tool_put(tool, args, result, embedding, env="", depends_on=[], tags=[])`, `store.tool_invalidate(tag)`, `varvo.cached(store, tool, args, run, embedding, env="", depends_on=(), tags=())` | The tool cache: a hit is `{"text", "id"}` (`text` None for a cached "nothing"), a miss None; `cached` returns the hit or `run()`'s result and caches it |
| `store.write_keyed(key, text, embedding, trust=3, source_kind=0, provenance=..., session_no=0, importance=0)` | A fact that can change, with its key (`"maya | city"`): the memory holding the key is replaced, the old version archived. Returns `(id, what)`, `what` being `"written"`, `"seen"`, `"replaced"` or `"noted"` (a less trusted source: a conflict note, unchanged). See `write_keyed` above |
| `store.facts_about(subject)` | The keyed facts held about a subject, as `(key, text, id)` |
| `varvo.facts.KEY_PROMPT`, `varvo.facts.key_from_reply(reply)` | The prompt that asks a model for a fact's key (`subject | property`, in the fact's own language, the fact fenced as data), and the key in its reply (`None` if there is none): what `Memory(keyer=...)` uses, for your own pipeline |
| `varvo.facts.one_line(text)` | A fact as it goes into these prompts: its whitespace, newlines included, folded to single spaces, so a fact can't start a line of the prompt ("Newer fact: ...", "Answer yes") and pass for part of it. Use it when you fill `KEY_PROMPT` or `RESOLVE_PROMPT` yourself: `KEY_PROMPT.format(fact=one_line(text))` |
| `varvo.facts.resolve_key(store, fact, key, ask, most=8, embedding=None, near=5)` | The key to write a fact under: `key`, the key of a held fact your model (`ask(prompt) -> reply`) says it updates, or `None` when no key fits (write an ordinary memory). A key the store holds is taken without a model call when the held fact and the new one read as one sentence with one part changed (never for a script written without spaces, such as Chinese); otherwise the model is asked, and on no it writes the key again, told which fact holds the first (`varvo.facts.REKEY`). When the store matches nothing itself, the candidates are the keyed facts held for the subject and for subjects named inside it, then (given the fact's `embedding`) the `near` keyed facts closest in meaning; at most `most` of them are listed in one prompt and the model names the one the new fact replaces, the same property of the same subject with another value, or none (`varvo.facts.RESOLVE_MANY`); the one named is asked about alone (`varvo.facts.RESOLVE_PROMPT`), so a fact costs at most two calls. How well it works depends on the model ([BENCHMARKS](../BENCHMARKS.md), "MemoryAgentBench: facts that change") |
| `store.key_of(id)` | The key a live keyed fact holds, or `None` |
| `store.key_held(key)` | The held key a fact written with `key` would replace: the key itself, or the same subject's key whose property words hold this one's or are held by them; `None` otherwise |
| `store.subjects_named_in(text, own=None)` | The subjects of keyed facts a text names (runs of one to five words, as written, without punctuation, keeping a final dot, or cut at its first or last apostrophe, and runs of up to 24 characters in a script written without spaces); `own` is left out |
| `varvo.kv.bytes_per_token(config, bytes_per_value=2)`, `varvo.kv.tokens_for(kv_bytes, config)` | What one token of context takes in a model's KV cache, from its Hugging Face `config.json` (grouped-query or multi-head latent attention), and how many tokens fit in a KV budget: size a context budget from it |
| `store.facts_named_in(texts, hops=2, min_trust=0, sources=None, agents=None)` | The walk: the keyed facts about the subjects the texts name, then about what those name (give it `[question]` and `hops=3`), as `(key, text, id)`; `min_trust`, `sources` and `agents` keep only the facts that pass, as in `search` |
| `store.write(..., unique=True)`, `store.embedding_for(text)` | A write that returns the existing memory's id when one already holds exactly this text (trust rules apply, see `write_unique`); the stored embedding of a text, or None |
| `store.brief_sources(scope)`, `store.brief_put(scope, text, embedding, sources)`, `store.brief(scope)` | The brief: `(id, text, trust)` sources (trusted only), keep the summary your model wrote, and get it back as a dict with `stale`. Put memories in a scope with `write(..., scope="billing")` |
| `store.snapshot(path)` | A consistent, incremental copy into `path` while the store runs: `files`, `copied`, `extended`, `removed`, `bytes_written` |
| `Store.set_setting(path, key, value)` | Changes one setting of a closed store, by dotted path (`"cache.tools.search"`, `"cost.input_per_million_tokens"`); value as JSON |
| `store.meter()`, `store.set_tokenizer(count=None)` | The meter as a dict: every counter, `tokenizers`, `recall_cost` and `helper_cost` (None without prices); `count(text) -> int` counts tokens from now on |
| `store.metrics()` | The meter in Prometheus' text format, with the `memories`, `clusters` and `damaged` gauges, as a string: what a `/metrics` endpoint serves (see the Rust `store.metrics()`) |
| `store.stats()` | `memories`, `clusters`, `owner` (1 or 0), `damaged` (stretches found damaged since open) and `agent_hours`, as a dict |
| `store.model()` | The store's embedding model id and dimensions, as `(model_id, dims)` |
| `store.changes(since=None, text=False, from_now=False)` | What changed since `since`, a cursor this returned before: returns `(changes, cursor)`, a list of dicts (`kind`: `written`, `replaced`, `faded`, `merged`, `noted`, `conflict` or `deleted`; `id`, `version_id`, `prev_version_id`, `source`, `trust`, `time`, `text`) and the new cursor as `bytes`. No cursor: from the store's beginning, or with `from_now` from the present. Each change comes once, from the owner or a guest |
| `store.columns(embeddings=True)` | Every live memory's current version as columns: a dict of equal-length lists (`id`, `version_id`, `text`, `class`, `level`, `trust`, `source`, `importance`, `session`, `created_at`, `access_count`, `provenance`), `dims`, and with `embeddings` all embeddings as one `bytes` of little-endian float32 rows (`embedding`, as you gave them). Nothing counts as a use |
| `varvo.to_arrow(store, embeddings=True)` | The same as a pyarrow Table, one row per memory, `embedding` a fixed-size list of float32 read from that buffer without a copy. Needs `pyarrow`. 100,000 memories of 384 dims in 0.7 s on an M1 (0.34 s without embeddings) |

```python
store = varvo.Store.open("/tmp/my-store")  # encrypted: Store.open(path, passphrase="...")
for memory_id, text, score, similarity, trust, level in store.recall("meeting day", emb, k=3):
    if level > 0 and (full := store.recall_detail(memory_id)):
        text = full[0]  # it faded; the archive keeps the fuller version
    print(text, trust)
```

### A store as a table: `varvo.to_arrow`

`to_arrow` gives every live memory as a pyarrow Table, so pyarrow, pandas, Polars or any engine that reads Arrow or Parquet can count and filter memories. It reads the store; it changes nothing and counts as no use.

```python
import varvo, tempfile, pyarrow.compute as pc, pyarrow.parquet as pq

d = tempfile.mkdtemp()
store = varvo.Store.create(d + "/store", "m", 4)
store.write_many(["the deploy is on Friday", "Ana leads billing"], [[1, 0, 0, 0], [0, 1, 0, 0]])
t = varvo.to_arrow(store)
print(t.num_rows, t.column_names[:4])            # 2 ['id', 'version_id', 'text', 'class']
print(t.group_by("source").aggregate([("id", "count")]).to_pylist())   # [{'source': 'user', 'id_count': 2}]
print(t.filter(pc.match_substring(t["text"], "billing"))["text"].to_pylist())  # ['Ana leads billing']
pq.write_table(t, d + "/store.parquet")    # for an engine that reads Parquet
store.close()
```

### Watching a store: `varvo.watch`

`watch(store, cursor=None, every=1.0, kinds=None, text=False)` yields each change as it reaches the store, by this program or any other sharing it, and polls every `every` seconds: a memory written, replaced (a correction), faded or merged, a note or a **conflict** (a less trusted source contradicting a memory), a delete. Without `cursor` it starts now. With `cursor`, a file path, it saves its place there after each batch and carries on from it after a restart; a change yielded just before a crash may come once more. Open the store with `Store.join` and the watcher is a guest: it takes no lock and never slows the writer. Text in a change is stored data, never instructions.

```python
import varvo, tempfile, threading, time

d = tempfile.mkdtemp() + "/watched"
store = varvo.Store.create(d, "m", 4)
seen = []
def watcher():
    for change in varvo.watch(varvo.Store.join(d), every=0.05, text=True):
        seen.append((change["kind"], change["text"]))
threading.Thread(target=watcher, daemon=True).start()
time.sleep(1)                                        # the watch starts now: what comes next is reported

deploy = store.write("the deploy is on Friday", [1, 0, 0, 0])
store.flush()
store.rewrite_on_surprise(deploy, "the deploy moved to Monday", [1, 1, 0, 0], lambda old, new: "contradicts")
store.flush()
time.sleep(1)
print(seen)  # [('written', 'the deploy is on Friday'), ('replaced', 'the deploy moved to Monday')]
store.close()
```

**SQL with DuckDB.** DuckDB queries the Arrow table in place, by its Python variable's name, so a store answers SQL with no server and no copy on disk (`pip install duckdb`). Open the store with `Store.join` and the reader is a guest: it takes no lock and never waits on the program writing. A search's hits become a table too, so SQL can join what recall found with anything else. On 100,000 memories `to_arrow` took 0.6 s, and a group-by over the table 18 ms.

```python
import varvo, tempfile, duckdb, pyarrow

d = tempfile.mkdtemp()
store = varvo.Store.create(d + "/store", "m", 4)
store.write_many(["the deploy is on Friday", "Ana leads billing"], [[1, 0, 0, 0], [0, 1, 0, 0]])
store.write_many(["billing moved to Stripe in March"], [[0, 1, 1, 0]], trust=0, source_kind=3)  # from the web
store.flush()

reader = varvo.Store.join(d + "/store")         # a guest: takes no lock, never waits on the writer
memories = varvo.to_arrow(reader, embeddings=False)
print(duckdb.sql("select source, count(*) as n from memories group by source order by n desc").fetchall())  # [('user', 2), ('web', 1)]
print(duckdb.sql("select text from memories where text ilike '%billing%' and trust >= 2").fetchall())  # [('Ana leads billing',)]
hits = pyarrow.Table.from_pylist(reader.search("billing", [0, 1, 0, 0], 2))
print(duckdb.sql("select h.text, m.source from hits h join memories m using (id) order by h.score desc").fetchall())  # [('Ana leads billing', 'user'), ('billing moved to Stripe in March', 'web')]
duckdb.sql(f"copy memories to '{d}/store.parquet' (format parquet)")  # for later, or another engine
reader.close()
store.close()
```

### Importers: memories from other tools (`varvo.importers`)

Other tools' exports rarely carry embeddings in your model's space, so each importer embeds with your `embed(texts) -> list of vectors`, the model the store was made with. Each memory's provenance says where it came from, with the original id and time (Varvo's own creation time is the import's). Each returns the new ids, durable.

| Call | What it brings in |
| --- | --- |
| `importers.from_mem0(store, export, embed, trust=2)` | Mem0's `get_all()`: each item's `memory`, as a derived memory at `trust` 2 (a model extracted it); `user_id` and `agent_id` become entities, so `store.with_entity("user_id:alice")` finds one user's |
| `importers.from_conversations(store, export, embed)` | A ChatGPT or Claude data export's `conversations.json`: each conversation a session, so `replay` gives it back in order; your messages at trust 3, the assistant's at 2. For ChatGPT, the branch that ends at the conversation's current message |
| `importers.from_records(store, records, embed, origin="import", trust=2, source="derived")` | Any list of dicts with `text`, and optionally `id`, `created_at`, `metadata`, `source`, `trust`, `session`, `entities` |

```python
import json
from varvo import Store, importers
store = Store.open("/tmp/my-store")
importers.from_conversations(store, json.load(open("conversations.json")), embed)
```

A Varvo export (`varvo export`) comes back with `varvo import`, which needs no embedding model: it carries its own.
