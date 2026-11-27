# Changelog

Silt has no releases yet. The format is a draft (v0.1) and changes between versions; changes to the bytes on disk or to required behavior are listed under **Format**, with their number in the spec's "Review findings" (`docs/SPEC.md`). Numbers like (#106) are pull requests.

## Unreleased

### Format
- **A LlamaIndex adapter** (`adapters/llama-index-vector-stores-silt`, imported as `llama_index.vector_stores.silt`): a vector store for `VectorStoreIndex`, with metadata filters (`==`, `!=`), delete by document and nodes by id.
- **A LangChain adapter** (`adapters/langchain-silt`): `SiltVectorStore`, a LangChain vector store over a Silt store, ids chosen by the caller and metadata kept; it passes LangChain's standard vector store tests. Python gains `store.get(id)`.
- **Faster recall, same results:** the fused order is sorted only as far as the hits need; a cluster's entries are matched to its vectors by a walk over both sorted lists; int8 rows are scored without decoding, bit for bit as before. Warm recall at 221k memories: 2.73 to 2.23 ms at 12 clusters, 4.88 to 3.90 at 24, with the same ids, scores and similarities.
- **A cap on records not yet in their caches** (SPEC #156): `segments.cache_unsaved_mb` (16). A store that grew a little in every cluster rewrote none, so every new record's index entry and terms stayed in RAM and were replayed at each open. At 1.25M memories: 26.5 MB held after open instead of 237, a 47 MB peak instead of 258, and an open of 5.6 s instead of 13.9.
- **A lighter open:** the check of `words.silt` keeps a 4-byte digest per slot instead of every 16-byte slot (SPEC #155): 108 MB less at the open's peak at 1M memories. `examples/open_peak` measures an open of an existing store.
- **Cold archive, more:** `silt verify` checks each stub (its checksum, and that it names its own file) and says where the copy is. C takes a cold archive of its own (`SiltCold`: put, get and remove callbacks). The kill -9 write test waited for any line before its first kill; it now waits for an acknowledged write, so a slow start no longer fails it.
- **Offloading the archive (a cold tier):** archive files roll at `archive.file_mb` (64 MB). Every one but the newest can be offloaded to a folder or S3 (`silt archive-offload`, `offload_archive`), leaving a checked stub. Reads fetch through a hook (`set_cold_archive`: a folder, or in Rust and Python your own put, get and remove), keep the file in `tmp/`, and fail with `Error::Cold` naming the file when they can't. Delete rewrites the files it must and removes their copies; `fetch_archive` brings everything back. Python, Node and C have it too. Covered by a kill -9 test and by tests against SeaweedFS.
- **Snapshots to object storage:** `silt snapshot <store> s3://bucket/prefix` and `silt restore s3://... <folder>`: incremental (only files whose size changed), `SNAPSHOT` last, one writer per prefix through conditional writes on a `WRITER` object, ciphertext only for an encrypted store. Signed with SigV4, path-style, so AWS S3 and compatible services work; tested against SeaweedFS.
- **The C ABI's last parts:** recall with filters (`silt_recall_filtered`), context as JSON, the tool cache and the brief. The C tests now build the library once, so they no longer race each other.
- **More of the C ABI:** named state, rewrite on surprise with a judge callback, a sleep that fades with a summarizer callback, replay, snapshots, settings, the agent clock, and stats and the meter as JSON. `examples/more.c` runs them in the tests.
- **Python wheels:** `crates/silt-py/build-wheels.sh` builds abi3 wheels for macOS universal2 and Linux x86_64 and aarch64 (manylinux2014), so `pip install` needs no Rust. Each was installed and run in a clean environment (the macOS Intel slice built, not run: no Rosetta here).
- **Importers** (`silt_memory.importers`): Mem0's `get_all()`, ChatGPT and Claude `conversations.json` exports (each conversation a session, your words at trust 3), and plain records, embedded with your model, the source and original time in each memory's provenance.
- **Chat history for LangChain and LlamaIndex:** `SiltChatMessageHistory` (for `RunnableWithMessageHistory`) and `SiltChatStore` (for `ChatMemoryBuffer`): a conversation is a Silt session, each message a memory in order, the user's trusted above the model's.
- **Async summarizers in Node:** `store.sleep(gist)` takes a summarizer that may return a promise; sleep waits for each answer on the libuv pool while the event loop runs. A thrown error or rejected promise falls back to truncation.
- **The rest of the API in Node:** `rewriteOnSurprise` with a JavaScript judge, `sleepWith` with a JavaScript summarizer (synchronous), the focus list, the tool cache (`toolGet`, `toolPut`, `toolInvalidate`) and `meter`.
- **More of the API in Node:** `search` (filters, citable hits), `related`, `getState` and `putState`, `assembleContext`, `replay`, `cacheGet`, the brief (`briefSources`, `briefPut`, `brief`), `snapshot` and `embeddingFor`.
- **Encryption in the C ABI:** `silt_create_encrypted`, `silt_open_with_key`, `silt_join_with_key`, `silt_change_key`, `silt_encrypt_into`; and `silt_current_text` with `silt_string_free`. `examples/encrypted.c` runs them in the tests.
- **Encrypting an existing store** (SPEC #154): `Store::encrypt_into`, `silt encrypt <store> <new-folder>`, Python `Store.encrypt_into` and Node `Store.encryptInto` copy a plain store into a new folder as an encrypted one, every memory under its own id, the plain store left as it was. A kill -9 test covers it.
- **A Node.js and TypeScript package** (`crates/silt-node`, a native module built with napi-rs): create, open, join and rekey a store (encrypted or not), write, recall, read, delete, `sleep` (a promise, off the main thread), flush, close and stats, with generated TypeScript types. See `docs/guide/node.md`.
- **Encrypted stores keep decrypted pages** (SPEC #152, #153): up to `recall.decrypted_pages_mb` (256 by default) of decrypted cache pages, so recall no longer decrypts the same pages every time. Encrypted recall went from 2.4 times as slow as plain to 1.36 times, and an open from 7.6 s to 3.6 s at 221k memories (BENCHMARKS, "What encryption costs"). A new benchmark, `bench/run.py encryption`.
- **Encryption at rest from Python, MCP and the `silt` command:** `Store.create`, `open` and `join` take `passphrase=` or `key=`, and `Store.change_key` rekeys. `silt-mcp` and `silt` read `SILT_PASSPHRASE` or `SILT_KEY_FILE`; `silt change-key` rekeys from `SILT_NEW_PASSPHRASE` or `SILT_NEW_KEY_FILE`; `silt verify` and `log` decode an encrypted store's files; `silt info` says whether a store is encrypted.
- **Encryption at rest, usable from Rust** (SPEC #151): `Store::create_encrypted`, `open_with_key`, `join_with_key` and `change_key`, with a passphrase (Argon2id, 64 MiB, 3 passes, 4 lanes) or an outside 32-byte key (`Key`). New errors `KeyNeeded` and `WrongKey`. `set_setting` refuses `encryption.*`.
- **Encryption at rest, stage 3:** an encrypted store also seals its cache files (`cache.silt`, `centroids.silt`, `words.silt`, `places.silt`, `locator.silt`, `focus.silt`, `clock.silt`) in 4 KiB pages, read a page at a time, so no file of an encrypted store holds plain text (SPEC #150). Still no public way to create one.
- **Encryption at rest, stage 2:** an encrypted store seals every record (`RCE1`) in segments, inboxes and journal entries, and every archive block, and sets the encrypted flag in those files' headers; reads open them. Records inside a sealed archive block are plain (SPEC #149). Not usable yet: there is no public way to create an encrypted store, and cache files are still plain. The whole test suite also runs against encrypted stores (`cargo test --features test-encrypt`).
- **Encryption at rest, exact layouts** (SPEC #148), and its first stage in code: key wrapping (Argon2id or an outside key), key derivation, and the record, block and page ciphers, tested on their own; the store doesn't use them yet. `MANIFEST` gains an optional `encryption` object.
- **Exact text** (SPEC #146): every version has a derived `text:` term, so a text is found exactly without counting a use. `write_unique` (Python `write(unique=True)`, and the MCP `remember`) doesn't make a second memory for the same text: same trust records an access (only for trust 2 or more), higher trust writes a new version, lower trust or a repeating tool or page writes nothing. `embedding_for` returns a stored embedding so a caller can skip its model. Stores from before get the term as their caches are rewritten; `silt repair` does it at once.
- **Snapshots** (SPEC #145): a consistent copy taken while the store runs, in one short pause, into a folder that is itself a store; taken again, only what changed is copied, and files the store no longer has are removed. `store.snapshot`, Python `snapshot`, `silt snapshot`.
- **Brief** (SPEC #143): a summary per scope, written by the caller's model from trusted sources only (trust 2 or more), cut to `brief.max_tokens`, kept as versions of one memory, stale when its sources change. MCP: `brief`, `brief_sources`, `brief_put`, and `remember(scope=)`.
- **Strength no longer ranks recall by default** (SPEC #142): `recall.strength_weight` is 0 for new stores. On LoCoMo, with the agent clock moving and the questions asked in order, it lowered evidence in the top 10 from 0.621 to 0.543 at the old 0.3, in every question type. Strength still decides fading. Existing stores keep their 0.3: `silt set <store> recall.strength_weight 0`.
- **Helper-model budget** (SPEC #141): `helper_model.max_tokens_per_sleep` caps what one sleep spends on a model, most-used memories first, and what doesn't fit waits; memories under `helper_model.min_tokens` (50) aren't sent to a model. `Gister::is_model()` tells a model from plain code, and the meter now counts only model calls as helper calls. A Python `gist` function counts as a model.
- **Tool cache** (SPEC #140): tools opt in through `cache.tools` with a version and lifetimes; keys normalize JSON arguments; empty results expire sooner; file validators and tags drop a result when what it depends on changes.
- **Context forms** (SPEC #139): a memory that doesn't fit the context budget is cut at a word boundary, when 8 or more words fit, instead of dropped; each fresh memory says whether it is full, short (faded) or cut. Python's `assemble_context` now returns a fourth item, `forms`.
- **Meter** (SPEC #138): per-program counter files in `meter/`, summed by readers and folded by the owner once their program has gone; prices only from `MANIFEST`.
- **Sessions are index terms** (SPEC #137, #107). A version with a session holds the term `session:<n>`, derived from its header, and the locator's sessions section is written empty. A store from before this rebuilds its caches once, on its first open.
- **Opening checks `words.silt` and `places.silt` streamed** (SPEC #136, #106), with the same checks as before. A save that finds damage arising later rebuilds instead of failing.
- **Shared stores** (SPEC #135, #104): an `agent` key in provenance. One named agent's contradiction of another's memory becomes a conflict note; recall can filter by agent.
- **Answer cache** (SPEC #134, #102): a model's answer is kept with its sources' versions and reused only while all of them are unchanged.
- **Entities and Related** (SPEC #133, #101): entities as `entity:` keyword terms, links on write, and a breadth-first walk over both.
- **Named state** (SPEC #132, #96): a pinned memory found by name, updated by compare-and-swap.
- **Recall filters and citations** (SPEC #131, #95): filter by trust, class, source, session and time; a reranker hook; citation fields on every hit.
- **Owner-only folders** (SPEC #130, #94): the owner narrows the store folder to 0700 on every open.
- **Archive blocks hold at most 64 MiB** (SPEC #129, #93); a reader refuses a block that claims more.

### Library
- **The first sleep after an open holds a bounded plan:** pointer repair works one cluster at a time, so at 500k memories its peak is 27 MB instead of 77, in the same time (#139).
- **A C ABI** (`crates/silt-ffi`, `silt.h`): create, open, join, write, flush, recall, delete, sleep, close and a per-thread last error, for C and anything with a C interface. Its test compiles and runs a C program on macOS and Linux.
- **Fixed:** `silt export` wrote embeddings in the store's rotated space, so `silt import` rotated them a second time and recall by meaning in the imported store was wrong. Export now writes them in the caller's space (`caller_embedding`), and the import test checks recall by meaning.
- **A stable API, marked:** the crate root's exports and the documented `Store` methods. The modules behind them and the low-level functions (`append_unchecked`, `read_record`, `cluster`, `advance_agent_clock`, …) are hidden from the crate docs and may change; `cache_key` and `ToolCache` are now at the root too. See "Stability" in the API guide.
- `Store::append` is now `append_unchecked`, so its lack of trust checks shows at every call; programs storing memories use `write`.
- **Lower RAM:**
  - opening a store no longer holds any store-wide structure (#106, #107): at 500k memories, 1 MB held after open and an 18 MB peak while opening, down from 13.7 MB and 125 MB;
  - the first sleep after an open peaks at 77 MB instead of 147 MB (#108).
- Rust and Python: the tool cache (`tool_get`, `tool_put`, `tool_invalidate`, `tool_cached`, Python `cached`); `set_setting`; `NewMemory` gains `terms` and `ttl_seconds`; `meter` and `set_tokenizer`, usage counters you can check (SPEC #138); `answer_put` and `answer_get` (#102); `related` and `with_entity`, and `links` and `entities` on write (#101); `get_state` and `put_state` (#96); `recall_with`, the `Filter` and `search` (#95); `assemble_context_with`, a budget in your own units such as tokens (#97).
- **Security fix** (#104): the owner now rechecks a guest's queued rewrite against the trust rules. Before, a guest that bypassed its own checks could replace a more trusted memory.

### MCP server
- `--agent NAME` stamps writes for a shared store, and `recall` takes `agents` (#104).
- New tools: `related` (#101), `state_get` and `state_put` (#96), `remember_document`, which splits long documents into parts (#99).
- `--read-only` keeps only the tools that read; `--rerank` turns on a cross-encoder, off by default (#95, #97).

### Command line
- `silt import`: writes a `silt export` file into a store made with the same model, with new ids and the links, entities, scopes, briefs, state and cached results kept; `--max-trust` caps trust for a file from someone else. `silt export` now includes each memory's embedding, model, terms, cache key and expiry.
- `silt set`: changes one setting of a closed store, with the checksum kept right. Editing MANIFEST by hand breaks it.
- `silt meter`: the usage counters, with amounts only at your prices.
- `silt log`: an audit trail of every write and delete (#97).

### Tests and benchmarks
- Conformance kit: a whole store left mid-transaction with an undrained guest inbox, and the state open must reach; `journal.silt` (every entry kind but ARCHIVE, an uncommitted transaction, a torn entry), `archive.silt` (two Zstandard blocks; `check.py` skips it without a zstd module), `cache.silt` (index, vectors and terms sections), `locator.silt` (as written now and from an older store) and `words.silt`, its hashed slot layout read by the spec-only Python reader, each word found again from its slot.
- A fuzzer for every parser (#94); conformance kit part 2 (#98); a test that the docs' examples run (#109).
- `bench/run.py all` reruns every benchmark (#103); `bench/run.py ram` measures RAM on open and during sleep (#106, #108).
- Results: reranking on FiQA (#105); the domains benchmark times recall with its caches written (#100).

### Docs
- A versioning policy in the spec (SPEC #147): what draft, 1.0, a new major version and deprecation promise, and how opt-in features like encryption fit the minor-version rules.
- A design for encryption at rest in v0.2, fitting v0.1's bytes (SPEC #144); the reference reader now refuses a header with unknown flags or nonzero reserved bytes, as the spec requires.
- Guide pages: running a store, troubleshooting, security (#110).
