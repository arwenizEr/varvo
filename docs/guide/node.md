# Node.js and TypeScript

`crates/varvo-node` is Varvo for Node.js 18 or later, with TypeScript types. It is a native module built from the same Rust core as the Python package, so a store made from one opens in the others. It covers the API that Python has. A summarizer for fading may be async, as a model behind a network call is: `await store.sleep(gist)`. A judge for `rewriteOnSurprise` is called synchronously. Counting tokens with your own tokenizer is Python only.

## Install it

```bash
npm install varvo
```

The package ships native files for macOS (arm64, x64) and Linux (x64, arm64, glibc 2.17 and newer).

## Build it from the source

You need Rust and Node. From the repository:

```bash
cd crates/varvo-node
npm install          # the napi build tool and the TypeScript checker
npm run build        # builds varvo.<platform>.node, index.js and index.d.ts
npm test             # the tests, with Node's built-in runner
npm run typecheck    # checks test/types.ts against the generated types
```

Then use the folder as a package: `npm install /path/to/varvo/crates/varvo-node` in your project.

## Example

Varvo doesn't embed text. Give it vectors from your embedding model: the same model, and the same number of dimensions, every time.

```js
const { Store } = require('varvo')

const store = Store.create('/tmp/my-store', 'bge-small-en-v1.5', 384)
const id = store.write('Maya lives in Lisbon', embed('Maya lives in Lisbon'), { keep: ['Lisbon'], entities: ['Maya'] })
store.flush()                                   // durable from here
for (const hit of store.recall('where does Maya live', embed('where does Maya live'), 3)) {
  console.log(hit.text, hit.score.toFixed(3), hit.trust)
}
await store.sleep(summarize)                    // maintenance off the main thread; summarize may be async
store.close()
```

In TypeScript, `import { Store, type Hit } from 'varvo'`.

## API

Every call but `sleep` runs on the calling thread. Recall takes milliseconds; `writeMany` and opening a large store take longer, so call them at startup or from a worker.

| Call | What it does |
| --- | --- |
| `Store.create(path, modelId, dims, options?)` | A new, empty store. `options`: `encoding` (`"int8"`, the default, or `"float16"`), `targetRecords`, `rotationSeed` (the int8 rotation's seed, 0 or more: stores created with one seed from the same embeddings recall alike; from the store's id by default), and `passphrase` or `key` (a 32-byte `Buffer`, named `keyId`) to encrypt it |
| `Store.open(path, key?)` | Opens a store as its only owner. `key`: `{ passphrase }` or `{ key }` for an encrypted store |
| `Store.join(path, key?)` | Opens as the owner if no other program has the store open, else as a guest whose writes the owner applies |
| `Store.changeKey(path, old, next)` | Wraps a closed encrypted store's data key with a new passphrase or key; the old one stops working |
| `Store.encryptInto(path, to, key)` | Copies a plain store into `to`, a new folder, as an encrypted store; returns `{ memories, segments, records, archiveBlocks, damagedSkipped }`. The plain store is left as it was |
| `Store.migrate(path, to, key?)` | Copies a store made under Varvo's first name, Silt, into `to`, a new folder, in Varvo's format; an encrypted one needs its `key`, which opens the copy too. Returns `{ memories, segments, records, archiveBlocks, keysRecomputed }`. The Silt store is left as it was |
| `Store.setSetting(path, key, value)` | Changes one setting of a closed store, by dotted path (`"recall.meaning_weight"`); `value` as JSON |
| `store.write(text, embedding, options?)` | Writes one memory and returns its id (32 hex digits). Durable after `flush`. `options`: `trust` (0 to 3; by default the most its `source` may claim: user, derived and system 3, agent 2, tool 1, web 0), `source` (`"user"`, the default, `"agent"`, `"tool"`, `"web"`, `"derived"`, `"system"`), `provenance` (JSON), `keep` (strings every shorter version keeps), `importance` (0 to 2), `sessionNo`, `memoryClass` (`"normal"`, `"pinned"`, `"cache"`, `"episode"`), `entities`, `scope` (a project or topic: the memory may then feed that scope's brief), `media` (JSON naming the file the memory stands for, `'{"type":"image/png","uri":"a.png"}'`, with the file's embedding from a model that puts text and files in one space) |
| `store.writeMany(texts, embeddings, options?)` | Writes many at once, durably; returns their ids |
| `store.recall(text, embedding, k?, probe?, meaningWeight?)` | The `k` (default 10) best memories: `{ id, text, score, similarity, trust, level }`, best first. `level` above 0 is a shortened version. `probe`: clusters read; `meaningWeight`: 0 keywords only to 1 meaning only |
| `store.search(text, embedding, options?)` | Recall with filters, each hit with what a citation needs: `id`, `text`, `score`, `similarity`, `trust`, `level`, `versionId`, `source`, `provenance`, `createdAt`, `media` (the file, if it stands for one), `stale` (a file in its provenance's `anchors` changed since). `options`: `k`, `probe`, `meaningWeight`, `minTrust`, `classes`, `sources`, `session`, `createdAfter`, `createdBefore` (microseconds), `agents`, `kinds` (`["image"]` for pictures: a text cue recalls no picture among texts without it) |
| `store.related(id, depth?, limit?)` | The memories connected to one through links and shared entities, breadth first: `{ id, depth }` (default depth 2, at most 50) |
| `store.getState(name)` | A named state's `{ value, version }`, or `null` |
| `store.putState(name, value, embedding, expected?, options?)` | Sets a named state if its version is still `expected` (`null` for a new one) and returns the new version; throws `Stale` if another write got there first: read it again and retry |
| `store.assembleContext(text, embedding, budget?, whole?)` | A turn's context in `budget` bytes of UTF-8 text (characters, in English; default 4000; `whole` gives faded memories their verbatim text, for a question about what the assistant said): `stable` (every pinned memory, the same bytes while the pins don't change: put it first in the prompt), `stableHash`, `fresh` (hits that fit), `forms` (`"full"`, `"short"` or `"cut"` for each) and `stale` (for each: a file it is about changed since it was written) |
| `store.replay(sessionNo)` | One session's memories in the order they were written: `{ id, text, trust }` |
| `store.cacheGet(tool, args)` | A cached tool result by its exact call, until it expires, or `null` |
| `store.briefSources(scope)`, `store.briefPut(scope, text, embedding, sources)`, `store.brief(scope)` | The brief: its trusted sources (memories written with that `scope`), keeping the summary your model wrote from them (a put with no sources is refused), and reading it back (`{ id, text, trust, createdAt, sources, stale }`) |
| `store.setColdArchive(folder)`, `store.offloadArchive()`, `store.fetchArchive()` | Old archive files offloaded to `folder` (one per store), leaving a stub each, and read back from it when needed; `fetchArchive` brings them home and removes the copies. Both return `{ files, bytes }`. See [Offloading the archive](operations.md#offloading-the-archive) |
| *(other storage)* | Node takes a folder only: most reads run on the JavaScript thread, where Varvo can't wait for a JavaScript callback. Mount the storage as a folder, or offload with `varvo archive-offload ... s3://...` (any store then reads it back through the `varvo` command or Python) |
| `setDefaultColdArchive(folder)` | The cold folder every store opened from then on starts with (`null`: none); open needs it to rebuild a missing `locator.vv` of a store with offloaded files |
| `fileAnchors(paths)` | The files as a memory's anchors, a JSON list for `"anchors"` in its provenance: `s.write(text, e, { provenance: JSON.stringify({ origin: 'agent', anchors: JSON.parse(fileAnchors(['deploy.toml'])) }) })`; `search` marks its hits `stale` once one changes |
| `store.snapshot(path)` | A consistent copy into `path` while the store runs; again into the same folder, only what changed: `{ files, copied, extended, removed, bytesWritten }` |
| `store.embeddingFor(text)` | The stored embedding of a memory holding exactly `text`, or `null`: reuse it instead of calling your model |
| `store.current(id)` | `{ text, level, trust }` of the memory's current version, or `null` |
| `store.recallDetail(id, level?)` | A fuller version of a faded memory (`level` 0, the default, is verbatim) |
| `store.replacedVersion(id)` | What the memory said before a source rewrote it: `{ text, level, trust }` of the version its current one replaced (a keyed fact replaced, a correction, an addition), or `null` after a fade or merge or for a first version. Counts no use |
| `store.delete(id)` | Hides the memory at once; the next `sleep` removes it from every file |
| `store.rewriteOnSurprise(id, text, embedding, judge, options?)` | New information about a memory. `judge(memory, new)` answers `"consistent"`, `"contradicts"` or `"adds"` (anything else, or an error, counts as `"adds"`: nothing is overwritten). Returns `"accessed"`, `"noted"`, `"rewritten"` or `"conflict_noted"` (a less trusted source contradicted it: kept as a note). `options` as for `write` |
| `store.sleepWith(gist)` | `sleep` with a synchronous `gist`, on the calling thread: it blocks the event loop meanwhile. Use `sleep(gist)` unless you need the report at once |
| `store.focus()`, `store.focusPin(id, until?)`, `store.focusRemove(id)` | The working-memory list (ids, oldest first; recall adds what it returns); keep one in it until agent time `until` (microseconds) or for good; take one out |
| `store.toolGet(tool, args, env?)`, `store.toolPut(tool, args, result, embedding, options?)`, `store.toolInvalidate(tag)` | The tool cache, for tools listed in `cache.tools` (see [Settings](settings.md)): a cached result `{ text, id }` or `null`; keep a result (`null`: the call returned nothing), with `options` `env`, `dependsOn` (files: stale once one changes) and `tags`; delete every result holding a tag, returning how many |
| `store.metrics()` | The meter in Prometheus' text format, with the `memories`, `clusters` and `damaged` gauges, as a string: serve it at your app's `/metrics` |
| `store.meter()` | What the store saved and spent, over every program that used it: `{ counters, tokenizers, recallCost, helperCost }` (costs `null` without prices in `MANIFEST`) |
| `store.sleep(gist?)` | A promise of `{ faded, merged, expired, compacted, purged }`: compaction, expiry, purging, and with `gist(text, level, keep)` fading, which it shortens with (level 1 trims, 2 gists, 3 merges texts joined by newlines). `gist` may return a string or a promise of one: sleep runs on the libuv thread pool and waits for each answer while your event loop goes on. A thrown error, a rejected promise or an empty answer falls back to truncation. Without `gist` nothing fades |
| `store.writeKeyed(key, text, embedding, options?)` | A fact that can change, with its key (`"maya | city"`): the memory holding the key is replaced, the old version archived, trust rules applied; a key written a little differently (`"maya | home city"`) finds the same fact. Returns `{ id, what }`, `what` being `"written"`, `"seen"`, `"replaced"` or `"noted"` |
| `store.factsAbout(subject)`, `store.factsNamedIn(texts, hops?)` | The keyed facts held about a subject, and the walk: those about the subjects the texts name, then about what those name (2 hops by default). Each `{ key, text, id }`. Give it `[question]` and 3 hops, and the facts to the model as a list after the hits |
| `store.sleepDialogue(user?)` | The same with the built-in `Dialogue` fade, no model: conversation memories (`user: ...` / `assistant: ...` turns) keep the user's words whole and lose the replies first; `user` names the user's role (default `"user"`) |
| `store.flush()` | Makes every write so far durable |
| `store.close()` | Flushes and closes; the store can't be used after |
| `store.isOwner()` | Whether this program owns the store |
| `store.stats()` | `{ memories, clusters, owner, damaged, agentHours }` |
| `store.advanceAgentClock(seconds)` | Moves the agent clock forward, for demos and tests |

Errors are thrown as `Error`s whose message starts with the core error's name, then says what happened, for example `KeyNeeded: the store is encrypted; open it with its key`: see [Errors](api.md#errors-error).
