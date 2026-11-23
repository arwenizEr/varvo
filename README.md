# Silt

**Disk-native memory for AI agents.** One store on an ordinary filesystem takes the place of the vector database, cache, summarizer and state store an agent usually needs. It runs as a library inside the agent's process, with no server.

Four ideas make it different:

1. **Placement is the index.** Memories live in cluster folders chosen by meaning. Recall picks the nearest clusters and reads those folders sequentially.
2. **Memories fade into gists.** Strength follows ACT-R activation on the agent's own clock. Weak memories are rewritten shorter, and the full version goes to the archive.
3. **Recall rewrites only on surprise.** New information that contradicts a memory writes a new version only if its source is at least as trusted. Otherwise it is kept as a note.
4. **The OS page cache is working memory.** Hot folders stay in RAM through the operating system, steered with hints.

> **Status: early development.** The on-disk format is a draft (v0.1) and will change. Not ready for production use.

## What works today

| Area | State |
| --- | --- |
| Format: checksummed records, segments, torn-write recovery | Done |
| Files, clusters, index rebuild, crash recovery on open | Done |
| Write and recall: k-means placement, parallel reads, BM25 + meaning fusion | Done |
| Shard writers, group commit, agent clock | Done |
| Journal, archive, rewrite on surprise, trust rules | Done |
| Sleep: strength, fading, merging old gists, cache expiry, compaction, pointer repair, cluster split and merge | Done |
| Sleep at scale: growing a store by splitting alone (within 0.5 recall points of k-means) | Done |
| Disk per memory over a simulated year: 2.7 KB with decay on, 2.3 KB with it off | Done |
| Locator: recall detail, cache lookup, session replay, exact words in recall; focus | Done |
| Several programs on one store: one owner, guests queue writes, takeover when the owner dies | Done |
| Delete: hidden at once, removed from every file at the next sleep | Done |
| Embedding model change: re-embed beside the old clusters, switch in one step | Done |

How to use it: the [user guide](docs/guide/README.md).

## Numbers so far

Apple M1, APFS, macOS. Details and method in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

| Measure | Result |
| --- | --- |
| Recall@10 against exact search, 221k real sentences (bge-small-en-v1.5), 24 of 432 folders | 91% |
| Recall time at 24 folders, warm / cold page cache | 10–12 ms / 29 ms |
| LoCoMo: answer turns found in the top 10, fused / BM25 only / meaning only | 62% / 52% / 59% |
| Durable writes: waiting on each / grouped every 100 ms | 294 / about 97,000 per second |
| kill -9 tests on APFS and ext4 | No acknowledged write lost, no transaction half applied |

## Build and test

Recent stable Rust. It is developed on 1.100; 1.89 is the oldest that can work (it uses `File::try_lock`), but it has not been tested there.

```bash
cargo build --release
cargo test                                      # unit, format and store tests
cargo test --release --test crash -- --ignored  # kill -9 crash tests (about 30 s)
```

On Linux the same commands work. From a Mac, the tests can run on Linux through Docker; see the commands in [`CLAUDE.md`](CLAUDE.md).

The Python binding (`crates/silt-py`, module `silt_memory`) is used for the benchmarks. Its setup is in [`bench/README.md`](bench/README.md); every command is in [`docs/guide/cli.md`](docs/guide/cli.md).

## Use from Rust

```rust
use silt_core::{Manifest, NewMemory, RecallOpts, Store};

let store = Store::create(path, &Manifest::new("bge-small-en-v1.5", 384, silt_core::format::new_id(), 0))?;
let memory = NewMemory {
    text: "The user prefers tea".into(),
    embedding,                                   // from your embedding model
    trust: 3,                                    // the user's own words
    provenance: r#"{"origin":"chat"}"#.into(),
    ..Default::default()
};
let (id, durable) = store.write(&memory)?;
durable.wait()?;                                 // returns after the group commit

let hits = store.recall("what does the user drink?", &cue_embedding, RecallOpts { k: 10, probe: None, meaning_weight: None })?;
```

Embeddings and summaries come from models you choose; Silt records which one placed each memory.

## Layout

| Path | What it holds |
| --- | --- |
| `crates/silt-core` | The format and the store |
| `crates/silt-py` | Python binding, for benchmarks |
| `bench/` | Benchmark scripts and results |
| `docs/SPEC.md` | The format specification: byte layouts, operations, trust rules. The source of truth |
| `docs/ARCHITECTURE.md` | How the implementation is put together |
| `docs/guide/` | The user guide: quickstart, concepts, API, command line, settings |
| `docs/BENCHMARKS.md` | Measured results |

## License

MIT or Apache-2.0, at your option. See [`LICENSE-MIT`](LICENSE-MIT) and [`LICENSE-APACHE`](LICENSE-APACHE).
