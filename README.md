<div align="center">

# Varvo

**Disk-native memory for AI agents**

One folder on an ordinary filesystem replaces the vector database, cache, summarizer and state store an agent usually needs.

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Rust](https://img.shields.io/badge/core-Rust-orange.svg)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)
![Node 18+](https://img.shields.io/badge/node-18%2B-green.svg)
![Platforms](https://img.shields.io/badge/platforms-macOS%20%7C%20Linux-lightgrey.svg)

[Quick start](#quick-start) · [Results](#results) · [Features](#features) · [User guide](docs/guide/README.md) · [Benchmarks](docs/BENCHMARKS.md)

</div>

---

Varvo is a library that runs inside the agent's process: **no server, no daemon, and no RAM of its own for vectors.** Memories are placed on disk by meaning, recalled by meaning and exact words together, faded into shorter gists as they lose relevance, and never lost silently: every replaced version goes to a compressed archive.

> **Status: early development.** The on-disk format is a draft (v0.1) and may change between versions.
> Varvo was called Silt until November 2026; `varvo migrate <old-store> <new-folder>` copies an old store into the new format and leaves the original untouched.

## At a glance

| | |
| --- | --- |
| **Answer accuracy** | 72.4% on LongMemEval-S (500 questions), against 69.0% for plain vector search |
| **Retrieval** | 61.8% of LoCoMo evidence in the top 10, against 58.1% for Letta and 45.5% for A-MEM |
| **Facts that change** | 92% single-hop and 65% multi-hop at 6k facts, against 79% and 18% for vector search |
| **Speed** | 4.1 ms recall on a warm cache; about 36 ms with the page cache emptied first |
| **Footprint** | 0.9 MB of heap at 100,000 memories; about 2.4 KB of disk per memory |
| **Durability** | No acknowledged write lost in kill -9 tests on APFS, ext4, XFS and btrfs |

## How it works

| Idea | What it means |
| --- | --- |
| **Placement is the index** | Memories live in cluster folders chosen by meaning. Recall picks the nearest clusters and reads them, so no vector index is held in memory. |
| **Memories fade into gists** | Strength follows ACT-R activation on the agent's own clock. Weak memories are rewritten shorter (by a summarizer you plug in, or the built-in model-free `Dialogue` fade) and merged with similar ones. The old versions are archived. |
| **Recall rewrites only on surprise** | New information that contradicts a memory replaces it only if its source is at least as trusted (user > agent > tool > web). Otherwise it is kept as a note. |
| **The page cache is working memory** | Each cluster keeps its index, embeddings and keyword lists in one `cache.vv` file. The operating system decides what stays in RAM; maintenance reads bypass the cache so hot files stay hot. |

## Quick start

### Any MCP agent (Claude Code, Claude Desktop, …)

`varvo-mcp` gives any MCP client sixteen memory tools (`remember`, `recall`, `facts`, `context`, `related`, `forget`, `sleep` and more) and embeds text itself on the CPU. You need Rust and Python 3.9+:

```bash
python3 -m venv .venv && .venv/bin/pip install "./crates/varvo-py[mcp]"
claude mcp add varvo -- "$PWD/.venv/bin/varvo-mcp" --store ~/.varvo/memory
```

Claude Desktop setup, options and every tool: [`docs/guide/mcp.md`](docs/guide/mcp.md).

### Python

The `varvo` module is built from `crates/varvo-py` (setup: [`bench/README.md`](bench/README.md)).

```python
import varvo, tempfile

store = varvo.Store.create(tempfile.mkdtemp() + "/store", "bge-small-en-v1.5", 4)
store.write("The user prefers tea", [1.0, 0.0, 0.0, 0.0], provenance='{"origin": "chat"}')
store.flush()                                       # waits until every write is on disk
memory_id, text, score, similarity, trust, level = store.recall("what does the user drink?", [1.0, 0.1, 0.0, 0.0], k=1)[0]
print(text, trust)                                  # The user prefers tea 3
store.close()
```

For text in and no vectors to bring, use `varvo.Memory.open(path)`: it embeds for you.

### Rust

Add `varvo-core` as a dependency, then:

```rust
use varvo_core::{Manifest, NewMemory, RecallOpts, Store};

fn main() -> Result<(), varvo_core::Error> {
    let dir = std::env::temp_dir().join("varvo-quickstart");
    let _ = std::fs::remove_dir_all(&dir);

    // A store is a folder. The manifest records which embedding model places the memories.
    let manifest = Manifest::new("bge-small-en-v1.5", 384, varvo_core::format::new_id(), 0);
    let store = Store::create(&dir, &manifest)?;

    // Embeddings come from your model; here a stand-in vector.
    let embedding = vec![0.1f32; 384];
    let memory = NewMemory {
        text: "The user prefers tea".into(),
        embedding: embedding.clone(),
        trust: 3,                                   // the user's own words
        provenance: r#"{"origin":"chat"}"#.into(), // where it came from (required)
        ..Default::default()
    };
    let (id, durable) = store.write(&memory)?;
    durable.wait()?;                                // returns once it is safely on disk

    let hits = store.recall("what does the user drink?", &embedding, RecallOpts { k: 5, probe: None, meaning_weight: None })?;
    assert_eq!(hits[0].memory_id, id);
    println!("{} (trust {})", hits[0].text, hits[0].trust);

    store.close()?;
    Ok(())
}
```

### Node.js, LangChain, LlamaIndex, C

- Node.js and TypeScript: [`docs/guide/node.md`](docs/guide/node.md)
- LangChain and LlamaIndex vector stores (`adapters/`): [`docs/guide/frameworks.md`](docs/guide/frameworks.md)
- Any language with a C FFI (`varvo.h`): [`docs/guide/c.md`](docs/guide/c.md)

Varvo doesn't make embeddings or summaries itself in the core library: they come from models you choose, and the store records which embedding model placed each memory.

## Results

All measured on an Apple M1 (macOS, APFS) unless marked. Methods and every other number: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

### Answer accuracy

Claude Haiku 5.5 answers from what was recalled and judges with LongMemEval's own prompts; embeddings are bge-small-en-v1.5. A small model answers, so compare the columns with each other, not with published scores.

| Benchmark | Varvo | Plain vector search | Whole history in the prompt |
| --- | --- | --- | --- |
| LongMemEval-S, 500 questions | **72.4%** | 69.0% | — |
| LongMemEval-S, 150 of them | 72.7% | 70.7% | 75.3%, reading 16× the tokens |
| LoCoMo, 600 questions, 100 turns recalled | **60.7%** | 58.0% | 67.8% |

### Against other memory systems

LoCoMo retrieval, 1,532 questions, no language model: the share of evidence turns in the top 10.

| System | Embedding model | Evidence in top 10 |
| --- | --- | --- |
| **Varvo** | bge-small-en-v1.5 | **61.8%** |
| Letta (archival search) | bge-small-en-v1.5 | 58.1% |
| Varvo | all-MiniLM-L6-v2 | 53.1% |
| A-MEM | all-MiniLM-L6-v2 | 45.5% |

### Facts that change

MemoryAgentBench conflict resolution, on a free local 7B model. With keyed facts, a fact written with its subject and property replaces the old one.

| At 6k facts | Varvo | Plain vector search | Mem0 | Every fact in the prompt |
| --- | --- | --- | --- | --- |
| Single-hop | **92%** | 79% | 54% | 39% |
| Multi-hop | **65%** | 18% | 8% | — |

**Finding the answer sessions** (no LLM): on LongMemEval-M, all 500 questions over 1.23 million rounds, Varvo's top 10 holds **80.9%** of the answer sessions against 76.9% for exact vector search.

### Speed and resources

| Measure | Result |
| --- | --- |
| Recall, 24 clusters of 20,000 memories, warm page cache | 4.1 ms |
| Recall, page cache emptied before each query (221k sentences) | 31 ms reading 12 clusters, 36 ms reading 24 |
| Recall@10 against exact search, 221k sentences | 93.0% reading 16 clusters (default), 95.5% reading 24 |
| Same at 1M memories, 1,753 clusters | 87.9% in 7.0 ms, 92.9% in 12.4 ms |
| Durable writes: waiting on each / grouped every 100 ms | 294 / 97,000 per second |
| Disk per memory over a simulated year | 2.4 KB with fading on, 2.3 KB off |
| Varvo's own RAM at 100,000 memories | 0.9 MB of heap |
| kill -9 crash tests on APFS, ext4, XFS and btrfs | No acknowledged write lost, no change half applied |
| 4,000+ corrupted, truncated or extended files | No crash; a damaged cache file changes no recall result |

### See it working

`bench/demo/dashboard.html` opens in any browser. One fictional user's eight sessions are answered four ways (no memory, the whole history, plain vector search, Varvo), with correctness, tokens, cost and time for each, and what Varvo did with the memories: fading, an update, an untrusted web claim kept as a note, a deleted phone number gone from every file.

```bash
bench/.venv/bin/python bench/run.py demo        # rebuilds the dashboard from the recorded run: free
bench/.venv/bin/python bench/run.py demo live   # asks the model again (a paid model needs VARVO_PAID=yes)
```

## Features

**Storage**
- Checksummed, append-only segments; crash recovery; a journal for every multi-file change
- int8 embeddings (rotated first, so they lose less) or float16
- Optional encryption at rest
- Several programs on one store: one owner writes, guests queue their writes, and a guest takes over if the owner dies

**Recall**
- Placement by meaning; recall fuses meaning and exact words (BM25), reading clusters in parallel
- Memories that stand for a file (an image, a video), recalled from text by kind
- **Keyed facts:** a fact written with its subject and property replaces the old one, archived, with trust rules applied and no judge call
- **Context assembly:** one call returns a turn's context within a budget, pinned memories first in stable bytes so a provider's prompt cache keeps hitting

**Lookups and caches**
- By id, older versions from the archive, and a session replayed in order
- A tool cache, and a model's answer reused only while every memory it came from is unchanged
- A meter of what recall returned, what caches saved, and how long recalls and sleeps took (`varvo meter`, or Prometheus text)

**Housekeeping (sleep)**
- Fading, merging, cache expiry, compaction, cluster splits and merges, pointer repair
- Delete hides a memory at once and removes its text from every file at the next sleep
- An embedding-model change re-embeds every memory beside the old clusters, then switches in one step

**Tools**
- **MCP server** over stdio, or over HTTP behind a token so agents on several machines share one store; credentials masked before anything is written
- **`varvo` CLI:** `info`, `ls`, `search`, `show`, `export` / `import`, `verify`, `forget`, `repair`, `log`, `meter`, `snapshot` / `restore` (incremental, to a folder or S3), `archive-offload` / `archive-fetch` and `set`
- **Agent skill** in `skills/varvo/`: start a session from memory, keep each reply, offload long tool output, save a session before compaction
- **Conformance kit** in `conformance/`: files with known bytes, plus a second, independent reader in plain Python that passes them

**Not built yet:** prefetch hints, Windows support.

## Build and test

Recent stable Rust (developed on 1.100).

```bash
cargo build --release
cargo test                                      # unit, format and store tests
cargo test --release --test crash -- --ignored  # kill -9 crash tests
(cd crates/varvo-core && cargo test --features test-encrypt)  # the same tests, every store encrypted
```

Every pull request runs the Linux tests on GitHub Actions. To run them on Linux from a Mac, use Docker (start Colima first):

```bash
docker run --rm -v "$PWD":/src:ro -v varvo-target:/target -v varvo-work:/work \
  -e CARGO_TARGET_DIR=/target -e TMPDIR=/work -w /src rust:1 \
  sh -c 'cargo test --release && cargo test --release --test crash -- --ignored'
```

**Filesystems.** Varvo needs only ordinary POSIX calls. The full suite and the crash tests pass on APFS, ext4, XFS and btrfs. ZFS is untested (it keeps its own cache, so Varvo's cache hints do nothing there). Network filesystems (NFS, SMB) and tmpfs are not supported.

## Documentation

| Where | What |
| --- | --- |
| [`docs/guide/`](docs/guide/README.md) | User guide: quickstart, concepts, API, commands, settings, operations, troubleshooting |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | How the implementation is put together |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | Every measurement, with its method |
| [`docs/THEORY.md`](docs/THEORY.md) | Claims about Varvo's behaviour, proved, open or refuted, each with its experiment |
| [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md) | What Varvo defends against, and what it doesn't |
| [`conformance/`](conformance/README.md) | Files for checking other implementations of the format |
| [`CHANGELOG.md`](CHANGELOG.md) | What changed, with format changes listed apart |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) · [`SECURITY.md`](SECURITY.md) | Taking part, and reporting a vulnerability |
| [`RELEASING.md`](RELEASING.md) · [`PROVENANCE.md`](PROVENANCE.md) | The release checklist; where dependencies, data and models come from |

**Code layout:** `crates/varvo-core` (format and store) · `crates/varvo-cli` (the `varvo` command) · `crates/varvo-py` (Python package and MCP server) · `crates/varvo-node` (Node.js and TypeScript) · `crates/varvo-ffi` (C ABI) · `adapters/` (framework adapters) · `bench/` (benchmarks and results)

## License

Apache-2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Contributions are accepted under the same licence, with a sign-off on each commit (see [`CONTRIBUTING.md`](CONTRIBUTING.md)). The name "Varvo" is not licensed under Apache-2.0.
