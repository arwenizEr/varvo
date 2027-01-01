<div align="center">

# Varvo

### Disk-native memory for AI agents

One folder on an ordinary filesystem replaces the vector database, cache, summarizer and state store an agent usually needs.

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Rust](https://img.shields.io/badge/core-Rust-orange.svg)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)
![Node 18+](https://img.shields.io/badge/node-18%2B-green.svg)
![MCP](https://img.shields.io/badge/MCP-server-8A2BE2.svg)
![Platforms](https://img.shields.io/badge/platforms-macOS%20%7C%20Linux-lightgrey.svg)

[Quickstart](#quickstart) · [Why Varvo](#why-varvo) · [Benchmarks](#benchmarks) · [Integrations](#integrations) · [Documentation](docs/guide/README.md)

</div>

> [!NOTE]
> Varvo is in early development. The on-disk format is a draft (v0.1) and may change between versions.

## Highlights

- **65% on multi-hop questions about facts that change**, against 18% for vector search and 8% for Mem0 (MemoryAgentBench; keys written by a local 9B, answers by a local 7B, no judge model)
- **Retrieval on par with a good hybrid search:** 62.1% of LoCoMo evidence in the top 10, against 61.4% for a plain BM25 + vector fusion and 58.2% for vector search alone
- **4 ms recall** from a warm page cache; **0.9 MB of heap** at 100,000 memories
- **No acknowledged write lost** in kill -9 tests on APFS, ext4, XFS and btrfs

## Why Varvo?

Most agent memory is a stack of services: a vector database for search, a cache for repeated work, a summarizer for old context, and a key-value store for state. Varvo is one library, inside the agent's process, writing to one folder.

| | Typical memory stack | Varvo |
| --- | --- | --- |
| **Deployment** | Several services, each with its own server and RAM | A library and a folder; no server, no daemon |
| **Vectors in RAM** | The whole index | None held; the OS page cache keeps what is hot |
| **Old memories** | Kept verbatim, or deleted | Faded into shorter gists; every old version archived |
| **Contradictions** | Usually the last write wins | Replaced only by a source at least as trusted (user > agent > tool > web) |
| **Crashes** | Depends on each service | Checksummed, append-only files; a journal for every multi-file change |
| **Search** | Meaning only, or a second keyword system | Meaning and exact words fused in one recall |

### How it works

1. **Placement is the index.** Memories live in cluster folders chosen by meaning. Recall picks the nearest clusters and reads them in parallel.
2. **Memories fade into gists.** Strength follows ACT-R activation on the agent's own clock. Weak memories are rewritten shorter, by a summarizer you plug in or the built-in model-free `Dialogue` fade, and merged with similar ones.
3. **Recall rewrites only on surprise.** New information that contradicts a memory replaces it when trust allows; otherwise it is kept as a note.
4. **The page cache is working memory.** Each cluster keeps its index, embeddings and keyword lists in one `cache.vv` file. The operating system decides what stays in RAM, and maintenance reads bypass the cache so hot files stay hot.

## Quickstart

### As an MCP server (Claude Code, Claude Desktop, any MCP client; Python 3.10+)

```bash
python3 -m venv .venv && .venv/bin/pip install "varvo[mcp]"
claude mcp add varvo -- "$PWD/.venv/bin/varvo-mcp" --store ~/.varvo/memory
```

Your agent now has eighteen memory tools, including `remember`, `remember_file`, `recall`, `facts`, `context`, `related`, `changes`, `forget` and `sleep`. Text is embedded locally on the CPU; nothing leaves the machine. Setup for other clients: [`docs/guide/mcp.md`](docs/guide/mcp.md).

### As a Python library

`pip install "varvo[mcp]"` (wheels for macOS and Linux, Python 3.9 and later; the `mcp` extra brings fastembed, which `varvo.Memory` embeds text with). Rust: `cargo add varvo-core`. Node.js: `npm install varvo`.

```python
import varvo, tempfile

store = varvo.Store.create(tempfile.mkdtemp() + "/store", "bge-small-en-v1.5", 4)
store.write("The user prefers tea", [1.0, 0.0, 0.0, 0.0], provenance='{"origin": "chat"}')
store.flush()                                       # waits until every write is on disk
memory_id, text, score, similarity, trust, level = store.recall("what does the user drink?", [1.0, 0.1, 0.0, 0.0], k=1)[0]
print(text, trust)                                  # The user prefers tea 3
store.close()
```

Bring your own embeddings, as above, or use `varvo.Memory.open(path)` to pass text only and let Varvo embed it.

<details>
<summary><b>As a Rust library</b></summary>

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

</details>

## Integrations

| | |
| --- | --- |
| **MCP** | `varvo-mcp` over stdio, or over HTTP behind a token so agents on several machines share one store · [guide](docs/guide/mcp.md) |
| **Python** | `varvo.Store` and `varvo.Memory` · [API](docs/guide/api.md) |
| **Node.js / TypeScript** | The `varvo` package · [guide](docs/guide/node.md) |
| **LangChain, LlamaIndex** | Vector stores and chat history in `adapters/` · [guide](docs/guide/frameworks.md) |
| **C and other languages** | A C ABI (`varvo.h`) · [guide](docs/guide/c.md) |
| **Agent skills** | `skills/varvo/`: start a session from memory, keep each reply, offload long tool output |
| **Command line** | `varvo info`, `search`, `verify`, `snapshot`, `repair` and more · [guide](docs/guide/cli.md) |

## Benchmarks

Measured on an Apple M1 unless marked. Methods, raw results and every other number: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

**Answer accuracy.** Claude Haiku 5.5 answers from what was recalled and judges with LongMemEval's own prompts; embeddings are bge-small-en-v1.5. A small model answers, so compare the columns, not the absolute scores.

| Benchmark | Varvo | Plain vector search | Whole history in the prompt |
| --- | --- | --- | --- |
| LongMemEval-S, 500 questions | **72.4%** | 69.0% | — |
| LongMemEval-S, 150 of them | 72.7% | 70.7% | 75.3%, reading 16× the tokens |
| LoCoMo, 600 questions, 100 turns recalled | **60.7%** | 58.0% | 67.8% |

On LongMemEval-S, Varvo answered 44 questions vector search missed and missed 27 it answered (p = 0.06): ahead, but not significant on its own.

**Against other memory systems.** LoCoMo retrieval, 1,532 questions: the share of evidence turns in the top 10. Most of Varvo's gain over vector search comes from combining keywords with meaning, which a plain hybrid search also does.

| System | Embedding model | Evidence in top 10 |
| --- | --- | --- |
| **Varvo** | bge-small-en-v1.5 | **61.8%** |
| Letta (archival search) | bge-small-en-v1.5 | 58.1% |
| Plain BM25 + vector fusion (RRF, meaning weighted 0.7) | bge-small-en-v1.5 | 61.4% |
| Plain vector search | bge-small-en-v1.5 | 58.2% |
| Varvo | all-MiniLM-L6-v2 | 53.1% |
| A-MEM | all-MiniLM-L6-v2 | 45.5% |

On one whole LoCoMo conversation (419 turns, 150 questions), Zep's Graphiti, with a free local 7B model building its graph, found 55.3% against Varvo's 61.2%, after 14.7 hours of ingest ([BENCHMARKS](docs/BENCHMARKS.md#zep-graphiti-baseline-on-a-local-model-2026-12-28)).

**Facts that change.** MemoryAgentBench conflict resolution at 6k facts. Varvo's keys were written by a free local 9B (Qwen3.5-9B), Mem0's memories by the 7B, and every answer by the same local 7B.

| | Varvo | Plain vector search | Mem0 | Every fact in the prompt |
| --- | --- | --- | --- | --- |
| Single-hop | **90%** | 79% | 54% | 39% |
| Multi-hop | **65%** | 18% | 8% | — |

<details>
<summary><b>Speed, scale and durability</b></summary>

| Measure | Result |
| --- | --- |
| Recall, 24 clusters of 20,000 memories, warm page cache | 4.1 ms |
| Recall, page cache emptied before each query (221k sentences) | 31 ms reading 12 clusters, 36 ms reading 24 |
| Recall@10 against exact search, 221k sentences | 93.0% reading 16 clusters (default), 95.5% reading 24 |
| Same at 1M memories, 1,753 clusters | 87.9% in 7.0 ms, 92.9% in 12.4 ms |
| Finding the answer sessions, LongMemEval-M (1.23M rounds) | 80.9% in the top 10, against 76.9% for exact vector search |
| Durable writes: waiting on each / grouped every 100 ms | 294 / 97,000 per second |
| Disk per memory over a simulated year | 2.4 KB with fading on, 2.3 KB off |
| Varvo's own RAM at 100,000 memories | 0.9 MB of heap |
| kill -9 crash tests on APFS, ext4, XFS and btrfs | No acknowledged write lost, no change half applied |
| 4,000+ corrupted, truncated or extended files | No crash; a damaged cache file changes no recall result |

</details>

<details>
<summary><b>See it working: a side-by-side demo</b></summary>

`bench/demo/dashboard.html` opens in any browser. One fictional user's eight sessions are answered four ways (no memory, the whole history, plain vector search, Varvo), with correctness, tokens, cost and time for each, and what Varvo did with the memories: fading, an update, an untrusted web claim kept as a note, a deleted phone number gone from every file.

```bash
bench/.venv/bin/python bench/run.py demo        # rebuilds the dashboard from the recorded run: free
bench/.venv/bin/python bench/run.py demo live   # asks the model again (a paid model needs VARVO_PAID=yes)
```

</details>

## Features

| Area | What you get |
| --- | --- |
| **Storage** | Checksummed append-only segments, crash recovery, int8 or float16 embeddings, optional encryption at rest |
| **Recall** | Meaning and exact words (BM25) fused; parallel per-cluster reads |
| **Any file** | Recordings, videos, pictures and documents as memories: any Hugging Face model can describe them (Whisper transcripts, captions) or embed them (CLIP), so they are found by what they say or show |
| **Facts that change** | Keyed facts: a fact written with its subject and property replaces the old one, archived, with no judge call |
| **Context assembly** | One call returns a turn's context within a token budget, with pinned memories first in stable bytes so prompt caches keep hitting |
| **Caches** | A tool cache, and model answers reused only while every memory they came from is unchanged |
| **Housekeeping** | Fading, merging, compaction, cluster splits and merges; deletes removed from every file at the next sleep |
| **Operations** | Incremental snapshots to a folder or S3, archive offload, `verify` and `repair`, an audit log, Prometheus metrics |
| **Analysis** | `varvo.to_arrow(store)`: every memory as an Arrow table (100,000 in 0.7 s), for pyarrow, pandas, Polars, Parquet or SQL with DuckDB; `varvo export` as JSON lines |
| **Multiple processes** | One owner writes, guests queue their writes, and a guest takes over if the owner dies |
| **Watching** | `varvo.watch(store)` or the MCP `changes` tool: every memory written, replaced, faded or merged, every note, conflict and delete, each once, from any program on the store |
| **Model changes** | Switch embedding models: every memory is re-embedded beside the old clusters, then switched in one step |

## Building from source

Requires recent stable Rust (developed on 1.100).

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

**Supported platforms.** macOS and Linux, on any local POSIX filesystem; tested on APFS, ext4, XFS and btrfs. Not supported: Windows, network filesystems (NFS, SMB) and tmpfs.

## Documentation

| | |
| --- | --- |
| [User guide](docs/guide/README.md) | Quickstart, concepts, API, commands, settings, operations, troubleshooting |
| [Architecture](docs/ARCHITECTURE.md) | Components, threads, data flow and design choices |
| [Benchmarks](docs/BENCHMARKS.md) | Every measurement, with its method |
| [Theory](docs/THEORY.md) | Claims about Varvo's behaviour, each with its experiment |
| [Threat model](docs/THREAT_MODEL.md) | What Varvo defends against, and what it doesn't |
| [Conformance kit](conformance/README.md) | Files for checking other implementations of the format |
| [Changelog](CHANGELOG.md) | What changed, with format changes listed apart |

## Contributing

Contributions are welcome. Read [`CONTRIBUTING.md`](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md) first. To report a vulnerability, see [`SECURITY.md`](SECURITY.md). Releases follow [`RELEASING.md`](RELEASING.md); third-party code, data and models are listed in [`PROVENANCE.md`](PROVENANCE.md).

## License

Apache-2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Contributions are accepted under the same licence, with a sign-off on each commit. The name "Varvo" is not licensed under Apache-2.0.
