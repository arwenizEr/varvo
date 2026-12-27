# Varvo

**Disk-native memory for AI agents.** One folder on an ordinary filesystem takes the place of the vector database, cache, summarizer and state store an agent usually needs. Varvo is a library that runs inside the agent's process: no server, no daemon, and no RAM of its own for vectors.

> **Status: early development.** The on-disk format is a draft (v0.1) and will change. Not ready for production use.
>
> Varvo was called Silt until November 2026. A store made under the old name opens after `varvo migrate <old-store> <new-folder>`, which copies it and leaves the original as it was.

## How it works

1. **Placement is the index.** Memories live in cluster folders chosen by meaning. Recall picks the nearest clusters and reads them, so no separate vector index is kept in memory.
2. **Memories fade into gists.** Strength follows ACT-R activation on the agent's own clock. Weak memories are rewritten shorter, by a summarizer you plug in or, for conversations, by the built-in `Dialogue` fade, which needs no model and keeps the user's own words, then merged with similar ones; without one, nothing fades. Every replaced version goes to a compressed archive, so nothing is lost silently.
3. **Recall rewrites only on surprise.** New information that contradicts a memory replaces it only if its source is at least as trusted (user > agent > tool > web). Otherwise it is kept as a note.
4. **The OS page cache is working memory.** Each cluster keeps its index, embeddings and keyword lists in one `cache.vv` file, opened once per recall. Recall reads it, the operating system decides what stays in RAM, and maintenance reads bypass the cache so they don't push the hot files out.

## Results

All on an Apple M1 (macOS, APFS) unless marked. Method and every other number: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

**Answer accuracy.** Claude Haiku 5.5 answers from what was recalled and judges the answers with LongMemEval's own prompts. Embeddings are bge-small-en-v1.5.

| Benchmark | Varvo | Plain vector search | Whole history in the prompt |
| --- | --- | --- | --- |
| LongMemEval-S, 500 questions | **72.4%** | 69.0% | — |
| LongMemEval-S, 150 of them | 72.7% | 70.7% | 75.3%, reading 16× the tokens |
| LoCoMo, 600 questions, 100 turns recalled | **60.7%** | 58.0% | 67.8% |

A small model answers here, so compare the columns with each other, not with published scores.

**Against A-MEM and Letta** (LoCoMo retrieval, 1,532 questions, no language model; BENCHMARKS): Varvo puts 61.8% of the evidence turns in its top 10. Letta's archival search puts 58.1% there with the same embedding model. A-MEM puts 45.5% there with its own; with that model, Varvo puts 53.1% there.

**Facts that change** (MemoryAgentBench, conflict resolution, free on a local 7B model): with keyed facts, a fact written with its subject and property replaces the old one. Single-hop: **92%** at 6k facts, against 79% for plain vector search and 39% with every fact in the prompt. Multi-hop, walking from what the question names to the facts those lead to: **65%** at 6k facts, against 18%, with single-hop at 90%; the keys written once by a 9B local model. Mem0 on the same model scored 54% and 8% at 6k. On LoCoMo the same 7B model scores Varvo and plain vector search level (43.3% and 45.0%, not a significant difference).

**Finding the answer sessions** (no LLM): on LongMemEval-M, all 500 questions over 1.23 million rounds, Varvo's top 5 holds **71.2%** of the answer sessions against 67.7% for exact vector search; its top 10, **80.9%** against 76.9%.

**Speed and resources**

| Measure | Result |
| --- | --- |
| Recall, 24 clusters of 20,000 memories, warm page cache | 4.1 ms |
| Recall, page cache emptied first (Linux VM, real-length texts) | 12.5 ms |
| Recall, page cache emptied before each query (macOS, 221k sentences) | 31 ms reading 12 clusters, 36 ms reading 24 (typical) |
| Recall@10 against exact search, 221k real sentences, 432 clusters | 93.0% reading 16 (default), 95.5% reading 24 |
| Same, store grown in batches of 10,000 with a sleep after each | 93.9% reading 24 (95.2% for the store built at once) |
| Same at 1M memories (real sentences grown by blending), 1,753 clusters | 87.9% reading 24 in 7.0 ms, 92.9% reading 48 in 12.4 ms |
| Durable writes: waiting on each / grouped every 100 ms | 294 / 97,000 per second (74 ms to acknowledge) |
| Disk per memory over a simulated year | 2.4 KB with fading on, 2.3 KB off |
| Varvo's own RAM, 100,000 memories at rest | 0.9 MB of heap: index entries, word lists and the per-memory map stay on disk |
| kill -9 tests on APFS, ext4, XFS and btrfs | No acknowledged write lost, no change half applied |
| Random-damage tests: 4,000+ corrupted, truncated or extended files | No crash; a damaged cache file changes no recall result |

## See it working

`bench/demo/dashboard.html` opens in any browser. It shows one fictional user's eight sessions with an assistant, answered four ways: with no memory, with the whole history in the prompt (standard chat), with plain vector search, and with Varvo. For each it shows correctness, tokens, cost and answer time. It also shows what Varvo did with the memories (fading, an update, an untrusted web claim kept as a note, a deleted phone number gone from every file), and the same comparison at benchmark scale.

```bash
bench/.venv/bin/python bench/run.py demo        # rebuilds the dashboard from the recorded run: free
bench/.venv/bin/python bench/run.py demo live   # asks the model again (a paid model needs VARVO_PAID=yes)
```

On a conversation this short, every way with memory answers all 12 questions. The differences are in what each sends and keeps. The whole history sends three times Varvo's tokens, a gap that grows with every session (16× on LongMemEval). It also put the number the user asked to forget in front of the model in all 12 prompts; Varvo in none.

## What works today

- **Store:** checksummed append-only segments, crash recovery, a journal for every multi-file change, int8 embeddings (rotated first, so they lose less) or float16.
- **Write and recall:** placement by meaning, recall that fuses meaning and exact words (BM25), parallel per-cluster reads, a group-committed write path. A memory can stand for a file (an image, a video), recalled from text by its kind.
- **Facts that change:** keyed facts (`write_keyed`, or `key` on the MCP `remember` tool): a fact written with its subject and property replaces the memory holding them, with the old version archived and the trust rules applied, and no judge call.
- **Lookups:** by id, an older version from the archive, a tool cache (opt-in tools, reused for the same call until a file or tag it depends on changes), a model's answer reused only while every memory it came from is unchanged, a meter of what recall returned, what caches and helpers saved or spent, and how long recalls and sleeps took (`varvo meter`, or Prometheus text from `store.metrics()` and `varvo-mcp --http`'s `/metrics`), a session replayed in order, and a working-memory list (focus).
- **Context assembly:** one call returns a turn's context within a budget: the pinned memories first, in bytes that stay the same while they do (so a provider's prompt cache keeps hitting), then what recall finds.
- **Sleep (housekeeping):** fading, merging, cache expiry, compaction, cluster splits and merges, pointer repair. Cache files are rewritten only once enough new data makes it worth it, so disk writes stay a fixed multiple of the data.
- **Conformance kit:** `conformance/` holds segment files with known bytes and their expected decoded values, plus a second reader written from the spec alone that passes them.
- **Inspect CLI:** `varvo info`, `ls`, `search`, `show`, `export` (one JSON line per memory, embedding included) and `import`, `verify` (checks every file without changing anything), `forget` (delete with proof the text is gone), `repair` (rebuild every cache from the segments), `log` (an audit trail), `meter` (usage counters), `snapshot` (a consistent, incremental backup while the store runs, to a folder or S3) with `restore`, `archive-offload` and `archive-fetch` (old archive files kept in a folder or a bucket, read back when needed) and `set` (change a setting safely).
- **Skill:** `skills/varvo/` gives agents that load skills the same memory, through `scripts/memory.py`, which can also start a session from memory (`sessionstart`), keep each reply's messages (`stop`), keep a long tool output out of the prompt (`offload`) and a session before the harness compacts it (`precompact`).
- **MCP server:** `varvo-mcp`, so any MCP agent can use a store as its memory, with text embedded locally by fastembed and credentials masked before anything is written; over stdio, or over HTTP behind a token (`--http`) so agents on several machines share one store. The same tools in Python: `varvo.Memory.open(path)`, text in, no vectors to bring; with `keyer=` your model, it keys facts that change by itself.
- **Several programs on one store:** one owner writes, guests queue their writes, and a guest takes over if the owner dies.
- **Delete:** a memory is hidden at once, and its text is removed from every file at the next sleep.
- **Embedding model change:** every memory is re-embedded beside the old clusters, then switched over in one step.

**Not built yet:** prefetch hints, Windows. A store-wide commit log was measured and left out: with fading on, it saves no disk writes (see BENCHMARKS). Still to benchmark: the rest of MemoryAgentBench (its conflict split is measured), MemCut, MemPoison.

## Quick start (Rust)

Add `varvo-core` as a path dependency, then:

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

## Use it from any agent (MCP)

`varvo-mcp` gives Claude Code, Claude Desktop or any MCP client sixteen memory tools: `remember`, `remember_document` (split a long document into searchable parts), `remember_image` (with `--model jinaai/jina-clip-v1`: a screenshot or photo, found again from words), `recall`, `facts` (a subject's current keyed facts), `context`, `detail`, `related` (connected memories, several hops), `update`, `forget`, `state_get`, `state_put`, `brief`, `brief_sources` and `brief_put` (a project's summary to start a session from), `status` and `sleep`. It embeds text itself, on the CPU. You need Rust and Python 3.9+:

```bash
python3 -m venv .venv && .venv/bin/pip install "./crates/varvo-py[mcp]"
claude mcp add varvo -- "$PWD/.venv/bin/varvo-mcp" --store ~/.varvo/memory
```

Setup for Claude Desktop, the options and the tools: [`docs/guide/mcp.md`](docs/guide/mcp.md).

From Node.js or TypeScript, see [`docs/guide/node.md`](docs/guide/node.md). From LangChain or LlamaIndex, `adapters/` has a vector store for each: [`docs/guide/frameworks.md`](docs/guide/frameworks.md).

## Quick start (Python)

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

Varvo doesn't make embeddings or summaries itself: they come from models you choose, and the store records which embedding model placed each memory.

## Build and test

Recent stable Rust (developed on 1.100).

```bash
cargo build --release
cargo test                                      # unit, format and store tests
cargo test --release --test crash -- --ignored  # kill -9 crash tests
(cd crates/varvo-core && cargo test --features test-encrypt)  # the same tests, every store encrypted
```

On Linux the same commands work. To run them on Linux from a Mac, use Docker (start Colima first). The test files go on an ext4 volume:

```bash
docker run --rm -v "$PWD":/src:ro -v varvo-target:/target -v varvo-work:/work \
  -e CARGO_TARGET_DIR=/target -e TMPDIR=/work -w /src rust:1 \
  sh -c 'cargo test --release && cargo test --release --test crash -- --ignored'
```

**Filesystems.** Varvo needs only ordinary POSIX calls, so any local filesystem should work. The full test suite and the crash tests pass on APFS (macOS) and on ext4, XFS and btrfs (Linux). Untested: ZFS keeps its own cache instead of the page cache, so there Varvo's cache hints do nothing. Not supported: network filesystems (NFS, SMB), where file locks and syncs can't be relied on, and tmpfs, which loses everything at reboot.

Benchmarks and every other command: [`docs/guide/cli.md`](docs/guide/cli.md).

## Documentation

| Where | What |
| --- | --- |
| [`docs/guide/`](docs/guide/README.md) | The user guide: quickstart, concepts, API, commands, settings, running a store, troubleshooting |
| [`docs/SPEC.md`](docs/SPEC.md) | The format specification: byte layouts, operations, trust rules. The source of truth |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | How the implementation is put together |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | Every measurement, with its method |
| [`docs/THEORY.md`](docs/THEORY.md) | Claims about Varvo's behaviour, proved, open or refuted, each with its experiment |
| [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md) | What Varvo defends against (poisoning, crafted files, leaks, deletion) and what it doesn't |
| [`conformance/`](conformance/README.md) | Files with known bytes for checking other implementations of the format |
| [`SECURITY.md`](SECURITY.md) | How to report a vulnerability |
| [`CHANGELOG.md`](CHANGELOG.md) | What changed, with format changes listed apart |
| [`ROADMAP.md`](ROADMAP.md) | What comes next |
| [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) | How to take part |
| [`RELEASING.md`](RELEASING.md) | The release checklist |
| [`PROVENANCE.md`](PROVENANCE.md) | Where dependencies, data and models come from, and their licences |

Code lives in `crates/varvo-core` (the format and the store), `crates/varvo-cli` (the `varvo` command), `crates/varvo-py` (the Python package and MCP server), `crates/varvo-node` (the Node.js and TypeScript package), `crates/varvo-ffi` (a C ABI, `varvo.h`), `adapters/` (framework adapters) and `bench/` (benchmark scripts and results).

## License

Apache-2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Contributions are accepted under the same licence, with a sign-off on each commit (see [`CONTRIBUTING.md`](CONTRIBUTING.md)). The name "Varvo" is not licensed under Apache-2.0.
