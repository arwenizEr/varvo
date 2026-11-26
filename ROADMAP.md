# Roadmap

Where Silt is going. The format is a draft (v0.1); everything here can change, and the spec (`docs/SPEC.md`) decides. What has shipped is in `CHANGELOG.md`.

## Now: finishing the draft format

- **Measure at 3 million memories:** recall quality and time are measured (see `docs/BENCHMARKS.md`, "Scale"). Still to do: RAM during sleep at 3M, and recall times on a quiet machine.

## Next: ready to use from other programs

- **Encryption at rest, the rest:** turning it on for an existing store, and the C ABI's calls for it. Rust, Python, MCP and the `silt` command have it; its cost is measured (BENCHMARKS, "What encryption costs").
- **A narrower write API:** the stable API is marked (`docs/guide/api.md`, "Stability"), but `Store::append` still writes raw records with no trust check.
- **Python wheels** for macOS (Apple silicon and Intel) and Linux, so `pip install` works without a Rust toolchain.
- **Adapters** for the agent frameworks most in use when they ship, each a small package of its own. Importers from other memory tools through the `silt export` format.

## Later

- **Snapshots to object storage:** snapshots to a local folder are built (`store.snapshot`); S3 and the like, encrypted before upload, with one writer enforced, are next.
- **A cold tier** for the archive, on the same backends.
- **More bindings:** the rest of the API in the Node package (`crates/silt-node` has the core calls now) and in the C ABI (`crates/silt-ffi`), and both published, with prebuilt binaries.
- **More benchmarks:** MemoryAgentBench (forgetting, conflicts), deleted facts that must stay unrecoverable, poisoning against the trust rules, and other memory systems as baselines.
- **A cost benchmark:** full context, plain vector search and Silt, with the same answering model and every cost counted.

## Settled by measurement

These were open questions, and the benchmarks answered them:

- int8 embeddings are the default: the same retrieval as float16 at half the bytes.
- Strength doesn't weigh in recall by default: it lowered retrieval at every weight tried.
- Fading needs a real summarizer: blind cutting loses facts, so without a helper model nothing fades.
