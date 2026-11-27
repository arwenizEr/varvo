# Roadmap

Where Silt is going. The format is a draft (v0.1); everything here can change, and the spec (`docs/SPEC.md`) decides. What has shipped is in `CHANGELOG.md`.

## Now: finishing the draft format

- **Measured at 3 million memories** (BENCHMARKS, "Scale" and "RAM on open and during sleep"): an open peaks at 54.9 MB (262 MB before SPEC #155 and #156), a sleep at 107 MB; warm recall on a quiet machine takes 2.76 ms at 12 clusters. The sleep's peak grows with the memories written since the last sleep (about 150–220 bytes each), not with the store.

## Next: ready to use from other programs

- **A narrower write API:** the stable API is marked (`docs/guide/api.md`, "Stability"), but `Store::append` still writes raw records with no trust check.
- **Python wheels** for macOS (Apple silicon and Intel) and Linux, so `pip install` works without a Rust toolchain.
- **More adapters:** LangChain and LlamaIndex have one (`adapters/`); chat history and memory interfaces next, each a small package of its own. Importers from other memory tools through the `silt export` format.

## Later

- **Snapshots to object storage:** snapshots to a local folder are built (`store.snapshot`); S3 and the like, encrypted before upload, with one writer enforced, are next.
- **A cold tier** for the archive, on the same backends.
- **More bindings:** the last of the API in the Node package (writing to the tool cache, focus, rewrite on surprise, a helper model for fading, the meter) and more in the C ABI (`crates/silt-ffi`), and both published, with prebuilt binaries.
- **More benchmarks:** MemoryAgentBench (forgetting, conflicts), deleted facts that must stay unrecoverable, poisoning against the trust rules, and other memory systems as baselines.
- **A cost benchmark:** full context, plain vector search and Silt, with the same answering model and every cost counted.

## Ideas being tested

From `docs/THEORY.md`: 4-bit or RaBitQ codes with an exact rerank stopped by a proved rule; choosing the probe from the store's size (the clusters needed grow like a power of their number, measured); fading in order of recall probability times loss per byte saved.

## Settled by measurement

These were open questions, and the benchmarks answered them:

- int8 embeddings are the default: the same retrieval as float16 at half the bytes.
- Strength doesn't weigh in recall by default: it lowered retrieval at every weight tried.
- Fading needs a real summarizer: blind cutting loses facts, so without a helper model nothing fades.
