# Roadmap

Where Silt is going. The format is a draft (v0.1); everything here can change, and the spec (`docs/SPEC.md`) decides. What has shipped is in `CHANGELOG.md`.

## Now: finishing the draft format

- **Measure at 3 million memories.** Recall quality and time, and RAM during sleep. Today's numbers go up to 1 million.
- **Bound the first sleep after an open.** It checks every memory's pointers, and its plan still grows with the store (about 150 bytes per memory).
- **Finish the conformance kit:** every file type has a case now; still to come is a whole store, with an unapplied transaction and a guest inbox, and its expected state after open.

## Next: ready to use from other programs

- **A small, stable public API:** open, write, recall, detail, the caches, replay, forget, sleep, close. Everything else becomes private.
- **Python wheels** for macOS (Apple silicon and Intel) and Linux, so `pip install` works without a Rust toolchain.
- **Adapters** for the agent frameworks most in use when they ship, each a small package of its own. Importers from other memory tools through the `silt export` format.
- **A versioning policy** in the spec: what "draft" and "1.0" promise, and that a 1.x reader reads every 1.x store.

## Later

- **Encryption at rest:** designed (see `docs/SPEC.md`, "Encryption at rest"), to be built. v0.1's headers already leave room for it, and a v0.1 reader refuses an encrypted file instead of misreading it.
- **Snapshots for agents in sandboxes:** consistent copies to a folder or object storage, incremental, encrypted before upload, one writer enforced.
- **A cold tier** for the archive, on the same backends.
- **More bindings:** a TypeScript package and a C ABI.
- **A cost benchmark:** full context, plain vector search and Silt, with the same answering model and every cost counted.

## Settled by measurement

These were open questions, and the benchmarks answered them:

- int8 embeddings are the default: the same retrieval as float16 at half the bytes.
- Strength doesn't weigh in recall by default: it lowered retrieval at every weight tried.
- Fading needs a real summarizer: blind cutting loses facts, so without a helper model nothing fades.
