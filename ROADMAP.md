# Roadmap

Where Silt is going. The format is a draft (v0.1); everything here can change, and the spec (`docs/SPEC.md`) decides. What has shipped is in `CHANGELOG.md`.

## Now: finishing the draft format

- **Measured at 3 million memories** (BENCHMARKS, "Scale" and "RAM on open and during sleep"): an open peaks at 54.9 MB (262 MB before SPEC #155 and #156), a sleep at 107 MB; warm recall on a quiet machine takes 2.76 ms at 12 clusters. The sleep's peak grows with the memories written since the last sleep (about 150–220 bytes each), not with the store.

## Next: ready to use from other programs

- **A narrower write API:** the stable API is marked (`docs/guide/api.md`, "Stability"), but `Store::append` still writes raw records with no trust check.
- **Python wheels** for macOS (Apple silicon and Intel) and Linux, so `pip install` works without a Rust toolchain.

## Later

- **Snapshots to object storage:** snapshots to a local folder are built (`store.snapshot`); S3 and the like, encrypted before upload, with one writer enforced, are next.
- **A cold tier** for the archive, on the same backends.
- **More bindings:** more of the API in the C ABI (`crates/silt-ffi`); the Node and C packages published, with prebuilt binaries.
- **More benchmarks:** MemoryAgentBench (forgetting, conflicts), deleted facts that must stay unrecoverable, poisoning against the trust rules, and other memory systems as baselines.
- **A cost benchmark:** full context, plain vector search and Silt, with the same answering model and every cost counted.

## Settled by measurement

These were open questions, and the benchmarks answered them:

- int8 embeddings are the default: the same retrieval as float16 at half the bytes.
- Strength doesn't weigh in recall by default: it lowered retrieval at every weight tried.
- Fading needs a real summarizer: blind cutting loses facts, so without a helper model nothing fades.
- The fade order stays weakest first: under a loss in proportion to the bytes saved it is the optimal order, and on LoCoMo it beat fading long memories first (THEORY, Proposition 4).
- 1-bit codes for a first pass change no result but don't speed a warm recall, and a read path for them would still touch most pages (THEORY, Claim 1b).
- The probe a target recall needs grows ever more slowly in Silt's stores: about the square root of the clusters for plain k-means, and an exponent falling to 0.23 by 3M with spill pointers (THEORY, Conjecture 2).
