# Roadmap

Where Varvo is going. The format is a draft (v0.1); everything here can change, and the spec (`docs/SPEC.md`) decides. What has shipped is in `CHANGELOG.md`.

## Now: finishing the draft format

- **Measured at 3 million memories** (BENCHMARKS, "Scale" and "RAM on open and during sleep"): an open peaks at 54.9 MB (262 MB before SPEC #155 and #156), a sleep at 107 MB; warm recall on a quiet machine takes 2.76 ms at 12 clusters. The sleep's peak grows with the memories written since the last sleep (about 150–220 bytes each), not with the store.

## Next: ready to use from other programs

- **Publishing** the Python wheels to PyPI, and the crates and Node package: the wheels are built and checked (`crates/varvo-py/build-wheels.sh`); the release itself waits on the owner.

## Later

- **More benchmarks:** MemoryAgentBench's other splits (accurate retrieval, test-time learning, long-range understanding) and other memory systems as baselines; its conflict split is measured on a local model (BENCHMARKS, "MemoryAgentBench: facts that change"). Mem0 on a local model would take about 30 hours for LoCoMo on the M1. Deleted facts staying unrecoverable and poisoning against the trust rules are measured (BENCHMARKS, "Deleted means gone, and trust holds under attack").
- **A cost benchmark:** full context, plain vector search and Varvo, with the same answering model and every cost counted.
- **Multi-hop recall:** the walk (`facts_named_in`, on by default in MCP) lifts it from 33%, 13% and 9% at 6k, 32k and 262k facts; long chains in large stores still fail. Walking from the subjects the question names, taking the facts it asks about (SPEC #173, #174), gave 67%, 64% and 48% with English property stems; those were removed (#176), and without them a 9B model writing keys gives 65% at 6k and 59% at 32k, against 67% and 64%. Closing that gap without language rules is open, as are 262k and other languages. A small model writing keys puts the value as the subject too often. Next: links in place of word runs: a keyed fact whose value names another subject could store the link, making the walk exact. `varvo export --graph` and a skill (`skills/varvo`) have shipped.
- **Caches without vectors** (LEANN, MLSys): measured, not built. In the 221k store (665 MB) the embeddings are 13% (87 MB, int8, inside the records) and the vectors cache 15% at 4 bits (101 MB). LEANN's large savings come from graph indexes, which keep full-precision vectors and neighbour lists; Varvo keeps neither. Keeping no embeddings at all would save at most 28% here, but each recall would embed every candidate of the clusters it reads, about 6,000 texts: some 6 s with bge-small on a CPU. Only a static embedding model (a lookup table, tens of thousands of texts a second) could make that cheap, so this waits on that measurement (BENCHMARKS, "Static embedding models").
- **Keys from a model trained for it:** keyed facts take their keys from the caller's model; a small model adapted to write keys (a LoRA, trained on data apart from the benchmarks) could find more of the conflicts than the 83–90% a general 7B model finds.

## Settled by measurement

These were open questions, and the benchmarks answered them:

- An answer cache for questions put another way (`answer_get_like`) never served a wrong answer, but only 1.7% of reworded questions recall exactly the same memories, so it rarely fires; a looser sources rule needs its own wrong-answer test first.
- Keeping the last context's order (`recall.context_keep_order`, opt-in) lengthens the reusable prompt prefix from 0.02% to 4.5% on LoCoMo; consecutive contexts share too few memories for more.
- Capping the walk at the 5 nearest walked facts gives back single-hop (92% against 87% at 32k) but loses multi-hop (43% against 57%), so the walk stays uncapped.

- int8 embeddings are the default: the same retrieval as float16 at half the bytes.
- Strength doesn't weigh in recall by default: it lowered retrieval at every weight tried.
- Fading needs a real summarizer: blind cutting loses facts, so without a helper model nothing fades.
- The fade order stays weakest first: under a loss in proportion to the bytes saved it is the optimal order, and on LoCoMo it beat fading long memories first (THEORY, Proposition 4).
- 1-bit codes for a first pass change no result but don't speed a warm recall, and a read path for them would still touch most pages (THEORY, Claim 1b).
- The probe a target recall needs grows ever more slowly in Varvo's stores: about the square root of the clusters for plain k-means, and an exponent falling to 0.23 by 3M with spill pointers (THEORY, Conjecture 2).
