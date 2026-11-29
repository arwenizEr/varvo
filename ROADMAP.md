# Roadmap

Where Varvo is going. The format is a draft (v0.1); everything here can change, and the spec (`docs/SPEC.md`) decides. What has shipped is in `CHANGELOG.md`.

## Now: finishing the draft format

- **Measured at 3 million memories** (BENCHMARKS, "Scale" and "RAM on open and during sleep"): an open peaks at 54.9 MB (262 MB before SPEC #155 and #156), a sleep at 107 MB; warm recall on a quiet machine takes 2.76 ms at 12 clusters. The sleep's peak grows with the memories written since the last sleep (about 150–220 bytes each), not with the store.

## Next: ready to use from other programs

- **Publishing** the Python wheels to PyPI, and the crates and Node package: the wheels are built and checked (`crates/varvo-py/build-wheels.sh`); the release itself waits on the owner.

## Later

- **More benchmarks:** MemoryAgentBench's other splits (accurate retrieval, test-time learning, long-range understanding) and other memory systems as baselines; its conflict split is measured on a local model (BENCHMARKS, "MemoryAgentBench: facts that change"). Mem0 on a local model would take about 30 hours for LoCoMo on the M1. Deleted facts staying unrecoverable and poisoning against the trust rules are measured (BENCHMARKS, "Deleted means gone, and trust holds under attack").
- **A cost benchmark:** full context, plain vector search and Varvo, with the same answering model and every cost counted.
- **An answer cache for questions put another way:** the answer cache returns an answer only for the same question, and only while its sources are unchanged. A cue that means the same (its embedding close to the cached question's) should get the answer too, but only if recall for it finds the same sources, still unchanged: similarity alone can't tell that an answer still applies. To measure on reworded benchmark questions: hits, and wrong answers served.
- **Contexts with a longer reusable prefix:** a model server or provider reuses the work on a prompt's prefix only while its bytes repeat (vLLM keys each block by everything before it). The stable part (pins) repeats; the fresh part is reordered every turn. Keeping memories still relevant in their earlier order, new ones after them, would lengthen the reused prefix. To measure on LoCoMo conversations replayed turn by turn: prompt tokens reusable per turn, and answer accuracy.
- **Keyed facts as a graph:** keyed facts are already subject–property–value; storing the value as a link when it names another subject makes the walk exact (no word-run matching), and `varvo export --graph` (CSV, Cypher) with each fact's provenance would hand the graph to other tools. Docling Graph's typed entity schemas are the model to compare against.
- **A Varvo skill:** coding agents adopt skills (`SKILL.md`) about as often as MCP (9 and 8 of 11 harnesses, arXiv 2609.00006), and none of them retrieves code by embeddings; a skill that teaches an agent `varvo` and keyed facts, the deterministic lookups, fits how they work.
- **Multi-hop recall:** the walk (`facts_named_in`, on by default in MCP) lifted it to 65% at 6k facts and 57% at 32k, from 32% and 14%, but costs single facts up to 4 points at 32k, and long chains still fail. Next: walk only from the facts the question's own entities lead to, and links in place of word runs (above).
- **Caches without vectors:** in a 221k-memory store the rebuildable caches were 48% of the disk; 4-bit vectors files (the default since SPEC #168) took the vectors part from 184 to 101 MB. LEANN (MLSys) goes further, keeping a pruned graph and recomputing embeddings at search time; Varvo's core has no embedder, but `Memory` does, so clusters rarely read could keep no vectors section and embed when read. Not measured yet.
- **Keys from a model trained for it:** keyed facts take their keys from the caller's model; a small model adapted to write keys (a LoRA, trained on data apart from the benchmarks) could find more of the conflicts than the 83–90% a general 7B model finds.

## Settled by measurement

These were open questions, and the benchmarks answered them:

- int8 embeddings are the default: the same retrieval as float16 at half the bytes.
- Strength doesn't weigh in recall by default: it lowered retrieval at every weight tried.
- Fading needs a real summarizer: blind cutting loses facts, so without a helper model nothing fades.
- The fade order stays weakest first: under a loss in proportion to the bytes saved it is the optimal order, and on LoCoMo it beat fading long memories first (THEORY, Proposition 4).
- 1-bit codes for a first pass change no result but don't speed a warm recall, and a read path for them would still touch most pages (THEORY, Claim 1b).
- The probe a target recall needs grows ever more slowly in Varvo's stores: about the square root of the clusters for plain k-means, and an exponent falling to 0.23 by 3M with spill pointers (THEORY, Conjecture 2).
