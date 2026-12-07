# Roadmap

Where Varvo is going. The format is a draft (v0.1); everything here can change, and the spec (`docs/SPEC.md`) decides. What has shipped is in `CHANGELOG.md`.

## Now: finishing the draft format

- **Measured at 3 million memories** (BENCHMARKS, "Scale" and "RAM on open and during sleep"): an open peaks at 54.9 MB (262 MB before SPEC #155 and #156), a sleep at 107 MB; warm recall on a quiet machine takes 2.76 ms at 12 clusters. The sleep's peak grows with the memories written since the last sleep (about 150–220 bytes each), not with the store.

## Next: ready to use from other programs

- **Publishing** the Python wheels to PyPI, and the crates and Node package: the wheels are built and checked (`crates/varvo-py/build-wheels.sh`); the release itself waits on the owner.

## Later

- **More benchmarks:** MemoryAgentBench's accurate retrieval is measured (RULER-QA: level with plain vector search, BENCHMARKS, "MemoryAgentBench: accurate retrieval"); its EventQA task, test-time learning and long-range understanding remain, as do other memory systems as baselines (LongMemOS's published FactConsolidation results are in BENCHMARKS: 10% multi-hop at 262k against 40% to 48% for the walk).
- **Tokens and time** are measured on the local model (BENCHMARKS, "Tokens and time"): 17 times fewer tokens and 3.3 times faster than the whole history, the same as plain vector search.
- **Multi-hop recall:** the walk (`facts_named_in`, on by default in MCP) lifts it from 33%, 13% and 9% at 6k, 32k and 262k facts; long chains in large stores still fail. Walking from the subjects the question names, taking the facts it asks about (SPEC #173, #174), gave 67%, 64% and 48% with English property stems; those were removed (#176), and without them a 9B model writing keys gives 65% at 6k and 59% at 32k, against 67% and 64%. Checking a held key before it merges (#177) closed the single-hop gap (92% at 6k and 32k, as with the English rules) and gave 61% multi-hop at 32k; the rest of the multi-hop gap is open, as is 262k. **Other languages** (BENCHMARKS, "MemoryAgentBench in other languages"): keyed facts help single-hop in Turkish and Chinese as in English; the walk needed names found in Turkish (endings after an apostrophe, #181, #182: multi-hop 15% to 30%) and in Chinese (no spaces, #179), against 68% in English. With a Chinese translation that keeps names (Qwen3.5-9B), keyed facts gave 73% single-hop against 61%, but the walk only 25% multi-hop and it cost single-hop 14 points; keys merged 57 of 157 conflicts. Next: why Chinese keys merge so few conflicts and why the walk brings so much there; keys whose subject is the holder in Turkish too. Resolving a new key now takes one call for its candidates and one to confirm (#183): 4.3 times fewer calls, the same answers. A small model writing keys puts the value as the subject too often. Next: links in place of word runs: a keyed fact whose value names another subject could store the link, making the walk exact. `varvo export --graph` and a skill (`skills/varvo`) have shipped.
- **A memory's KV cache** (SPEC #184): keep each memory's keys and values computed once, so a context is loaded instead of computed again for every question. To measure first, on the local model: time to the first token, answers when memories computed apart are joined, and the bytes a memory takes with its KV quantized.
- **Caches without vectors** (LEANN, MLSys): measured, not built. In the 221k store (665 MB) the embeddings are 13% (87 MB, int8, inside the records) and the vectors cache 15% at 4 bits (101 MB). LEANN's large savings come from graph indexes, which keep full-precision vectors and neighbour lists; Varvo keeps neither. Keeping no embeddings at all would save at most 28% here, but each recall would embed every candidate of the clusters it reads, about 6,000 texts: some 6 s with bge-small on a CPU. Only a static embedding model could make that cheap, and now one does: blink-8M embeds about 526,000 texts a second on the M1 CPU, so 6,000 candidates take about 12 ms, though it finds less than bge-small (BENCHMARKS, "Static embedding models"). Next: recall with no stored embeddings, embedding the read clusters\' texts with blink, against today\'s recall.
- **Saying "not in memory":** measured with no answering model (BENCHMARKS, "Reranking and a gate on agent memory"). On LongMemEval-S, a reranker over the 50 nearest rounds put the evidence in the top 5 for 98.3% of answerable questions (95.3% by meaning alone), but a floor on the best score is no gate: keeping 95% of answerable questions, it stops 27% of the 30 abstention questions. Next: the reranker with Varvo's own recall and an answering model, scored on answers; and a gate asked of the model itself (does this context answer the question?) against the reader's own abstention.
- **Images and video as memories:** open-weight embedders now put text, images and video in one space (Mistral Multimodal Embed 1B: Apache 2.0, 1,024 dimensions), so a text cue could recall a screenshot or a clip. A store already holds any embedding of its fixed size; what's missing is a memory whose body points to a file, and a benchmark. Parsing documents with tables and equations (RAG-Anything: MinerU and a vision model into a graph) stays the caller's job: its text goes in through `remember_document`.
- **Hooks for agent harnesses:** harnesses (Pi, Hermes, OpenClaw, OpenCode) compact old turns into a summary and keep large tool output on disk with only its tail in the prompt. The skill's script now does both with Varvo (`offload`, and `precompact` as a PreCompact hook; guide, "As a skill"); still to measure: the tokens saved and the details recalled after a compaction on real sessions.
- **Keys from a model trained for it:** measured, not adopted. A LoRA on a 1.5B model, trained on data written apart from the benchmarks, gained 11 to 13 points over the untrained model but stayed 27 under a 9B on multi-hop (BENCHMARKS, "A small model trained to write keys"). Next would be a larger base model or more data.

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
