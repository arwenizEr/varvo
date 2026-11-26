# Provenance

Where everything in this repository that wasn't written for it comes from.

## Code

No code was copied from other projects. Silt's code depends on these crates, fetched by Cargo and not stored here:

- **Direct:** `argon2`, `chacha20poly1305`, `crc32c`, `getrandom`, `half`, `hkdf`, `libc`, `pyo3`, `serde`, `serde_json`, `sha2`, `uuid`, `zeroize`, `zstd`. The five cryptography crates (Argon2, XChaCha20-Poly1305, HKDF, the random source, key zeroing) are from the RustCrypto project and rust-random.
- **With their dependencies,** 83 crates, under these licences (from `cargo metadata`, 2026-11-26): MIT or Apache-2.0 (68), MIT (3), MIT, Apache-2.0 or LGPL-2.1-or-later (2), Apache-2.0 with the LLVM exception, Apache-2.0 or MIT (2), BSD-2-Clause, Apache-2.0 or MIT (2), BSD-3-Clause (2), Unlicense or MIT (1), Apache-2.0 with the LLVM exception (1), MIT or Apache-2.0 and Unicode-3.0 (1), BSD-3-Clause and BSD-2-Clause (1).

All allow use in Apache-2.0 software, Silt's licence. Run `cargo metadata --format-version 1` for the current list.

## Data and models

The benchmarks download these at run time into `bench/data/`, which is not committed. Nothing from them is redistributed, except numbers measured on them in `bench/results/` and `docs/BENCHMARKS.md`. Each has its own terms; see its source.

| What | Source | Used by |
| --- | --- | --- |
| BEIR datasets (FiQA, NFCorpus, SciFact, TREC-COVID) | `https://huggingface.co/datasets/BeIR/` | `bench/domains.py` |
| LongMemEval (S and M, cleaned) and its evaluation script | `https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned`, `https://github.com/xiaowu0162/LongMemEval` | `bench/answer.py`, `bench/lme_m.py`, `bench/demo.py` |
| LoCoMo | `https://github.com/snap-research/locomo` | `bench/retrieval.py`, `bench/answer.py`, `bench/demo.py` |
| NLTK corpora (sentences for the recall benchmark) | `https://www.nltk.org/nltk_data/` | `bench/retrieval.py` |
| Embedding models: bge-small-en-v1.5, bge-large-en-v1.5, e5-base-v2, all-mpnet-base-v2 | Hugging Face: `BAAI/`, `intfloat/`, `sentence-transformers/` | the benchmarks; the MCP server uses bge-small by default |
| Cross-encoders: ms-marco-MiniLM-L-6-v2, bge-reranker-base | Hugging Face, through fastembed | `silt-mcp --rerank`, the reranking measurement |

The demo in `bench/demo/` uses one fictional user, written for this repository.
