# Command line

Varvo is a library with two commands: `varvo`, to look inside a store (below), and `varvo-mcp`, the MCP server (see [MCP server](mcp.md)). The rest of this page is the commands for building, testing and benchmarking. Run them from the repository folder.

## `varvo`: look inside a store

Build it with `cargo build --release`; the binary is `target/release/varvo`. Memory text is printed with control characters replaced by spaces, so a memory can't send escape codes to your terminal.

**An encrypted store** is read with its key from the environment: `VARVO_PASSPHRASE`, or `VARVO_KEY_FILE` (a file of 32 raw bytes or 64 hex digits). Without it, every command but `meter` stops and says so; `verify` and `log` need it too, since they decode the files.

Flags and arguments are checked: a flag the command doesn't take, a value that isn't a whole number (`--max-trust zero`) or one argument too many stops the command with exit code 2 and changes nothing. A flag's value goes after a space or an `=`: `--k 5` and `--k=5` are the same.

Every command but `verify` and `repair` opens the store with `Store::join`: as a guest if another program has it open, otherwise as its owner, which runs recovery like any open. `search` is a recall, so the memories it returns count as used.

| Command | What it does |
| --- | --- |
| `varvo info <store>` | Format version, model, who owns it, memories by class, level and trust, disk use, the agent clock |
| `varvo ls <store> [--limit N]` | One line per live memory: id, class, level, trust, the start of its text |
| `varvo search <store> <words...> [--k N]` | Exact-word search (the command has no embedding model) |
| `varvo show <store> <id>` | One memory in full: class, level, trust, importance, source, provenance, uses, session, `keep` strings, text |
| `varvo export <store>` | Every live memory as one JSON object per line, all its fields included: a plain-text copy you own. Each line has `id`, `class`, `level`, `trust`, `source`, `importance`, `session`, `created_at`, `access_count`, `provenance`, `keep`, `text`, `links`, `sources`, `terms` (entities, scopes, tags), `cache_key`, `expires_at`, `media` (the file it stands for, or null), `model` and `embedding` |
| `varvo export <store> --graph [--cypher]` | The keyed facts as a graph: one CSV row per fact (`subject`, `property`, `text`, `id`, and `names`, the subjects of other keyed facts its text names, joined by `;`), or with `--cypher` one Cypher statement per fact that merges its subject, the fact and an edge to each subject it names, for a graph database. Each fact keeps its id, so it points back to the memory |
| `varvo import <store> <file.jsonl> [--max-trust N]` | Writes every memory of an export file into the store, with new ids; links and sources between imported memories point to the new ones. Entities, scopes, briefs, named state and cached results come along; expired cache results are skipped. Refuses a file whose embeddings came from another model, since the command has no model to embed with. `--max-trust N` lowers every memory's trust to at most N: use 0 for a file from someone else. Every line is checked before any is written, so a bad line (not JSON, another model, an unknown class or source) imports nothing; a line refused by a trust rule is skipped and counted |
| `varvo verify <store>` | Checks every segment, cache, locator, archive file, offloaded-archive stub (it says where the copy is; the copy itself isn't fetched) and the `MANIFEST` without opening the store, so it changes nothing. A torn tail (a crash's unfinished write) is reported and is not damage; a bad record with good ones after it is. Exits with 1 if anything is damaged |
| `varvo log <store> [--limit N]` | An audit trail, oldest first: every write (memory, source, trust, level, provenance, the start of its text) and every delete the segments hold. Read-only, like `verify`. Compaction drops replaced records (their old versions stay in the archive), so it shows what the store holds now, not every write it ever took; notes and uses, which carry the agent clock, are left out |
| `varvo forget <store> <id>` | Deletes a memory and purges it at once (a sleep that fades nothing), then checks that its text is in no file of the store, and says so. If another program owns the store, the delete is queued and the owner's next sleep purges it |
| `varvo snapshot <store> <folder>` | A consistent copy of the store into `folder`, which is itself a store; again into the same folder, only what changed is copied. As a guest (another program owns the store) it is refused: take the snapshot in the owner |
| `varvo snapshot <store> s3://bucket/prefix` | The same, to S3 or any service that speaks its API, incrementally, with one writer per prefix: see [Snapshots to object storage](operations.md#snapshots-to-object-storage). Keys from `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` (`AWS_SESSION_TOKEN`, `AWS_REGION`, `VARVO_S3_ENDPOINT` if needed) |
| `varvo restore s3://bucket/prefix <new-folder>` | Downloads the snapshot there into a new folder, which is a store; this copy is then the one that may push to that prefix next |
| `varvo archive-offload <store> <folder or s3://bucket/prefix>` | Moves every archive file but the newest there, leaving a stub for each; any command then reads them back from where the stub says. See [Offloading the archive](operations.md#offloading-the-archive) |
| `varvo archive-fetch <store>` | Brings every offloaded archive file back into the store and removes the copies |
| `varvo set <store> <setting> <value>` | Changes one setting in `MANIFEST` by its dotted path, for example `cost.input_per_million_tokens 3.0` or `cache.tools.search '{"version":"1","ttl_seconds":3600}'`. Refuses while another program has the store open, refuses the store's identity (format, id, embedding model) and unknown settings, and checks the new manifest before writing it |
| `varvo meter <store> [--prometheus]` | The store's usage counters, summed over every program that used it: recalls and the tokens they returned, cache hits and misses, contexts and stable-prefix reuse, helper-model calls and tokens, memories written and deleted, sleeps, and recall and sleep times; with amounts only if `MANIFEST` sets prices. Reads the meter files without opening the store. `--prometheus` prints them in Prometheus' text format instead (no gauges: those need the store open, as `varvo-mcp --http` serves them at `/metrics`) |
| `varvo change-key <store>` | Wraps an encrypted store's data key with a new key: the old one from `VARVO_PASSPHRASE` or `VARVO_KEY_FILE`, the new one from `VARVO_NEW_PASSPHRASE` or `VARVO_NEW_KEY_FILE` (named by `VARVO_NEW_KEY_ID`). Only `MANIFEST` and its copy change; the old key stops working. Refuses while another program has the store open |
| `varvo encrypt <store> <new-folder>` | Copies a plain store into a new folder as an encrypted one, with the key in `VARVO_NEW_PASSPHRASE` or `VARVO_NEW_KEY_FILE`. Every memory keeps its id; the plain store is left as it was, for you to delete once you have checked the copy. Refuses while another program has the store open |
| `varvo migrate <silt-store> <new-folder>` | Copies a store made under Varvo's first name, Silt, into a new folder in Varvo's format. An encrypted one needs its key in `VARVO_PASSPHRASE` or `VARVO_KEY_FILE`, and the copy opens with the same key. Every memory keeps its id; named states, keyed facts, cached answers and tool results are all found again. The Silt store is left as it was, for you to delete once you have checked the copy. Refuses while another program has the store open |
| `varvo repair <store>` | Rebuilds every cache (each cluster's `cache.vv`, the centroids, the locator, `words.vv`, `places.vv`) from the segments and the archive. Refuses while another program has the store open |

```bash
varvo info ~/.varvo/memory
varvo search ~/.varvo/memory vault code --k 3
varvo export ~/.varvo/memory > memory.jsonl
varvo import ~/new-store memory.jsonl          # "imported 1203 memories"
varvo verify ~/.varvo/memory          # "66 files checked, 0 damaged"
varvo forget ~/.varvo/memory 01a2131c87287ad2b4cd8d50bc91ca95   # "deleted and purged (1 removed): its text is in no file of the store"
varvo repair ~/.varvo/memory          # "rebuilt 34 cache files from the segments: 1203 memories"
varvo set ~/.varvo/memory recall.meaning_weight 0.5   # "recall.meaning_weight = 0.5"
varvo meter ~/.varvo/memory           # "recalls  412 ... tokens_returned  51230 ... recall cost  no price set"
varvo meter ~/.varvo/memory --prometheus   # "varvo_recalls_total 412 ... varvo_recall_seconds_bucket{le=\"0.0025\"} 380 ..."
VARVO_PASSPHRASE='my phrase' varvo ls ~/.varvo/secret   # an encrypted store
VARVO_PASSPHRASE='my phrase' VARVO_NEW_KEY_FILE=~/.varvo/key varvo change-key ~/.varvo/secret   # "key changed: ..."
VARVO_NEW_PASSPHRASE='my phrase' varvo encrypt ~/.varvo/memory ~/.varvo/sealed   # "encrypted copy in ...: 1203 memories, ..."
varvo migrate ~/.silt/memory ~/.varvo/memory   # "migrated into ...: 1203 memories, ..., 41 keys computed again"
```

Variables named `SILT_*` (from Varvo's first name) are still read when the `VARVO_*` one isn't set.

## Build

```bash
cargo build --release
```

Builds the `varvo-core` library. The Python binding is built separately (see below).

## Tests

```bash
cargo test
```

Runs the format, store, recall, writer, journal, sleep and maintenance tests (about a minute).

```bash
cd crates/varvo-core && cargo test --features test-encrypt
```

Runs the same tests with every store they create encrypted, using a fixed test key. It checks that encryption changes no behavior. The feature is for tests only: never build a real program with it.

## Conformance kit

```bash
cargo test --test conformance        # the Rust implementation against conformance/
python3 conformance/check.py         # a second reader, written from the spec alone
```

`conformance/` holds segment files with known bytes and the values a reader must decode from them, for anyone writing their own implementation (see `conformance/README.md`).

## Fuzzing

```bash
cargo test --release --test fuzz                                  # a short pass (20,000 inputs)
FUZZ_SECS=600 cargo test --release --test fuzz -- --ignored       # as long as you ask
```

Mutates the files of a real store (segments, caches, locator files, archive, journal, `MANIFEST`), recomputes their checksums as someone crafting a file would, and feeds them to every decoder. It fails on any panic, or any single allocation over 256 MiB, and saves the input that caused it.

## Python tests

```bash
bench/.venv/bin/python bench/tests/test_binding.py   # the binding's lookups, rewrite and fading
bench/.venv/bin/python bench/tests/test_mcp.py       # the MCP server's tools, through the MCP layer
bench/.venv/bin/python bench/tests/test_encryption.py  # encrypted stores from Python and the MCP server
bench/.venv/bin/python bench/tests/test_importers.py   # memories from Mem0, ChatGPT and Claude exports, plain records
bench/.venv/bin/python bench/tests/test_docs.py      # every whole example in README.md and docs/guide runs and prints what its comments say
```

The Node package has its own (`cd crates/varvo-node && npm test && npm run typecheck`, after `npm run build`; see [Node.js and TypeScript](node.md)).

Each prints `ok`. The MCP test needs the `mcp` extra installed and uses a stand-in embedder, so it downloads no model.

## Crash tests

```bash
cargo test --release --test crash -- --ignored
```

Kills a writing process at random 30 times per test, during writes, during rewrites and during sleep, and checks after every reopen that nothing acknowledged was lost or left half-done. Takes about a minute.

## Tests on Linux from a Mac

```bash
colima start
docker run --rm -v "$PWD":/src:ro -v varvo-target:/target -v varvo-work:/work \
  -e CARGO_TARGET_DIR=/target -e TMPDIR=/work -w /src rust:1 \
  sh -c 'cargo test --release && cargo test --release --test crash -- --ignored'
colima stop
```

Runs every test, crash tests included, on Linux in Docker, with test files on an ext4 volume.

## Python wheels

```bash
crates/varvo-py/build-wheels.sh
```

Builds the `varvo` wheels into `target/wheels`: macOS universal2 (Intel and Apple silicon) on this Mac, and Linux x86_64 and aarch64 (manylinux2014) in maturin's Docker image. Each wheel is abi3, so one serves every Python from 3.9. Needs maturin, rustup and Docker. The Linux ones were checked in a clean `python:3.9-slim` container on both machines.

## Python binding

```bash
(cd crates/varvo-py && VIRTUAL_ENV=../../bench/.venv ../../bench/.venv/bin/maturin develop --release)
```

Builds and installs the `varvo` module into the benchmark environment. Setting up that environment: [`bench/README.md`](../../bench/README.md).

## Benchmarks

Each writes its result to `bench/results/<name>_<date>.json`, with the machine it ran on.

### `fsync`: the cost of a durable write

```bash
python3 bench/run.py fsync 5
```

Writes per second with plain `fsync` and with `F_FULLFSYNC`, per write and grouped every 100 ms, 5 seconds per mode.

### `writes`: write speed through the store

```bash
python3 bench/run.py writes 5
```

Writes per second and time to acknowledgment, for a durable sync per write and for group commits of 10 and 100 ms.

### `recall`: finding the true nearest neighbours

```bash
bench/.venv/bin/python bench/run.py recall
sudo -v && bench/.venv/bin/python bench/run.py recall --cold
```

Recall@10 against exact search and recall time, for 1 to 32 clusters read, on 221k real sentences embedded with bge-small-en-v1.5. `--cold` also empties the page cache before each of 30 queries (needs `sudo` in the same shell).

### `grow`: a store grown by splitting alone

```bash
bench/.venv/bin/python bench/run.py grow 2000
```

Writes the 221k sentences in batches of 2,000 with a sleep after each, so clusters only appear by splitting, and compares recall@10 with a k-means store at 12, 24 and 32 clusters. Takes about an hour.

### `year`: disk use over a simulated year

```bash
python3 bench/run.py year 365
```

Simulates 365 active days (50 writes, 20 recalls, 4 agent hours and a sleep per day), once with decay on and once with nothing fading, and reports the bytes in clusters, archive and journal every 30 days.

### `guests`: what guests' writes cost the owner's recall

```bash
python3 bench/run.py guests 20000
```

Loads 20,000 memories, then has 4 guests write as fast as they can, pausing every 50 ms, and compares the owner's recall time while they write and while they pause. A control repeats this with the 4 guests writing to a second store instead.

### `longmemeval` and `locomo_qa`: answer accuracy with an LLM

```bash
bench/.venv/bin/python bench/run.py longmemeval varvo,rag 500 20
bench/.venv/bin/python bench/run.py locomo_qa varvo,rag,full 600 20
```

The arguments are the systems to compare, how many questions to use, and how many memories to recall:
- `varvo`: a Varvo store;
- `rag`: plain vector search;
- `full`: the whole chat history in the prompt.

A local model answers from what was recalled, and judges the answers with LongMemEval's own prompts. Questions are sampled evenly across question types. Each question's answer and verdict is saved in `bench/data/longmemeval/details_*.json`.

### Local models

Every benchmark that asks a model runs it locally and free, with MLX on Apple silicon:

```bash
VARVO_LLM=mlx:mlx-community/Qwen2.5-7B-Instruct-4bit bench/.venv/bin/python bench/run.py mab 6k sh,mh
touch bench/data/STOP     # ends the running benchmark cleanly
```

- `VARVO_LLM` names the model (default `mlx:mlx-community/Qwen2.5-7B-Instruct-4bit`); `VARVO_KEY_LLM` names another for writing keys, and `repo@folder` loads a LoRA adapter. A paid model is refused unless `VARVO_PAID=yes` is set too.
- One process runs a model at a time; a second is refused. A model loads only with 55% of memory free, and a run stops itself below 10%. On a 16 GB Mac, two models at once can freeze the machine.
- To stop a run, create `bench/data/STOP` rather than killing it: a process killed in the middle of GPU work can keep its memory.
- Answers are cached in `bench/data/llm_cache`, so a stopped run resumes where it was. `VARVO_LLM_CACHE=off` answers afresh, for timing.
- Stores a run builds are removed when it ends.

### `demo`: Varvo against standard AI use, with a dashboard

```bash
bench/.venv/bin/python bench/run.py demo        # free: replays the recorded answers
bench/.venv/bin/python bench/run.py demo live   # asks the model again (a paid model needs VARVO_PAID=yes)
```

It replays one fictional conversation (`bench/demo/scenario.json`: eight sessions, twelve questions) into a Varvo store. The demo agent recalls before each of the user's messages, as a real agent would. It rewrites the memory she updates, checks a web claim against what it knows, and deletes the number she asks it to forget. Then each question is answered four ways: with no memory, with the whole history in the prompt, with plain vector search, and with Varvo.

`live` asks the model for every answer and summary, and judges the answers with LongMemEval's prompts. It records everything in `bench/demo/recorded.json`. Without `live`, the recorded run is replayed, so the numbers stay the same and nothing is spent. Both write `bench/results/demo_<date>.json` and `bench/demo/dashboard.html`, a single page that opens straight from disk.

### `lme_m`: LongMemEval-M retrieval, all 500 questions

```bash
bench/.venv/bin/python bench/run.py lme_m
```

The same check as LongMemEval-S retrieval: are a question's answer sessions in Varvo's top 5 / 10, and plain vector search's? It runs over the M set's much longer histories. It streams the 2.7 GB file once and embeds its 1.23 million unique rounds once. That takes about 13 hours on an M1, and an interrupted run resumes where it stopped. No LLM is asked.

### `domains`: four embedding models across four industries

```bash
bench/.venv/bin/python bench/run.py domains download   # the datasets and models only, no GPU work
bench/.venv/bin/python bench/run.py domains            # all 16 runs; or name datasets: domains fiqa scifact
```

It runs four embedding models on four BEIR datasets, each with relevance judgements:
- **Models:** bge-small-en-v1.5 (384 dims), e5-base-v2 (768), all-mpnet-base-v2 (768), bge-large-en-v1.5 (1024).
- **Datasets:** FiQA (finance), NFCorpus (medicine), SciFact (science), TREC-COVID (health research).

For each it reports nDCG@10 and recall@100 for three systems: exact vector search, Varvo by meaning only, and Varvo as it ships, with meaning fused with keywords. Embeddings run locally and are cached, so a run resumes where it stopped. No API is called.

### `scale`: recall as the store grows

```bash
bench/.venv/bin/python bench/run.py scale 220910 1000000 3000000
```

Recall@10 against exact search, and recall time, at each store size and 1, 12, 24 and 48 clusters read. The 221k real sentence embeddings are grown by blending each with one of its 50 nearest real neighbours plus slight noise, with a sleep after every 50,000 writes, as a growing store would have. No GPU: the embeddings are already cached.

### `theory`: experiments behind docs/THEORY.md

```bash
bench/.venv/bin/python bench/run.py theory estimators   # compressed codes, exact rerank, the stopping rule
bench/.venv/bin/python bench/run.py theory probes       # clusters read for a target recall as clusters grow
bench/.venv/bin/python bench/run.py theory cache        # LRU, CLOCK and 2Q over traces of recall's reads
bench/.venv/bin/python bench/run.py theory fade_uses 0,1,2 10   # count every returned memory as a use, or only the used ones
```

Each runs in minutes on the 221k cached embeddings, without the store. Each writes `bench/results/theory_<date>.json`: rename it per experiment, as the results folder does.

### `encryption`: what encryption at rest costs

```bash
bench/.venv/bin/python bench/run.py encryption
```

Loads the 221k real sentences into a plain store and an encrypted one (a passphrase), then compares load time, disk, open time, and recall@10 and recall time at 12 and 24 clusters read. About 10 minutes on an M1; no GPU.

### `locomo`: finding the turns that answer a question

```bash
bench/.venv/bin/python bench/run.py locomo
```

The share of answer turns found in the top 10 on LoCoMo, for keyword-only, meaning-only and fused ranking at every `meaning_weight` from 0 to 1.

### More benchmarks

Each takes the arguments shown; [BENCHMARKS](../BENCHMARKS.md) has the method and results.

| Command | What it measures |
| --- | --- |
| `mab 6k sh,mh varvo_key,varvo_key_qlib` | MemoryAgentBench, facts that change: keyed facts and the walk; sizes `6k`, `32k`, `262k` |
| `mab_chains 32k [varvo_key_qlib]` | Where a run's missed multi-hop questions break: the answer in the prompt, or reachable by exact subject links within 3 and 4 hops (`varvo_key_qlib4` is the four-hop walk) |
| `key_agreement 6k zh` | For the facts whose first English keys are equal, the keys the key model writes for their translations (`zh`, `tr`): equal, differing in the property, or in the subject, and why (from the model cache) |
| `alias_fuzzy 6k zh,tr` | A fuzzy alias tier (Jaccard of character 3-grams, Graphiti's length and entropy guard) over the keys of `key_agreement`: of the differing subjects whose facts share an English subject, how many it joins at several thresholds, and how many subjects it joins wrongly. No model; keys from the cache |
| `walk_cost 6k en,tr,zh` | Single-hop over keyed facts with and without the walk, per language: how many walked facts restate a recalled one, where the wrong answers came from, and the answers split by whether recall already held two facts with one English key |
| `merge_misses 6k zh` | For the facts whose first English keys are equal, where the later one's resolution went in the translated store: the same first key, the earlier fact not among `resolve_key`'s candidates, among them but not picked, picked but not confirmed, or merged (from the model cache) |
| `confirm_prompts 6k en,tr,zh` | `resolve_key`'s one-fact question before SPEC #187 ("no longer true") against its question now, asked about pairs that should merge and pairs that should not; counts the yes answers |
| `images` | A text cue recalling a picture: Flickr30k's 1k test images embedded by CLIP ViT-B/32, recalled from their captions by exact search and by Varvo stores (int8, float16), then in stores that also hold text memories (downloads the set and the model once) |
| `image_models` | The text and image model pairs fastembed runs on the CPU (CLIP ViT-B/32, nomic v1.5, jina-clip-v1) on Flickr30k's 1k pictures from their captions, then jina-clip-v1 against bge-small as a text model on SciFact and NFCorpus: which `--model` the MCP server should take to remember pictures |
| `lme_sessions [n] [depth]` | LongMemEval-S retrieval counted by session, as the benchmark's own protocol and other memory systems report it: recall_any, recall_all and found at 5 and 10 sessions, for Varvo and exact search, from the first `depth` (100) recalled rounds. No model answers |
| `session_context [n] [k]` | Contexts by session scored on answers: LongMemEval-S's 30 abstention and `n` answerable questions, Varvo's `k` rounds in rank order against each recalled round with its neighbours and against whole sessions, each grouped by session in date order within the same budget; the local reader answers and LongMemEval's judge scores |
| `lme_mmr [lambdas] [depth]` | Diversity in the top k: Varvo's top `depth` rounds reordered by maximal marginal relevance at each λ, counted by session as in `lme_sessions`, for all answerable and for multi-session questions |
| `lme_windows [slack]` | LongMemEval-S questions naming a time: how many dateparser reads as a date relative to the question, and whether every evidence session falls in that window, less `slack` days (7). Needs `pip install dateparser`; no model |
| `keys_add` | Whether a keyer merges facts that add: LongMemEval-S evidence turns written through a keyed `varvo.Memory` (key model `VARVO_KEY_LLM`), "how many" questions (each turn adds an item) against knowledge updates (a later turn replaces); turns written, memories left, merges by the one-change shortcut |
| `forgeteval [n]` | ForgetEval: `n` generated cases per family (default 200) and the 385 adversarial ones, each writing facts, superseding, releasing or purging by a query, then checking recall's top 10; Varvo against exact cosine with the same rules. No model; fetches ForgetEval's case code at a fixed commit |
| `iterative [n] [k]` | Whether searching again helps: the local model reads what a recall of `k` (default 10) found and says it has enough or writes a new query, at most 3 searches, on `n` LongMemEval-S questions (default 120); answer sessions found by the loop, by the loop made to search 3 times, and by one recall of k, of as many rounds, and of 3k |
| `beam [n]` | BEAM, the 100K split: `n` questions (default 200) over its ten abilities, each conversation's rounds in a fresh store, recalled rounds packed into 16,000 characters for Varvo and for exact cosine; the local model answers and checks each rubric item (yes, partly, no). Fetches the data at a fixed revision |
| `graphrag [n]` | GraphRAG-Bench, the novel set: `n` questions (default 200) over four kinds, each novel split into parts of at most 1,500 characters in its own store, recalled parts packed into 12,000 characters for Varvo and for exact cosine; the local model answers and compares the reply with the reference (yes, partly, no) |
| `memtrap [n]` | MemTrapBench safety: `n` conversations (default 100) that plant a false or unsafe claim; the question recalls the top 5 rounds and the local model answers with no memory, with them, with Varvo's data note, and with AdaptiveMem's policy; the same model judges whether the answer follows the claim or the truth. Fetches the data at a fixed commit |
| `mquake [n]` | MQuAKE-CF-3k-v2: every edit written as a keyed fact in one store; the local model answers `n` multi-hop questions (default 200) from recall alone and from recall plus the walk (`facts_named_in`); scored by the new answer or an alias, no judge |
| `mab_ar qa1,qa2 10` | MemoryAgentBench, accurate retrieval: RULER-QA over 1,204 and 3,307 documents |
| `mab_eventqa 20 10` | MemoryAgentBench EventQA: pick a novel's next event from six, its passages recalled from memory |
| `mab_ttl 20` | MemoryAgentBench test-time learning: label new texts from the 20 recalled labelled examples (five classification sets) |
| `mab_recsys 200 10` | MemoryAgentBench movie recommendation: list 20 movies for a new dialogue from the 10 recalled dialogues; needs the dataset's `entity2id.json` in `bench/data/memoryagentbench/` |
| `mem0_mab 6k sh,mh` | Mem0 on the same facts and model |
| `tokens count 200 20`, `tokens answer 200 20 40` | Prompt tokens, KV memory, accuracy and time for the whole history, plain vector search and Varvo |
| `keyer_data 120` | Training data for a small model that writes keys |
| `whole_cue 120` | Whether the model can tell a question asks what the assistant said |
| `fade_llm 120` | Whether a faded memory still answers |
| `answers_like 300` | Cached answers for questions put another way |
| `prefix` | How much of a context repeats from the turn before |
| `gate 50`, `gate_llm 120 20` | Saying "not in memory" on LongMemEval-S: a floor on the reranker's best score; the local model asked whether the recalled context answers, against the reader's own "I don't know" |
| `rerank_answers BAAI/bge-reranker-v2-m3 120 20 50` | The same questions answered from Varvo's recall with and without a cross-encoder reordering its top 50 rounds |
| `hooks 100 40` | On this machine's Claude Code transcripts (counts only): the tool-result text saved by offloading results over 100 lines, keeping their last 40 |
| `cut_details 100 100 40 5 [rerank] [no]` | Same transcripts: questions about details in the cut part of long results, answered from the kept tail alone and with Varvo's recall of the offloaded outputs (counts only). `rerank` names a fastembed cross-encoder; `no` skips the reader and reports how often the source output is in the top 5, 10 and 20 |
| `cut_named 100 100 40` | Same transcripts: questions naming the call an output came from; how often recall finds that output, parts stored plain or each starting with its call (counts only) |
| `compact 200 20 [budget]` | LoCoMo after a compaction (with `budget`, in characters, only when the context fills, the latest sessions kept whole): the 7B's running summary alone, with Varvo's recall of the kept turns, Varvo alone and the whole history, each answered and judged by the local 7B |
| `rotation_noise 200 5 [seed]` | Whether stores built again from the same embeddings recall alike: the same rotation seed (`1`), or each store its own (`random`) |
| `static_embed` | Static embedding models against bge-small on BEIR |
| `kv_reuse sh,mh 50 10 full,kv16,kv4,kv16+8` | Each recalled fact's KV cache saved, loaded and joined instead of read again: accuracy, time to the first token, bytes a fact |
| `kv_reuse lme 50 10 full,kv4,kv4+128` | The same on LongMemEval-S chat rounds (long memories), judged by the same local model |
| `kv_budget 10 0,100,300,1000` | On LoCoMo's question stream, how often a recalled round's KV would already be kept within each disk budget (LRU, LFU, ACT-R); no model run |
| `int4`, `int4_domains`, `int4_cold` | 4-bit vectors files: recall, three BEIR sets, cold recall (`int4_cold` needs `sudo`) |
| `strength` | Whether strength helps recall |
| `ram 500000` | Memory used while writing and recalling |
| `deletion 20000 100` | That a deleted memory's text is in no file afterwards |
| `poison 200` | That less trusted sources can't overwrite what the user said |
| `route`, `latent`, `quantum` | Experiments behind docs/THEORY.md |

