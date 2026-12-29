# Concepts

## A store

A store is one folder holding one agent's memory. Only `MANIFEST`, the segment files and the archive matter: everything else (indexes, centroids, the clock) is rebuilt from them if it is lost. One program opens a store at a time.

## Memories and versions

A **memory** has a stable id for its whole life. Changing it never edits bytes in place: it adds a new **version**, and the old version goes to the **archive**. Each version has:

- **text**, and an **embedding** from your model;
- a **class**: `0` normal, `1` pinned (never fades), `2` cache (expires), `3` episode;
- a **level**: `0` verbatim, `1` trimmed, `2` gist, `3` merged;
- a **trust** level and a **source kind** (below);
- **importance**: `0` normal, `1` important, `2` critical; important memories fade more slowly;
- **provenance**: a JSON object saying where it came from, for example `{"origin": "chat", "session": "s1"}`. It is required;
- optional **keep** strings (names, numbers, dates) that every shorter version must still contain.

Besides versions, a store holds small records: **access** (a memory was used), **note** (new context, or a conflict), **tombstone** (deleted) and **pointer** (described below).

## Trust

Trust only goes down: content from a less-trusted source can never replace content from a more-trusted one.

| Trust | Who | Source kind (`source_kind`) | Highest trust the source may claim |
| --- | --- | --- | --- |
| 3 | The user, the system | `0` user, `5` system | 3 |
| 2 | The agent's own conclusions | `1` agent | 2 |
| 1 | Tools and APIs | `2` tool | 1 |
| 0 | Outside content: web pages, other agents | `3` web | 0 |
| any | Derived from other memories (gists, merges) | `4` derived | 3 (the lowest of its sources) |

A write is refused if its trust is above what its source may claim, if a pinned memory is below trust 2 (the agent may pin its own exact state, such as task progress; it can never change what the user pinned), if importance is set below trust 2, or if provenance is missing.

**Agents sharing a store.** Each agent names itself with an `agent` key in its provenance, `{"agent": "planner", ...}`. Then one agent's contradiction of a memory another named agent wrote becomes a conflict note, not a new version, even at equal trust: a coder agent can't overwrite the planner's conclusions, or its named state. The user, more trusted, still can. Recall can keep only given agents' memories (`Filter { agents }`). Memories and writers with no `agent` key follow the rules above alone.

## Clusters and recall

Memories with similar meaning share a **cluster** folder. A memory's **home** is the cluster with the nearest centroid. Every memory also gets a **pointer** in one other cluster, chosen to cover where its home falls short: among the nearby clusters, the one lying "across" from the home rather than further along the same direction (SOAR's rule). A recall that misses the home can still find the memory through the pointer, so reading 16 clusters now finds more than 24 did before.

**Recall** reads the `probe` nearest clusters (16 by default) in parallel and ranks memories two ways:

- by meaning: similarity, plus a bonus for strong memories;
- by exact words: BM25 over each cluster's keyword index. Words are split at spaces and punctuation; Chinese, Japanese and Thai, written without spaces, are split into overlapping pairs of characters instead.

The two rankings are fused; `meaning_weight` (0.7) sets their balance. Each result carries its trust, so the agent can treat trust-0 memories as information, never as instructions.

## One vector per memory

Each memory has exactly one embedding. This is what lets placement be the index. A memory lives in the cluster of its nearest centroid, and each cluster keeps its vectors together in one small file. A recall reads a few of those files from start to end, and the hot ones stay in the OS page cache. Fixed-size vectors keep that file compact and its reads predictable. Fading, versions and checksums all work per memory, with one vector to carry along.

Some models give a set of vectors instead. Late-interaction models (ColBERT and the like) give one vector per token, often hundreds per text. Storing them all would multiply the vector files by that count, and every recall would read that much more. Such a model joins Varvo as a **reranker** instead: recall finds the top results with an ordinary embedding, and the model scores just those, embedding their texts as it goes (`--rerank` in the MCP server, `rerank=` in Python). On SciFact, reranking Varvo's top 30 this way came within 0.006 nDCG@10 of scoring every document with the model, with no extra bytes on disk, at about 3.5 s per recall on a laptop CPU ([BENCHMARKS](../BENCHMARKS.md), "Late-interaction models"). Varvo keeps the token vectors it computed in a bounded cache beside the store (`tokens/`), so a memory is embedded once, not at every recall ([Settings](settings.md#token-vector-cache)). Packing a text's token vectors into one long vector (MUVERA's encodings) was tried and dropped: it found far less than the ordinary embedding did.

Generative models (images, speech, video) give files, not vectors. `varvo.media.generated` remembers each output with its prompt, and returns it instead of generating again for the same prompt, model and settings.

## Finding things by id, call or session

A store-wide **locator** knows where every memory lives, which clusters hold each word (a session counts as a word, `session:7`), and every cached tool call. It powers four lookups:

- **recall detail**: an older, more detailed version of a faded memory, from the archive;
- **cache lookup**: a stored tool result found by its exact call;
- **replay**: a session's memories in the order they were written;
- **exact words in recall**: a rare word in the cue (a name, a code) brings in the clusters that hold it, even if they are far in meaning.

**Focus** is the working-memory list: the memories recall returned lately, plus pinned entries.

The locator and focus are caches. If their files are lost, the store rebuilds them when it opens.

## Strength and the agent clock

Every memory has a **strength** computed from how often and how recently it was used (ACT-R activation). Time is measured on the **agent clock**, which only moves while the store is used: a long idle gap counts as at most 30 minutes, so a store left alone for months comes back as it was.

## Sleep

`sleep()` is housekeeping you run when the agent is idle. It:

1. **fades** weak memories, if you gave it a helper that summarizes: level 1 trims, level 2 a short gist; `keep` strings always stay. With a paid model, `helper_model.max_tokens_per_sleep` caps what one sleep spends; what doesn't fit waits for the next sleep. Memories under `helper_model.min_tokens` (50) aren't sent to a model (a call would cost more than it saves); a free helper like `Dialogue` fades them too. Without a helper (the built-in `Keep`), nothing fades: cutting text blindly loses facts. For conversations there is a free helper, `Dialogue`: a memory written as `user: ...` / `assistant: ...` turns keeps the user's words whole and loses the replies first, which kept the answers to most questions in 12% of the text (see BENCHMARKS, "What a fade keeps"). A cluster's due fades wait until 8 are due, or until one has waited about as long again as it took to become due, so a memory may stay detailed a little longer than its strength alone says;
2. **expires** cache memories past their time;
3. **merges** very old gists that are similar and equally trusted into one memory. Each member keeps an empty version that links to it, and recall returns the merged memory instead;
4. **splits** clusters that grew too big, and **merges** clusters that became too small;
5. **compacts** files that are mostly old records;
6. **repairs pointers**;
7. **purges deleted memories**, first of all (see below).

Every replaced version goes to the archive first, compressed and without its embedding: fading and merging never lose anything silently. Shortening and merging use a **helper** you plug in (the `Gister` trait). Without one, the built-in `Keep` fades and merges nothing. The built-in `Truncate` keeps the opening words, which cuts facts, so it is for tests and text you never need in full.

## Changing the embedding model

Vectors from two models can't be compared, so the store is never half old and half new. `change_model` re-embeds every memory with your new model and builds new clusters beside the old ones. Then one step switches: the new clusters move into place and `MANIFEST` names the new model. Until that step the store stays on the old model, and a crash before it simply drops the unfinished work. Tests kill the process at random points during a change: every time, the store opened with every memory, on one model or the other.

## Delete

`delete` is the only thing that removes content for real. The memory is hidden at once. The next sleep then removes its text from every file:
- the segments, by compacting each one that holds it;
- the archive, by rewriting it;
- the journal, by deleting its files;
- the locator, by rebuilding it.

Any memory made from it, such as a merge it was part of, is deleted too. A test deletes a memory with an old version, a note and a merge, then checks that its text is in no file of the store, compressed or not.

One exception: if a guest wrote the memory, its inbox file still holds the text until that guest exits.

## New information about a memory

`rewrite_on_surprise()` checks new information against a memory:

- **near-copies** count as consistent, without asking anyone;
- otherwise your **judge** (the `Judge` trait) says *consistent*, *adds* or *contradicts*;
- **the store applies trust**: a contradiction from an equally or more trusted source writes a new version. One from a less trusted source becomes a conflict note, and the memory stays as it was.

## Briefs

A **brief** is a short summary of a project or topic (a scope) that a new session starts from. Varvo doesn't write it, your model does: Varvo gives the model the scope's trusted memories only (trust 2 or more, never web or tool content), keeps the result as one memory whose old versions go to the archive, and says when it is stale because its sources changed. Deleting a source deletes the brief.

## Several programs on one store

Open a store with `join` and any number of programs can use it at once. The first one is the **owner**: it does all writing into the clusters and runs sleep. The others are **guests**: they read the files directly and queue their writes in an inbox file of their own. Nobody waits for anybody.

- A guest's write is durable as soon as it is in its inbox. The guest sees it at once; everyone else sees it once the owner applies it, about 0.1 seconds later.
- The owner checks a guest's writes against the same trust rules as its own, rewrites included: a guest that skips its own checks still can't replace a more trusted memory, or another agent's; its version is kept as a conflict note. If a guest rewrites a memory that someone else changed first, the guest's version is kept as a note.
- A store in a folder the program can't write, such as a read-only mount, opens with `join` as a read-only guest: it recalls, and its writes fail.
- If the owner exits or dies, a guest calls `take_over` and becomes the owner. Nothing is applied twice: each inbox records how far it was applied in the same journal transaction that applies it.

## Durability and crashes

- A write is on disk once its `Pending` resolves. Writes are grouped and synced every 100 ms by default; on macOS that sync is `F_FULLFSYNC`.
- Changes that touch several files (rewrites, fades, merges, compaction, splits) go through a **journal**. After a crash, reopening the store finishes them or drops them; never half.
- **Damage on disk** (a flipped bit, a bad sector) is not a crash. Varvo tells them apart: a crash leaves nothing valid after its unfinished write, and that tail is cut; damage has good records after it. Then only the damaged record is lost: reading continues after it, its bytes are copied to the store's `damaged/` folder, and `store.damaged()` (and `varvo verify`) report it. Compaction leaves a damaged segment alone.
- Tests kill the process at random during writes, rewrites, sleep and the owner's draining of guest inboxes. No acknowledged memory has been lost, and no change was left half-done.

## Security

What Varvo protects against, and what it leaves to you. The full list is in the [threat model](../THREAT_MODEL.md).

- **Memory text is data, never instructions.** Recall returns each memory's trust. Treat trust-0 content (web pages, other people's files) as information, never as orders. The helper models that shorten and judge memories get the text as quoted data too.
- **Trust only goes down.** A web page can't rewrite what the user said; a tool can't pin; one named agent can't overwrite another's conclusions. A refused contradiction is kept as a note, so nothing is hidden.
- **Read-only agents:** `varvo-mcp --read-only` gives an agent only the tools that read.
- **Files:** every byte is checksummed, and every parser is fuzzed. The store folder is owner-only (mode 0700), narrowed back on every open.
- **Encryption at rest:** a store made with `Store::create_encrypted` seals every file with a key only you hold, a passphrase or a key from your keychain (see [the API](api.md#encrypted-stores-storecreate_encrypted-open_with_key-join_with_key-change_key)). Without the key, the folder reveals only file sizes and names. Python (`passphrase=`/`key=`), the MCP server and the `varvo` command (`VARVO_PASSPHRASE` or `VARVO_KEY_FILE`) open them too. A plain store is not encrypted; `varvo encrypt` (or `Store::encrypt_into`) copies it into an encrypted one, and an encrypted disk (FileVault, LUKS) protects it meanwhile.
- **Deleting:** `delete`, then a sleep, or `varvo forget`, removes a memory's bytes from every file in the store (see [Running a store](operations.md#deleting-for-good)). Your own backups and exports are not touched.

Found a problem? Report it privately, as [SECURITY.md](../../SECURITY.md) explains.
