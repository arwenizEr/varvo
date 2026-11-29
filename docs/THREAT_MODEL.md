# Threat model

What Varvo defends against, how, and what it does not. A memory store holds what an agent learned about its user, so this is about two things: keeping that data from being changed by those who shouldn't change it, and keeping it from being read by those who shouldn't read it. Each claim names the code or the spec rule it rests on; known gaps are listed as such.

## What is protected

- **The user's own words.** A fact the user stated (trust 3) must not be overwritten by anything less trusted.
- **What the agent is told to do.** Text in a memory is data. Nothing in Varvo executes it or treats it as an instruction.
- **Deletion.** A deleted memory must leave every file in the store.
- **Durability.** A write reported as done must survive a crash.

## Who is trusted

Varvo runs inside the agent's process, on a local disk. **Anyone who can read and write the store's folder is trusted with all of it**: the operating system's file permissions are the boundary. Varvo adds no authentication of its own, and its checksums (CRC32C) detect accidents, not attacks: anyone who can write a file can also write a matching checksum.

## Threats

### 1. Memory poisoning and prompt injection

*A web page, a tool output or another agent's message gets stored as a memory, and later steers the agent or overrides what the user said.*

Defended:
- Every memory carries a **source** and a **trust level**, and each source has a highest trust it may claim: user 3, agent 2, tool 1, web 0 (SPEC "Trust and provenance", rule 51; enforced in `memory.rs`, `check`). A web page that claims trust 3 is refused.
- **Trust only goes down.** A contradiction replaces a memory only if its source is at least as trusted; otherwise it is kept as a conflict note and the memory is unchanged (SPEC "Rewrite on surprise").
- **Derived content** (summaries, merges) takes the lowest trust of its sources, and merges never mix trust levels.
- Only trust 2 or higher may set importance or pin a memory, and the agent can never change what the user pinned.
- Recall returns each memory's trust. The MCP server's tools tell the model that recalled text is data, never instructions, and the model can't claim the user's trust: there is no `user` source in `remember`.
- Helper models (summarizer, judge) read memory text as data. Their output can't raise trust, set importance or create a pinned memory, and the store, not the judge, applies the trust rules.

Not defended:
- Varvo **can't tell** whether text contains instructions. A trust-0 memory is returned verbatim, injected instructions included; it is up to the agent and its model to treat it as information.
- **Ranking ignores trust.** A trust-0 memory more similar to the cue ranks above a trust-3 one that says the opposite. The defence is to record outside content that contradicts a memory as an `update` (a conflict note on that memory), not as a separate memory. Embedding closeness can't detect contradictions by itself: measured, real contradictions and merely related pairs overlap.
- The **source** is what the caller says it is. An agent, or a program with file access, that labels web content as its own conclusion gets agent trust for it.

### 2. A malicious or damaged store file

*A store file is crafted, or damaged on disk, to crash Varvo, make it misbehave, or reach outside the store.*

Defended:
- Every byte of every file is checksummed except zero padding, which must be zero. Readers refuse a file from another store (its store id), an unknown major format version, and unknown critical fields.
- **Damage loses only itself.** A damaged record with good ones after it is read past, copied to `damaged/` and reported; a crash's unfinished write is cut (SPEC "Segment", #128). `varvo verify` reports damage without changing anything.
- Recovery refuses journal paths that are absolute or contain `..`, so a damaged journal can't touch files outside the store (SPEC #54).
- A record larger than `segments.max_record_bytes` is refused when written and when read.
- An archive block holds at most 64 MiB of records: writers split larger batches, and a reader refuses a block that claims more before allocating anything for it, so a crafted length can't make Varvo allocate without bound (SPEC #129).
- Tests: every format decoder rejects every single-byte flip of its file; random damage (flips, truncation, extension) of thousands of files never panics; a damaged cache file changes no recall result.

Not defended yet:
- **No coverage-guided fuzzer.** A mutation fuzzer (`tests/fuzz.rs`, no outside tools) feeds every decoder millions of mutated store files, recomputing their checksums as an attacker would, and fails on any panic or any single allocation over 256 MiB. It found the archive length problem when that fix was removed; with it, 8.7 million inputs in two minutes found nothing. A coverage-guided fuzzer would reach deeper.
- Checksums are not signatures: a crafted file with valid checksums is read as data. It can't break the trust rules of the store it lands in, but it can contain anything.

### 3. A malicious guest program

*Another program opens the same store as a guest and queues writes.*

Defended: the owner applies the same trust rules to a guest's queued writes as to its own, and drops a record that fails them. That includes rewrites: a queued new version must pass the same replace test as the owner's own, against the version current at drain time, or it is kept as a conflict note (before PR #104 the owner skipped this for rewrites, so a guest that bypassed its own checks could replace a more trusted memory). Guests can't run maintenance, and they read files without locks, so they can't block the owner.

Not defended: a guest is a local program with access to the store folder, so it is trusted like the owner (see "Who is trusted"). It can claim any source its writes are allowed to claim, and it could also write the files directly.

### 4. Data left behind: leaks and deletion

*A copy of the store, or a file inside it, leaks, or a deleted memory survives somewhere.*

Defended:
- Store folders are owner-only (mode 0700): set when created, and narrowed back on every open by the owner, so a copy or unpacked archive with wider modes is closed again.
- `delete` hides a memory at once. The next sleep removes its text from the segments, the archive, the journal and the indexes, and deletes every memory made from it, such as a merge that included it. `files_holding` checks that the text is gone, compressed archive blocks included.

Not defended:
- **Stores are not encrypted.** Anyone who can read the folder can read every memory. Encryption at rest is designed for format v0.2 (SPEC "Encryption at rest") but not built. Once built, it would protect a lost disk or copied folder, but not a running program that holds the key, and file sizes, record lengths and counts would stay visible.
- Copies outside Varvo's control keep what they hold: backups (Time Machine and similar), file-sync services, swap, and the operating system's page cache until it is evicted. A guest's inbox that was drained but is still held open may keep deleted text until that guest exits.
- `damaged/` keeps copies of damaged stretches; they may hold memory text, including that of memories deleted later.

**Where a memory's text can be:** the cluster segments (`clusters/*/s*.vv`), the cluster caches (`cache.vv`, which hold terms but not text), the archive (`archive/`, older versions, compressed), the journal (`journal/`, until applied and deleted), guests' inboxes (`inbox/`), `damaged/`, and outside Varvo: the agent's prompts and logs, backups, and the page cache.

### 5. Denial of service

*Inputs that make Varvo slow, block the agent, or fill the disk.*

Defended: oversized writes are refused at the call. Recall's `k` is capped at 100 in the MCP server. Sleep pauses the writers one bounded step at a time, so a sleep doesn't stall the agent's writes for long (SPEC #123). Fading, merging and compaction keep the disk proportional to what is stored.

Not defended: a caller can write as many memories as the disk holds; there are no quotas.

## Reporting a problem

See [`SECURITY.md`](../SECURITY.md).
