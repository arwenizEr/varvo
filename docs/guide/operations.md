# Running a store

How to back up, move, size, check, repair and clean a Varvo store. The commands are described in full in [Command line](cli.md).

## Backing up and copying

A store is one folder. Two ways to back it up:

- **A snapshot, while it runs:** `store.snapshot(folder)` in the program that owns it, or `varvo snapshot <store> <folder>` when nothing else has it open. It copies the store as it was at one moment, and taken again into the same folder it copies only what changed. The folder is itself a store: open it to restore. Its caches are rebuilt on that first open.
- **A plain copy, closed:** copy the folder **while no program has it open**. A plain copy of a store that is being written isn't consistent, because its files are copied at different moments.

```bash
varvo snapshot ~/.varvo/memory ~/backups/varvo   # "snapshot of 14 files: 14 copied, ..."
varvo snapshot ~/.varvo/memory ~/backups/varvo   # later: only what changed
varvo verify ~/backups/varvo
```

For a plain-text copy you can read with any tool, export every live memory as JSON lines, embeddings included. `varvo import` writes such a file into a store made with the same embedding model:

```bash
varvo export ~/.varvo/memory > memory.jsonl
varvo import ~/restored memory.jsonl
```

An import gives memories new ids, and keeps their links, entities, scopes, briefs, named state and cached results. It does not keep the archive (older versions), access history or the agent clock, so a folder copy is still the complete backup. A file from someone else is outside content: import it with `--max-trust 0`.

To restore, copy the folder back. When a store opens, Varvo narrows the folder to owner-only (mode 0700) again, whatever modes the copy came with.

## Snapshots to object storage

An agent in a sandbox, a container or a short-lived VM can keep its memory in a bucket: snapshot to it when the work pauses, restore from it when a new sandbox starts.

```bash
export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=...    # and AWS_REGION, or VARVO_S3_ENDPOINT for another service
varvo snapshot ~/.varvo/memory s3://my-bucket/agents/alice   # "snapshot of 66 files to s3://...: 3 uploaded ..."
varvo restore s3://my-bucket/agents/alice ./memory          # in the next sandbox: a new folder, which is the store
```

- **Incremental:** the snapshot is first taken into a local staging folder (`$VARVO_SNAPSHOT_STAGING`, or one in the system's temporary folder named by the store's id). Each file goes to an object named by its path and a hash of its content (`MANIFEST.<hash>`), so an object never changes once written, and only content no object holds yet is uploaded: a grown segment, or a `MANIFEST` rewritten by `varvo set` or `change-key`, even at the same size. `SNAPSHOT` then names the objects; only after it is in place are the objects no snapshot needs removed. A push cut off at any point leaves the last whole snapshot restorable.
- **Compressed:** each file is sent compressed with zstd when that makes it smaller (an object name then ends in `.zst`), so objects cost less to store and move: about a quarter less for a store's segments and half for its caches. An encrypted store's files don't compress and go up as they are. Snapshots pushed before this restore as before.
- **Restoring** decompresses each compressed file, then checks it against the length and SHA-256 its `SNAPSHOT` lists, refuses a listed name that would land outside the new folder, and syncs every file before it reports success.
- **One writer per prefix:** a `WRITER` object in the prefix names the store and counts the pushes, and is replaced only by conditional writes (`If-Match`). A copy may push only if it holds the `WRITER` it last saw: the store that pushed last, or the copy `varvo restore` made from it. An older copy that pushes after a newer one has is refused, with what to do, so two sandboxes can never overwrite each other's memories. A copy whose staging folder was lost must restore again before it pushes.
- **Encrypted before upload:** an encrypted store's files are ciphertext, so the bucket, and anyone who reads it, sees only that. A plain store's text goes as it is, and the command says so; make an encrypted copy with `varvo encrypt` first. Give the key with `VARVO_PASSPHRASE` or `VARVO_KEY_FILE`, as for every command.
- **Any S3 service:** requests are signed with AWS Signature Version 4 and use path-style URLs, so AWS S3 and anything that speaks its API work (set `VARVO_S3_ENDPOINT`, for example `http://127.0.0.1:8333` for a local SeaweedFS). The service must support conditional writes (`If-Match`, `If-None-Match`); AWS S3 has since 2024.
- **Tested** against SeaweedFS in Docker: `VARVO_S3_TEST=s3://bucket/prefix cargo test -p varvo-cli` (with the endpoint and keys set) pushes, pushes again with nothing changed, restores, pushes from the restored copy and checks the old copy is refused.

## Offloading the archive

Old versions of memories (before a rewrite or a fade) go to the archive, which only grows. They are read rarely: `recall_detail`, a rebuild, and Delete. So old archive files can live on a bigger, cheaper disk or in a bucket.

```bash
varvo archive-offload ~/.varvo/memory s3://my-bucket/archives/alice   # or a folder: /mnt/big/alice-archive
# "offloaded 12 archive files (805306368 bytes) to s3://...; the newest stays"
varvo archive-fetch ~/.varvo/memory                                    # bring them all back
```

- **What moves:** the archive is split into files of `archive.file_mb` (64 MB). Every file but the newest, which is still being written, is copied out, read back and checked, then replaced by a small stub, `archive/aNNNNNNNN.cold`, that says where the copy is, with its length and checksum.
- **Reading:** a read that needs an offloaded file fetches it, checks it against the stub, and keeps it in `tmp/` until the store closes. The `varvo` command fetches from wherever the stub says (a folder or `s3://`, with the usual AWS settings). A program sets where with `set_cold_archive`: a folder, or in Rust and Python its own `put`, `get` and `remove` (a database, another service). Without one, or if the copy is missing or changed, the read fails with an error that names the file; it never answers as if the old versions were not there.
- **Opening:** a store whose `locator.vv` is missing rebuilds it from every archive file, offloaded ones too, so give the cold archive before opening (`set_default_cold_archive` in Python, `cold::set_default` in Rust); the `varvo` command does.
- **Delete:** a purge fetches the offloaded files that hold a version of the deleted memory, rewrites them in the store (they are local again), and removes their copies. So deleted text stays out of every file Varvo put anywhere. But a bucket with versioning, replication or backups keeps old copies Varvo can't reach: for a store that must forget for real, use a bucket without them, or encrypt the store, so the copies are ciphertext.
- **Encrypted stores:** archive files are ciphertext, so their copies are too. `encrypt_into` needs every file local: `varvo archive-fetch` first.
- **Snapshots** keep the stubs, and share the copies with the store; a purge or a fetch back in either one removes them, and the other then reports the missing file by name.
- **Use its own place:** one folder or bucket prefix per store, not the one its snapshots go to.

## Moving between machines

The file format is the same everywhere: little-endian, with no machine-specific fields. Copy the closed folder to the new machine. Varvo runs on macOS and Linux. Copying one store between the two hasn't been tested yet; each platform passes the same tests on its own.

## How much disk and RAM

Measured on an Apple M1 ([Benchmarks](../BENCHMARKS.md)):

- **Disk:** about 2.3 KB per memory with nothing fading, and about 2.7 KB with fading on. That's with 384-dimension float16 embeddings and 600-byte texts, over a simulated year. Disk grows in a straight line with the number of memories, never faster. Replaced versions are kept in the archive: nothing is lost without your say.
- **RAM after opening:** about 1 MB at 500,000 memories. Opening briefly needs about 18 MB.
- **RAM during sleep:** a sleep checks the pointers of the memories written since the last one, at about 150 to 220 bytes each, whatever the store's size: about 27 MB after 125,000 new memories, 107 MB after 750,000 (16-dimension test vectors). Sleeping every few thousand writes keeps it to a few MB.
- **RAM after open:** about 2 bytes per memory, plus the records written since their clusters' caches were saved (about 4 times their bytes), which `segments.cache_unsaved_mb` keeps under about 16 MB of records.
- **The page cache:** recall reads small per-cluster files (`cache.vv`), and the operating system keeps the busy ones in memory. That memory is the OS's to manage, not Varvo's: it gives it back when other programs need it.

## Upgrading Varvo

The format is a draft (v0.1) and may change between versions. A newer Varvo may rebuild a store's caches the first time it opens it; for example, stores written before sessions became index terms rebuild them once. Your memories are not changed: caches are always rebuilt from the segments and the archive, which are the store's real contents. The first open after such an upgrade, and the first recalls, are slower while that happens.

Since 0.2, a memory's text is stored compressed when that makes it smaller, and the first open by 0.2 or later marks the store (`format_minor` 3) so that older versions refuse it with "store has a newer minor version" instead of misreading it. Upgrade every program that uses a store together: once a newer one has opened it, an older one can't, and a newer guest refuses to join a store whose owner is older.

## Deleting for good

- `store.delete(id)` (or the MCP `forget` tool) hides a memory at once. The next sleep removes its bytes from every file, along with anything made from it: summaries, merged memories, cached answers, and older versions made from it, such as an earlier brief.
- A purge cut short by a crash or an error is finished by the next sleep: the store lists the memories it still has to remove in `purge.vv` until they are gone. Don't delete that file: it is the only record of a purge left half done.
- `varvo forget <store> <id>` deletes and purges at once, then checks that the text is in no file of the store:

```bash
varvo forget ~/.varvo/memory 01a2131c87287ad2b4cd8d50bc91ca95
# "deleted and purged (1 removed): its text is in no file of the store"
```

Copies you made yourself, such as backups or exports, are yours to delete.

## Checking and repairing

- `varvo verify <store>` reads every file and changes nothing. For an offloaded archive file it checks the stub and prints where the copy is, without fetching it. A torn tail, the unfinished last write of a crash, is reported but isn't damage: the next open trims it. A bad record with good ones after it *is* damage.
- When Varvo finds damage while reading a segment, it keeps reading past the bad record. An open reads only what was written after the store last saved its indexes, so damage in older bytes is found when the segment is next read whole, by sleep's compaction or `varvo verify`. It copies the bad bytes into the store's `damaged/` folder and reports them through `store.damaged()`. Only the damaged memories are affected. Deleting a memory also removes the copies there that hold it. In an encrypted store, a record or cache file that isn't encrypted was put there without the key: the record counts as damage and the cache is rebuilt.
- `varvo repair <store>` rebuilds every cache from the segments and the archive. Use it if a cache file was lost or edited. It refuses while another program has the store open.

```bash
varvo verify ~/.varvo/memory
varvo repair ~/.varvo/memory          # "rebuilt 34 cache files from the segments: 1203 memories"
```

## Crashes

A write is safe on disk once its `wait()` returns (in Python, after `flush()`). After a crash or a power cut, the next open finishes or undoes any half-done change, and trims the unfinished last write. Nothing that was reported as written is lost. See [Concepts: durability and crashes](concepts.md#durability-and-crashes).
