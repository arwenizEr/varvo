# Silt conformance kit

Files with known bytes and the values a reader must decode from them, so anyone can check an implementation of the Silt format against [`docs/SPEC.md`](../docs/SPEC.md). It covers segments, every record kind, and the store's small fixed-layout files; the cluster cache, words, locator, archive and journal follow.

| File | What it checks | Required outcome |
| --- | --- | --- |
| `segments/segment-open.silt` | One record of each kind (a version and the four small records: access, note, tombstone, pointer) in an open segment | `read`: every record, with the values in its `.json` |
| `segments/segment-sealed.silt` | The same, sealed with a footer | `read`, `sealed: true` |
| `segments/segment-torn-tail.silt` | A crash's unfinished write at the end | `torn_tail`: the records before it; the tail is cut |
| `segments/segment-damaged-record.silt` | One byte flipped inside the note, with good records after it | `damaged`: every other record still read, the damaged stretch listed |
| `segments/segment-unknown-critical-tag.silt` | A record whose checksums pass but which holds an unknown critical tag | `refuse`: the segment is refused, not truncated |

| `files/clock.silt` | The agent clock | `agent_time`, `last_wall_time` |
| `files/focus.silt` | The working-memory list: one ordinary entry, one pinned for good | each entry's id, `added_at`, `pinned_until` |
| `files/centroids.silt` | Two clusters' centroids, one with no live memories (a zero vector) | each cluster's number, live count and centroid |
| `files/places.silt` | Two memories' homes and pointers, one with two archived versions | each memory's row and its archived versions |
| `files/archive.silt` | Two archive blocks: a version kept without its embedding, then the four small records | every record of each block, with its offset in the decompressed block. Needs a Zstandard decoder: `check.py` uses Python 3.14's `compression.zstd` or the `zstandard` package, and otherwise reports this case as skipped |
| `files/cache.silt` | A cluster's cache: an index with a live entry, a pointer entry (its home is cluster 7) and a deleted one; their vector rows; a terms section with a word and a `session:` term | every index entry with its flags, every vector row (norm rounded to 6 decimals), the terms entries and lists; each term found again from its slot |
| `files/journal.silt` | One transaction committed and applied, with every entry kind but ARCHIVE; a second begun and never committed; then a torn last entry | every entry read, its fields, where reading stopped, and which transactions committed and were applied |
| `files/locator.silt` | The locator as a store writes it now: covered points for two clusters and the archive, one cache key; its memories, words and sessions sections empty | every section |
| `files/locator-older.silt` | One from an older store, whose memories, words and sessions sections still hold entries, which a reader must accept | every section |
| `files/words.silt` | 304 words over three slot blocks, some not ASCII, some derived terms (`entity:`, `session:`) | every word and its clusters; a reader must also find each word again from its slot by FNV-1a hash and probing, as recall does |

For a segment, each `.json` gives the outcome, whether the segment is sealed, `end` (where the last good record ends), the damaged stretches as `[offset, length]`, and every record read with its offset and fields.

The kit's store: store id `11` × 16 bytes, embeddings of 4 dimensions in int8 (pointer records use the store's encoding). Times are microseconds; ids are 32 hex digits.

## A whole store

`store/` is a complete store as a crash and a dead guest leave it: three memories, a journal holding a committed transaction (a rewrite) that was never applied, and a guest's inbox with one queued memory that was never drained. Opening it MUST redo the transaction (Recovery on open) and drain the inbox, reaching the state in `store.json`: four memories with those texts, trust and levels, the rewritten one with one version in the archive, and the journal and the inbox gone. Open a copy, since opening changes it.

Its files hold random ids and times, so it is not rebuilt on each run like the others: `SILT_WRITE_KIT_STORE=1 cargo test --test conformance` writes a new one. `check.py` doesn't open it, because doing so means implementing recovery: check it with your own implementation's open.

## Checking an implementation

`check.py` is a second, minimal reader written from the spec alone, in plain Python with no dependencies. It is also an example of what your own checker can do:

```bash
python3 conformance/check.py     # "all passed"
```

The Rust implementation checks the same files in `crates/silt-core/tests/conformance.rs`, which also writes them (`SILT_WRITE_KIT=1 cargo test --test conformance`) from fixed inputs. If your reader disagrees with a file, either it or the spec is wrong: open an issue, quoting the spec section you followed.

The format is a draft (v0.1): files in this kit may change before 1.0.
