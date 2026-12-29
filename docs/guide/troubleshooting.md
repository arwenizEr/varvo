# Troubleshooting

What each error means and what to do about it. In Rust these are the `varvo_core::Error` variants. In Python they arrive as `RuntimeError`, in Node as an `Error`, from C in `varvo_last_error()` and from `varvo` on its error line, each message starting with the variant's name and then saying what happened (`Trust: provenance must be a JSON object with at least one key`); the MCP server returns them as tool errors.

| Error | What happened | What to do |
| --- | --- | --- |
| `Locked` | Another program holds the store's lock. `open` wants to be the only owner, and so do `varvo set` and `varvo repair`. | Use `join` instead: it becomes a guest when someone else owns the store. Or close the other program. `varvo repair` and changing the embedding model also need the store to themselves. |
| `Guest` | This program is a guest, and only the owner can do this (sleep, creating clusters, changing the model). | Run it in the program that owns the store, or call `take_over` once the owner has exited. |
| `KeyNeeded` | The store is encrypted, and it was opened without its key. | Give the passphrase or key: `Store::open_with_key` in Rust, `passphrase=` or `key=` in Python and Node, `VARVO_PASSPHRASE` or `VARVO_KEY_FILE` for `varvo` and `varvo-mcp`. |
| `WrongKey` | That passphrase or key doesn't open this store. Nothing was read or changed. | Use the store's own. If the key was changed with `change_key`, the old one no longer works. A lost key can't be recovered: Varvo keeps no copy of it. |
| `Exists` | `create` was given a folder that isn't empty. | Point it at a new or empty folder, or `open` the existing store. |
| `NotFound` | No live memory has that id. It was deleted, or the id is wrong. | Check the id with `varvo ls` or `varvo show`. |
| `Stale` | A compare-and-swap lost: `put_state` named a version that isn't the state's current one any more. | Read again with `get_state`, decide again, and retry with the new version. |
| `Trust: ...` | A trust rule refused it, and the message says which. The write claims more trust than its source may (user 3, agent 2, tool 1, web 0), has no provenance (a JSON object with at least one key), or pins or sets importance below trust 2. Or a less trusted source, or another named agent, tried to change a state. | Give it the right source and a provenance. To record a disagreement, use rewrite on surprise: it keeps a less trusted contradiction as a note. Never raise a source's trust to get past this. |
| `BadInput: ...` | The call is malformed, and the message says what. "this tool is not in cache.tools": opt the tool in with `varvo set` first, and only if it has no effects. Or the write is malformed: an embedding of the wrong length, or a class, source, trust or importance out of range; a cache key on a memory that is neither a cache result nor a named state; a `max_record_bytes` above 64 MiB at `create`. | Fix the call. |
| `TooLarge` | The record is bigger than `segments.max_record_bytes` (1 MiB by default). | Split the text, for example with the MCP server's `remember_document`, or raise the setting when you create the store (at most 64 MiB). |
| `Closed` | The store was closed, or a writer thread stopped, before the operation finished. | Open it again. If it keeps happening, look for an I/O error just before it. |
| `NeedsRecovery` | A change committed to the journal failed to apply, so writes are refused until it is finished. | Close and reopen the store: the open finishes the change. |
| `Io: ...` | The disk or the file system said no: full, read-only, or permission denied. | Check free space and folder permissions. The store folder belongs to its owner, mode 0700. |
| `Format: ...` | A file failed its checks: a bad checksum, a wrong type, a damaged length. | Run `varvo verify`. Caches are rebuilt by `varvo repair`. Damaged records are copied to `damaged/` and reported by `store.damaged()`. |
| `Manifest: <folder> is not a Varvo store: it has no MANIFEST` | The path is wrong, or names a folder that was never made a store. Nothing in the folder was changed. | Check the path. To make a new store there, use `Store::create`. |
| `Io: the store was opened read-only ...` | `join` opened the store as a read-only guest, because this program can't write its folder. | Writes need write access to the folder: remount it read-write, or copy the store somewhere writable. |
| `Manifest: a store in Silt's format ...` | The store was made before Varvo was renamed from Silt. Its files and labels use the old name. | Copy it into Varvo's format with `varvo migrate <store> <new folder>` (or `Store::migrate`); the old store is left as it was. |
| `Manifest: store has a newer minor version` | A newer Varvo has opened this store (since 0.2, text is stored compressed), and this program's Varvo is older. | Upgrade this program's Varvo. |
| `Manifest: the program that owns this store runs an older Varvo ...` | This program joined as a guest, and the owner runs an older Varvo that could not read what this one writes. | Upgrade the owner's Varvo, or join once the owner has closed the store (this program then becomes the owner). |
| `Manifest: ...` | The `MANIFEST` can't be read or has a bad value. | It has a copy, `MANIFEST.bak`, which open falls back to. If both are bad, restore the folder from a backup. |

## Other things you may see

- **"was made with X (N dims), not Y"** (MCP server): the store records the embedding model that made it, and you started the server with another one. Pass `--model X`, or use another store. Searching with the wrong model would return nonsense.
- **A fact seems forgotten:** it may have faded to a shorter version. Recall returns a `level` above 0 for those; call `recall_detail` (MCP: `detail`) for the full text. Use `keep` for strings that must survive every shortening, or `pinned` for state that must never fade.
- **Recall misses an exact word:** search by meaning and exact words are fused, and exact words count less by default. Lower `meaning_weight` for that recall, or search by words alone with `varvo search`.
- **A web or tool claim didn't replace what the user said:** that's the trust rules working. The claim is kept as a conflict note on the memory, for you or the user to settle.
- **The disk is full:** writes fail with `Io: No space left on device`, and every write acknowledged before that is kept. The store still opens and recalls, and new writes go in while there is room. Sleep and close need room to rewrite files, so they report the same error until you free some space; close has made every write durable before it tries.
- **The first open after an upgrade is slow:** a newer Varvo may rebuild the caches once (see [Running a store](operations.md#upgrading-varvo)).
