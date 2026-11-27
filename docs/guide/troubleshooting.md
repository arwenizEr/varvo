# Troubleshooting

What each error means and what to do about it. In Rust these are the `silt_core::Error` variants. In Python they arrive as `RuntimeError` with the variant's name in the message; the MCP server returns them as tool errors.

| Error | What happened | What to do |
| --- | --- | --- |
| `Locked` | Another program holds the store's lock. `open` wants to be the only owner, and so do `silt set` and `silt repair`. | Use `join` instead: it becomes a guest when someone else owns the store. Or close the other program. `silt repair` and changing the embedding model also need the store to themselves. |
| `Guest` | This program is a guest, and only the owner can do this (sleep, creating clusters, changing the model). | Run it in the program that owns the store, or call `take_over` once the owner has exited. |
| `KeyNeeded` | The store is encrypted, and it was opened without its key. | Give the passphrase or key: `Store::open_with_key` in Rust, `passphrase=` or `key=` in Python and Node, `SILT_PASSPHRASE` or `SILT_KEY_FILE` for `silt` and `silt-mcp`. |
| `WrongKey` | That passphrase or key doesn't open this store. Nothing was read or changed. | Use the store's own. If the key was changed with `change_key`, the old one no longer works. A lost key can't be recovered: Silt keeps no copy of it. |
| `Exists` | `create` was given a folder that isn't empty. | Point it at a new or empty folder, or `open` the existing store. |
| `NotFound` | No live memory has that id. It was deleted, or the id is wrong. | Check the id with `silt ls` or `silt show`. |
| `Stale` | A compare-and-swap lost: `put_state` named a version that isn't the state's current one any more. | Read again with `get_state`, decide again, and retry with the new version. |
| `Trust("...")` | A trust rule refused it, and the message says which. The write claims more trust than its source may (user 3, agent 2, tool 1, web 0), has no provenance (a JSON object with at least one key), or pins or sets importance below trust 2. Or a less trusted source, or another named agent, tried to change a state. | Give it the right source and a provenance. To record a disagreement, use rewrite on surprise: it keeps a less trusted contradiction as a note. Never raise a source's trust to get past this. |
| `BadInput("...")` | The call is malformed, and the message says what. "this tool is not in cache.tools": opt the tool in with `silt set` first, and only if it has no effects. Or the write is malformed: an embedding of the wrong length, or a class, source, trust or importance out of range; a cache key on a memory that is neither a cache result nor a named state; a `max_record_bytes` above 64 MiB at `create`. | Fix the call. |
| `TooLarge` | The record is bigger than `segments.max_record_bytes` (1 MiB by default). | Split the text, for example with the MCP server's `remember_document`, or raise the setting when you create the store (at most 64 MiB). |
| `Closed` | The store was closed, or a writer thread stopped, before the operation finished. | Open it again. If it keeps happening, look for an I/O error just before it. |
| `NeedsRecovery` | A change committed to the journal failed to apply, so writes are refused until it is finished. | Close and reopen the store: the open finishes the change. |
| `Io(...)` | The disk or the file system said no: full, read-only, or permission denied. | Check free space and folder permissions. The store folder belongs to its owner, mode 0700. |
| `Format(...)` | A file failed its checks: a bad checksum, a wrong type, a damaged length. | Run `silt verify`. Caches are rebuilt by `silt repair`. Damaged records are copied to `damaged/` and reported by `store.damaged()`. |
| `Manifest(...)` | The `MANIFEST` can't be read or has a bad value. | It has a copy, `MANIFEST.bak`, which open falls back to. If both are bad, restore the folder from a backup. |

## Other things you may see

- **"was made with X (N dims), not Y"** (MCP server): the store records the embedding model that made it, and you started the server with another one. Pass `--model X`, or use another store. Searching with the wrong model would return nonsense.
- **A fact seems forgotten:** it may have faded to a shorter version. Recall returns a `level` above 0 for those; call `recall_detail` (MCP: `detail`) for the full text. Use `keep` for strings that must survive every shortening, or `pinned` for state that must never fade.
- **Recall misses an exact word:** search by meaning and exact words are fused, and exact words count less by default. Lower `meaning_weight` for that recall, or search by words alone with `silt search`.
- **A web or tool claim didn't replace what the user said:** that's the trust rules working. The claim is kept as a conflict note on the memory, for you or the user to settle.
- **The first open after an upgrade is slow:** a newer Silt may rebuild the caches once (see [Running a store](operations.md#upgrading-silt)).
