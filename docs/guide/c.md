# Using Silt from C (and other languages)

`crates/silt-ffi` is a C ABI over the core library: create or open a store, write, recall, delete, sleep and close. Anything that can call C can use it: C and C++ directly, and Go (cgo), Swift, Zig or Ruby through their foreign-function interfaces. For Node.js and TypeScript there is a native package instead: see [Node.js and TypeScript](node.md). The header is `crates/silt-ffi/include/silt.h`.

## Build

```bash
cargo build --release -p silt-ffi
# target/release/libsilt_ffi.a (static) and libsilt_ffi.dylib / .so (shared)
cc my_program.c -I crates/silt-ffi/include target/release/libsilt_ffi.a -framework CoreFoundation -framework Security -o my_program   # macOS
cc my_program.c -I crates/silt-ffi/include target/release/libsilt_ffi.a -lpthread -ldl -lm -o my_program                            # Linux
```

## The calls

| Call | What it does |
| --- | --- |
| `silt_create(path, model_id, dims)` | Creates a store in an empty folder, for an embedding model and its dimensions. Returns a `SiltStore*`, or `NULL` |
| `silt_open(path)`, `silt_join(path)` | Opens a store as its owner; `join` becomes a guest if another program owns it |
| `silt_write(store, text, embedding, dims, trust, source_kind, provenance, out_id)` | Writes a memory. `trust` 0–3; `source_kind` 0 user, 1 agent, 2 tool, 3 web; `provenance` a JSON object with at least one key. The new id goes to `out_id` (16 bytes, or `NULL`). The write is queued: `silt_flush` waits until it is on disk |
| `silt_flush(store)` | Waits until every write so far is on disk |
| `silt_recall(store, text, embedding, dims, k)` | The `k` best matches by meaning and exact words, as a `SiltHits*`: `hits[i].id`, `.text`, `.score`, `.trust`, `.level`. Free it with `silt_hits_free` |
| `silt_delete(store, id)` | Deletes a memory; the next sleep removes its bytes from every file |
| `silt_sleep(store)` | Housekeeping when idle: expiry, purges, compaction, pointer repair. Nothing fades: the C ABI has no summarizer yet |
| `silt_current_text(store, id)` | A memory's current text, as a string you free with `silt_string_free`; `NULL` if the memory is gone |
| `silt_close(store)` | Waits for every write, saves the caches and frees the store |
| `silt_create_encrypted(path, model_id, dims, passphrase, key, key_id)` | Creates an encrypted store. Give a passphrase (`key` `NULL`), or 32 key bytes from your keychain (`passphrase` `NULL`) named `key_id` |
| `silt_open_with_key(path, passphrase, key)`, `silt_join_with_key(path, passphrase, key)` | Open an encrypted store. Without its key `silt_open` fails with `KeyNeeded`; a wrong key fails with `WrongKey` |
| `silt_change_key(path, passphrase, key, new_passphrase, new_key, new_key_id)` | Wraps a closed encrypted store's data key with a new key; the old one stops working |
| `silt_encrypt_into(path, to, passphrase, key, key_id)` | Copies a closed plain store into `to`, a new folder, as an encrypted store; the plain store is left as it was |
| `silt_last_error()` | Why the last call on this thread failed, or `NULL` |

Every call that can fail returns 0 on success and -1 on failure (`NULL` for the constructors and `silt_recall`); `silt_last_error()` then has the reason, until your next call on that thread. Strings are UTF-8 and NUL-terminated. A `NULL` pointer where one is needed is refused, not followed.

## Example

`crates/silt-ffi/examples/basic.c`, run by the crate's tests on macOS and Linux:

```c
SiltStore *s = silt_create("/tmp/silt-demo", "demo-model", 4);
float tea[4] = {1, 0, 0, 0};
uint8_t id[16];
silt_write(s, "The user prefers tea", tea, 4, 3, 0, "{\"origin\":\"c\"}", id);
silt_flush(s);
float cue[4] = {0.9f, 0.1f, 0, 0};
SiltHits *h = silt_recall(s, "what does the user drink?", cue, 4, 1);
printf("%s (trust %d)\n", h->hits[0].text, h->hits[0].trust);   /* The user prefers tea (trust 3) */
silt_hits_free(h);
silt_close(s);
```

`crates/silt-ffi/examples/encrypted.c` does the same with an encrypted store: create, refuse a wrong key, change the key, read back, copy a plain store.

```c
SiltStore *s = silt_create_encrypted("/tmp/silt-sealed", "demo-model", 4, "my phrase", NULL, NULL);
/* ... */
silt_close(s);
s = silt_open_with_key("/tmp/silt-sealed", "my phrase", NULL);
```

## Not in the C ABI yet

Everything else the Rust API has: filters, versions and detail beyond the current text, contexts, state, the caches, briefs, snapshots, settings and the meter. Ask for what you need, or call the Python package, which has all of it.
