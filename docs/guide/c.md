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
| `silt_sleep(store)` | Housekeeping when idle: expiry, purges, compaction, pointer repair. Nothing fades (see `silt_sleep_with` and `silt_sleep_dialogue`) |
| `silt_sleep_dialogue(store)` | A sleep with the built-in `Dialogue` fade, no model: conversation memories (`user: ...` / `assistant: ...` turns) keep the user's words whole and lose the replies first |
| `silt_current_text(store, id)` | A memory's current text, as a string you free with `silt_string_free`; `NULL` if the memory is gone |
| `silt_close(store)` | Waits for every write, saves the caches and frees the store |
| `silt_create_encrypted(path, model_id, dims, passphrase, key, key_id)` | Creates an encrypted store. Give a passphrase (`key` `NULL`), or 32 key bytes from your keychain (`passphrase` `NULL`) named `key_id` |
| `silt_open_with_key(path, passphrase, key)`, `silt_join_with_key(path, passphrase, key)` | Open an encrypted store. Without its key `silt_open` fails with `KeyNeeded`; a wrong key fails with `WrongKey` |
| `silt_change_key(path, passphrase, key, new_passphrase, new_key, new_key_id)` | Wraps a closed encrypted store's data key with a new key; the old one stops working |
| `silt_encrypt_into(path, to, passphrase, key, key_id)` | Copies a closed plain store into `to`, a new folder, as an encrypted store; the plain store is left as it was |
| `silt_recall_filtered(store, text, embedding, dims, k, min_trust, classes, sources, session_no)` | Recall with filters: trust at least `min_trust`; `classes` and `sources` as bitmasks (classes: bit 0 normal, 1 pinned, 2 cache, 3 episode; sources: bit 0 user, 1 agent, 2 tool, 3 web, 4 derived, 5 system; 0 for any); `session_no` 0 for any |
| `silt_context_json(store, text, embedding, dims, budget)` | A turn's context in `budget` characters, as JSON: `stable` (every pinned memory: put it first in the prompt), `stable_hash`, `fresh` (hits that fit) and `forms` |
| `silt_tool_get(store, tool, args, env, found)`, `silt_tool_put(store, tool, args, result, embedding, dims, env, tags, ntags, out_id)`, `silt_tool_invalidate(store, tag)` | The tool cache, for tools listed in `cache.tools`: a cached result's text (sets `*found`; the text is `NULL` when the call returned nothing), keeping one (`result` `NULL`: it returned nothing; `env` may be `NULL`), and deleting every result with a tag (returns how many) |
| `silt_brief_sources(store, scope)`, `silt_brief_put(store, scope, text, embedding, dims, sources, nsources, out_id)`, `silt_brief_json(store, scope)` | The brief: its trusted sources as `SiltHits`; keeping the summary your model wrote from them (`sources`: `nsources` 16-byte ids back to back); reading it back as JSON (`NULL`: none) |
| `silt_replay(store, session_no)` | One session's memories in the order they were written, as `SiltHits` (score 0); free with `silt_hits_free` |
| `silt_get_state(store, name, out_version)`, `silt_put_state(store, name, value, embedding, dims, expected, out_version)` | Named state: its value (free with `silt_string_free`) and 16-byte version, or `NULL` with no error if there is none; set it if its version is still `expected` (`NULL` for a new one), else it fails with `Stale`: read it again and retry |
| `silt_rewrite_on_surprise(store, id, text, embedding, dims, trust, source_kind, provenance, judge, user)` | New information about a memory. `judge(user, memory, new_text)` returns 0 consistent, 1 adds, 2 contradicts; the result is 0 accessed, 1 noted, 2 rewritten, 3 conflict noted (a less trusted source contradicted it), or -1 |
| `silt_sleep_with(store, gist, user)` | A sleep that fades with your summarizer: `gist(user, text, level, keep, out, cap)` writes the shorter text into `out` (at most `cap` bytes) and returns its length; 0 truncates instead. `keep` lists, joined by newlines, strings it must keep |
| `silt_advance_agent_clock(store, micros)` | Moves the agent clock forward, for demos and tests |
| `silt_write_keyed(store, key, text, embedding, dims, trust, out_id, &what)` | A fact that can change, with its key (`"maya | city"`): the memory holding the key is replaced, trust rules allowing. `what`: 0 written, 1 seen, 2 replaced, 3 noted (a less trusted source left a note). `out_id` and `what` may be `NULL` |
| `silt_facts_about_json(store, subject)`, `silt_facts_named_in_json(store, texts, n, hops)` | The keyed facts held about a subject, and the walk (the facts about the subjects `n` texts name, then about what those name), each as a JSON array of `{key, text, id}`; free with `silt_string_free` |
| `silt_set_cold_folder(store, folder)`, `silt_offload_archive(store, &files)`, `silt_fetch_archive(store, &files)` | Old archive files offloaded to `folder` (one per store), leaving a stub each, and read back from it when needed; fetching brings them home and removes the copies. `files` may be `NULL`. See [Offloading the archive](operations.md#offloading-the-archive) |
| `silt_set_cold_archive(store, &cold)`, `silt_set_default_cold_archive(&cold)` | The same with a cold archive of your own (a database, a service): a `SiltCold` of `user` and three callbacks, `put` (keep the bytes, write their location), `get` (return the bytes' length, copying them only if they fit; Silt calls again with room) and `remove`. They may be called from any thread that calls into the store. `examples/more.c` keeps them in memory |
| `silt_set_default_cold_folder(folder)` | The cold folder every store opened from then on starts with (`NULL`: none); open needs it to rebuild a missing `locator.silt` |
| `silt_snapshot(store, dir)` | A consistent copy into `dir`, a folder that becomes a store; again into the same folder, only what changed |
| `silt_set_setting(path, key, value)` | Changes one setting of a closed store, by dotted path; `value` as JSON |
| `silt_stats_json(store)`, `silt_meter_json(store)` | The store at a glance, and what it saved and spent, as JSON strings; free with `silt_string_free` |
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

`crates/silt-ffi/examples/more.c` runs named state, rewrite on surprise with a judge, recall with filters, context, the tool cache, the brief, fading with a summarizer, replay, a snapshot, settings, stats, the meter, the cold archive and keyed facts with the walk. `crates/silt-ffi/examples/encrypted.c` does the first example's steps with an encrypted store: create, refuse a wrong key, change the key, read back, copy a plain store.

```c
SiltStore *s = silt_create_encrypted("/tmp/silt-sealed", "demo-model", 4, "my phrase", NULL, NULL);
/* ... */
silt_close(s);
s = silt_open_with_key("/tmp/silt-sealed", "my phrase", NULL);
```

## Not in the C ABI

Versions beyond the current text (`recall_detail`), encrypted-store creation details beyond a passphrase or key, and the low-level calls. Use the Python or Node package for those. Ask for what you need, or call the Python package, which has all of it.
