# Using Varvo from C (and other languages)

`crates/varvo-ffi` is a C ABI over the core library: create or open a store, write, recall, delete, sleep and close. Anything that can call C can use it: C and C++ directly, and Go (cgo), Swift, Zig or Ruby through their foreign-function interfaces. For Node.js and TypeScript there is a native package instead: see [Node.js and TypeScript](node.md). The header is `crates/varvo-ffi/include/varvo.h`.

## Build

```bash
cargo build --release -p varvo-ffi
# target/release/libvarvo_ffi.a (static) and libvarvo_ffi.dylib / .so (shared)
cc my_program.c -I crates/varvo-ffi/include target/release/libvarvo_ffi.a -framework CoreFoundation -framework Security -o my_program   # macOS
cc my_program.c -I crates/varvo-ffi/include target/release/libvarvo_ffi.a -lpthread -ldl -lm -o my_program                            # Linux
```

## The calls

| Call | What it does |
| --- | --- |
| `varvo_create(path, model_id, dims)` | Creates a store in an empty folder, for an embedding model and its dimensions. Returns a `VarvoStore*`, or `NULL` |
| `varvo_open(path)`, `varvo_join(path)` | Opens a store as its owner; `join` becomes a guest if another program owns it |
| `varvo_write(store, text, embedding, dims, trust, source_kind, provenance, out_id)` | Writes a memory. `trust` 0–3; `source_kind` 0 user, 1 agent, 2 tool, 3 web; `provenance` a JSON object with at least one key. The new id goes to `out_id` (16 bytes, or `NULL`). The write is queued: `varvo_flush` waits until it is on disk |
| `varvo_flush(store)` | Waits until every write so far is on disk |
| `varvo_recall(store, text, embedding, dims, k)` | The `k` best matches by meaning and exact words, as a `VarvoHits*`: `hits[i].id`, `.text`, `.score`, `.trust`, `.level`. Free it with `varvo_hits_free` |
| `varvo_delete(store, id)` | Deletes a memory; the next sleep removes its bytes from every file |
| `varvo_sleep(store)` | Housekeeping when idle: expiry, purges, compaction, pointer repair. Nothing fades (see `varvo_sleep_with` and `varvo_sleep_dialogue`) |
| `varvo_sleep_dialogue(store)` | A sleep with the built-in `Dialogue` fade, no model: conversation memories (`user: ...` / `assistant: ...` turns) keep the user's words whole and lose the replies first |
| `varvo_sleep_dialogue_as(store, user)` | `varvo_sleep_dialogue` with another name for the user's role (`"customer"`, `"client"`) |
| `varvo_current_text(store, id)` | A memory's current text, as a string you free with `varvo_string_free`; `NULL` if the memory is gone |
| `varvo_close(store)` | Waits for every write, saves the caches and frees the store, even when it fails (-1): never use or close it again |
| `varvo_create_encrypted(path, model_id, dims, passphrase, key, key_id)` | Creates an encrypted store. Give a passphrase (`key` `NULL`), or 32 key bytes from your keychain (`passphrase` `NULL`) named `key_id` |
| `varvo_open_with_key(path, passphrase, key)`, `varvo_join_with_key(path, passphrase, key)` | Open an encrypted store. Without its key `varvo_open` fails with `KeyNeeded`; a wrong key fails with `WrongKey` |
| `varvo_change_key(path, passphrase, key, new_passphrase, new_key, new_key_id)` | Wraps a closed encrypted store's data key with a new key; the old one stops working |
| `varvo_encrypt_into(path, to, passphrase, key, key_id)` | Copies a closed plain store into `to`, a new folder, as an encrypted store; the plain store is left as it was |
| `varvo_migrate(path, to, passphrase, key)` | Copies a closed store made under Varvo's first name, Silt, into `to`, a new folder, in Varvo's format. For a plain store pass `NULL` for both key arguments; an encrypted one needs its passphrase or 32-byte key, which opens the copy too |
| `varvo_recall_filtered(store, text, embedding, dims, k, min_trust, classes, sources, session_no)` | Recall with filters: trust at least `min_trust`; `classes` and `sources` as bitmasks (classes: bit 0 normal, 1 pinned, 2 cache, 3 episode; sources: bit 0 user, 1 agent, 2 tool, 3 web, 4 derived, 5 system; 0 for any); `session_no` 0 for any Memories that stand for a file (`media`) and recall by kind are not in the C API yet: use Rust, Python or Node for them. |
| `varvo_context_json(store, text, embedding, dims, budget)` | A turn's context in `budget` bytes of UTF-8 text (characters, in English), as JSON: `stable` (every pinned memory: put it first in the prompt), `stable_hash`, `fresh` (hits that fit, each with `stale`: a file it is about changed since) and `forms` |
| `varvo_context_whole_json(store, text, embedding, dims, budget, whole)` | `varvo_context_json`, and with `whole` non-zero faded memories at their verbatim text: for a question about what the assistant said |
| `varvo_tool_get(store, tool, args, env, found)`, `varvo_tool_put(store, tool, args, result, embedding, dims, env, tags, ntags, out_id)`, `varvo_tool_invalidate(store, tag)` | The tool cache, for tools listed in `cache.tools`: a cached result's text (sets `*found`; the text is `NULL` when the call returned nothing), keeping one (`result` `NULL`: it returned nothing; `env` may be `NULL`), and deleting every result with a tag (returns how many) |
| `varvo_brief_sources(store, scope)`, `varvo_brief_put(store, scope, text, embedding, dims, sources, nsources, out_id)`, `varvo_brief_json(store, scope)` | The brief: its trusted sources as `VarvoHits`; keeping the summary your model wrote from them (`sources`: `nsources` 16-byte ids back to back); reading it back as JSON (`NULL`: none) |
| `varvo_replay(store, session_no)` | One session's memories in the order they were written, as `VarvoHits` (score 0); free with `varvo_hits_free` |
| `varvo_get_state(store, name, out_version)`, `varvo_put_state(store, name, value, embedding, dims, expected, out_version)` | Named state: its value (free with `varvo_string_free`) and 16-byte version, or `NULL` with no error if there is none; set it if its version is still `expected` (`NULL` for a new one), else it fails with `Stale`: read it again and retry |
| `varvo_rewrite_on_surprise(store, id, text, embedding, dims, trust, source_kind, provenance, judge, user)` | New information about a memory. `judge(user, memory, new_text)` returns 0 consistent, 1 adds, 2 contradicts; the result is 0 accessed, 1 noted, 2 rewritten, 3 conflict noted (a less trusted source contradicted it), or -1 |
| `varvo_sleep_with(store, gist, user)` | A sleep that fades with your summarizer: `gist(user, text, level, keep, out, cap)` writes the shorter text into `out` (at most `cap` bytes) and returns its length; 0 truncates instead. `keep` lists, joined by newlines, strings it must keep |
| `varvo_advance_agent_clock(store, micros)` | Moves the agent clock forward, for demos and tests |
| `varvo_write_keyed(store, key, text, embedding, dims, trust, out_id, &what)` | A fact that can change, with its key (`"maya | city"`): the memory holding the key is replaced, trust rules allowing. `what`: 0 written, 1 seen, 2 replaced, 3 noted (a less trusted source left a note). `out_id` and `what` may be `NULL` |
| `varvo_facts_about_json(store, subject)`, `varvo_facts_named_in_json(store, texts, n, hops)` | The keyed facts held about a subject, and the walk (the facts about the subjects `n` texts name, then about what those name; give it the question and 3 hops), each as a JSON array of `{key, text, id}`; free with `varvo_string_free` |
| `varvo_set_cold_folder(store, folder)`, `varvo_offload_archive(store, &files)`, `varvo_fetch_archive(store, &files)` | Old archive files offloaded to `folder` (one per store), leaving a stub each, and read back from it when needed; fetching brings them home and removes the copies. `files` may be `NULL`. See [Offloading the archive](operations.md#offloading-the-archive) |
| `varvo_set_cold_archive(store, &cold)`, `varvo_set_default_cold_archive(&cold)` | The same with a cold archive of your own (a database, a service): a `VarvoCold` of `user` and three callbacks, `put` (keep the bytes, write their location), `get` (return the bytes' length, copying them only if they fit; Varvo calls again with room) and `remove`. They may be called from any thread that calls into the store. `examples/more.c` keeps them in memory |
| `varvo_set_default_cold_folder(folder)` | The cold folder every store opened from then on starts with (`NULL`: none); open needs it to rebuild a missing `locator.vv` |
| `varvo_snapshot(store, dir)` | A consistent copy into `dir`, a folder that becomes a store; again into the same folder, only what changed |
| `varvo_set_setting(path, key, value)` | Changes one setting of a closed store, by dotted path; `value` as JSON |
| `varvo_stats_json(store)`, `varvo_meter_json(store)` | The store at a glance, and what it saved and spent, as JSON strings; free with `varvo_string_free` |
| `varvo_last_error()` | Why the last call on this thread failed, or `NULL` |

Every call that can fail returns 0 on success and -1 on failure (`NULL` for the constructors and `varvo_recall`); `varvo_last_error()` then has the reason, until your next call on that thread. Strings are UTF-8 and NUL-terminated. A `NULL` pointer where one is needed is refused, not followed.

## Example

`crates/varvo-ffi/examples/basic.c`, run by the crate's tests on macOS and Linux:

```c
VarvoStore *s = varvo_create("/tmp/varvo-demo", "demo-model", 4);
float tea[4] = {1, 0, 0, 0};
uint8_t id[16];
varvo_write(s, "The user prefers tea", tea, 4, 3, 0, "{\"origin\":\"c\"}", id);
varvo_flush(s);
float cue[4] = {0.9f, 0.1f, 0, 0};
VarvoHits *h = varvo_recall(s, "what does the user drink?", cue, 4, 1);
printf("%s (trust %d)\n", h->hits[0].text, h->hits[0].trust);   /* The user prefers tea (trust 3) */
varvo_hits_free(h);
varvo_close(s);
```

`crates/varvo-ffi/examples/more.c` runs named state, rewrite on surprise with a judge, recall with filters, context, the tool cache, the brief, fading with a summarizer, replay, a snapshot, settings, stats, the meter, the cold archive and keyed facts with the walk. `crates/varvo-ffi/examples/encrypted.c` does the first example's steps with an encrypted store: create, refuse a wrong key, change the key, read back, copy a plain store.

```c
VarvoStore *s = varvo_create_encrypted("/tmp/varvo-sealed", "demo-model", 4, "my phrase", NULL, NULL);
/* ... */
varvo_close(s);
s = varvo_open_with_key("/tmp/varvo-sealed", "my phrase", NULL);
```

## Not in the C ABI

Versions beyond the current text (`recall_detail`, `replaced_version`), encrypted-store creation details beyond a passphrase or key, and the low-level calls. Use the Python or Node package for those. Ask for what you need, or call the Python package, which has all of it.
