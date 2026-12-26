/* Varvo's C ABI. Every function that can fail returns 0 on success and -1 on failure (NULL for
 * the constructors); varvo_last_error() then says why, until the next call on that thread.
 * Strings are UTF-8 and NUL-terminated. Ids are 16 bytes. The library owns what it returns:
 * free a store with varvo_close and hits with varvo_hits_free. */
#ifndef VARVO_H
#define VARVO_H

#include <stddef.h>
#include <stdint.h>

typedef struct VarvoStore VarvoStore;

typedef struct {
    uint8_t id[16];
    const char *text; /* owned by the VarvoHits that holds it */
    double score;
    uint8_t trust;
    uint8_t level;
} VarvoHit;

typedef struct {
    VarvoHit *hits;
    size_t len;
} VarvoHits;

/* Creates a store in an empty folder, for an embedding model and its dimensions. */
VarvoStore *varvo_create(const char *path, const char *model_id, uint16_t dims);
/* Opens a store as its owner; another program holding it makes this fail ("Locked"). */
VarvoStore *varvo_open(const char *path);
/* Opens it as the owner if free, otherwise as a guest whose writes the owner applies. */
VarvoStore *varvo_join(const char *path);
/* Encrypted stores. A key is a passphrase (passphrase non-NULL, key NULL) or 32 bytes from a
 * keychain or KMS (key non-NULL, passphrase NULL), named by key_id (NULL: "external"). Opening an
 * encrypted store without its key fails with "KeyNeeded", with another one with "WrongKey". */
VarvoStore *varvo_create_encrypted(const char *path, const char *model_id, uint16_t dims,
                                 const char *passphrase, const uint8_t *key, const char *key_id);
VarvoStore *varvo_open_with_key(const char *path, const char *passphrase, const uint8_t *key);
VarvoStore *varvo_join_with_key(const char *path, const char *passphrase, const uint8_t *key);
/* Wraps a closed encrypted store's data key with a new key; the old one stops working. */
int varvo_change_key(const char *path, const char *passphrase, const uint8_t *key,
                    const char *new_passphrase, const uint8_t *new_key, const char *new_key_id);
/* Copies the closed plain store at path into to, a new folder, as an encrypted store. */
int varvo_encrypt_into(const char *path, const char *to, const char *passphrase, const uint8_t *key,
                      const char *key_id);
/* Copies a closed store in Silt's format (Varvo's first name) into to, a new folder, in Varvo's.
 * A plain store: passphrase and key NULL; an encrypted one: its key, which opens the copy too. */
int varvo_migrate(const char *path, const char *to, const char *passphrase, const uint8_t *key);
/* Waits for every write, saves the caches and frees the store, even when it fails (-1): never
 * use or close it again. NULL is allowed. */
int varvo_close(VarvoStore *store);

/* Writes a memory; dims floats at embedding. trust 0-3, source_kind 0 user, 1 agent, 2 tool,
 * 3 web. provenance is a JSON object with at least one key. The id goes to out_id. */
int varvo_write(VarvoStore *store, const char *text, const float *embedding, size_t dims,
               uint8_t trust, uint8_t source_kind, const char *provenance, uint8_t out_id[16]);
/* Waits until every write so far is on disk. */
int varvo_flush(VarvoStore *store);
/* The k best matches by meaning and exact words. Free the result with varvo_hits_free. */
VarvoHits *varvo_recall(VarvoStore *store, const char *text, const float *embedding, size_t dims, size_t k);
void varvo_hits_free(VarvoHits *hits);
/* Deletes a memory; the next sleep removes its bytes from every file. */
int varvo_delete(VarvoStore *store, const uint8_t id[16]);
/* Housekeeping when idle: no fading (no summarizer given), expiry, purges, compaction. */
int varvo_sleep(VarvoStore *store);
/* A memory's current text, or NULL if it is gone. Free it with varvo_string_free. */
char *varvo_current_text(VarvoStore *store, const uint8_t id[16]);
void varvo_string_free(char *s);

/* A consistent copy into dir, a folder that becomes a store; again into it, only what changed. */
int varvo_snapshot(VarvoStore *store, const char *dir);
/* A fact that can change, with its key ("maya | city"): the memory holding the key is replaced,
 * trust rules allowing. *out_what: 0 written, 1 seen (it said this), 2 replaced, 3 noted (a less
 * trusted source: a conflict note, unchanged). out_id and out_what may be NULL. */
int varvo_write_keyed(VarvoStore *store, const char *key, const char *text, const float *embedding, size_t dims, uint8_t trust, uint8_t out_id[16], int *out_what);
/* The keyed facts held about subject, as a JSON array of {key, text, id}. Free with varvo_string_free. */
char *varvo_facts_about_json(VarvoStore *store, const char *subject);
/* The walk: the keyed facts about the subjects the n texts name, then about what those name, up to
 * hops times (2 is a good default), as JSON like varvo_facts_about_json. */
char *varvo_facts_named_in_json(VarvoStore *store, const char *const *texts, size_t n, unsigned hops);
/* Offloaded archive files go to, and are fetched from, this folder (one per store). */
int varvo_set_cold_folder(VarvoStore *store, const char *folder);
/* The cold folder every store opened from now on starts with (open may need it to rebuild);
 * NULL for none. */
int varvo_set_default_cold_folder(const char *folder);
/* A cold archive of your own (a database, a service): Varvo calls these from any thread that
 * calls into the store, so they must be safe there; user and the functions stay valid while a
 * store uses them.
 * put: keep data (len bytes, the archive file `name`); write where it went, NUL-terminated, into
 *      location (at most cap bytes); return 0, or nonzero on failure.
 * get: the bytes at location: return their length, copying them into out only if they fit in
 *      cap (Varvo then calls again with room); SIZE_MAX on failure.
 * remove: remove them; 0 also when they are already gone. */
typedef struct {
    void *user;
    int (*put)(void *user, const char *name, const uint8_t *data, size_t len, char *location, size_t cap);
    size_t (*get)(void *user, const char *location, uint8_t *out, size_t cap);
    int (*remove)(void *user, const char *location);
} VarvoCold;
int varvo_set_cold_archive(VarvoStore *store, const VarvoCold *cold);
/* The cold archive every store opened from now on starts with; NULL for none. */
int varvo_set_default_cold_archive(const VarvoCold *cold);
/* Moves every archive file but the newest to the cold folder; how many in *files (may be NULL). */
int varvo_offload_archive(VarvoStore *store, uint64_t *files);
/* Brings every offloaded archive file back and removes its copy; how many in *files. */
int varvo_fetch_archive(VarvoStore *store, uint64_t *files);
/* Changes one setting of a closed store by dotted path ("recall.meaning_weight"); value as JSON. */
int varvo_set_setting(const char *path, const char *key, const char *value);
/* The store at a glance, and what it saved and spent, as JSON. Free with varvo_string_free. */
char *varvo_stats_json(VarvoStore *store);
char *varvo_meter_json(VarvoStore *store);
/* One session's memories in the order they were written (score 0). Free with varvo_hits_free. */
VarvoHits *varvo_replay(VarvoStore *store, uint64_t session_no);
/* A named state's value (free with varvo_string_free) and its version, or NULL with no error. */
char *varvo_get_state(VarvoStore *store, const char *name, uint8_t out_version[16]);
/* Sets a named state if its version is still expected (NULL for a new one); "Stale" if not. */
int varvo_put_state(VarvoStore *store, const char *name, const char *value, const float *embedding,
                   size_t dims, const uint8_t *expected, uint8_t out_version[16]);
/* New information about a memory: judge returns 0 consistent, 1 adds, 2 contradicts. Returns
 * 0 accessed, 1 noted, 2 rewritten, 3 conflict noted (a less trusted source), or -1. */
typedef int (*VarvoJudge)(void *user, const char *memory, const char *new_text);
int varvo_rewrite_on_surprise(VarvoStore *store, const uint8_t id[16], const char *text,
                             const float *embedding, size_t dims, uint8_t trust, uint8_t source_kind,
                             const char *provenance, VarvoJudge judge, void *user);
/* A sleep that fades with your summarizer: write the shorter text into out (at most cap bytes)
 * and return its length; 0 truncates instead. keep: strings it must keep, joined by newlines. */
typedef size_t (*VarvoGist)(void *user, const char *text, uint8_t level, const char *keep, char *out, size_t cap);
int varvo_sleep_with(VarvoStore *store, VarvoGist gist, void *user);
/* A sleep with the built-in Dialogue fade, no model: conversation memories written as "user: ..." /
 * "assistant: ..." turns keep the user's words whole and lose the replies first. */
int varvo_sleep_dialogue(VarvoStore *store);
/* varvo_sleep_dialogue with another name for the user's role ("customer:", "client:"). */
int varvo_sleep_dialogue_as(VarvoStore *store, const char *user);
/* Recall with filters: trust at least min_trust; classes and sources as bitmasks (bit 0 normal or
 * user, 1 pinned or agent, 2 cache or tool, 3 episode or web, 4 derived, 5 system; 0: any);
 * session_no 0: any. Free with varvo_hits_free. */
VarvoHits *varvo_recall_filtered(VarvoStore *store, const char *text, const float *embedding, size_t dims,
                               size_t k, uint8_t min_trust, uint32_t classes, uint32_t sources, uint64_t session_no);
/* A turn's context in budget bytes of UTF-8 text, as JSON: stable, stable_hash, fresh, forms. */
char *varvo_context_json(VarvoStore *store, const char *text, const float *embedding, size_t dims, size_t budget);
/* varvo_context_json, and with whole non-zero faded memories in their verbatim text: for a question
 * about what the assistant said. */
char *varvo_context_whole_json(VarvoStore *store, const char *text, const float *embedding, size_t dims, size_t budget,
                               int whole);
/* The tool cache (tools listed in cache.tools). varvo_tool_get sets *found; its text is NULL when
 * the cached call returned nothing. result NULL: it returned nothing. Free texts with varvo_string_free. */
char *varvo_tool_get(VarvoStore *store, const char *tool, const char *args, const char *env, int *found);
int varvo_tool_put(VarvoStore *store, const char *tool, const char *args, const char *result,
                  const float *embedding, size_t dims, const char *env, const char *const *tags, size_t ntags,
                  uint8_t out_id[16]);
int64_t varvo_tool_invalidate(VarvoStore *store, const char *tag);
/* The brief: its trusted sources (VarvoHits), keeping the summary your model wrote from them
 * (sources: nsources ids of 16 bytes back to back), and reading it back as JSON (NULL: none). */
VarvoHits *varvo_brief_sources(VarvoStore *store, const char *scope);
int varvo_brief_put(VarvoStore *store, const char *scope, const char *text, const float *embedding, size_t dims,
                   const uint8_t *sources, size_t nsources, uint8_t out_id[16]);
char *varvo_brief_json(VarvoStore *store, const char *scope);
/* Moves the agent clock forward by micros, as if the agent had worked that long (demos, tests). */
int varvo_advance_agent_clock(VarvoStore *store, int64_t micros);

/* Why the last call on this thread failed, or NULL. Valid until the next call. */
const char *varvo_last_error(void);

#endif
