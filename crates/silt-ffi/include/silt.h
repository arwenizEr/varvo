/* Silt's C ABI. Every function that can fail returns 0 on success and -1 on failure (NULL for
 * the constructors); silt_last_error() then says why, until the next call on that thread.
 * Strings are UTF-8 and NUL-terminated. Ids are 16 bytes. The library owns what it returns:
 * free a store with silt_close and hits with silt_hits_free. */
#ifndef SILT_H
#define SILT_H

#include <stddef.h>
#include <stdint.h>

typedef struct SiltStore SiltStore;

typedef struct {
    uint8_t id[16];
    const char *text; /* owned by the SiltHits that holds it */
    double score;
    uint8_t trust;
    uint8_t level;
} SiltHit;

typedef struct {
    SiltHit *hits;
    size_t len;
} SiltHits;

/* Creates a store in an empty folder, for an embedding model and its dimensions. */
SiltStore *silt_create(const char *path, const char *model_id, uint16_t dims);
/* Opens a store as its owner; another program holding it makes this fail ("Locked"). */
SiltStore *silt_open(const char *path);
/* Opens it as the owner if free, otherwise as a guest whose writes the owner applies. */
SiltStore *silt_join(const char *path);
/* Encrypted stores. A key is a passphrase (passphrase non-NULL, key NULL) or 32 bytes from a
 * keychain or KMS (key non-NULL, passphrase NULL), named by key_id (NULL: "external"). Opening an
 * encrypted store without its key fails with "KeyNeeded", with another one with "WrongKey". */
SiltStore *silt_create_encrypted(const char *path, const char *model_id, uint16_t dims,
                                 const char *passphrase, const uint8_t *key, const char *key_id);
SiltStore *silt_open_with_key(const char *path, const char *passphrase, const uint8_t *key);
SiltStore *silt_join_with_key(const char *path, const char *passphrase, const uint8_t *key);
/* Wraps a closed encrypted store's data key with a new key; the old one stops working. */
int silt_change_key(const char *path, const char *passphrase, const uint8_t *key,
                    const char *new_passphrase, const uint8_t *new_key, const char *new_key_id);
/* Copies the closed plain store at path into to, a new folder, as an encrypted store. */
int silt_encrypt_into(const char *path, const char *to, const char *passphrase, const uint8_t *key,
                      const char *key_id);
/* Waits for every write, saves the caches and frees the store. NULL is allowed. */
int silt_close(SiltStore *store);

/* Writes a memory; dims floats at embedding. trust 0-3, source_kind 0 user, 1 agent, 2 tool,
 * 3 web. provenance is a JSON object with at least one key. The id goes to out_id. */
int silt_write(SiltStore *store, const char *text, const float *embedding, size_t dims,
               uint8_t trust, uint8_t source_kind, const char *provenance, uint8_t out_id[16]);
/* Waits until every write so far is on disk. */
int silt_flush(SiltStore *store);
/* The k best matches by meaning and exact words. Free the result with silt_hits_free. */
SiltHits *silt_recall(SiltStore *store, const char *text, const float *embedding, size_t dims, size_t k);
void silt_hits_free(SiltHits *hits);
/* Deletes a memory; the next sleep removes its bytes from every file. */
int silt_delete(SiltStore *store, const uint8_t id[16]);
/* Housekeeping when idle: no fading (no summarizer given), expiry, purges, compaction. */
int silt_sleep(SiltStore *store);
/* A memory's current text, or NULL if it is gone. Free it with silt_string_free. */
char *silt_current_text(SiltStore *store, const uint8_t id[16]);
void silt_string_free(char *s);

/* A consistent copy into dir, a folder that becomes a store; again into it, only what changed. */
int silt_snapshot(SiltStore *store, const char *dir);
/* A fact that can change, with its key ("maya | city"): the memory holding the key is replaced,
 * trust rules allowing. *out_what: 0 written, 1 seen (it said this), 2 replaced, 3 noted (a less
 * trusted source: a conflict note, unchanged). out_id and out_what may be NULL. */
int silt_write_keyed(SiltStore *store, const char *key, const char *text, const float *embedding, size_t dims, uint8_t trust, uint8_t out_id[16], int *out_what);
/* The keyed facts held about subject, as a JSON array of {key, text, id}. Free with silt_string_free. */
char *silt_facts_about_json(SiltStore *store, const char *subject);
/* The walk: the keyed facts about the subjects the n texts name, then about what those name, up to
 * hops times (2 is a good default), as JSON like silt_facts_about_json. */
char *silt_facts_named_in_json(SiltStore *store, const char *const *texts, size_t n, unsigned hops);
/* Offloaded archive files go to, and are fetched from, this folder (one per store). */
int silt_set_cold_folder(SiltStore *store, const char *folder);
/* The cold folder every store opened from now on starts with (open may need it to rebuild);
 * NULL for none. */
int silt_set_default_cold_folder(const char *folder);
/* A cold archive of your own (a database, a service): Silt calls these from any thread that
 * calls into the store, so they must be safe there; user and the functions stay valid while a
 * store uses them.
 * put: keep data (len bytes, the archive file `name`); write where it went, NUL-terminated, into
 *      location (at most cap bytes); return 0, or nonzero on failure.
 * get: the bytes at location: return their length, copying them into out only if they fit in
 *      cap (Silt then calls again with room); SIZE_MAX on failure.
 * remove: remove them; 0 also when they are already gone. */
typedef struct {
    void *user;
    int (*put)(void *user, const char *name, const uint8_t *data, size_t len, char *location, size_t cap);
    size_t (*get)(void *user, const char *location, uint8_t *out, size_t cap);
    int (*remove)(void *user, const char *location);
} SiltCold;
int silt_set_cold_archive(SiltStore *store, const SiltCold *cold);
/* The cold archive every store opened from now on starts with; NULL for none. */
int silt_set_default_cold_archive(const SiltCold *cold);
/* Moves every archive file but the newest to the cold folder; how many in *files (may be NULL). */
int silt_offload_archive(SiltStore *store, uint64_t *files);
/* Brings every offloaded archive file back and removes its copy; how many in *files. */
int silt_fetch_archive(SiltStore *store, uint64_t *files);
/* Changes one setting of a closed store by dotted path ("recall.meaning_weight"); value as JSON. */
int silt_set_setting(const char *path, const char *key, const char *value);
/* The store at a glance, and what it saved and spent, as JSON. Free with silt_string_free. */
char *silt_stats_json(SiltStore *store);
char *silt_meter_json(SiltStore *store);
/* One session's memories in the order they were written (score 0). Free with silt_hits_free. */
SiltHits *silt_replay(SiltStore *store, uint64_t session_no);
/* A named state's value (free with silt_string_free) and its version, or NULL with no error. */
char *silt_get_state(SiltStore *store, const char *name, uint8_t out_version[16]);
/* Sets a named state if its version is still expected (NULL for a new one); "Stale" if not. */
int silt_put_state(SiltStore *store, const char *name, const char *value, const float *embedding,
                   size_t dims, const uint8_t *expected, uint8_t out_version[16]);
/* New information about a memory: judge returns 0 consistent, 1 adds, 2 contradicts. Returns
 * 0 accessed, 1 noted, 2 rewritten, 3 conflict noted (a less trusted source), or -1. */
typedef int (*SiltJudge)(void *user, const char *memory, const char *new_text);
int silt_rewrite_on_surprise(SiltStore *store, const uint8_t id[16], const char *text,
                             const float *embedding, size_t dims, uint8_t trust, uint8_t source_kind,
                             const char *provenance, SiltJudge judge, void *user);
/* A sleep that fades with your summarizer: write the shorter text into out (at most cap bytes)
 * and return its length; 0 truncates instead. keep: strings it must keep, joined by newlines. */
typedef size_t (*SiltGist)(void *user, const char *text, uint8_t level, const char *keep, char *out, size_t cap);
int silt_sleep_with(SiltStore *store, SiltGist gist, void *user);
/* A sleep with the built-in Dialogue fade, no model: conversation memories written as "user: ..." /
 * "assistant: ..." turns keep the user's words whole and lose the replies first. */
int silt_sleep_dialogue(SiltStore *store);
/* Recall with filters: trust at least min_trust; classes and sources as bitmasks (bit 0 normal or
 * user, 1 pinned or agent, 2 cache or tool, 3 episode or web, 4 derived, 5 system; 0: any);
 * session_no 0: any. Free with silt_hits_free. */
SiltHits *silt_recall_filtered(SiltStore *store, const char *text, const float *embedding, size_t dims,
                               size_t k, uint8_t min_trust, uint32_t classes, uint32_t sources, uint64_t session_no);
/* A turn's context in budget characters, as JSON: stable, stable_hash, fresh, forms. */
char *silt_context_json(SiltStore *store, const char *text, const float *embedding, size_t dims, size_t budget);
/* The tool cache (tools listed in cache.tools). silt_tool_get sets *found; its text is NULL when
 * the cached call returned nothing. result NULL: it returned nothing. Free texts with silt_string_free. */
char *silt_tool_get(SiltStore *store, const char *tool, const char *args, const char *env, int *found);
int silt_tool_put(SiltStore *store, const char *tool, const char *args, const char *result,
                  const float *embedding, size_t dims, const char *env, const char *const *tags, size_t ntags,
                  uint8_t out_id[16]);
int64_t silt_tool_invalidate(SiltStore *store, const char *tag);
/* The brief: its trusted sources (SiltHits), keeping the summary your model wrote from them
 * (sources: nsources ids of 16 bytes back to back), and reading it back as JSON (NULL: none). */
SiltHits *silt_brief_sources(SiltStore *store, const char *scope);
int silt_brief_put(SiltStore *store, const char *scope, const char *text, const float *embedding, size_t dims,
                   const uint8_t *sources, size_t nsources, uint8_t out_id[16]);
char *silt_brief_json(SiltStore *store, const char *scope);
/* Moves the agent clock forward by micros, as if the agent had worked that long (demos, tests). */
int silt_advance_agent_clock(SiltStore *store, int64_t micros);

/* Why the last call on this thread failed, or NULL. Valid until the next call. */
const char *silt_last_error(void);

#endif
