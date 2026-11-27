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

/* Why the last call on this thread failed, or NULL. Valid until the next call. */
const char *silt_last_error(void);

#endif
