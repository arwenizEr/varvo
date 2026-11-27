/* Encrypted stores from C: create one with a passphrase, refuse a wrong one, change the key to a
 * 32-byte key, read a memory back, and copy a plain store into an encrypted one. */
#include <stdio.h>
#include <string.h>
#include "silt.h"

static int fail(const char *what) { fprintf(stderr, "%s: %s\n", what, silt_last_error()); return 1; }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: encrypted <empty folder>\n"); return 2; }
    char sealed[4096], plain[4096], copy[4096];
    snprintf(sealed, sizeof sealed, "%s/sealed", argv[1]);
    snprintf(plain, sizeof plain, "%s/plain", argv[1]);
    snprintf(copy, sizeof copy, "%s/copy", argv[1]);
    float e[4] = {1, 0, 0, 0};
    uint8_t id[16], key[32];
    memset(key, 7, sizeof key);

    SiltStore *s = silt_create_encrypted(sealed, "demo-model", 4, "c phrase", NULL, NULL);
    if (!s) return fail("create");
    if (silt_write(s, "a sealed note", e, 4, 3, 0, "{\"origin\":\"c\"}", id) != 0 || silt_close(s) != 0) return fail("write");
    if (silt_open(sealed)) { fprintf(stderr, "opened without its key\n"); return 1; }
    printf("no key: %s\n", silt_last_error());
    if (silt_open_with_key(sealed, "wrong", NULL)) { fprintf(stderr, "opened with a wrong key\n"); return 1; }
    printf("wrong key: %s\n", silt_last_error());
    if (silt_open_with_key(sealed, "c phrase", key)) { fprintf(stderr, "took two keys\n"); return 1; }
    if (silt_change_key(sealed, "c phrase", NULL, NULL, key, "test-key") != 0) return fail("change key");
    s = silt_join_with_key(sealed, NULL, key);
    if (!s) return fail("join");
    char *t = silt_current_text(s, id);
    if (!t) return fail("current");
    printf("read back: %s\n", t);
    silt_string_free(t);
    if (silt_close(s) != 0) return fail("close");

    s = silt_create(plain, "demo-model", 4);
    if (!s || silt_write(s, "a plain note", e, 4, 3, 0, "{\"origin\":\"c\"}", id) != 0 || silt_close(s) != 0) return fail("plain");
    if (silt_encrypt_into(plain, copy, NULL, key, "test-key") != 0) return fail("encrypt into");
    s = silt_open_with_key(copy, NULL, key);
    if (!s) return fail("open copy");
    t = silt_current_text(s, id);
    printf("copied: %s\n", t ? t : "(none)");
    silt_string_free(t);
    return silt_close(s) == 0 ? 0 : fail("close copy");
}
