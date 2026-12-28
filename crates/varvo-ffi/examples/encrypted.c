/* Encrypted stores from C: create one with a passphrase, refuse a wrong one, change the key to a
 * 32-byte key, read a memory back, and copy a plain store into an encrypted one. */
#include <stdio.h>
#include <string.h>
#include "varvo.h"

static int fail(const char *what) { fprintf(stderr, "%s: %s\n", what, varvo_last_error()); return 1; }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: encrypted <empty folder>\n"); return 2; }
    char sealed[4096], plain[4096], copy[4096];
    snprintf(sealed, sizeof sealed, "%s/sealed", argv[1]);
    snprintf(plain, sizeof plain, "%s/plain", argv[1]);
    snprintf(copy, sizeof copy, "%s/copy", argv[1]);
    float e[4] = {1, 0, 0, 0};
    uint8_t id[16], key[32];
    memset(key, 7, sizeof key);

    VarvoStore *s = varvo_create_encrypted(sealed, "demo-model", 4, "c phrase", NULL, NULL);
    if (!s) return fail("create");
    if (varvo_write(s, "a sealed note", e, 4, 3, 0, "{\"origin\":\"c\"}", id) != 0 || varvo_close(s) != 0) return fail("write");
    if (varvo_open(sealed)) { fprintf(stderr, "opened without its key\n"); return 1; }
    printf("no key: %s\n", varvo_last_error());
    if (varvo_open_with_key(sealed, "wrong", NULL)) { fprintf(stderr, "opened with a wrong key\n"); return 1; }
    printf("wrong key: %s\n", varvo_last_error());
    if (varvo_open_with_key(sealed, "c phrase", key)) { fprintf(stderr, "took two keys\n"); return 1; }
    if (varvo_change_key(sealed, "c phrase", NULL, NULL, key, "test-key") != 0) return fail("change key");
    s = varvo_join_with_key(sealed, NULL, key);
    if (!s) return fail("join");
    char *t = varvo_current_text(s, id);
    if (!t) return fail("current");
    printf("read back: %s\n", t);
    varvo_string_free(t);
    if (varvo_close(s) != 0) return fail("close");

    s = varvo_create(plain, "demo-model", 4);
    if (!s || varvo_write(s, "a plain note", e, 4, 3, 0, "{\"origin\":\"c\"}", id) != 0 || varvo_close(s) != 0) return fail("plain");
    if (varvo_encrypt_into(plain, copy, NULL, key, "test-key") != 0) return fail("encrypt into");
    s = varvo_open_with_key(copy, NULL, key);
    if (!s) return fail("open copy");
    t = varvo_current_text(s, id);
    printf("copied: %s\n", t ? t : "(none)");
    varvo_string_free(t);
    return varvo_close(s) == 0 ? 0 : fail("close copy");
}
