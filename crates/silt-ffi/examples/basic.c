/* A C program using Silt: create a store, write two memories, recall one, delete, close. */
#include <stdio.h>
#include <string.h>
#include "silt.h"

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: basic <empty folder>\n"); return 2; }
    SiltStore *s = silt_create(argv[1], "demo-model", 4);
    if (!s) { fprintf(stderr, "create: %s\n", silt_last_error()); return 1; }
    float tea[4] = {1, 0, 0, 0}, coffee[4] = {0, 1, 0, 0};
    uint8_t id[16];
    if (silt_write(s, "The user prefers tea", tea, 4, 3, 0, "{\"origin\":\"c\"}", id) != 0
        || silt_write(s, "The office has a coffee machine", coffee, 4, 3, 0, "{\"origin\":\"c\"}", NULL) != 0
        || silt_flush(s) != 0) {
        fprintf(stderr, "write: %s\n", silt_last_error());
        return 1;
    }
    float cue[4] = {0.9f, 0.1f, 0, 0};
    SiltHits *h = silt_recall(s, "what does the user drink?", cue, 4, 1);
    if (!h || h->len != 1) { fprintf(stderr, "recall: %s\n", silt_last_error()); return 1; }
    printf("%s (trust %d)\n", h->hits[0].text, h->hits[0].trust);
    int same = memcmp(h->hits[0].id, id, 16) == 0;
    silt_hits_free(h);
    if (silt_write(s, "bad", tea, 4, 3, 0, "not json", NULL) == 0) { fprintf(stderr, "a bad provenance was accepted\n"); return 1; }
    printf("refused: %s\n", silt_last_error() ? "yes" : "no");
    if (silt_delete(s, id) != 0 || silt_sleep(s) != 0 || silt_close(s) != 0) { fprintf(stderr, "end: %s\n", silt_last_error()); return 1; }
    return same ? 0 : 1;
}
