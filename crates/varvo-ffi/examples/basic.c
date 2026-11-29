/* A C program using Varvo: create a store, write two memories, recall one, delete, close. */
#include <stdio.h>
#include <string.h>
#include "varvo.h"

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: basic <empty folder>\n"); return 2; }
    VarvoStore *s = varvo_create(argv[1], "demo-model", 4);
    if (!s) { fprintf(stderr, "create: %s\n", varvo_last_error()); return 1; }
    float tea[4] = {1, 0, 0, 0}, coffee[4] = {0, 1, 0, 0};
    uint8_t id[16];
    if (varvo_write(s, "The user prefers tea", tea, 4, 3, 0, "{\"origin\":\"c\"}", id) != 0
        || varvo_write(s, "The office has a coffee machine", coffee, 4, 3, 0, "{\"origin\":\"c\"}", NULL) != 0
        || varvo_flush(s) != 0) {
        fprintf(stderr, "write: %s\n", varvo_last_error());
        return 1;
    }
    float cue[4] = {0.9f, 0.1f, 0, 0};
    VarvoHits *h = varvo_recall(s, "what does the user drink?", cue, 4, 1);
    if (!h || h->len != 1) { fprintf(stderr, "recall: %s\n", varvo_last_error()); return 1; }
    printf("%s (trust %d)\n", h->hits[0].text, h->hits[0].trust);
    int same = memcmp(h->hits[0].id, id, 16) == 0;
    varvo_hits_free(h);
    if (varvo_write(s, "bad", tea, 4, 3, 0, "not json", NULL) == 0) { fprintf(stderr, "a bad provenance was accepted\n"); return 1; }
    printf("refused: %s\n", varvo_last_error() ? "yes" : "no");
    if (varvo_delete(s, id) != 0 || varvo_sleep(s) != 0 || varvo_close(s) != 0) { fprintf(stderr, "end: %s\n", varvo_last_error()); return 1; }
    return same ? 0 : 1;
}
