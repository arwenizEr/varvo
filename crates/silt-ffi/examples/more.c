/* The rest of the C ABI: named state, rewrite on surprise with a judge, fading with a summarizer,
 * replay, snapshots, settings, stats and the meter. */
#include <stdio.h>
#include <string.h>
#include "silt.h"

static int fail(const char *what) { fprintf(stderr, "%s: %s\n", what, silt_last_error()); return 1; }

static int contradicts(void *user, const char *memory, const char *new_text) { (void)memory; (void)new_text; ++*(int *)user; return 2; }

static size_t summarize(void *user, const char *text, uint8_t level, const char *keep, char *out, size_t cap) {
    (void)level; (void)keep; ++*(int *)user;
    const char *g = strstr(text, "Porto") ? "Lives in Porto" : "";
    size_t n = strlen(g) < cap ? strlen(g) : cap;
    memcpy(out, g, n);
    return n;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: more <empty folder>\n"); return 2; }
    char path[4096], snap[4096];
    snprintf(path, sizeof path, "%s/store", argv[1]);
    snprintf(snap, sizeof snap, "%s/snap", argv[1]);
    SiltStore *s = silt_create(path, "demo-model", 4);
    if (!s || silt_close(s) != 0) return fail("create");
    if (silt_set_setting(path, "helper_model.min_tokens", "0") != 0) return fail("set");
    s = silt_open(path);
    if (!s) return fail("open");

    float e[4] = {0, 1, 0, 0}, e2[4] = {0.8f, 0.6f, 0, 0};
    uint8_t v1[16], v2[16], id[16];
    if (silt_put_state(s, "step", "planning", e, 4, NULL, v1) != 0) return fail("put");
    if (silt_put_state(s, "step", "booking", e, 4, v1, v2) != 0) return fail("put again");
    if (silt_put_state(s, "step", "late", e, 4, v1, NULL) == 0) { fprintf(stderr, "a stale put was taken\n"); return 1; }
    printf("stale: %s\n", strstr(silt_last_error(), "Stale") ? "refused" : silt_last_error());
    uint8_t got[16];
    char *st = silt_get_state(s, "step", got);
    printf("state: %s, current version %s\n", st, memcmp(got, v2, 16) == 0 ? "yes" : "no");
    silt_string_free(st);
    if (silt_get_state(s, "nothing", NULL) || silt_last_error()) { fprintf(stderr, "a missing state is not NULL without error\n"); return 1; }

    if (silt_write(s, "Maya lives in Lisbon near the river", e, 4, 3, 0, "{\"origin\":\"c\"}", id) != 0 || silt_flush(s) != 0) return fail("write");
    int asked = 0;
    int a = silt_rewrite_on_surprise(s, id, "Maya moved to Porto", e2, 4, 3, 0, "{\"origin\":\"c\"}", contradicts, &asked);
    printf("rewrite: %d (judge asked %d)\n", a, asked);
    char *t = silt_current_text(s, id);
    printf("now: %s\n", t);
    silt_string_free(t);

    int summaries = 0;
    /* sixty agent hours later the memory is weak: silt_sleep_with fades it through summarize */
    if (silt_advance_agent_clock(s, 60LL * 3600 * 1000000) != 0 || silt_sleep_with(s, summarize, &summaries) != 0) return fail("sleep with");
    t = silt_current_text(s, id);
    printf("faded: %s (summarizer asked %d)\n", t, summaries);
    silt_string_free(t);

    SiltHits *r = silt_replay(s, 0);
    if (!r) return fail("replay");
    silt_hits_free(r);
    char *stats = silt_stats_json(s), *meter = silt_meter_json(s);
    printf("stats: %s\n", strstr(stats, "\"memories\"") ? "json" : stats);
    printf("meter: %s\n", strstr(meter, "\"counters\"") ? "json" : meter);
    silt_string_free(stats);
    silt_string_free(meter);
    if (silt_snapshot(s, snap) != 0) return fail("snapshot");
    if (silt_close(s) != 0) return fail("close");
    SiltStore *c = silt_open(snap);
    if (!c) return fail("open snapshot");
    t = silt_current_text(c, id);
    printf("snapshot: %s\n", t);
    silt_string_free(t);
    return silt_close(c) == 0 ? 0 : fail("close snapshot");
}
