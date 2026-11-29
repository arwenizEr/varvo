/* The rest of the C ABI: named state, rewrite on surprise with a judge, fading with a summarizer,
 * replay, snapshots, settings, stats, the meter and the cold archive. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "varvo.h"

static int fail(const char *what) { fprintf(stderr, "%s: %s\n", what, varvo_last_error()); return 1; }

static int contradicts(void *user, const char *memory, const char *new_text) { (void)memory; (void)new_text; ++*(int *)user; return 2; }

static size_t summarize(void *user, const char *text, uint8_t level, const char *keep, char *out, size_t cap) {
    (void)level; (void)keep; ++*(int *)user;
    const char *g = strstr(text, "Porto") ? "Lives in Porto" : "";
    size_t n = strlen(g) < cap ? strlen(g) : cap;
    memcpy(out, g, n);
    return n;
}

/* A cold archive in memory: the shape of one kept in a database or a service. */
typedef struct { char names[8][64]; uint8_t *data[8]; size_t len[8]; int puts, gets; } Shelf;

static int shelf_put(void *user, const char *name, const uint8_t *data, size_t len, char *location, size_t cap) {
    Shelf *s = user;
    for (int i = 0; i < 8; i++) if (!s->data[i]) {
        snprintf(s->names[i], sizeof s->names[i], "shelf:%s", name);
        s->data[i] = malloc(len);
        memcpy(s->data[i], data, len);
        s->len[i] = len;
        snprintf(location, cap, "%s", s->names[i]);
        s->puts++;
        return 0;
    }
    return 1;
}

static size_t shelf_get(void *user, const char *location, uint8_t *out, size_t cap) {
    Shelf *s = user;
    for (int i = 0; i < 8; i++) if (s->data[i] && !strcmp(s->names[i], location)) {
        if (s->len[i] <= cap) { memcpy(out, s->data[i], s->len[i]); s->gets++; }
        return s->len[i];
    }
    return SIZE_MAX;
}

static int shelf_remove(void *user, const char *location) {
    Shelf *s = user;
    for (int i = 0; i < 8; i++) if (s->data[i] && !strcmp(s->names[i], location)) { free(s->data[i]); s->data[i] = NULL; }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: more <empty folder>\n"); return 2; }
    char path[4096], snap[4096];
    snprintf(path, sizeof path, "%s/store", argv[1]);
    snprintf(snap, sizeof snap, "%s/snap", argv[1]);
    VarvoStore *s = varvo_create(path, "demo-model", 4);
    if (!s || varvo_close(s) != 0) return fail("create");
    if (varvo_set_setting(path, "helper_model.min_tokens", "0") != 0) return fail("set");
    if (varvo_set_setting(path, "archive.file_mb", "0") != 0) return fail("set archive");
    if (varvo_set_setting(path, "cache.tools.weather", "{\"version\": \"1\", \"ttl_seconds\": 3600}") != 0) return fail("set tools");
    s = varvo_open(path);
    if (!s) return fail("open");

    float e[4] = {0, 1, 0, 0}, e2[4] = {0.8f, 0.6f, 0, 0};
    uint8_t v1[16], v2[16], id[16];
    if (varvo_put_state(s, "step", "planning", e, 4, NULL, v1) != 0) return fail("put");
    if (varvo_put_state(s, "step", "booking", e, 4, v1, v2) != 0) return fail("put again");
    if (varvo_put_state(s, "step", "late", e, 4, v1, NULL) == 0) { fprintf(stderr, "a stale put was taken\n"); return 1; }
    printf("stale: %s\n", strstr(varvo_last_error(), "Stale") ? "refused" : varvo_last_error());
    uint8_t got[16];
    char *st = varvo_get_state(s, "step", got);
    printf("state: %s, current version %s\n", st, memcmp(got, v2, 16) == 0 ? "yes" : "no");
    varvo_string_free(st);
    if (varvo_get_state(s, "nothing", NULL) || varvo_last_error()) { fprintf(stderr, "a missing state is not NULL without error\n"); return 1; }

    if (varvo_write(s, "Maya lives in Lisbon near the river", e, 4, 3, 0, "{\"origin\":\"c\"}", id) != 0 || varvo_flush(s) != 0) return fail("write");
    int asked = 0;
    int a = varvo_rewrite_on_surprise(s, id, "Maya moved to Porto", e2, 4, 3, 0, "{\"origin\":\"c\"}", contradicts, &asked);
    printf("rewrite: %d (judge asked %d)\n", a, asked);
    char *t = varvo_current_text(s, id);
    printf("now: %s\n", t);
    varvo_string_free(t);

    /* recall with filters: trust 3 only, user source only */
    float web[4] = {0.79f, 0.61f, 0, 0};
    if (varvo_write(s, "a web page says Maya moved to Faro", web, 4, 0, 3, "{\"url\":\"x\"}", NULL) != 0 || varvo_flush(s) != 0) return fail("write web");
    VarvoHits *f = varvo_recall_filtered(s, "where does Maya live", e2, 4, 5, 3, 0, 1u << 0, 0);
    int only_trusted = f != NULL;
    for (size_t i = 0; f && i < f->len; i++) only_trusted &= f->hits[i].trust == 3;
    printf("filtered: %s, %zu hits\n", only_trusted ? "trusted only" : "not filtered", f ? f->len : 0);
    varvo_hits_free(f);
    char *ctx = varvo_context_json(s, "where does Maya live", e2, 4, 500);
    printf("context: %s\n", ctx && strstr(ctx, "\"stable\"") && strstr(ctx, "\"fresh\"") ? "json" : "missing");
    varvo_string_free(ctx);
    /* the tool cache */
    int found = 1;
    char *miss = varvo_tool_get(s, "weather", "{\"city\":\"Paris\"}", NULL, &found);
    const char *tags[1] = {"paris"};
    float te[4] = {1, 0, 0, 0};
    if (varvo_tool_put(s, "weather", "{\"city\":\"Paris\"}", "sunny", te, 4, NULL, tags, 1, NULL) != 0) return fail("tool put");
    char *hit = varvo_tool_get(s, "weather", "{\"city\":\"Paris\"}", NULL, &found);
    printf("tool: miss %s, hit %s (found %d), invalidated %lld\n", miss ? miss : "none", hit ? hit : "none", found, (long long)varvo_tool_invalidate(s, "paris"));
    varvo_string_free(hit);
    /* the brief: no scope written, so no sources and no brief */
    VarvoHits *bs = varvo_brief_sources(s, "project-x");
    char *brief = varvo_brief_json(s, "project-x");
    printf("brief: %zu sources, %s\n", bs ? bs->len : 99, brief ? brief : "none");
    varvo_hits_free(bs);

    int summaries = 0;
    /* long after its last use (the recalls above count as uses), the memory is weak: varvo_sleep_with fades it */
    if (varvo_advance_agent_clock(s, 2000LL * 3600 * 1000000) != 0 || varvo_sleep_with(s, summarize, &summaries) != 0) return fail("sleep with");
    t = varvo_current_text(s, id);
    printf("faded: %s (summarizer asked %d)\n", t, summaries);
    varvo_string_free(t);

    VarvoHits *r = varvo_replay(s, 0);
    if (!r) return fail("replay");
    varvo_hits_free(r);
    char *stats = varvo_stats_json(s), *meter = varvo_meter_json(s);
    printf("stats: %s\n", strstr(stats, "\"memories\"") ? "json" : stats);
    printf("meter: %s\n", strstr(meter, "\"counters\"") ? "json" : meter);
    varvo_string_free(stats);
    varvo_string_free(meter);
    float ke[4] = {0.2f, 0.4f, 0.6f, 0.8f};
    int what = -1;
    if (varvo_write_keyed(s, "Maya | city", "Maya lives in Lisbon", ke, 4, 3, NULL, &what) != 0 || what != 0) return fail("keyed write");
    if (varvo_write_keyed(s, "maya | city", "Maya moved to Porto", ke, 4, 3, NULL, &what) != 0 || what != 2) return fail("keyed replace");
    if (varvo_write_keyed(s, "Porto | country", "Porto is in Portugal", ke, 4, 3, NULL, &what) != 0) return fail("keyed second");
    char *about = varvo_facts_about_json(s, "maya");
    const char *found_texts[1] = {"Maya moved to Porto"};
    char *walked = varvo_facts_named_in_json(s, found_texts, 1, 2);
    printf("keyed: %s, %s\n", about && strstr(about, "Porto") && !strstr(about, "Lisbon") ? "replaced" : "wrong", walked && strstr(walked, "Portugal") ? "walked" : "not walked");
    varvo_string_free(about);
    varvo_string_free(walked);
    if (varvo_sleep_dialogue(s) != 0) return fail("sleep dialogue");
    printf("dialogue sleep: ok\n");
    if (varvo_snapshot(s, snap) != 0) return fail("snapshot");
    char far[4096];
    snprintf(far, sizeof far, "%s/far", argv[1]);
    uint64_t off = 0, back = 0;
    if (varvo_set_cold_folder(s, far) != 0 || varvo_offload_archive(s, &off) != 0 || varvo_fetch_archive(s, &back) != 0) return fail("cold");
    printf("cold: %s\n", off > 0 && off == back ? "offloaded and fetched back" : "nothing moved");
    Shelf shelf = {0};
    VarvoCold own = { &shelf, shelf_put, shelf_get, shelf_remove };
    if (varvo_set_cold_archive(s, &own) != 0 || varvo_offload_archive(s, &off) != 0 || varvo_fetch_archive(s, &back) != 0) return fail("own cold");
    int left = 0;
    for (int i = 0; i < 8; i++) left += shelf.data[i] != NULL;
    printf("own cold: %s\n", off > 0 && off == back && shelf.puts == (int)off && shelf.gets >= (int)off && left == 0 ? "put, checked, fetched back, removed" : "wrong");
    if (varvo_close(s) != 0) return fail("close");
    VarvoStore *c = varvo_open(snap);
    if (!c) return fail("open snapshot");
    t = varvo_current_text(c, id);
    printf("snapshot: %s\n", t);
    varvo_string_free(t);
    return varvo_close(c) == 0 ? 0 : fail("close snapshot");
}
