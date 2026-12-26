//! Sleep fades weak memories, keeps keep-strings, expires caches; strength in recall.

use varvo_core::format::*;
use varvo_core::{Keep, Manifest, NewMemory, RecallOpts, Store, Truncate};
use std::fs;
use std::path::PathBuf;

const D: u16 = 4;
const HOUR: i64 = 3_600_000_000;
const LONG: &str = "On the trip the user said they moved to Paris in March and now work at the museum near the river with two colleagues every weekday";

fn store(name: &str, f: impl FnOnce(&mut Manifest)) -> (Store, PathBuf) {
    let root = std::env::temp_dir().join(format!("varvo-sleep-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    m.sleep.fade_batch = 1; // these tests check what a fade does; batching has its own test
    m.helper_model.min_tokens = 0; // and the helpers here are models with short texts; the minimum has its own test
    f(&mut m);
    (Store::create(&root, &m).unwrap(), root)
}

fn mem(text: &str, e: [f32; 4]) -> NewMemory {
    NewMemory { text: text.into(), embedding: e.to_vec(), trust: 3, provenance: r#"{"origin":"test"}"#.into(), ..Default::default() }
}

fn write(s: &Store, m: NewMemory) -> Id {
    let (id, p) = s.write(&m).unwrap();
    p.wait().unwrap();
    id
}

fn current(s: &Store, id: Id) -> VersionRecord {
    s.current(id).unwrap().unwrap().2
}

#[test]
fn weak_memories_fade_to_trimmed_then_gist_keeping_every_keep_string() {
    let (s, root) = store("fade", |_| {});
    let id = write(&s, NewMemory { keep: vec!["Paris".into(), "March".into()], ..mem(LONG, [1.0, 0.0, 0.0, 0.0]) });
    let old = current(&s, id);

    s.advance_agent_clock(HOUR); // used once, 1 h ago: B = -4.09, still verbatim
    assert_eq!(s.sleep(&Truncate).unwrap().faded, 0);

    s.advance_agent_clock(9 * HOUR); // 10 h: B = -5.24 < -5.1
    assert_eq!(s.sleep(&Truncate).unwrap().faded, 1);
    let v = current(&s, id);
    let t = v.body.text.clone().unwrap();
    assert_eq!((v.level, v.source_kind, v.trust, v.prev_version_id), (1, 4, 3, old.version_id));
    assert!(t.len() < LONG.len() && t.contains("Paris") && t.contains("March"), "{t}");
    assert_eq!(v.body.sources, Some(vec![(id, old.version_id)]));
    assert_eq!(v.embedding, old.embedding, "placement unchanged");
    assert!(s.replaced_version(id).unwrap().is_none(), "a fade replaced nothing a source said");
    let kept = VersionRecord { embedding: Embedding::F16(Vec::new()), ..old.clone() };
    assert_eq!(s.read_archive(1, 40).unwrap(), vec![Record::Version(kept)], "verbatim version archived, without its embedding");

    s.advance_agent_clock(40 * HOUR); // 50 h: B = -6.0 < -5.9
    s.sleep(&Truncate).unwrap();
    let v = current(&s, id);
    let t = v.body.text.clone().unwrap();
    assert_eq!(v.level, 2);
    assert!(t.split_whitespace().count() <= 14 && t.contains("Paris") && t.contains("March"), "{t}");

    s.advance_agent_clock(1000 * HOUR); // far below level 3: fading stops at the gist
    assert_eq!(s.sleep(&Truncate).unwrap().faded, 0);
    assert_eq!(current(&s, id).level, 2);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn importance_use_and_pinning_keep_memories_detailed() {
    let (s, root) = store("keep", |_| {});
    let plain = write(&s, mem(LONG, [1.0, 0.0, 0.0, 0.0]));
    let critical = write(&s, NewMemory { importance: 2, ..mem(LONG, [0.0, 1.0, 0.0, 0.0]) });
    let pinned = write(&s, NewMemory { class: CLASS_PINNED, ..mem(LONG, [0.0, 0.0, 1.0, 0.0]) });
    let used = write(&s, mem(LONG, [0.0, 0.0, 0.0, 1.0]));
    for _ in 0..10 {
        s.advance_agent_clock(HOUR);
        let t = s.agent_time();
        s.append_unchecked(1, Record::Small(SmallRecord { source_kind: 5, trust: 3, memory_id: used, time: t, body: SmallBody::Access })).wait().unwrap();
    }
    s.sleep(&Truncate).unwrap();
    assert_eq!(current(&s, plain).level, 1, "10 h unused");
    assert_eq!(current(&s, critical).level, 0, "critical: +1.0");
    assert_eq!(current(&s, pinned).level, 0, "pinned never fades");
    assert_eq!(current(&s, used).level, 0, "used every hour");
    s.advance_agent_clock(500 * HOUR);
    s.sleep(&Truncate).unwrap();
    assert_eq!(current(&s, pinned).level, 0);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn expired_cache_memories_are_tombstoned() {
    let (s, root) = store("expire", |m| m.cache.default_ttl_seconds = 1);
    let cached = write(&s, NewMemory { class: CLASS_CACHE, ..mem("tool result: 42", [1.0, 0.0, 0.0, 0.0]) });
    let kept = write(&s, mem("a normal memory", [1.0, 0.1, 0.0, 0.0]));
    assert_eq!(s.sleep(&Truncate).unwrap().expired, 0);
    std::thread::sleep(std::time::Duration::from_millis(1100));
    assert_eq!(s.sleep(&Truncate).unwrap().expired, 1);
    assert!(s.current(cached).unwrap().is_none());
    let hits = s.recall("", &[1.0, 0.0, 0.0, 0.0], RecallOpts { k: 5, probe: None, meaning_weight: Some(1.0) }).unwrap();
    assert_eq!(hits.iter().map(|h| h.memory_id).collect::<Vec<_>>(), vec![kept]);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn recall_prefers_the_stronger_of_two_equally_similar_memories() {
    // a store that weighs strength in recall (the default is 0, SPEC #142)
    let (s, root) = store("rank", |m| m.recall.strength_weight = 0.3);
    let weak = write(&s, mem("first", [1.0, 0.0, 0.0, 0.0]));
    let strong = write(&s, mem("second", [1.0, 0.0, 0.0, 0.0]));
    for _ in 0..5 {
        let t = s.agent_time();
        s.append_unchecked(1, Record::Small(SmallRecord { source_kind: 5, trust: 3, memory_id: strong, time: t, body: SmallBody::Access })).wait().unwrap();
    }
    s.advance_agent_clock(5 * HOUR);
    let hits = s.recall("", &[1.0, 0.0, 0.0, 0.0], RecallOpts { k: 2, probe: None, meaning_weight: Some(1.0) }).unwrap();
    assert_eq!(hits.iter().map(|h| h.memory_id).collect::<Vec<_>>(), vec![strong, weak]);
    fs::remove_dir_all(&root).unwrap();
}

struct Bad(fn(&str) -> String);
impl varvo_core::Gister for Bad {
    fn shorten(&self, text: &str, _level: u8, _keep: &[String]) -> String {
        (self.0)(text)
    }
}

#[test]
fn a_helper_that_returns_nothing_or_more_falls_back_to_truncation() {
    let (s, root) = store("bad-helper", |m| m.segments.max_record_bytes = 4096);
    let empty = write(&s, NewMemory { keep: vec!["Paris".into()], ..mem(LONG, [1.0, 0.0, 0.0, 0.0]) });
    s.advance_agent_clock(10 * HOUR);
    assert_eq!(s.sleep(&Bad(|_| String::new())).unwrap().faded, 1);
    let text = current(&s, empty).body.text.unwrap();
    assert_eq!(text, varvo_core::Gister::shorten(&Truncate, LONG, 1, &[]), "never an empty memory");
    assert!(text.contains("Paris"));

    let huge = write(&s, mem(LONG, [0.0, 1.0, 0.0, 0.0]));
    s.advance_agent_clock(10 * HOUR);
    let report = s.sleep(&Bad(|t| t.repeat(1000))).unwrap(); // 140 KB, far past max_record_bytes
    assert!(report.faded >= 1, "the bad output did not stop the sleep");
    assert!(current(&s, huge).body.text.unwrap().len() < LONG.len());
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn old_similar_gists_of_the_same_trust_merge_and_recall_returns_the_merged_memory_once() {
    let (s, root) = store("merge", |_| {});
    let about = |i: f32| [1.0, 0.02 * i, 0.0, 0.0];
    let members: Vec<Id> = (0..3)
        .map(|i| write(&s, NewMemory { keep: vec![["Alice", "Bob", "Carol"][i].into()], ..mem(&format!("{LONG} number {i}"), about(i as f32)) }))
        .collect();
    let agent = write(&s, NewMemory { source_kind: 1, trust: 2, ..mem(LONG, about(1.5)) }); // similar, but trust 2
    let other = write(&s, mem(LONG, [0.0, 0.0, 1.0, 0.0])); // trust 3, but unrelated
    for (i, id) in members.iter().enumerate() {
        for t in 0..=i {
            s.append_unchecked(1, Record::Small(SmallRecord { source_kind: 5, trust: 3, memory_id: *id, time: 1 + t as i64, body: SmallBody::Access })).wait().unwrap();
        }
    }
    s.advance_agent_clock(5000 * HOUR); // below every threshold, even with member 2's three uses
    let report = s.sleep(&Truncate).unwrap();
    assert_eq!(report.merged, 1, "{report:?}");

    let finals: Vec<VersionRecord> = members.iter().map(|id| current(&s, *id)).collect();
    let merged_id = finals[0].body.links.as_ref().unwrap()[0];
    for f in &finals {
        assert_eq!((f.level, f.body.text.as_deref(), f.body.links.as_ref().map(|l| l[0])), (3, Some(""), Some(merged_id)));
    }
    let merged = current(&s, merged_id);
    let text = merged.body.text.clone().unwrap();
    assert_eq!((merged.level, merged.trust, merged.source_kind, merged.access_count), (3, 3, 4, 1 + 2 + 3));
    assert!(text.contains("Alice") && text.contains("Bob") && text.contains("Carol"), "{text}");
    assert_eq!(merged.body.sources.as_ref().unwrap().len(), 3);
    assert_eq!((current(&s, agent).level, current(&s, other).level), (2, 2), "different trust or no neighbour: stays a gist");
    let archived: Vec<Record> = s.read_archive(1, 40).unwrap(); // the first block: a fade
    assert!(!archived.is_empty());

    let hits = s.recall("", &about(1.0), RecallOpts { k: 5, probe: None, meaning_weight: Some(1.0) }).unwrap();
    let ids: Vec<Id> = hits.iter().map(|h| h.memory_id).collect();
    assert_eq!(ids.iter().filter(|i| **i == merged_id).count(), 1, "merged memory once, members never");
    assert!(members.iter().all(|m| !ids.contains(m)));
    assert_eq!(hits.iter().find(|h| h.memory_id == merged_id).unwrap().text, text);
    drop(s);

    fs::remove_file(root.join("centroids.vv")).unwrap();
    fs::remove_file(root.join("clusters/c00000001/cache.vv")).unwrap();
    let s = Store::open(&root).unwrap();
    assert_eq!(current(&s, merged_id).body.text.unwrap(), text, "rebuilt from segments alone");
    assert_eq!(current(&s, members[2]).body.links.unwrap(), vec![merged_id]);
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

struct BadMerge;
impl varvo_core::Gister for BadMerge {
    fn shorten(&self, text: &str, level: u8, keep: &[String]) -> String {
        varvo_core::Gister::shorten(&Truncate, text, level, keep)
    }
    fn merge(&self, texts: &[String], _keep: &[String]) -> String {
        texts.concat().repeat(100)
    }
}

#[test]
fn a_helper_merge_longer_than_its_inputs_falls_back_to_joining_them() {
    let (s, root) = store("bad-merge", |_| {});
    let a = write(&s, mem(LONG, [1.0, 0.0, 0.0, 0.0]));
    write(&s, mem(LONG, [1.0, 0.01, 0.0, 0.0]));
    s.advance_agent_clock(2000 * HOUR);
    assert_eq!(s.sleep(&BadMerge).unwrap().merged, 1);
    let merged = current(&s, current(&s, a).body.links.unwrap()[0]).body.text.unwrap();
    let gist = varvo_core::Gister::shorten(&Truncate, LONG, 2, &[]);
    assert!(merged.len() <= 2 * LONG.len() && merged.contains(&gist), "{merged}");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_clusters_fades_wait_for_a_batch_but_never_too_long() {
    let (s, root) = store("batch", |m| m.sleep.fade_batch = 8);
    let id = write(&s, mem(LONG, [1.0, 0.0, 0.0, 0.0]));

    s.advance_agent_clock(10 * HOUR); // B = -5.24: due for level 1, but alone in its cluster
    assert_eq!(s.sleep(&Truncate).unwrap().faded, 0, "waits for more fades");
    assert_eq!(current(&s, id).level, 0);

    s.advance_agent_clock(6 * HOUR); // 16 h: B = -5.48, more than 0.35 below -5.1
    assert_eq!(s.sleep(&Truncate).unwrap().faded, 1, "waited long enough");
    assert_eq!(current(&s, id).level, 1);

    // one that waits past a second threshold fades straight to it
    let id2 = write(&s, mem(LONG, [1.0, 0.0, 0.0, 0.0]));
    s.advance_agent_clock(50 * HOUR); // B = -6.0, past -5.9; no sleep since it was written
    s.sleep(&Truncate).unwrap();
    let v = current(&s, id2);
    assert_eq!((v.level, v.body.sources.as_ref().map(|x| x.len())), (2, Some(1)), "one fade, straight to the gist");
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn without_a_helper_nothing_fades_and_truncate_must_be_chosen() {
    let (s, root) = store("no-helper", |_| {});
    let ids: Vec<Id> = (0..10).map(|i| write(&s, mem(&format!("{LONG} {i}"), [1.0, i as f32 * 0.1, 0.0, 0.0]))).collect();
    s.advance_agent_clock(300 * HOUR);
    let r = s.sleep(&Keep).unwrap();
    assert_eq!((r.faded, r.merged), (0, 0), "Keep fades and merges nothing");
    assert!(ids.iter().all(|id| { let v = current(&s, *id); v.level == 0 && v.body.text.as_deref().unwrap().starts_with(LONG) }), "full text, level 0");
    let r = s.sleep(&Truncate).unwrap();
    assert_eq!(r.faded, ids.len(), "the same memories fade once a cutting helper is chosen");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

/// A model helper that counts its calls.
struct Counting(std::cell::Cell<usize>);
impl varvo_core::Gister for Counting {
    fn shorten(&self, text: &str, level: u8, keep: &[String]) -> String {
        self.0.set(self.0.get() + 1);
        varvo_core::Gister::shorten(&Truncate, text, level, keep)
    }
}

#[test]
fn a_helper_budget_limits_model_calls_and_the_rest_waits() {
    // each memory: 60 words = 15 tokens at characters / 4 each... counted as the meter counts
    let text = |i: usize| format!("memory {i} {}", "alpha beta gamma delta ".repeat(15));
    let (s, root) = store("budget", |m| (m.helper_model.min_tokens, m.helper_model.max_tokens_per_sleep) = (50, Some(700)));
    let ids: Vec<_> = (0..6).map(|i| write(&s, mem(&text(i), [1.0, i as f32 * 0.01, 0.0, 0.0]))).collect();
    let short = write(&s, mem("a short memory of a few words", [0.0, 1.0, 0.0, 0.0]));
    s.advance_agent_clock(10 * HOUR);
    let helper = Counting(std::cell::Cell::new(0));
    let r = s.sleep(&helper).unwrap();
    let per_call = 85 + 43; // input and output tokens of one fade at characters / 4, about
    assert!(r.faded >= 1 && r.faded < 6, "the budget let some fade, not all: {}", r.faded);
    assert!(helper.0.get() * per_call / 2 <= 700 + per_call, "stayed near the budget: {} calls", helper.0.get());
    assert_eq!(ids.iter().filter(|id| s.current(**id).unwrap().unwrap().2.level > 0).count(), r.faded);
    assert_eq!(s.current(short).unwrap().unwrap().2.level, 0, "under min_tokens: never sent to the model");
    // the next sleep spends a new budget on the rest
    let before = r.faded;
    let r2 = s.sleep(&helper).unwrap();
    assert!(r2.faded >= 1, "the rest waited, then faded: {before} then {}", r2.faded);
    // plain code isn't limited: the built-in cutter fades the short one too
    s.advance_agent_clock(10 * HOUR);
    s.sleep(&Truncate).unwrap();
    assert!(s.current(short).unwrap().unwrap().2.level > 0);
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn marked_strings_are_what_a_shortening_tends_to_drop() {
    let got = varvo_core::marked_strings("I paid $45 on 2023/05/12 for flight UA-982; config at ~/app/settings.yaml, set max_retries and retryDelay. MAX_SIZE too, `x y`. Again: UA-982.");
    assert_eq!(got, ["$45", "2023/05/12", "UA-982", "~/app/settings.yaml", "max_retries", "retryDelay", "MAX_SIZE"]);
    assert_eq!(varvo_core::marked_strings("Dün akşam 3 kitap aldım, 21:30'da İstanbul'da"), ["21:30"]);
    assert_eq!(varvo_core::marked_strings("见面在2023年5月 at `cfg_v2`"), ["见面在2023年5月", "`cfg_v2`"]);
    assert_eq!(varvo_core::marked_strings(&(0..40).map(|i| format!("v{i} ")).collect::<String>()).len(), 16, "at most 16");
}

struct Hinted(std::sync::Mutex<Vec<String>>);
impl varvo_core::Gister for Hinted {
    fn shorten(&self, text: &str, level: u8, keep: &[String]) -> String {
        *self.0.lock().unwrap() = keep.to_vec();
        varvo_core::Gister::shorten(&Truncate, text, level, &[])
    }
}

#[test]
fn the_helper_gets_marked_strings_after_the_keep_strings_and_only_keep_is_enforced() {
    let (s, root) = store("hints", |_| {});
    let text = format!("{LONG} on 2024-03-09 at gate B12 with ticket ZX-4471-Q");
    let id = write(&s, NewMemory { keep: vec!["Paris".into()], ..mem(&text, [1.0, 0.0, 0.0, 0.0]) });
    s.advance_agent_clock(10 * HOUR);
    let h = Hinted(Default::default());
    assert_eq!(s.sleep(&h).unwrap().faded, 1);
    assert_eq!(*h.0.lock().unwrap(), ["Paris", "2024-03-09", "B12", "ZX-4471-Q"]);
    let faded = current(&s, id).body.text.unwrap();
    assert!(faded.contains("Paris") && !faded.contains("ZX-4471-Q"), "keep appended, marked strings not: {faded}");
    fs::remove_dir_all(&root).unwrap();
}

/// A fade keeps a memory's exact terms: a keyed fact its key, a scoped memory its scope, a brief
/// its brief term (SPEC #197).
#[test]
fn a_fade_keeps_keys_scopes_and_briefs() {
    let (s, root) = store("fade-terms", |m| {
        m.sleep.fade_batch = 1;
        m.helper_model.min_tokens = 0;
    });
    let prov = r#"{"o":"t"}"#;
    let m = |text: &str, e: [f32; 4]| NewMemory { provenance: prov.into(), ..mem(text, e) };
    let (id, _) = s.write_keyed("maya | city", &m(LONG, [1.0, 0.0, 0.0, 0.0])).unwrap();
    let (sid, p) = s.write(&NewMemory { terms: vec![varvo_core::brief::scope_term("proj")], ..m(&format!("{LONG} scoped"), [0.0, 1.0, 0.0, 0.0]) }).unwrap();
    p.wait().unwrap();
    s.brief_put("proj", LONG, &[0.0, 0.0, 1.0, 0.0], &[sid]).unwrap();
    s.advance_agent_clock(10 * HOUR);
    assert!(s.sleep(&Truncate).unwrap().faded >= 2);
    assert_eq!(current(&s, id).level, 1, "it faded");
    assert_eq!(s.key_of(id).unwrap().as_deref(), Some("maya | city"));
    assert_eq!(s.facts_about("maya").unwrap().len(), 1);
    assert_eq!(s.brief_sources("proj").unwrap().iter().map(|(i, _)| *i).collect::<Vec<_>>(), vec![sid]);
    assert!(s.brief("proj").unwrap().is_some());
    drop(s);
    let _ = fs::remove_dir_all(root);
}

struct Contradicts;
impl varvo_core::Judge for Contradicts {
    fn judge(&self, _: &str, _: &str) -> varvo_core::Outcome {
        varvo_core::Outcome::Contradicts
    }
}

/// Two agents' similar memories are never merged into one; one agent's are, and the merged memory
/// is still that agent's, so another agent at the same trust can't rewrite it (SPEC #197).
#[test]
fn merges_never_mix_agents_and_keep_the_shared_one() {
    let (s, root) = store("merge-agents", |m| {
        m.sleep.fade_batch = 1;
        m.helper_model.min_tokens = 0;
    });
    let w = |text: &str, e: [f32; 4], agent: &str| write(&s, NewMemory { provenance: format!(r#"{{"agent":"{agent}"}}"#), ..mem(text, e) });
    let a = w(LONG, [1.0, 0.0, 0.0, 0.0], "planner");
    let b = w(&format!("{LONG} also"), [1.0, 0.01, 0.0, 0.0], "critic");
    let c = w(&format!("{LONG} again"), [1.0, 0.02, 0.0, 0.0], "planner");
    s.advance_agent_clock(5000 * HOUR);
    let merged: usize = (0..3).map(|_| s.sleep(&Truncate).unwrap().merged).sum();
    assert_eq!(merged, 1, "the planner's two, not the critic's");
    assert!(current(&s, b).body.links.is_none(), "the critic's memory stays apart");
    let merged = current(&s, a).body.links.clone().unwrap()[0];
    assert_eq!(current(&s, c).body.links.clone().unwrap()[0], merged);
    assert_eq!(varvo_core::surprise::agent_of(current(&s, merged).body.provenance.as_deref().unwrap()).as_deref(), Some("planner"));
    let intruder = NewMemory { provenance: r#"{"agent":"intruder"}"#.into(), ..mem("something else entirely", [0.0, 0.0, 0.0, 1.0]) };
    assert!(!matches!(s.rewrite_on_surprise(merged, &intruder, &Contradicts).unwrap(), varvo_core::Action::Rewritten { .. }), "another agent may not rewrite it");
    drop(s);
    let _ = fs::remove_dir_all(root);
}
