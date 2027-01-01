//! The locator and its lookups: recall detail, cache lookup, replay, exact terms, focus. The exit
//! test: every lookup still works after the locator file is deleted, or left stale by a crash.

use varvo_core::format::*;
use varvo_core::lookups::cache_key;
use varvo_core::{Manifest, NewMemory, RecallOpts, Store, Truncate};
use std::fs;
use std::path::{Path, PathBuf};

const D: u16 = 4;
const HOUR: i64 = 3_600_000_000;
const LONG: &str = "The user said they moved to Paris in March and now work at the museum near the river with two colleagues every weekday";

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-lookups-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn mem(text: &str, e: [f32; 4]) -> NewMemory {
    NewMemory { text: text.into(), embedding: e.to_vec(), trust: 3, provenance: r#"{"origin":"test"}"#.into(), ..Default::default() }
}

fn write(s: &Store, m: NewMemory) -> Id {
    let (id, p) = s.write(&m).unwrap();
    p.wait().unwrap();
    id
}

fn dir(i: usize) -> [f32; 4] {
    let a = i as f32 * 0.37;
    [a.cos(), a.sin(), (i % 5) as f32 * 0.3, (i % 7) as f32 * 0.2]
}

struct Fixture {
    faded: Id,
    session: Vec<Id>,
    code: Id,
}

/// A store with a twice-faded memory, a cached tool result, a session, and a rare code word in a
/// cluster far from its meaning.
fn fixture(root: &Path) -> (Store, Fixture) {
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    (m.clusters.target_records, m.clusters.merge_below, m.recall.strength_weight) = (16, 1, 0.0);
    let s = Store::create(root, &m).unwrap();
    let mut ms: Vec<NewMemory> = (0..120).map(|i| mem(&format!("ordinary note {i}"), dir(i))).collect();
    ms[37].text = "the vault code is zx4471".into();
    let ids = s.write_many(&ms).unwrap();
    let faded = write(&s, NewMemory { keep: vec!["Paris".into()], ..mem(LONG, [0.0, 0.0, 1.0, 0.0]) });
    write(&s, NewMemory { class: CLASS_CACHE, cache_key: Some(cache_key("weather", r#"{"city":"Paris"}"#)), ..mem("sunny, 21 C", [0.0, 1.0, 0.0, 0.0]) });
    let session: Vec<Id> = ["first", "second", "third"].iter().map(|t| write(&s, NewMemory { session_no: 7, ..mem(t, dir(3)) })).collect();
    s.advance_agent_clock(10 * HOUR);
    s.sleep(&Truncate).unwrap(); // level 1
    s.advance_agent_clock(40 * HOUR);
    s.sleep(&Truncate).unwrap(); // level 2
    (s, Fixture { faded, session, code: ids[37] })
}

fn check_lookups(s: &Store, f: &Fixture, why: &str) {
    assert_eq!(s.current(f.faded).unwrap().unwrap().2.level, 2, "{why}");
    let verbatim = s.recall_detail(f.faded, None).unwrap().unwrap_or_else(|| panic!("{why}: no detail"));
    assert_eq!((verbatim.level, verbatim.body.text.as_deref()), (0, Some(LONG)), "{why}: most detailed");
    assert_eq!(s.recall_detail(f.faded, Some(1)).unwrap().unwrap().level, 1, "{why}: at level 1");
    assert!(s.recall_detail(f.faded, Some(2)).unwrap().is_none(), "{why}: level 2 is current, not archived");

    let hit = s.cache_get("weather", r#"{"city":"Paris"}"#).unwrap().unwrap_or_else(|| panic!("{why}: cache miss"));
    assert_eq!(hit.body.text.as_deref(), Some("sunny, 21 C"));
    assert!(s.cache_get("weather", r#"{"city":"Berlin"}"#).unwrap().is_none(), "{why}");

    let replay: Vec<String> = s.replay(7).unwrap().into_iter().map(|v| v.body.text.unwrap()).collect();
    assert_eq!(replay, ["first", "second", "third"], "{why}: replay in write order");
    assert_eq!(s.replay(7).unwrap().iter().map(|v| v.memory_id).collect::<Vec<_>>(), f.session);

    // meaning points far away and only one cluster is read; the rare term finds it anyway
    let hits = s.recall("what is the zx4471 code", &[0.0, 0.0, 0.0, 1.0], RecallOpts { k: 3, probe: Some(1), meaning_weight: Some(0.3) }).unwrap();
    assert!(hits.iter().any(|h| h.memory_id == f.code), "{why}: exact term missed");
}

#[test]
fn every_lookup_works_and_survives_a_lost_or_stale_locator() {
    let root = scratch("exit");
    let (s, f) = fixture(&root);
    check_lookups(&s, &f, "live");
    s.close().unwrap();

    let s = Store::open(&root).unwrap();
    check_lookups(&s, &f, "reopened");
    drop(s);

    fs::remove_file(root.join("locator.vv")).unwrap();
    let s = Store::open(&root).unwrap();
    check_lookups(&s, &f, "locator deleted");
    assert!(root.join("locator.vv").exists(), "rebuilt and written back");
    s.close().unwrap();

    // a crash after the last save: newer records must be found by catching up
    let s = Store::open(&root).unwrap();
    let late = write(&s, NewMemory { session_no: 7, ..mem("fourth", dir(3)) });
    write(&s, NewMemory { class: CLASS_CACHE, cache_key: Some(cache_key("weather", "{}")), ..mem("cloudy", [0.0, 1.0, 0.1, 0.0]) });
    drop(s); // no close: locator.vv is stale
    let saved = fs::read(root.join("locator.vv")).unwrap();
    for why in ["caught up from the segments", "and again: a small tail is not written at open"] {
        let s = Store::open(&root).unwrap();
        assert_eq!(s.replay(7).unwrap().last().unwrap().memory_id, late, "{why}");
        assert!(s.cache_get("weather", "{}").unwrap().is_some());
        assert_eq!(fs::read(root.join("locator.vv")).unwrap(), saved, "{why}: the locator file is left as it was");
        drop(s);
    }
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn without_the_exact_term_rule_the_rare_word_is_missed() {
    let root = scratch("no-exact");
    let (s, f) = fixture(&root);
    s.close().unwrap();
    let mut m = Manifest::load(&root).unwrap();
    m.recall.exact_term_clusters = 0;
    m.save(&root).unwrap();
    let s = Store::open(&root).unwrap();
    let hits = s.recall("what is the zx4471 code", &[0.0, 0.0, 0.0, 1.0], RecallOpts { k: 3, probe: Some(1), meaning_weight: Some(0.3) }).unwrap();
    assert!(hits.iter().all(|h| h.memory_id != f.code), "the test must need the rule");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn expired_cache_results_are_not_returned() {
    let root = scratch("cache-ttl");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    m.cache.default_ttl_seconds = 1;
    let s = Store::create(&root, &m).unwrap();
    write(&s, NewMemory { class: CLASS_CACHE, cache_key: Some(cache_key("ls", "/")), ..mem("a b c", [1.0, 0.0, 0.0, 0.0]) });
    assert!(s.cache_get("ls", "/").unwrap().is_some());
    // expiry is on the wall clock, which a VM may step by a few hundred ms: leave room
    std::thread::sleep(std::time::Duration::from_millis(1500));
    assert!(s.cache_get("ls", "/").unwrap().is_none());
    assert!(matches!(s.write(&NewMemory { cache_key: Some([1; 32]), ..mem("not a cache", [1.0, 0.0, 0.0, 0.0]) }), Err(varvo_core::Error::BadInput(_))));
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn focus_keeps_the_strongest_and_the_pinned() {
    let root = scratch("focus");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    m.focus.max_entries = 3;
    let s = Store::create(&root, &m).unwrap();
    let pinned_class = write(&s, NewMemory { class: CLASS_PINNED, ..mem("always", [0.0, 0.0, 0.0, 1.0]) });
    for i in 0..6 {
        write(&s, mem(&format!("m{i}"), dir(i)));
    }
    let r = |q: [f32; 4]| s.recall("", &q, RecallOpts { k: 1, probe: None, meaning_weight: Some(1.0) }).unwrap()[0].memory_id;
    let first = r(dir(0));
    s.focus_pin(first, i64::MAX);
    for i in 1..6 {
        r(dir(i));
    }
    let f = s.focus();
    assert!(f.iter().any(|e| e.memory_id == first), "a pinned entry is never evicted");
    assert!(f.len() <= 3, "at most max_entries: {}", f.len());
    // five hits at once into a focus of three: several leave in one go, never the pinned one
    s.recall("", &dir(2), RecallOpts { k: 5, probe: None, meaning_weight: Some(1.0) }).unwrap();
    let f = s.focus();
    assert_eq!(f.len(), 3, "exactly max_entries after several leave at once");
    assert!(f.iter().any(|e| e.memory_id == first), "the pinned one stays");
    s.focus_remove(first);
    assert!(s.focus().iter().all(|e| e.memory_id != first));
    s.close().unwrap();
    fs::remove_file(root.join("focus.vv")).unwrap();
    let s = Store::open(&root).unwrap();
    assert!(s.focus().iter().any(|e| e.memory_id == pinned_class), "losing the focus file never loses pinned memories");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn locator_and_focus_files_round_trip_and_detect_damage() {
    let root = scratch("files");
    let (s, _) = fixture(&root);
    let store_id = s.manifest().store_id();
    s.close().unwrap();
    let loc = varvo_core::store::test_read_cache(&root.join("locator.vv")).unwrap();
    let decoded = LocatorFile::decode(&loc, store_id).unwrap();
    assert_eq!(decoded.encode(store_id), loc);
    assert!(decoded.memories.is_empty(), "written empty: the memories are in places.vv");
    let places = varvo_core::store::test_read_cache(&root.join("places.vv")).unwrap();
    let p = PlacesFile::decode(&places, store_id).unwrap();
    assert_eq!(p.encode(store_id), places, "places round trip");
    assert!(p.memories.values().any(|m| m.archived.len() == 2), "two archived versions of the faded memory");
    for i in 0..places.len() {
        let mut d = places.clone();
        d[i] ^= 0x10;
        assert!(PlacesFile::decode(&d, store_id).is_err(), "places byte {i}");
    }
    let focus = varvo_core::store::test_read_cache(&root.join("focus.vv")).unwrap();
    assert_eq!(encode_focus(&decode_focus(&focus, store_id).unwrap(), store_id), focus);
    for i in 0..loc.len() {
        let mut d = loc.clone();
        d[i] ^= 0x10;
        assert!(LocatorFile::decode(&d, store_id).is_err(), "locator byte {i}");
    }
    for i in 0..focus.len() {
        let mut d = focus.clone();
        d[i] ^= 0x10;
        assert!(decode_focus(&d, store_id).is_err(), "focus byte {i}");
    }
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn places_read_from_disk_and_changed_later_match_a_rebuild() {
    let root = scratch("places");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    (m.clusters.target_records, m.clusters.merge_below, m.recall.strength_weight) = (16, 1, 0.0);
    m.segments.cache_rewrite_share = 0.0; // every close writes the locator's files, so they can be compared
    let s = Store::create(&root, &m).unwrap();
    let store_id = s.manifest().store_id();
    s.write_many(&(0..120).map(|i| mem(&format!("ordinary note {i}"), dir(i))).collect::<Vec<_>>()).unwrap();
    let faded = write(&s, NewMemory { keep: vec!["Paris".into()], ..mem(LONG, [0.0, 0.0, 1.0, 0.0]) });
    s.advance_agent_clock(10 * HOUR);
    s.sleep(&Truncate).unwrap();
    s.close().unwrap();

    // its row is on disk only now; fading it again changes that row and adds an archived version
    let s = Store::open(&root).unwrap();
    s.advance_agent_clock(40 * HOUR);
    s.sleep(&Truncate).unwrap();
    s.write_many(&(120..160).map(|i| mem(&format!("later note {i}"), dir(i))).collect::<Vec<_>>()).unwrap();
    s.close().unwrap();
    let saved = PlacesFile::decode(&varvo_core::store::test_read_cache(&root.join("places.vv")).unwrap(), store_id).unwrap();
    assert_eq!(saved.memories.get(&faded).unwrap().archived.len(), 2, "both fades archived");
    assert_eq!(saved.memories.len(), 161);

    // the same rows from the records alone
    for f in ["locator.vv", "places.vv", "words.vv"] {
        fs::remove_file(root.join(f)).unwrap();
    }
    Store::open(&root).unwrap().close().unwrap();
    let rebuilt = PlacesFile::decode(&varvo_core::store::test_read_cache(&root.join("places.vv")).unwrap(), store_id).unwrap();
    assert_eq!(saved, rebuilt, "rows kept on disk and changed later equal a rebuild");
    let s = Store::open(&root).unwrap();
    assert_eq!(s.recall_detail(faded, Some(1)).unwrap().unwrap().level, 1, "an archived version found through its row");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn assembled_context_keeps_its_stable_part_and_fits_the_budget() {
    let root = scratch("context");
    let s = Store::create(&root, &Manifest::new("test-embed", D, new_id(), 0)).unwrap();
    let pin = |text: &str, source_kind: u8, trust: u8, e: [f32; 4]| write(&s, NewMemory { class: CLASS_PINNED, source_kind, trust, ..mem(text, e) });
    let rule = pin("Always answer in English", 0, 3, [0.0, 0.0, 0.0, 1.0]);
    let state = pin("Task: step 4 of 7 is next", 1, 2, [0.0, 0.0, 1.0, 0.0]);
    for i in 0..30 {
        write(&s, mem(&format!("note {i} about the Lisbon office move and its budget"), dir(i)));
    }
    write(&s, NewMemory { source_kind: 3, trust: 0, ..mem("The office moves on May 3", [1.0, 0.1, 0.0, 0.0]) });
    write(&s, mem("the office moves on may 3", [1.0, 0.2, 0.0, 0.0])); // the same text, from the user
    let ctx = s.assemble_context("when does the office move", &[1.0, 0.15, 0.0, 0.0], 600).unwrap();
    let mut ids = vec![rule, state];
    ids.sort();
    assert_eq!(ctx.pinned, ids, "every pin, in id order");
    assert!(ctx.stable.contains("[trust 3] Always answer in English\n") && ctx.stable.contains("[trust 2] Task: step 4 of 7 is next\n"));
    let used = ctx.stable.len() + ctx.fresh.iter().map(|h| h.text.len() + 1).sum::<usize>();
    assert!(used <= 600 && !ctx.fresh.is_empty(), "within the budget: {used}");
    assert!(ctx.fresh.iter().all(|h| !ids.contains(&h.memory_id)), "no pin twice");
    let copies: Vec<u8> = ctx.fresh.iter().filter(|h| h.text.to_lowercase() == "the office moves on may 3").map(|h| h.trust).collect();
    assert_eq!(copies, [3], "of identical texts, only the most trusted");
    let again = s.assemble_context("something else entirely", &[0.0, 1.0, 0.0, 0.0], 600).unwrap();
    assert_eq!((again.stable.as_str(), again.stable_hash), (ctx.stable.as_str(), ctx.stable_hash), "same pins, same bytes");
    assert!(s.assemble_context("x", &[1.0, 0.0, 0.0, 0.0], 10).unwrap().fresh.is_empty(), "the stable part is never cut");
    // the budget in the caller's units: here words, as a tokenizer would count tokens
    let words = |t: &str| t.split_whitespace().count();
    let w = s.assemble_context_with("when does the office move", &[1.0, 0.15, 0.0, 0.0], 40, &words).unwrap();
    let used = words(&w.stable) + w.fresh.iter().map(|h| words(&h.text) + 1).sum::<usize>();
    assert!(used <= 40 && !w.fresh.is_empty(), "within 40 words: {used}");
    s.delete(state).unwrap();
    assert_eq!(s.assemble_context("x", &[1.0, 0.0, 0.0, 0.0], 600).unwrap().pinned, vec![rule], "a deleted pin leaves at once");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn recall_filters_reranks_and_cites() {
    use varvo_core::Filter;
    let root = scratch("filters");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    m.recall.strength_weight = 0.0;
    let s = Store::create(&root, &m).unwrap();
    let user: Vec<Id> = (0..6).map(|i| write(&s, NewMemory { session_no: 1, ..mem(&format!("the office plan {i}"), [1.0, 0.1 * i as f32, 0.0, 0.0]) })).collect();
    let web: Vec<Id> = (0..6).map(|i| write(&s, NewMemory { source_kind: 3, trust: 0, provenance: format!(r#"{{"url":"https://x.example/{i}"}}"#), ..mem(&format!("the office plan rumor {i}"), [1.0, 0.1 * i as f32 + 0.05, 0.0, 0.0]) })).collect();
    let cue = [1.0, 0.2, 0.0, 0.0];
    let o = RecallOpts { k: 4, probe: None, meaning_weight: None };

    let only_user = s.recall_with("office plan", &cue, o, &Filter { min_trust: 3, ..Default::default() }, None).unwrap();
    assert_eq!(only_user.len(), 4, "still k, though half the candidates fail");
    assert!(only_user.iter().all(|h| user.contains(&h.memory_id) && h.trust == 3));
    let only_web = s.recall_with("office plan", &cue, o, &Filter { sources: Some(vec![3]), ..Default::default() }, None).unwrap();
    assert!(only_web.len() == 4 && only_web.iter().all(|h| web.contains(&h.memory_id)));
    assert!(only_web[0].provenance.as_deref().unwrap().starts_with(r#"{"url":"https://x.example/"#), "a citation: where it came from");
    assert!(only_web.iter().all(|h| h.source_kind == 3 && h.created_at > 0 && h.version_id != [0; 16]));
    let session = s.recall_with("office plan", &cue, o, &Filter { session: Some(1), ..Default::default() }, None).unwrap();
    assert!(session.iter().all(|h| user.contains(&h.memory_id)));

    // a reranker over the top 10 that prefers the highest-numbered text; only the 4 returned are used
    let rank = |_: &str, hs: &[varvo_core::Hit]| hs.iter().map(|h| h.text.chars().last().unwrap().to_digit(10).unwrap() as f64).collect();
    s.flush().unwrap(); // the uses of the recalls above are counted by the writers, asynchronously
    let before: u32 = (user.iter().chain(&web)).map(|id| s.current(*id).unwrap().unwrap().1.access_count).sum();
    let hits = s.recall_with("office plan", &cue, o, &Filter::default(), Some((&rank, 10))).unwrap();
    s.flush().unwrap();
    assert_eq!(hits.len(), 4);
    assert!(hits.windows(2).all(|w| w[0].text.ends_with(|c: char| c >= w[1].text.chars().last().unwrap())), "in the reranker's order");
    let after: u32 = (user.iter().chain(&web)).map(|id| s.current(*id).unwrap().unwrap().1.access_count).sum();
    assert_eq!(after - before, 4, "only the returned hits count as uses");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn named_state_is_compare_and_swap_with_its_history_kept() {
    use varvo_core::Error;
    let root = scratch("state");
    let s = Store::create(&root, &Manifest::new("test-embed", D, new_id(), 0)).unwrap();
    let st = |text: &str, trust: u8, source_kind: u8| NewMemory { text: text.into(), trust, source_kind, ..mem(text, [0.0, 1.0, 0.0, 0.0]) };
    assert!(s.get_state("deploy").unwrap().is_none());
    let v1 = s.put_state("deploy", &st("step 4 of 7", 2, 1), None).unwrap();
    assert!(matches!(s.put_state("deploy", &st("step 4 again", 2, 1), None), Err(Error::Stale)), "it exists: creating again is stale");
    let v2 = s.put_state("deploy", &st("step 5 of 7", 2, 1), Some(v1)).unwrap();
    assert!(matches!(s.put_state("deploy", &st("step 9", 2, 1), Some(v1)), Err(Error::Stale)), "an old version loses");
    assert_eq!(s.get_state("deploy").unwrap(), Some(("step 5 of 7".into(), v2)), "a near-identical text still updates");
    assert!(matches!(s.put_state("deploy", &st("step 1", 1, 2), Some(v2)), Err(Error::Trust(_))), "a tool can't change the agent's state");
    assert!(s.cache_get("varvo.state", "deploy").unwrap().is_none(), "a state is not a cache hit");

    // eight threads, each reading and putting +1 fifty times, retrying when stale: no update lost
    let s = std::sync::Arc::new(s);
    s.put_state("count", &st("0", 2, 1), None).unwrap();
    let workers: Vec<_> = (0..8).map(|_| { let s = s.clone(); std::thread::spawn(move || {
        for _ in 0..50 {
            loop {
                let (n, v) = s.get_state("count").unwrap().unwrap();
                let next = (n.parse::<u32>().unwrap() + 1).to_string();
                match s.put_state("count", &st(&next, 2, 1), Some(v)) {
                    Ok(_) => break,
                    Err(Error::Stale) => continue,
                    Err(e) => panic!("{e:?}"),
                }
            }
        }
    }) }).collect();
    workers.into_iter().for_each(|w| w.join().unwrap());
    assert_eq!(s.get_state("count").unwrap().unwrap().0, "400", "every increment counted once");
    let s = std::sync::Arc::try_unwrap(s).ok().unwrap();
    s.close().unwrap();
    let s = Store::open(&root).unwrap();
    assert_eq!(s.get_state("deploy").unwrap().unwrap().0, "step 5 of 7", "survives a reopen");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn related_walks_shared_entities_and_links_and_keeps_them_through_fades() {
    use varvo_core::{Judge, Outcome};
    struct Contradicts;
    impl Judge for Contradicts {
        fn judge(&self, _: &str, _: &str) -> Outcome {
            Outcome::Contradicts
        }
    }
    let root = scratch("related");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    (m.recall.strength_weight, m.sleep.fade_batch) = (0.0, 1);
    let s = Store::create(&root, &m).unwrap();
    let ent = |text: &str, e: &[&str], v: [f32; 4]| NewMemory { entities: e.iter().map(|x| x.to_string()).collect(), ..mem(text, v) };
    let a = write(&s, ent("Priya Raman manages the data team", &["Priya Raman", "data team"], [1.0, 0.0, 0.0, 0.0]));
    let b = write(&s, ent("The data team ships the Q3 dashboard", &["data team", "Q3 dashboard"], [0.0, 1.0, 0.0, 0.0]));
    let c = write(&s, ent("The Q3 dashboard reads the Snowflake warehouse", &["Q3 dashboard", "Snowflake"], [0.0, 0.0, 1.0, 0.0]));
    write(&s, ent("The cafeteria serves soup on Fridays", &["cafeteria"], [0.0, 0.0, 0.0, 1.0]));
    let e = write(&s, NewMemory { links: vec![c], ..mem("follow-up on the warehouse costs", [0.0, 0.0, 0.9, 0.1]) });

    let ids = |r: Vec<(Id, usize)>| r.into_iter().collect::<Vec<_>>();
    assert_eq!(s.with_entity("Data Team").unwrap(), { let mut v = vec![a, b]; v.sort(); v }, "case and spaces don't matter");
    assert_eq!(ids(s.related(a, 1, 50).unwrap()), vec![(b, 1)], "one hop: the team's other memory");
    let two = ids(s.related(a, 2, 50).unwrap());
    assert!(two.contains(&(b, 1)) && two.contains(&(c, 2)) && two.len() == 2, "two hops reach the warehouse: {two:?}");
    assert_eq!(ids(s.related(e, 1, 50).unwrap()), vec![(c, 1)], "a link is followed");
    // the text's own words still find it: entities are added to its keywords, not put in their place
    let hits = s.recall("snowflake warehouse", &[0.0, 0.0, 1.0, 0.0], RecallOpts { k: 1, probe: None, meaning_weight: Some(0.0) }).unwrap();
    assert_eq!(hits[0].memory_id, c);

    // a rewrite, a fade with a real cutting helper, and a reopen keep the connections
    s.rewrite_on_surprise(b, &mem("The data team now ships the Q4 dashboard", [0.0, 1.0, 0.0, 0.0]), &Contradicts).unwrap();
    s.advance_agent_clock(300 * HOUR);
    s.sleep(&varvo_core::Truncate).unwrap();
    s.close().unwrap();
    let s = Store::open(&root).unwrap();
    assert!(s.current(a).unwrap().unwrap().2.level > 0, "it faded");
    let two = ids(s.related(a, 2, 50).unwrap());
    assert!(two.contains(&(b, 1)) && two.contains(&(c, 2)), "still connected after a rewrite, a fade and a reopen: {two:?}");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn an_answer_is_reused_only_while_its_sources_are_unchanged() {
    use varvo_core::{Judge, Outcome};
    struct Contradicts;
    impl Judge for Contradicts {
        fn judge(&self, _: &str, _: &str) -> Outcome {
            Outcome::Contradicts
        }
    }
    let root = scratch("answers");
    let s = Store::create(&root, &Manifest::new("test-embed", D, new_id(), 0)).unwrap();
    let a = write(&s, mem("The deploy window is Tuesday 14:00", [1.0, 0.0, 0.0, 0.0]));
    let b = write(&s, NewMemory { trust: 1, ..mem("Deploys need two approvals", [0.0, 1.0, 0.0, 0.0]) });
    let q = "When can I deploy?";
    let ans = s.answer_put(q, "model-x", "Tuesday at 14:00, with two approvals.", &[0.5, 0.5, 0.0, 0.0], &[a, b]).unwrap();
    assert_eq!(s.current(ans).unwrap().unwrap().2.trust, 1, "the lowest trust of its sources");
    for bad in [[f32::NAN, 0.0, 0.0, 0.0], [f32::INFINITY, 0.0, 0.0, 0.0], [1e38, 1e38, 1e38, 1e38]] {
        assert!(matches!(s.write(&mem("bad", bad)), Err(varvo_core::Error::BadInput(_))), "{bad:?}: a value or a length not finite");
        assert!(matches!(s.recall("bad", &bad, RecallOpts { k: 1, probe: None, meaning_weight: None }), Err(varvo_core::Error::BadInput(_))));
    }
    let bare = s.answer_put("What is 2 + 2?", "model-x", "4", &[0.0, 0.0, 0.0, 1.0], &[]).unwrap();
    assert_eq!(s.current(bare).unwrap().unwrap().2.trust, 2, "no sources: an agent's own word, never the user's");

    let hit = Some("Tuesday at 14:00, with two approvals.".to_string());
    assert_eq!(s.answer_get("  when CAN i   deploy? ", "model-x", None).unwrap(), hit, "case and spacing don't matter");
    assert_eq!(s.answer_get(q, "model-y", None).unwrap(), None, "another model's answer is not reused");
    assert_eq!(s.answer_get("When can I deploy today?", "model-x", None).unwrap(), None, "only the exact question");
    assert_eq!(s.answer_get(q, "model-x", Some(&[b, a])).unwrap(), hit, "the same sources, in any order");
    let found: Vec<_> = s.recall(q, &[0.5, 0.5, 0.0, 0.0], RecallOpts { k: 3, probe: None, meaning_weight: None }).unwrap().iter().map(|h| h.memory_id).collect();
    assert!(found.contains(&ans), "recall finds the answer by its question's embedding");
    assert_eq!(s.answer_get(q, "model-x", Some(&found)).unwrap(), hit, "the answer itself in the recalled memories is set aside");
    assert_eq!(s.answer_get_like("When may I deploy?", &[0.5, 0.5, 0.0, 0.0], "model-x", &found).unwrap(), hit, "also put another way");
    let c =write(&s, mem("Deploys are frozen in December", [0.0, 0.0, 1.0, 0.0]));
    assert_eq!(s.answer_get(q, "model-x", Some(&[a, b, c])).unwrap(), None, "a newly relevant memory forces a fresh answer");

    let act = s.rewrite_on_surprise(a, &mem("The deploy window is Thursday 10:00", [0.6, 0.0, 0.0, 0.8]), &Contradicts).unwrap();
    assert!(matches!(act, varvo_core::Action::Rewritten { .. }), "{act:?}");
    assert_eq!(s.answer_get(q, "model-x", None).unwrap(), None, "a source changed");

    // a fresh answer on the new version; deleting a source takes the answer with it at the next sleep
    let ans = s.answer_put(q, "model-x", "Thursday at 10:00.", &[0.5, 0.5, 0.0, 0.0], &[a, b]).unwrap();
    assert_eq!(s.answer_get(q, "model-x", None).unwrap().as_deref(), Some("Thursday at 10:00."));
    s.delete(b).unwrap();
    assert_eq!(s.answer_get(q, "model-x", None).unwrap(), None);
    s.sleep(&varvo_core::Keep).unwrap();
    assert!(s.current(ans).unwrap().is_none(), "the answer was purged with its source");
    assert!(varvo_core::files_holding(&root, b"Thursday at 10:00.").unwrap().is_empty());
    assert_eq!(s.answer_put(q, "m", "x", &[1.0, 0.0, 0.0, 0.0], &[b]).unwrap_err().to_string(), varvo_core::Error::NotFound.to_string());
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn agents_sharing_a_store_do_not_overwrite_each_other() {
    use varvo_core::{Action, Filter, Judge, Outcome};
    struct Contradicts;
    impl Judge for Contradicts {
        fn judge(&self, _: &str, _: &str) -> Outcome {
            Outcome::Contradicts
        }
    }
    let root = scratch("agents");
    let s = Store::create(&root, &Manifest::new("test-embed", D, new_id(), 0)).unwrap();
    let by = |agent: &str, text: &str, v: [f32; 4]| NewMemory { trust: 2, source_kind: 1, provenance: format!(r#"{{"agent":"{agent}"}}"#), ..mem(text, v) };
    let plan = write(&s, by("planner", "The release ships on Friday", [1.0, 0.0, 0.0, 0.0]));
    write(&s, by("coder", "The release branch is cut", [0.9, 0.1, 0.0, 0.0]));
    let other = s.rewrite_on_surprise(plan, &by("coder", "The release ships on Monday", [0.6, 0.0, 0.0, 0.8]), &Contradicts).unwrap();
    assert_eq!(other, Action::ConflictNoted, "another agent at equal trust leaves a note");
    let own = s.rewrite_on_surprise(plan, &by("planner", "The release ships on Monday", [0.6, 0.0, 0.0, 0.8]), &Contradicts).unwrap();
    assert!(matches!(own, Action::Rewritten { .. }), "the same agent may change its own: {own:?}");
    let user = s.rewrite_on_surprise(plan, &mem("The release ships on Tuesday", [0.0, 0.6, 0.0, 0.8]), &Contradicts).unwrap();
    assert!(matches!(user, Action::Rewritten { .. }), "the user, more trusted, still can: {user:?}");

    let st = s.put_state("sprint", &by("planner", "day 3", [0.0, 0.0, 1.0, 0.0]), None).unwrap();
    assert!(matches!(s.put_state("sprint", &by("coder", "day 9", [0.0, 0.0, 1.0, 0.0]), Some(st)), Err(varvo_core::Error::Trust(_))), "nor another agent's state");

    let q = |agents: &[&str]| {
        let f = Filter { agents: Some(agents.iter().map(|a| a.to_string()).collect()), ..Default::default() };
        s.recall_with("release", &[1.0, 0.0, 0.0, 0.0], RecallOpts { k: 10, probe: None, meaning_weight: None }, &f, None).unwrap().into_iter().map(|h| h.text).collect::<Vec<_>>()
    };
    assert_eq!(q(&["coder"]), vec!["The release branch is cut".to_string()]);
    assert_eq!(q(&["planner"]), vec!["day 3".to_string()], "only its state: the user's rewrite has no agent");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_save_that_finds_damaged_words_or_places_rebuilds_instead_of_failing() {
    for name in ["words.vv", "places.vv"] {
        let root = scratch(&format!("resave-{name}"));
        let s = Store::create(&root, &Manifest::new("test-embed", D, new_id(), 0)).unwrap();
        let first = write(&s, mem("the heron nests by the quarry", [1.0, 0.0, 0.0, 0.0]));
        s.sleep(&varvo_core::Keep).unwrap();
        // damaged while the store is open: open's check has already passed
        let p = root.join(name);
        let mut b = fs::read(&p).unwrap();
        let at = b.len() - 6;
        b[at] ^= 0x40;
        fs::write(&p, &b).unwrap();
        for i in 0..20 {
            write(&s, mem(&format!("filler {i}"), [0.0, 1.0, 0.0, 0.0]));
        }
        s.sleep(&varvo_core::Keep).unwrap();
        s.close().unwrap();
        let s = Store::open(&root).unwrap();
        assert!(s.current(first).unwrap().is_some(), "{name}: the memory is still found");
        let hits = s.recall("heron quarry", &[0.0, 0.0, 0.0, 1.0], RecallOpts { k: 1, probe: None, meaning_weight: Some(0.0) }).unwrap();
        assert_eq!(hits[0].memory_id, first, "{name}: and by its words");
        drop(s);
        fs::remove_dir_all(&root).unwrap();
    }
}

#[test]
fn a_store_from_before_session_terms_rebuilds_its_caches_and_replays() {
    let root = scratch("old-sessions");
    let s = Store::create(&root, &Manifest::new("test-embed", D, new_id(), 0)).unwrap();
    let store_id = s.manifest().store_id();
    let ids: Vec<Id> = ["one", "two", "three"].iter().map(|t| write(&s, NewMemory { session_no: 4, ..mem(t, [1.0, 0.0, 0.0, 0.0]) })).collect();
    s.sleep(&varvo_core::Keep).unwrap();
    s.close().unwrap();
    // what an older version wrote: the session's ids in the locator
    let p = root.join("locator.vv");
    let mut l = LocatorFile::decode(&varvo_core::store::test_read_cache(&p).unwrap(), store_id).unwrap();
    assert!(l.sessions.is_empty(), "written empty now");
    l.sessions.insert(4, ids.iter().copied().collect());
    varvo_core::store::test_write_cache(&p, l.encode(store_id)).unwrap();
    let w = root.join("words.vv");
    let mut words = WordsFile::decode(&varvo_core::store::test_read_cache(&w).unwrap(), store_id).unwrap();
    assert!(words.words.remove("session:4").is_some());
    varvo_core::store::test_write_cache(&w, words.encode(store_id)).unwrap();

    let s = Store::open(&root).unwrap();
    // its caches were dropped and rebuilt, now holding the session's term
    for c in fs::read_dir(root.join("clusters")).unwrap() {
        if let Ok(b) = varvo_core::store::test_read_cache(&c.unwrap().path().join("cache.vv")) {
            let h = CacheHeader::decode(&b, store_id).unwrap();
            let t = TermsFile::decode(&b[h.terms.0 as usize..(h.terms.0 + h.terms.1) as usize], store_id).unwrap();
            assert!(t.terms.contains_key("session:4"), "{:?}", t.terms.keys().collect::<Vec<_>>());
        }
    }
    assert_eq!(s.replay(4).unwrap().iter().map(|v| v.memory_id).collect::<Vec<_>>(), ids, "replay works from the records");
    s.sleep(&varvo_core::Keep).unwrap();
    s.close().unwrap();
    assert!(LocatorFile::decode(&varvo_core::store::test_read_cache(&p).unwrap(), store_id).unwrap().sessions.is_empty());
    let s = Store::open(&root).unwrap();
    assert_eq!(s.replay(4).unwrap().iter().map(|v| v.memory_id).collect::<Vec<_>>(), ids, "and from the rebuilt caches");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_memory_that_does_not_fit_is_cut_and_each_says_its_form() {
    use varvo_core::Form;
    let root = scratch("forms");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    m.recall.strength_weight = 0.0;
    let s = Store::create(&root, &m).unwrap();
    let long = "the quarterly report covers revenue costs hiring plans office moves and the budget for every team in detail across all regions";
    let big = write(&s, mem(long, [1.0, 0.0, 0.0, 0.0]));
    write(&s, mem("short note on revenue", [0.95, 0.05, 0.0, 0.0]));
    let faded = write(&s, NewMemory { ..mem(&"older revenue notes, ".repeat(20), [0.9, 0.1, 0.0, 0.0]) });
    s.advance_agent_clock(300 * HOUR);
    s.sleep(&Truncate).unwrap();
    assert!(s.current(faded).unwrap().unwrap().2.level > 0 && s.current(big).unwrap().unwrap().2.level > 0);
    // fresh texts again, unfaded: one long, one short
    let (big2, small2) = (write(&s, mem(long, [1.0, 0.0, 0.0, 0.0])), write(&s, mem("a brief revenue line", [0.97, 0.0, 0.0, 0.0])));
    let words = |t: &str| t.split_whitespace().count();
    let ctx = s.assemble_context_with("revenue", &[1.0, 0.0, 0.0, 0.0], 14, &words).unwrap();
    assert_eq!(ctx.forms.len(), ctx.fresh.len());
    let form_of = |id| ctx.fresh.iter().zip(&ctx.forms).find(|(h, _)| h.memory_id == id).map(|(h, f)| (h.text.clone(), *f));
    let (cut_text, form) = form_of(big2).expect("the best match is kept, cut");
    assert_eq!(form, Form::Cut);
    assert!(cut_text.ends_with(" …") && long.starts_with(cut_text.trim_end_matches(" …")) && words(&cut_text) > 8, "{cut_text}");
    let used: usize = ctx.fresh.iter().map(|h| words(&h.text) + 1).sum();
    assert!(used <= 14, "within the budget: {used}");
    // with room, the same memory is whole, and a faded one says so
    let roomy = s.assemble_context_with("revenue", &[1.0, 0.0, 0.0, 0.0], 400, &words).unwrap();
    let all: Vec<(Id, Form)> = roomy.fresh.iter().map(|h| h.memory_id).zip(roomy.forms.iter().copied()).collect();
    assert!(all.contains(&(big2, Form::Full)) && all.contains(&(small2, Form::Full)), "{all:?}");
    // sleep faded the first three, and may have merged them into a new memory: whatever is short is faded
    assert!(roomy.fresh.iter().zip(&roomy.forms).any(|(_, f)| *f == Form::Short), "{all:?}");
    assert!(roomy.fresh.iter().zip(&roomy.forms).all(|(h, f)| (*f == Form::Short) == (h.level > 0)), "short means faded: {all:?}");
    // too little room for 8 words: skipped, not cut to a stub
    let tight = s.assemble_context_with("revenue", &[1.0, 0.0, 0.0, 0.0], 5, &words).unwrap();
    assert!(tight.forms.iter().all(|f| *f != Form::Cut), "{:?}", tight.fresh.iter().map(|h| &h.text).collect::<Vec<_>>());
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn only_real_uses_count_when_recall_does_not() {
    let root = scratch("used");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    m.strength.recall_counts = false;
    let s = Store::create(&root, &m).unwrap();
    let id = write(&s, mem("the museum near the river", [1.0, 0.0, 0.0, 0.0]));
    let uses = |s: &Store| s.current(id).unwrap().unwrap().1.access_count;
    let before = uses(&s);
    for _ in 0..3 {
        assert_eq!(s.recall("museum", &[1.0, 0.0, 0.0, 0.0], RecallOpts { k: 1, probe: None, meaning_weight: None }).unwrap()[0].memory_id, id);
    }
    assert_eq!(s.used(&[id, new_id()]).unwrap(), 1, "an unknown id is skipped");
    s.close().unwrap();
    let s = Store::open(&root).unwrap();
    assert_eq!(uses(&s), before + 1, "three recalls counted nothing, one use counted once");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}
