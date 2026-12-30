//! Compaction, pointer repair, recall during maintenance, recovery at every crash point.

use varvo_core::format::*;
use varvo_core::{Action, Judge, Manifest, NewMemory, Outcome, RecallOpts, Store, Truncate};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

const D: u16 = 4;

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-maint-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn mem(text: &str, e: [f32; 4], source_kind: u8, trust: u8) -> NewMemory {
    NewMemory { text: text.into(), embedding: e.to_vec(), source_kind, trust, provenance: r#"{"origin":"test"}"#.into(), ..Default::default() }
}

fn dir(i: usize) -> [f32; 4] {
    let a = i as f32 * 0.7;
    [a.cos(), a.sin(), 0.3, (i % 3) as f32 * 0.2]
}

struct Says(Outcome);
impl Judge for Says {
    fn judge(&self, _: &str, _: &str) -> Outcome {
        self.0
    }
}

/// What must survive maintenance: each memory's text and access count, deletions, notes.
#[derive(Debug, PartialEq)]
struct State {
    texts: BTreeMap<Id, Option<(String, u32)>>,
    notes: BTreeSet<(Id, String, bool)>,
}

fn state(s: &Store, ids: &[Id]) -> State {
    let texts = ids.iter().map(|id| (*id, s.current(*id).unwrap().map(|(_, e, v)| (v.body.text.unwrap(), e.access_count)))).collect();
    let m = s.manifest().clone();
    let mut notes = BTreeSet::new();
    for c in s.clusters() {
        for seg in &c.segments {
            let b = fs::read(s.root().join(format!("clusters/c{:08x}/s{seg:08x}.vv", c.no))).unwrap();
            for (_, r) in scan_segment_with(&b, m.embed_spec(), 1 << 20, varvo_core::store::test_keys(&m).as_deref()).unwrap().records {
                if let Record::Small(SmallRecord { memory_id, body: SmallBody::Note { text, conflict }, .. }) = r {
                    notes.insert((memory_id, text, conflict));
                }
            }
        }
    }
    State { texts, notes }
}

/// 20 memories buried under access records, with notes, a conflict note, a rewrite and a delete.
/// `delete`: also delete one memory, which makes the next sleep purge (and retire the journal).
fn busy_store(root: &Path, delete: bool) -> (Store, Vec<Id>) {
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    m.segments.seal_bytes = 4096;
    let s = Store::create(root, &m).unwrap();
    let ids: Vec<Id> = (0..20).map(|i| { let (id, p) = s.write(&mem(&format!("memory {i}"), dir(i), 0, 3)).unwrap(); p.wait().unwrap(); id }).collect();
    let mut pend = Vec::new();
    for round in 0..30 {
        for id in &ids {
            pend.push(s.append_unchecked(1, Record::Small(SmallRecord { source_kind: 5, trust: 3, memory_id: *id, time: 1 + round, body: SmallBody::Access })));
        }
    }
    for p in pend {
        p.wait().unwrap();
    }
    assert_eq!(s.rewrite_on_surprise(ids[0], &mem("adds a detail", dir(7), 0, 3), &Says(Outcome::Adds)).unwrap(), Action::Noted);
    assert_eq!(s.rewrite_on_surprise(ids[1], &mem("web disagrees", dir(8), 3, 0), &Says(Outcome::Contradicts)).unwrap(), Action::ConflictNoted);
    assert!(matches!(s.rewrite_on_surprise(ids[2], &mem("memory 2, corrected", dir(9), 0, 3), &Says(Outcome::Contradicts)).unwrap(), Action::Rewritten { .. }));
    if delete {
        s.append_unchecked(1, Record::Small(SmallRecord { source_kind: 0, trust: 3, memory_id: ids[3], time: 1, body: SmallBody::Tombstone { pointer_only: false } })).wait().unwrap();
    }
    (s, ids)
}

#[test]
fn compaction_keeps_texts_access_counts_notes_and_deletions() {
    let root = scratch("compact");
    let (s, ids) = busy_store(&root, true);
    let before = state(&s, &ids);
    let segments = s.clusters()[0].segments.len();
    assert!(segments > 4, "test must seal several segments");
    let report = s.sleep(&Truncate).unwrap();
    assert!(report.compacted > 0, "{report:?}");
    assert!(s.clusters()[0].segments.len() < segments);
    assert_eq!(state(&s, &ids), before, "live");
    assert_eq!(before.texts[&ids[0]].as_ref().unwrap().1, 30);
    for (id, e) in s.clusters()[0].index.entries.iter().filter(|(_, e)| !e.deleted && !e.pointer) {
        let (_, _, v) = s.current(*id).unwrap().unwrap();
        // every access record is either still in a segment or merged into a header
        let in_segments = s.clusters()[0].segments.iter().map(|seg| {
            let b = fs::read(root.join(format!("clusters/c00000001/s{seg:08x}.vv"))).unwrap();
            scan_segment_with(&b, s.manifest().embed_spec(), 1 << 20, varvo_core::store::test_keys(s.manifest()).as_deref()).unwrap().records.iter().filter(|(_, r)| matches!(r, Record::Small(SmallRecord { memory_id, body: SmallBody::Access, .. }) if memory_id == id)).count() as u32
        }).sum::<u32>();
        assert!(v.access_count + in_segments >= e.access_count, "access counts for {id:?} would live only in the index");
    }
    drop(s);
    fs::remove_file(root.join("centroids.vv")).unwrap();
    fs::remove_file(root.join("clusters/c00000001/cache.vv")).unwrap();
    let s = Store::open(&root).unwrap();
    assert_eq!(state(&s, &ids), before, "rebuilt from segments alone");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn recall_keeps_working_while_sleep_compacts() {
    let root = scratch("compact-recall");
    let (s, _) = busy_store(&root, true);
    std::thread::scope(|sc| {
        let h = sc.spawn(|| s.sleep(&Truncate).unwrap());
        for _ in 0..200 {
            let hits = s.recall("memory", &dir(5), RecallOpts { k: 3, probe: None, meaning_weight: None }).unwrap();
            assert_eq!(hits.len(), 3);
        }
        assert!(h.join().unwrap().compacted > 0);
    });
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for e in fs::read_dir(from).unwrap() {
        let p = e.unwrap().path();
        let t = to.join(p.file_name().unwrap());
        if p.is_dir() {
            copy_dir(&p, &t);
        } else {
            fs::copy(&p, &t).unwrap();
        }
    }
}

#[test]
fn a_crash_anywhere_in_compaction_loses_nothing() {
    let before_dir = scratch("compact-crash-before");
    let (s, ids) = busy_store(&before_dir, false);
    let before = state(&s, &ids);
    s.close().unwrap();
    let after = scratch("compact-crash-after");
    copy_dir(&before_dir, &after);
    // the journal rolls over at seal_bytes; keep this sleep's transactions in one file
    let mut m = Manifest::load(&after).unwrap();
    m.segments.seal_bytes = 1 << 20;
    m.save(&after).unwrap();
    let s = Store::open(&after).unwrap();
    assert!(s.sleep(&Truncate).unwrap().compacted > 1);
    drop(s);
    let journal = fs::read(after.join("journal/000000000001.vv")).unwrap();
    let cuts: Vec<usize> = read_entries(&journal).iter().map(|e| e.0).chain([journal.len()]).collect();
    assert!(cuts.len() > 10);
    for (i, &cut) in cuts.iter().enumerate() {
        for keep in [cut, cut.saturating_sub(7).max(40)] {
            let r = scratch(&format!("compact-crash-{i}-{keep}"));
            copy_dir(&before_dir, &r);
            // The store as it was at the cut: everything committed so far is redone, so transactions
            // already APPLIED are replayed too (redo is idempotent); a torn last entry stays torn.
            let mut j = journal[..40].to_vec();
            let entries = read_entries(&journal[..keep]);
            for (at, _, e) in &entries {
                if *e != Entry::Applied {
                    let len = u32::from_le_bytes(journal[at + 4..at + 8].try_into().unwrap()) as usize;
                    j.extend_from_slice(&journal[*at..at + len]);
                }
            }
            let parsed_end = entries.last().map_or(40, |(at, _, _)| at + u32::from_le_bytes(journal[at + 4..at + 8].try_into().unwrap()) as usize);
            j.extend_from_slice(&journal[parsed_end..keep]);
            fs::write(r.join("journal/000000000001.vv"), j).unwrap();
            let s = Store::open(&r).unwrap();
            assert_eq!(state(&s, &ids), before, "crash after {keep} journal bytes");
            drop(s);
            fs::remove_dir_all(&r).unwrap();
        }
    }
    fs::remove_dir_all(&before_dir).unwrap();
    fs::remove_dir_all(&after).unwrap();
}

#[test]
fn pointers_are_added_retired_and_added_back() {
    let root = scratch("pointers");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    m.clusters.target_records = 16;
    m.clusters.boundary_margin = 0.0;
    m.clusters.spill_weight = None; // the margin rule of stores made before spill pointers
    m.clusters.merge_below = 1; // small clusters on purpose: this test is about pointers
    let s = Store::create(&root, &m).unwrap();
    let n = 64;
    s.write_many(&(0..n).map(|i| mem(&format!("m{i}"), dir(i), 0, 3)).collect::<Vec<_>>()).unwrap();
    let pointers = |s: &Store| s.clusters().iter().map(|c| c.index.entries.values().filter(|e| e.pointer && !e.deleted).count()).sum::<usize>();
    assert_eq!(pointers(&s), 0);
    s.close().unwrap();

    let set_margin = |margin: f64| {
        let mut m = Manifest::load(&root).unwrap();
        m.clusters.boundary_margin = margin;
        m.save(&root).unwrap();
        Store::open(&root).unwrap()
    };
    let s = set_margin(2.0); // every memory now belongs in a second cluster too
    assert_eq!(s.sleep(&Truncate).unwrap().pointers_added, n);
    assert_eq!(pointers(&s), n);
    s.close().unwrap();
    let s = set_margin(0.0);
    assert_eq!(s.sleep(&Truncate).unwrap().pointers_retired, n);
    assert_eq!(pointers(&s), 0);
    s.close().unwrap();
    let mut m = Manifest::load(&root).unwrap();
    m.segments.cache_rewrite_share = 0.0; // so this sleep's save rewrites every cluster's cache
    m.save(&root).unwrap();
    let s = set_margin(2.0);
    assert_eq!(s.sleep(&Truncate).unwrap().pointers_added, n, "a retired pointer can be added again");
    let hits = s.recall("", &dir(3), RecallOpts { k: 10, probe: Some(1), meaning_weight: Some(1.0) }).unwrap();
    assert_eq!(hits.iter().map(|h| h.memory_id).collect::<BTreeSet<_>>().len(), 10, "no duplicates through pointers");
    // a pointer sleep adds where its save rewrites the vectors file carries no embedding: the
    // cache rebuilt from the segments reads it from the home
    let (mut bare, mut full) = (0, 0);
    for c in s.clusters() {
        for seg in &c.segments {
            let b = fs::read(root.join(format!("clusters/c{:08x}/s{seg:08x}.vv", c.no))).unwrap();
            for (off, r) in scan_segment_with(&b, s.manifest().embed_spec(), 1 << 20, varvo_core::store::test_keys(s.manifest()).as_deref()).unwrap().records {
                let live = c.index.entries.get(&r.memory_id()).is_some_and(|e| e.pointer && !e.deleted && (e.segment_no, e.offset) == (*seg, off));
                if let (true, Record::Small(SmallRecord { body: SmallBody::Pointer { embedding, .. }, .. })) = (live, r) {
                    *(if embedding.is_none() { &mut bare } else { &mut full }) += 1;
                }
            }
        }
    }
    assert_eq!((bare, full), (n, 0), "every cluster's cache is rewritten at this sleep's save");
    let probes = |s: &Store| [1, 2, 4].map(|p| s.recall("", &dir(3), RecallOpts { k: 10, probe: Some(p), meaning_weight: Some(1.0) }).unwrap());
    let nos: Vec<u32> = s.clusters().iter().map(|c| c.no).collect();
    s.close().unwrap();
    let s = Store::open(&root).unwrap(); // the same state both times: reopened, and no recall's accesses yet
    let before = probes(&s);
    drop(s);
    let s = Store::open(&root).unwrap();
    assert_eq!(probes(&s), before);
    s.close().unwrap();
    for no in nos {
        fs::remove_file(root.join(format!("clusters/c{no:08x}/cache.vv"))).unwrap();
    }
    let s = Store::open(&root).unwrap();
    assert_eq!(probes(&s), before);
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn every_memory_spills_to_one_other_cluster_and_sleep_keeps_it() {
    let root = scratch("spill");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    (m.clusters.target_records, m.clusters.merge_below) = (16, 1);
    assert_eq!(m.clusters.spill_weight, Some(1.0), "new stores spill");
    let s = Store::create(&root, &m).unwrap();
    let n = 64;
    let ids = s.write_many(&(0..n).map(|i| mem(&format!("m{i}"), dir(i), 0, 3)).collect::<Vec<_>>()).unwrap();
    // (memory, cluster) of every live pointer, and each memory's home
    let spills = |s: &Store| {
        let cs = s.clusters();
        let home: BTreeMap<Id, u32> = cs.iter().flat_map(|c| c.index.entries.iter().filter(|(_, e)| !e.pointer && !e.deleted).map(move |(id, _)| (*id, c.no))).collect();
        let ptrs: Vec<(Id, u32)> = cs.iter().flat_map(|c| c.index.entries.iter().filter(|(_, e)| e.pointer && !e.deleted).map(move |(id, _)| (*id, c.no))).collect();
        (home, ptrs)
    };
    let (home, ptrs) = spills(&s);
    assert_eq!(ptrs.len(), n, "one pointer per memory");
    assert!(ptrs.iter().all(|(id, c)| home[id] != *c), "never in the home cluster");
    assert_eq!(ptrs.iter().map(|(id, _)| *id).collect::<BTreeSet<_>>().len(), n);
    let r = s.sleep(&Truncate).unwrap();
    assert_eq!(spills(&s).1.len(), n, "sleep keeps one per memory: {r:?}");
    for i in [0, 9, 40] {
        let hits = s.recall("", &dir(i), RecallOpts { k: 10, probe: Some(3), meaning_weight: Some(1.0) }).unwrap();
        assert_eq!(hits.iter().map(|h| h.memory_id).collect::<BTreeSet<_>>().len(), hits.len(), "no duplicates through pointers");
        assert_eq!(hits[0].memory_id, ids[i]);
    }
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn concurrent_sleeps_do_not_deadlock() {
    let root = scratch("concurrent-sleep");
    let s = std::sync::Arc::new(busy_store(&root, true).0);
    let (done, wait) = std::sync::mpsc::channel();
    // detached threads, so a deadlock fails the test instead of hanging it
    for _ in 0..4 {
        let (done, s) = (done.clone(), s.clone());
        std::thread::spawn(move || {
            s.sleep(&Truncate).unwrap();
            done.send(()).unwrap();
        });
    }
    for _ in 0..4 {
        wait.recv_timeout(std::time::Duration::from_secs(60)).expect("sleeps deadlocked");
    }
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_big_open_segment_is_compacted_too() {
    let root = scratch("compact-open");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    m.segments.seal_bytes = 1 << 20; // the cluster never fills a segment
    m.segments.compact_open_bytes = 4096;
    let s = Store::create(&root, &m).unwrap();
    let ids: Vec<Id> = (0..20).map(|i| { let (id, p) = s.write(&mem(&format!("memory {i}"), dir(i), 0, 3)).unwrap(); p.wait().unwrap(); id }).collect();
    let pend: Vec<_> = (0..30).flat_map(|t| ids.iter().map(move |id| (t, *id))).map(|(t, id)| s.append_unchecked(1, Record::Small(SmallRecord { source_kind: 5, trust: 3, memory_id: id, time: 1 + t, body: SmallBody::Access }))).collect();
    for p in pend {
        p.wait().unwrap();
    }
    assert_eq!(s.clusters()[0].segments.len(), 1, "one open segment, never sealed");
    let before = state(&s, &ids);
    assert!(s.sleep(&Truncate).unwrap().compacted >= 1);
    assert_eq!(state(&s, &ids), before);
    let size: u64 = s.clusters()[0].segments.iter().map(|seg| fs::metadata(root.join(format!("clusters/c00000001/s{seg:08x}.vv"))).unwrap().len()).sum();
    assert!(size < 20 * 30 * 48 / 2, "the access records are gone: {size} bytes left");
    drop(s);
    fs::remove_file(root.join("clusters/c00000001/cache.vv")).unwrap();
    let s = Store::open(&root).unwrap();
    assert_eq!(state(&s, &ids), before, "rebuilt from segments alone");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn after_a_split_every_memory_still_spills() {
    let root = scratch("spill-split");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    (m.clusters.target_records, m.clusters.split_at, m.clusters.merge_below) = (16, 32, 1);
    let s = Store::create(&root, &m).unwrap();
    let old = s.write_many(&(0..64).map(|i| mem(&format!("m{i}"), dir(i), 0, 3)).collect::<Vec<_>>()).unwrap();
    s.sleep(&Truncate).unwrap(); // after it, nothing written so far counts as changed
    let pointers = |s: &Store| -> (BTreeMap<Id, u32>, Vec<(Id, u32)>) {
        let cs = s.clusters();
        let home = cs.iter().flat_map(|c| c.index.entries.iter().filter(|(_, e)| !e.pointer && !e.deleted).map(move |(id, _)| (*id, c.no))).collect();
        let ptrs = cs.iter().flat_map(|c| c.index.entries.iter().filter(|(_, e)| e.pointer && !e.deleted).map(move |(id, _)| (*id, c.no))).collect();
        (home, ptrs)
    };
    let (home, ptrs) = pointers(&s);
    let target = home[&old[0]];
    let pointing_in: Vec<Id> = ptrs.iter().filter(|(id, c)| *c == target && home[id] != target).map(|(id, _)| *id).collect();
    assert!(!pointing_in.is_empty(), "an untouched memory elsewhere spills into the cluster that will split");

    // memory 0's cluster grows past split_at; a split drops the pointers into it
    let near: Vec<NewMemory> = (0..40).map(|k| { let mut e = dir(0); e[3] += 0.01 * k as f32; mem(&format!("near {k}"), e, 0, 3) }).collect();
    s.write_many(&near).unwrap();
    s.sleep(&Truncate).unwrap();
    let (home, ptrs) = pointers(&s);
    assert!(!home.values().any(|c| *c == target), "it split");
    assert_eq!(ptrs.len(), home.len(), "every memory has one pointer again: {} of {}", ptrs.len(), home.len());
    assert!(pointing_in.iter().all(|id| ptrs.iter().any(|(p, _)| p == id)), "including those never written since");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}
