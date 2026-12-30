//! Cluster split and merge through the journal; retired numbers never come back.

use varvo_core::format::*;
use varvo_core::{Action, Judge, Manifest, NewMemory, Outcome, RecallOpts, Store, Truncate};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

const D: u16 = 4;

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-clusters-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn mem(text: &str, e: [f32; 4]) -> NewMemory {
    NewMemory { text: text.into(), embedding: e.to_vec(), trust: 3, provenance: r#"{"origin":"test"}"#.into(), ..Default::default() }
}

fn dir(i: usize) -> [f32; 4] {
    let a = i as f32 * 0.37;
    [a.cos(), a.sin(), (i % 5) as f32 * 0.3, (i % 7) as f32 * 0.2]
}

struct Adds;
impl Judge for Adds {
    fn judge(&self, _: &str, _: &str) -> Outcome {
        Outcome::Adds
    }
}

#[derive(Debug, PartialEq)]
struct State {
    texts: BTreeMap<Id, Option<(String, u32)>>,
    notes: BTreeSet<(Id, String)>,
}

fn state(s: &Store, ids: &[Id]) -> State {
    let texts = ids.iter().map(|id| (*id, s.current(*id).unwrap().map(|(_, e, v)| (v.body.text.unwrap(), e.access_count)))).collect();
    let mut notes = BTreeSet::new();
    for c in s.clusters() {
        for seg in &c.segments {
            let b = fs::read(s.root().join(format!("clusters/c{:08x}/s{seg:08x}.vv", c.no))).unwrap();
            for (_, r) in scan_segment_with(&b, s.manifest().embed_spec(), 1 << 20, varvo_core::store::test_keys(s.manifest()).as_deref()).unwrap().records {
                if let Record::Small(SmallRecord { memory_id, body: SmallBody::Note { text, .. }, .. }) = r {
                    notes.insert((memory_id, text));
                }
            }
        }
    }
    State { texts, notes }
}

/// One cluster of 100 memories, some accessed, some with notes; splits at 32 into ~16s.
fn crowded(root: &Path) -> (Store, Vec<Id>) {
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    (m.clusters.target_records, m.clusters.split_at, m.clusters.merge_below) = (16, 32, 4);
    let s = Store::create(root, &m).unwrap();
    let ids: Vec<Id> = (0..100).map(|i| s.write(&mem(&format!("memory {i}"), dir(i))).unwrap()).map(|(id, p)| { p.wait().unwrap(); id }).collect();
    for (i, id) in ids.iter().enumerate().step_by(9) {
        for t in 0..i % 4 {
            s.append_unchecked(1, Record::Small(SmallRecord { source_kind: 5, trust: 3, memory_id: *id, time: 1 + t as i64, body: SmallBody::Access })).wait().unwrap();
        }
        // the note's embedding only feeds the near-copy check: point it the other way, so it is never one
        assert_eq!(s.rewrite_on_surprise(*id, &mem(&format!("note on {i}"), dir(i).map(|x| -x)), &Adds).unwrap(), Action::Noted);
    }
    (s, ids)
}

#[test]
fn a_crowded_cluster_splits_and_everything_moves_along() {
    let root = scratch("split");
    let (s, ids) = crowded(&root);
    let before = state(&s, &ids);
    assert_eq!(s.clusters().len(), 1);
    s.sleep(&Truncate).unwrap();
    let clusters = s.clusters();
    assert!(clusters.len() >= 5 && clusters.iter().all(|c| c.no != 1 && c.live <= 32), "{:?}", clusters.iter().map(|c| (c.no, c.live)).collect::<Vec<_>>());
    assert!(!root.join("clusters/c00000001").exists(), "old cluster retired");
    assert_eq!(state(&s, &ids), before);
    drop(s);
    fs::remove_file(root.join("centroids.vv")).unwrap();
    for c in fs::read_dir(root.join("clusters")).unwrap() {
        fs::remove_file(c.unwrap().path().join("cache.vv")).unwrap();
    }
    let s = Store::open(&root).unwrap();
    assert_eq!(state(&s, &ids), before, "rebuilt from segments alone");
    let hits = s.recall("memory", &dir(42), RecallOpts { k: 1, probe: Some(32), meaning_weight: Some(1.0) }).unwrap();
    assert_eq!(hits[0].memory_id, ids[42], "recall finds it in its new cluster");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_shrunken_cluster_merges_into_its_neighbour_and_its_number_is_never_reused() {
    let root = scratch("merge");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    (m.clusters.target_records, m.clusters.split_at, m.clusters.merge_below) = (16, 1000, 4);
    let s = Store::create(&root, &m).unwrap();
    let ids = s.write_many(&(0..200).map(|i| mem(&format!("m{i}"), dir(i))).collect::<Vec<_>>()).unwrap();
    let top = s.clusters().iter().map(|c| c.no).max().unwrap();
    let doomed: Vec<Id> = s.cluster(top).unwrap().index.entries.iter().filter(|(_, e)| !e.pointer).map(|(id, _)| *id).collect();
    for id in &doomed[2..] {
        s.append_unchecked(top, Record::Small(SmallRecord { source_kind: 0, trust: 3, memory_id: *id, time: 1, body: SmallBody::Tombstone { pointer_only: false } })).wait().unwrap();
    }
    let before = state(&s, &ids);
    s.sleep(&Truncate).unwrap();
    assert!(s.cluster(top).is_none(), "cluster {top} retired");
    assert_eq!(state(&s, &ids), before, "its two survivors moved, the rest stay deleted");
    s.close().unwrap();
    let s = Store::open(&root).unwrap();
    assert!(s.create_cluster().unwrap() > top, "a retired number never comes back");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_record_queued_for_a_cluster_sleep_retired_goes_to_its_memorys_home() {
    // a write routed just before a sleep waits in its shard while the sleep merges the cluster away
    let root = scratch("retired-queue");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    (m.clusters.target_records, m.clusters.split_at, m.clusters.merge_below) = (16, 1000, 4);
    let s = Store::create(&root, &m).unwrap();
    s.write_many(&(0..200).map(|i| mem(&format!("m{i}"), dir(i))).collect::<Vec<_>>()).unwrap();
    let top = s.clusters().iter().map(|c| c.no).max().unwrap();
    let doomed: Vec<Id> = s.cluster(top).unwrap().index.entries.iter().filter(|(_, e)| !e.pointer).map(|(id, _)| *id).collect();
    for id in &doomed[1..] {
        s.append_unchecked(top, Record::Small(SmallRecord { source_kind: 0, trust: 3, memory_id: *id, time: 1, body: SmallBody::Tombstone { pointer_only: false } })).wait().unwrap();
    }
    s.sleep(&Truncate).unwrap();
    assert!(s.cluster(top).is_none(), "cluster {top} retired");

    // a use of the survivor, which moved
    let survivor = doomed[0];
    let uses = s.current(survivor).unwrap().unwrap().1.access_count;
    s.append_unchecked(top, Record::Small(SmallRecord { source_kind: 5, trust: 3, memory_id: survivor, time: 2, body: SmallBody::Access })).wait().unwrap();
    assert_eq!(s.current(survivor).unwrap().unwrap().1.access_count, uses + 1);

    // a new memory: it goes to the nearest cluster
    let (_, _, v) = s.current(survivor).unwrap().unwrap();
    let id = new_id();
    let body = Body { text: Some("queued before the sleep".into()), ..v.body.clone() };
    s.append_unchecked(top, Record::Version(VersionRecord { memory_id: id, version_id: new_id(), cluster_no: top, body, ..v.clone() })).wait().unwrap();
    let (home, _, nv) = s.current(id).unwrap().expect("written, not lost");
    assert!(home != top && nv.cluster_no == home && s.cluster(home).is_some());
    assert_eq!(nv.body.text.as_deref(), Some("queued before the sleep"));

    // a stray pointer is dropped, as a missing pointer is harmless
    let ptr = SmallBody::Pointer { home_cluster: home, embedding: Some(v.embedding.clone()) };
    assert!(s.append_unchecked(top, Record::Small(SmallRecord { source_kind: 0, trust: 3, memory_id: id, time: 0, body: ptr })).wait().is_err());
    s.close().unwrap();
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
fn a_crash_anywhere_in_a_split_loses_nothing() {
    let before_dir = scratch("split-crash-before");
    let (s, ids) = crowded(&before_dir);
    let before = state(&s, &ids);
    s.close().unwrap();
    let after = scratch("split-crash-after");
    copy_dir(&before_dir, &after);
    let s = Store::open(&after).unwrap();
    s.sleep(&Truncate).unwrap();
    drop(s);
    let journal = fs::read(after.join("journal/000000000001.vv")).unwrap();
    let entries = read_entries(&journal);
    assert!(entries.iter().any(|e| matches!(e.2, Entry::Retire(ref p) if p == "clusters/c00000001")), "the split was journaled");
    let len_at = |at: usize| u32::from_le_bytes(journal[at + 4..at + 8].try_into().unwrap()) as usize;
    let cuts: Vec<usize> = entries.iter().map(|e| e.0).chain([journal.len()]).collect();
    for (i, &cut) in cuts.iter().enumerate().step_by(3) {
        for keep in [cut, cut.saturating_sub(5).max(40)] {
            let r = scratch(&format!("split-crash-{i}-{keep}"));
            copy_dir(&before_dir, &r);
            // New clusters exist before COMMIT, as BEGIN lists them; a real crash leaves them on disk.
            for c in fs::read_dir(after.join("clusters")).unwrap() {
                let p = c.unwrap().path();
                let name = p.file_name().unwrap();
                if !r.join("clusters").join(name).exists() {
                    fs::create_dir(r.join("clusters").join(name)).unwrap();
                    fs::copy(p.join("s00000001.vv"), r.join("clusters").join(name).join("s00000001.vv")).unwrap();
                    let f = fs::OpenOptions::new().write(true).open(r.join("clusters").join(name).join("s00000001.vv")).unwrap();
                    f.set_len(64).unwrap(); // just the segment header, as created
                }
            }
            let mut j = journal[..40].to_vec();
            let got = read_entries(&journal[..keep]);
            for (at, _, e) in &got {
                if *e != Entry::Applied {
                    j.extend_from_slice(&journal[*at..at + len_at(*at)]);
                }
                if let Entry::ReplaceFile { tmp, .. } = e {
                    fs::copy(after.join("MANIFEST"), r.join(tmp)).unwrap(); // its temp file, written before COMMIT
                }
            }
            let end = got.last().map_or(40, |(at, _, _)| at + len_at(*at));
            j.extend_from_slice(&journal[end..keep]);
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
fn a_cluster_without_structure_is_not_moved_again_and_again() {
    let root = scratch("no-structure");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    (m.clusters.target_records, m.clusters.split_at, m.clusters.merge_below) = (16, 32, 4);
    let s = Store::create(&root, &m).unwrap();
    for i in 0..50 {
        s.write(&mem(&format!("same {i}"), [1.0, 0.0, 0.0, 0.0])).unwrap().1.wait().unwrap();
    }
    for _ in 0..3 {
        s.sleep(&Truncate).unwrap();
        assert_eq!(s.clusters().iter().map(|c| c.no).collect::<Vec<_>>(), vec![1], "identical vectors cannot be split");
    }
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn the_first_sleep_after_an_open_checks_only_what_came_since() {
    let root = scratch("checked");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    (m.clusters.target_records, m.clusters.split_at, m.clusters.merge_below) = (16, 32, 4);
    let s = Store::create(&root, &m).unwrap();
    s.write_many(&(0..120).map(|i| mem(&format!("memory {i}"), dir(i))).collect::<Vec<_>>()).unwrap();
    s.sleep(&Truncate).unwrap();
    // one old memory's pointer retired behind the sleep's back: only a full check would put it back
    let (no, id) = s.clusters().iter().find_map(|c| c.index.entries.iter().find(|(_, e)| e.pointer && !e.deleted).map(|(id, _)| (c.no, *id))).unwrap();
    s.append_unchecked(no, Record::Small(SmallRecord { source_kind: 5, trust: 3, memory_id: id, time: 1, body: SmallBody::Tombstone { pointer_only: true } })).wait().unwrap();
    s.close().unwrap();
    assert!(root.join("checked.vv").exists());
    // a memory written while the store wants no pointers, then the setting put back behind its back
    let set = |w: Option<f64>| {
        let mut m = Manifest::load(&root).unwrap();
        m.clusters.spill_weight = w;
        m.save(&root).unwrap();
    };
    set(None);
    let s = Store::open(&root).unwrap();
    let (_, p) = s.write(&mem("a new one", [0.0, 0.0, 0.0, 1.0])).unwrap();
    p.wait().unwrap();
    s.close().unwrap();
    set(Some(1.0));
    let s = Store::open(&root).unwrap();
    assert_eq!(s.sleep(&Truncate).unwrap().pointers_added, 1, "the memory written since is checked, the old ones are not");
    s.close().unwrap();
    // a changed setting voids the checked points, so the next sleep acts on it everywhere
    Store::set_setting(&root, "clusters.spill_weight", "40").unwrap();
    let s = Store::open(&root).unwrap();
    let r = s.sleep(&Truncate).unwrap();
    assert!(r.pointers_added + r.pointers_retired > 2, "every memory checked again: {r:?}");
    s.close().unwrap();
    fs::remove_dir_all(&root).unwrap();
}

/// Every live memory's pointers, by the home each names: (pointer cluster, named home).
fn pointers_of(s: &Store) -> BTreeMap<Id, Vec<(u32, u32)>> {
    let mut out: BTreeMap<Id, Vec<(u32, u32)>> = BTreeMap::new();
    for c in s.clusters() {
        for seg in &c.segments {
            let b = fs::read(s.root().join(format!("clusters/c{:08x}/s{seg:08x}.vv", c.no))).unwrap();
            for (off, r) in scan_segment_with(&b, s.manifest().embed_spec(), 1 << 20, varvo_core::store::test_keys(s.manifest()).as_deref()).unwrap().records {
                let live = c.index.entries.get(&r.memory_id()).is_some_and(|e| e.pointer && !e.deleted && (e.segment_no, e.offset) == (*seg, off));
                if let (true, Record::Small(SmallRecord { memory_id, body: SmallBody::Pointer { home_cluster, .. }, .. })) = (live, r) {
                    out.entry(memory_id).or_default().push((c.no, home_cluster));
                }
            }
        }
    }
    out
}

#[test]
fn after_a_reopen_a_split_still_leaves_every_pointer_naming_its_memorys_home() {
    let root = scratch("reopen-split");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    (m.clusters.target_records, m.clusters.split_at, m.clusters.merge_below) = (16, 32, 4);
    let s = Store::create(&root, &m).unwrap();
    let mut ids = s.write_many(&(0..60).map(|i| mem(&format!("memory {i}"), dir(i))).collect::<Vec<_>>()).unwrap();
    s.sleep(&Truncate).unwrap();
    s.close().unwrap();
    for round in 0..3 {
        // memories leave their homes as crowded clusters split, after an open that trusted checked.vv
        let s = Store::open(&root).unwrap();
        ids.extend(s.write_many(&(0..40).map(|i| mem(&format!("more {round} {i}"), dir(60 + 40 * round + i))).collect::<Vec<_>>()).unwrap());
        s.sleep(&Truncate).unwrap();
        s.sleep(&Truncate).unwrap();
        let ps = pointers_of(&s);
        for id in &ids {
            let home = s.current(*id).unwrap().unwrap().0;
            assert_eq!(ps.get(id).map(|p| p.iter().map(|x| x.1).collect::<Vec<_>>()), Some(vec![home]), "round {round}: one pointer, naming the home");
        }
        s.close().unwrap();
    }
    fs::remove_dir_all(&root).unwrap();
}
