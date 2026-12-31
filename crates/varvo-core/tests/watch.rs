//! A watcher sees every change once: new memories, replaced versions, notes and conflicts,
//! deletes, in each memory's order. Sleep's compactions and splits repeat nothing, records written
//! and then compacted between two looks are still seen, a guest watches the owner, and a saved
//! watch round-trips and refuses any damaged byte.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use varvo_core::format::*;
use varvo_core::watch::{Change, ChangeKind, Watch};
use varvo_core::{Judge, Manifest, NewMemory, Outcome, Store, Truncate};

const D: u16 = 4;

struct Says(Outcome);
impl Judge for Says {
    fn judge(&self, _: &str, _: &str) -> Outcome {
        self.0
    }
}

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-watch-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn dir(i: usize) -> Vec<f32> {
    let a = i as f32 * 0.37;
    vec![a.cos(), a.sin(), (i % 5) as f32 * 0.3, 0.2]
}

/// Near `dir(i)` but far enough that a rewrite is not taken for a copy.
fn moved(i: usize) -> Vec<f32> {
    let a = i as f32 * 0.37;
    vec![a.cos(), a.sin(), 1.4, -0.9]
}

fn mem(text: &str, e: Vec<f32>, trust: u8) -> NewMemory {
    NewMemory { text: text.into(), embedding: e, trust, source_kind: if trust == 3 { 0 } else { 3 }, provenance: r#"{"origin":"test"}"#.into(), ..Default::default() }
}

/// Small segments that compact at every sleep.
fn store(root: &PathBuf) -> Store {
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    (m.segments.seal_bytes, m.segments.compact_open_bytes) = (4096, 4096);
    Store::create(root, &m).unwrap()
}

fn segment_files(root: &PathBuf) -> Vec<PathBuf> {
    fs::read_dir(root.join("clusters")).unwrap().flat_map(|c| fs::read_dir(c.unwrap().path()).unwrap()).map(|f| f.unwrap().path()).filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with('s')).collect()
}

fn kinds(cs: &[Change], id: Id) -> Vec<ChangeKind> {
    cs.iter().filter(|c| c.memory_id == id).map(|c| c.kind).collect()
}

/// No version reported twice across all the looks.
fn no_repeats(all: &[Change]) {
    let mut seen = HashMap::new();
    for c in all.iter().filter(|c| c.version_id.is_some()) {
        assert!(seen.insert(c.version_id, c.kind).is_none(), "a version reported twice: {c:?}");
    }
}

#[test]
fn every_kind_of_change_is_seen_once() {
    let root = scratch("kinds");
    let s = store(&root);
    let mut w = Watch::default();
    let ids = s.write_many(&(0..40).map(|i| mem(&format!("note {i}"), dir(i), 3)).collect::<Vec<_>>()).unwrap();
    s.flush().unwrap();
    let first = s.changes(&mut w, false).unwrap();
    assert_eq!(first.len(), 40);
    assert!(first.iter().all(|c| c.kind == ChangeKind::Written && c.text.is_none()), "no text unless asked");
    assert!(s.changes(&mut w, false).unwrap().is_empty(), "nothing new, nothing reported");

    let a = ids[0];
    s.rewrite_on_surprise(a, &mem("the meeting moved to Lisbon on Tuesday", moved(0), 3), &Says(Outcome::Contradicts)).unwrap();
    s.rewrite_on_surprise(a, &mem("a web page says the meeting is in Porto", dir(0), 0), &Says(Outcome::Contradicts)).unwrap();
    s.rewrite_on_surprise(a, &mem("a blog adds that lunch is served after it", dir(0), 0), &Says(Outcome::Adds)).unwrap();
    s.delete(ids[1]).unwrap();
    s.flush().unwrap();
    let next = s.changes(&mut w, true).unwrap();
    assert_eq!(kinds(&next, a), vec![ChangeKind::Replaced, ChangeKind::Conflict, ChangeKind::Noted], "{next:?}");
    let replaced = next.iter().find(|c| c.kind == ChangeKind::Replaced).unwrap();
    assert_eq!(replaced.prev_version_id, Some(first[0].version_id.unwrap()), "the version it followed");
    assert_eq!(replaced.text.as_deref(), Some("the meeting moved to Lisbon on Tuesday"));
    let conflict = next.iter().find(|c| c.kind == ChangeKind::Conflict).unwrap();
    assert_eq!((conflict.source_kind, conflict.trust), (3, 0), "who said it");
    assert_eq!(kinds(&next, ids[1]), vec![ChangeKind::Deleted]);
    assert_eq!(next.len(), 4);

    // sleep compacts, archives and may split: everything it copies was seen already
    s.sleep(&Truncate).unwrap();
    s.flush().unwrap();
    let after = s.changes(&mut w, false).unwrap();
    assert!(after.iter().all(|c| matches!(c.kind, ChangeKind::Faded | ChangeKind::Merged)), "only what sleep itself wrote: {after:?}");
    no_repeats(&[first, next, after].concat());
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn changes_compacted_before_a_look_are_still_seen_once() {
    let root = scratch("compacted");
    let s = store(&root);
    let mut w = Watch::default();
    let ids = s.write_many(&(0..60).map(|i| mem(&format!("first {i}"), dir(i), 3)).collect::<Vec<_>>()).unwrap();
    s.flush().unwrap();
    let mut all = s.changes(&mut w, false).unwrap();
    let read = segment_files(&root);
    // replaced and compacted with no look between: the segments read up to are retired
    for (i, id) in ids.iter().enumerate().take(30) {
        s.rewrite_on_surprise(*id, &mem(&format!("replaced: item {i} now lives in drawer {}", i * 7 + 3), moved(i), 3), &Says(Outcome::Contradicts)).unwrap();
    }
    let later = s.write_many(&(0..10).map(|i| mem(&format!("later {i}"), dir(i + 60), 3)).collect::<Vec<_>>()).unwrap();
    s.flush().unwrap();
    s.sleep(&Truncate).unwrap();
    s.flush().unwrap();
    assert!(read.iter().any(|p| !p.exists()), "the test needs sleep to retire a segment the watch had read");
    let got = s.changes(&mut w, false).unwrap();
    for id in ids.iter().take(30) {
        assert_eq!(kinds(&got, *id).iter().filter(|k| **k == ChangeKind::Replaced).count(), 1, "each replace once");
    }
    for id in &later {
        assert_eq!(kinds(&got, *id).first(), Some(&ChangeKind::Written), "each later write once");
    }
    assert!(ids.iter().skip(30).all(|id| !kinds(&got, *id).contains(&ChangeKind::Written)), "nothing from before repeats");
    all.extend(got);
    no_repeats(&all);
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_guest_watches_the_owner_and_a_watch_can_start_now() {
    let root = scratch("guest");
    let s = store(&root);
    s.write_many(&(0..5).map(|i| mem(&format!("old {i}"), dir(i), 3)).collect::<Vec<_>>()).unwrap();
    s.flush().unwrap();
    let g = Store::join(&root).unwrap();
    assert!(!g.is_owner());
    let mut w = g.watch_from_now().unwrap();
    let (id, p) = s.write(&mem("new while watched", dir(9), 3)).unwrap();
    p.wait().unwrap();
    let got = g.changes(&mut w, true).unwrap();
    assert_eq!(got.len(), 1, "only what came after the start: {got:?}");
    assert_eq!((got[0].memory_id, got[0].kind, got[0].text.as_deref()), (id, ChangeKind::Written, Some("new while watched")));
    drop(g);
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_saved_watch_round_trips_and_refuses_damage() {
    let root = scratch("saved");
    let s = store(&root);
    s.write_many(&(0..8).map(|i| mem(&format!("m {i}"), dir(i), 3)).collect::<Vec<_>>()).unwrap();
    s.flush().unwrap();
    let mut w = Watch::default();
    s.changes(&mut w, false).unwrap();
    let b = w.encode();
    let mut back = Watch::decode(&b).unwrap();
    assert_eq!(back, w);
    assert!(s.changes(&mut back, false).unwrap().is_empty(), "a reloaded watch carries on where it was");
    for i in 0..b.len() {
        let mut d = b.clone();
        d[i] ^= 0x40;
        assert!(Watch::decode(&d).is_err(), "byte {i} flipped was accepted");
    }
    assert!(Watch::decode(&b[..b.len() - 1]).is_err());
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}
