//! Uses are counted at once and written in batches: the index sees every use, at most
//! three access records per memory reach the disk, and nothing is counted twice after a reopen.

use varvo_core::format::*;
use varvo_core::{Judge, Manifest, NewMemory, Outcome, RecallOpts, Store};
use std::fs;
use std::path::{Path, PathBuf};

const D: u16 = 4;
const HOUR: i64 = 3_600_000_000;

struct Says(Outcome);
impl Judge for Says {
    fn judge(&self, _: &str, _: &str) -> Outcome {
        self.0
    }
}

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-uses-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn mem(text: &str) -> NewMemory {
    NewMemory { text: text.into(), embedding: vec![1.0, 0.1, 0.0, 0.0], trust: 3, provenance: r#"{"origin":"test"}"#.into(), ..Default::default() }
}

/// Access records for `id` in the store's segments.
fn access_records(root: &Path, id: Id) -> usize {
    let spec = Manifest::load(root).unwrap().embed_spec();
    let mut n = 0;
    for c in fs::read_dir(root.join("clusters")).unwrap() {
        for f in fs::read_dir(c.unwrap().path()).unwrap().map(|e| e.unwrap().path()).filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with('s')) {
            n += scan_segment_with(&fs::read(&f).unwrap(), spec, 1 << 20, varvo_core::store::test_keys(&Manifest::load(root).unwrap()).as_deref()).unwrap().records.iter().filter(|(_, r)| r.memory_id() == id && matches!(r, Record::Small(SmallRecord { body: SmallBody::Access | SmallBody::Uses { .. }, .. }))).count();
        }
    }
    n
}

#[test]
fn ten_uses_are_counted_at_once_and_written_as_three_records() {
    let root = scratch("ten");
    let s = Store::create(&root, &Manifest::new("test-embed", D, new_id(), 0)).unwrap();
    let (id, p) = s.write(&mem("the user likes green tea")).unwrap();
    p.wait().unwrap();
    let mut times = Vec::new();
    for _ in 0..10 {
        s.advance_agent_clock(HOUR);
        times.push(s.agent_time());
        s.recall("", &[1.0, 0.1, 0.0, 0.0], RecallOpts { k: 1, probe: None, meaning_weight: Some(1.0) }).unwrap();
    }
    s.flush().unwrap();
    let e = s.current(id).unwrap().unwrap().1;
    assert_eq!(e.access_count, 10, "every use counted");
    assert!(e.last_access[0] >= times[9] && e.last_access[2] >= times[7], "the three newest uses: {:?}", e.last_access);
    let seen = (e.access_count, e.last_access);
    assert!(access_records(&root, id) <= 3, "at most three records on disk, not ten");
    s.close().unwrap();

    let s = Store::open(&root).unwrap();
    let e = s.current(id).unwrap().unwrap().1;
    assert_eq!((e.access_count, e.last_access), seen, "the same after a reopen: nothing counted twice");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_rewrite_between_uses_counts_nothing_twice() {
    let root = scratch("rewrite");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    m.segments.cache_rewrite_share = 1e9; // no cache is rewritten: the reopen catches up from the records
    let s = Store::create(&root, &m).unwrap();
    let (id, p) = s.write(&mem("the meeting is on thursday")).unwrap();
    p.wait().unwrap();
    s.close().unwrap(); // the index is saved before any use
    let s = Store::open(&root).unwrap();
    for _ in 0..5 {
        s.advance_agent_clock(HOUR);
        s.recall("", &[1.0, 0.1, 0.0, 0.0], RecallOpts { k: 1, probe: None, meaning_weight: Some(1.0) }).unwrap();
    }
    s.rewrite_on_surprise(id, &mem("the meeting moved to friday"), &Says(Outcome::Contradicts)).unwrap();
    s.flush().unwrap();
    let before = s.current(id).unwrap().unwrap().1.access_count;
    drop(s); // no close: the saved index predates the uses and the rewrite
    let s = Store::open(&root).unwrap();
    assert_eq!(s.current(id).unwrap().unwrap().1.access_count, before, "caught up from disk, counted once");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_guests_ten_uses_reach_the_owner_as_three_records() {
    let root = scratch("guest");
    let s = Store::create(&root, &Manifest::new("test-embed", D, new_id(), 0)).unwrap();
    let (id, p) = s.write(&mem("the user likes green tea")).unwrap();
    p.wait().unwrap();
    s.flush().unwrap();
    let g = Store::join(&root).unwrap();
    assert!(!g.is_owner());
    for _ in 0..10 {
        g.recall("", &[1.0, 0.1, 0.0, 0.0], RecallOpts { k: 1, probe: None, meaning_weight: Some(1.0) }).unwrap();
    }
    g.close().unwrap();
    s.close().unwrap();

    let s = Store::open(&root).unwrap();
    let t = std::time::Instant::now(); // the owner drains inboxes on its own clock
    while s.current(id).unwrap().unwrap().1.access_count < 10 && t.elapsed().as_secs() < 10 {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert_eq!(s.current(id).unwrap().unwrap().1.access_count, 10, "every use counted");
    s.flush().unwrap();
    assert!(access_records(&root, id) <= 3, "at most three records, not ten: {}", access_records(&root, id));
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}
