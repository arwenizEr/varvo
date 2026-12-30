//! Shard writers with group commit, access records from recall, the agent clock.

use varvo_core::format::*;
use varvo_core::store::{now_micros, Clock};
use varvo_core::{Manifest, NewMemory, RecallOpts, Store};
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

const D: u16 = 4;
const HOUR: i64 = 3_600_000_000;

fn store(name: &str, group_commit_ms: u64) -> (Store, PathBuf) {
    let root = std::env::temp_dir().join(format!("varvo-writers-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    m.durability.group_commit_ms = group_commit_ms;
    (Store::create(&root, &m).unwrap(), root)
}

fn mem(i: usize) -> NewMemory {
    let mut e = vec![0.1f32; D as usize];
    e[i % D as usize] = 1.0;
    NewMemory { text: format!("memory {i}"), embedding: e, class: 0, source_kind: 0, trust: 3, importance: 0, provenance: r#"{"origin":"test"}"#.into(), session_no: 0, keep: Vec::new(), cache_key: None, links: Vec::new(), entities: Vec::new(), sources: Vec::new(), terms: Vec::new(), ttl_seconds: None, media: None }
}

#[test]
fn clock_caps_idle_gaps_and_never_runs_backward() {
    let mut c = Clock { agent_time: 0, last_wall_time: 0, idle_cap: HOUR / 2 };
    assert_eq!(c.tick(10_000_000), 10_000_000, "a short pause counts fully");
    assert_eq!(c.tick(10_000_000 + 90 * 24 * HOUR), 10_000_000 + HOUR / 2, "three idle months count as 30 minutes");
    let t = c.agent_time;
    assert_eq!(c.tick(5), t, "wall clock jumped back: no step");
    assert_eq!(c.tick(5 + 1_000_000), t + 1_000_000, "and it counts again from the new wall time");
}

#[test]
fn clock_survives_close_idle_gaps_and_a_lost_clock_file() {
    let (s, root) = store("clock", 100);
    let store_id = s.manifest().store_id();
    s.close().unwrap();
    let write = |agent_time, last_wall_time| varvo_core::store::test_write_cache(&root.join("clock.vv"), ClockFile { agent_time, last_wall_time }.encode(store_id)).unwrap();

    write(5 * HOUR, now_micros() - 3 * HOUR); // closed three hours ago
    let t = Store::open(&root).unwrap().agent_time();
    assert!((5 * HOUR + HOUR / 2..5 * HOUR + HOUR / 2 + 10_000_000).contains(&t), "idle gap capped at 30 min: {t}");

    write(7 * HOUR, now_micros() + HOUR); // wall clock now earlier than when it closed
    let s = Store::open(&root).unwrap();
    assert!((7 * HOUR..7 * HOUR + 10_000_000).contains(&s.agent_time()));
    let (_, p) = s.write(&mem(0)).unwrap();
    p.wait().unwrap();
    let newest = s.clusters()[0].index.entries.values().next().unwrap().first_seen;
    assert!(newest >= 7 * HOUR, "records carry agent time");
    drop(s); // crash-like: the clock file is not rewritten
    fs::remove_file(root.join("clock.vv")).unwrap();
    assert!(Store::open(&root).unwrap().agent_time() >= newest, "lost clock restarts from the newest record");
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn recall_queues_one_access_record_per_returned_memory() {
    let (s, root) = store("access", 100);
    let ids: Vec<Id> = (0..4).map(|i| s.write(&mem(i)).unwrap().0).collect();
    s.flush().unwrap();
    let hits = s.recall("", &mem(1).embedding, RecallOpts { k: 2, probe: None, meaning_weight: Some(1.0) }).unwrap();
    let t = s.agent_time();
    s.flush().unwrap();
    let entries = s.clusters()[0].index.entries.clone();
    for id in &ids {
        let e = entries[id];
        if hits.iter().any(|h| h.memory_id == *id) {
            assert_eq!(e.access_count, 1);
            assert!(e.last_access[0] > 0 && e.last_access[0] <= t);
        } else {
            assert_eq!((e.access_count, e.last_access[0]), (0, 0), "only returned memories are strengthened");
        }
    }
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_flush_commits_at_once() {
    // a group commit far longer than any fsync: a flush that didn't wait for it ends long before it
    // (a 250 ms bound failed now and then on a busy machine, where the fsyncs alone took longer)
    let (s, root) = store("group-flush", 30_000);
    let t = Instant::now();
    let pending: Vec<_> = (0..500).map(|i| s.write(&mem(i)).unwrap().1).collect();
    s.flush().unwrap();
    for p in pending {
        p.wait().unwrap();
    }
    assert!(t.elapsed() < Duration::from_secs(10), "flush commits at once, not after the 30 s group commit: {:?}", t.elapsed());
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn recall_runs_while_another_thread_writes() {
    let (s, root) = store("concurrent", 10);
    s.write(&mem(0)).unwrap().1.wait().unwrap();
    std::thread::scope(|sc| {
        sc.spawn(|| {
            let pending: Vec<_> = (0..3000).map(|i| s.write(&mem(i)).unwrap().1).collect();
            for p in pending {
                p.wait().unwrap();
            }
        });
        for _ in 0..300 {
            let hits = s.recall("memory", &mem(2).embedding, RecallOpts { k: 5, probe: None, meaning_weight: None }).unwrap();
            assert!(!hits.is_empty() && hits.iter().all(|h| h.text.starts_with("memory ")));
        }
    });
    s.flush().unwrap();
    assert_eq!(s.clusters()[0].index.entries.len(), 3001);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_failed_append_leaves_no_record_behind() {
    let (s, root) = store("rollback", 10);
    let (id, p) = s.write(&mem(0)).unwrap();
    let (seg, off) = p.wait().unwrap();
    let Record::Version(mut v) = s.read_record(1, seg, off).unwrap() else { panic!("not a version") };
    let path = root.join(format!("clusters/c00000001/s{seg:08x}.vv"));
    let mut b = fs::read(&path).unwrap();
    b[off as usize + 20] ^= 1; // damage the stored version, so a rewrite cannot unindex it
    fs::write(&path, &b).unwrap();

    v.version_id = new_id();
    v.body = Body::text("rewritten");
    assert!(s.append_unchecked(1, Record::Version(v)).wait().is_err());
    assert_eq!(fs::metadata(&path).unwrap().len(), b.len() as u64, "the failed record was cut off again");
    let e = s.cluster(1).unwrap().index.entries[&id];
    assert_eq!((e.segment_no, e.offset), (seg, off), "index unchanged");
    s.write(&mem(1)).unwrap().1.wait().unwrap();
    assert_eq!(s.cluster(1).unwrap().index.entries.len(), 2, "the store keeps working");
    fs::remove_dir_all(&root).unwrap();
}

// A group commit far longer than any fsync, so a write that waited for it could never pass;
// loose bounds, as a busy machine's fsyncs alone can take long.
#[test]
fn a_waited_write_commits_at_once_even_right_after_another() {
    let (s, root) = store("hurry", 30_000);
    for i in 0..3 {
        let t = Instant::now();
        s.write(&mem(i)).unwrap().1.wait().unwrap();
        assert!(t.elapsed() < Duration::from_secs(10), "write {i} waited {:?} for the window", t.elapsed());
    }
    s.close().unwrap();
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn writers_on_many_threads_each_waiting_wait_for_no_window() {
    let (s, root) = store("hurry-many", 30_000);
    let s = std::sync::Arc::new(s);
    let t = Instant::now();
    let hs: Vec<_> = (0..8).map(|k| { let s = s.clone(); std::thread::spawn(move || (0..25).for_each(|i| drop(s.write(&mem(100 * k + i)).unwrap().1.wait().unwrap()))) }).collect();
    hs.into_iter().for_each(|h| h.join().unwrap());
    assert!(t.elapsed() < Duration::from_secs(10), "200 waited writes took {:?}", t.elapsed());
    assert_eq!(s.cluster(1).unwrap().index.entries.len(), 200);
    std::sync::Arc::try_unwrap(s).ok().unwrap().close().unwrap();
    fs::remove_dir_all(&root).unwrap();
}
