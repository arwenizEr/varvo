//! Per-memory KV caches: kept across a reopen for that version and key only, within the budget,
//! never read once the memory is deleted or rewritten, purged with it, and evicted weakest first.

use std::fs;
use std::path::PathBuf;
use varvo_core::format::*;
use varvo_core::{Manifest, NewMemory, Store, Truncate};

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-kv-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn manifest(cache_mb: u64) -> Manifest {
    let mut m = Manifest::new("test-embed", 4, new_id(), 0);
    (m.tokens.free_floor_percent, m.tokens.free_floor_mb) = (0.0, 0);
    m.kv.cache_mb = cache_mb;
    m
}

fn written(s: &Store, n: usize, importance: impl Fn(usize) -> u8) -> Vec<(Id, Id)> {
    let ms: Vec<NewMemory> = (0..n)
        .map(|i| {
            let a = i as f32 * 0.37;
            NewMemory { text: format!("note {i}"), embedding: vec![a.cos(), a.sin(), 0.3, 0.2], trust: 3, provenance: r#"{"origin":"test"}"#.into(), importance: importance(i), ..Default::default() }
        })
        .collect();
    s.write_many(&ms).unwrap().into_iter().map(|id| (id, s.current(id).unwrap().unwrap().2.version_id)).collect()
}

fn kv_files(root: &std::path::Path) -> usize {
    fs::read_dir(root.join("kv")).map_or(0, |d| d.count())
}

#[test]
fn kept_kv_comes_back_after_a_reopen_for_that_version_and_key_only() {
    let root = scratch("reopen");
    let s = Store::create(&root, &manifest(64)).unwrap();
    let at = written(&s, 3, |_| 0);
    let bytes: Vec<u8> = (0..100_000u32).map(|i| (i * 7 % 251) as u8).collect();
    assert!(s.kv_put(at[0].0, at[0].1, "model|head", &bytes).unwrap());
    s.close().unwrap();
    let s = Store::open(&root).unwrap();
    assert_eq!(s.kv_get(at[0].0, at[0].1, "model|head").unwrap(), Some(bytes.clone()));
    assert_eq!(s.kv_get(at[0].0, at[0].1, "model|other head").unwrap(), None, "another key");
    assert_eq!(s.kv_get(at[0].0, at[1].1, "model|head").unwrap(), None, "another version");
    assert_eq!(s.kv_get(at[1].0, at[1].1, "model|head").unwrap(), None, "never kept");
    // a damaged file is a miss, never wrong bytes
    let f = fs::read_dir(root.join("kv")).unwrap().next().unwrap().unwrap().path();
    let mut b = fs::read(&f).unwrap();
    let mid = b.len() / 2;
    b[mid] ^= 1;
    fs::write(&f, b).unwrap();
    assert_eq!(s.kv_get(at[0].0, at[0].1, "model|head").unwrap(), None);
    s.close().unwrap();
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_put_past_the_budget_or_with_the_cache_off_writes_nothing() {
    let root = scratch("budget");
    let s = Store::create(&root, &manifest(1)).unwrap();
    let at = written(&s, 3, |_| 0);
    let half = vec![5u8; 600 << 10];
    assert!(s.kv_put(at[0].0, at[0].1, "k", &half).unwrap());
    assert!(!s.kv_put(at[1].0, at[1].1, "k", &half).unwrap(), "two would pass 1 MB");
    assert!(s.kv_put(at[0].0, at[0].1, "k", &half).unwrap(), "a replace counts once");
    assert_eq!(kv_files(&root), 1);
    s.close().unwrap();
    let root2 = scratch("off");
    let s = Store::create(&root2, &manifest(0)).unwrap();
    let at = written(&s, 1, |_| 0);
    assert!(!s.kv_put(at[0].0, at[0].1, "k", b"x").unwrap());
    assert_eq!(kv_files(&root2), 0);
    s.close().unwrap();
    fs::remove_dir_all(&root).unwrap();
    fs::remove_dir_all(&root2).unwrap();
}

#[test]
fn a_deleted_memory_s_kv_is_never_read_and_goes_at_the_purge() {
    let root = scratch("delete");
    let s = Store::create(&root, &manifest(64)).unwrap();
    let at = written(&s, 2, |_| 0);
    for (id, v) in &at {
        assert!(s.kv_put(*id, *v, "k", b"keys").unwrap());
    }
    s.delete(at[0].0).unwrap();
    assert_eq!(s.kv_get(at[0].0, at[0].1, "k").unwrap(), None, "deleted: not read, though not purged yet");
    s.sleep(&Truncate).unwrap();
    assert_eq!(kv_files(&root), 1, "the purge took the deleted memory's file");
    assert_eq!(s.kv_get(at[1].0, at[1].1, "k").unwrap().as_deref(), Some(&b"keys"[..]));
    s.close().unwrap();
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn past_the_budget_sleep_keeps_the_strongest() {
    let root = scratch("evict");
    let s = Store::create(&root, &manifest(64)).unwrap();
    let at = written(&s, 10, |i| if i < 5 { 0 } else { 2 }); // the last five matter more
    for (id, v) in &at {
        assert!(s.kv_put(*id, *v, "k", &vec![1u8; 200 << 10]).unwrap());
    }
    s.close().unwrap();
    Store::set_setting(&root, "kv.cache_mb", "1").unwrap(); // ten files of 200 KB against 1 MB
    let s = Store::open(&root).unwrap();
    s.sleep(&Truncate).unwrap();
    let kept: Vec<bool> = at.iter().map(|(id, v)| s.kv_get(*id, *v, "k").unwrap().is_some()).collect();
    assert_eq!(kept.iter().filter(|k| **k).count(), 4, "down to 80% of 1 MB");
    assert!(kept[6..].iter().all(|k| *k), "the strongest stay: {kept:?}");
    s.close().unwrap();
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_full_cache_takes_new_puts_again_after_a_sleep() {
    let root = scratch("full");
    let s = Store::create(&root, &manifest(1)).unwrap();
    let at = written(&s, 4, |i| if i == 3 { 2 } else { 0 });
    let third = vec![7u8; 300 << 10];
    for (id, v) in &at[..3] {
        assert!(s.kv_put(*id, *v, "k", &third).unwrap());
    }
    assert!(!s.kv_put(at[3].0, at[3].1, "k", &third).unwrap(), "full: 900 KB of 1 MB");
    s.sleep(&Truncate).unwrap(); // past 80%: the weakest goes
    assert!(s.kv_put(at[3].0, at[3].1, "k", &third).unwrap(), "room again");
    s.close().unwrap();
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_prompt_start_s_kv_survives_reopens_and_deletes_and_goes_first_when_space_is_wanted() {
    let root = scratch("start");
    let s = Store::create(&root, &manifest(64)).unwrap();
    let at = written(&s, 4, |_| 2);
    let start: Vec<u8> = (0..50_000u32).map(|i| (i % 253) as u8).collect();
    assert!(s.kv_put_start("model|system prompt", &start).unwrap());
    assert!(s.kv_put_start("model|older prompt", &[5u8; 200 << 10]).unwrap());
    for (id, v) in &at {
        assert!(s.kv_put(*id, *v, "k", &vec![1u8; 200 << 10]).unwrap());
    }
    s.delete(at[0].0).unwrap();
    s.flush().unwrap();
    s.close().unwrap();
    let s = Store::open(&root).unwrap();
    assert_eq!(s.kv_get_start("model|system prompt").unwrap(), Some(start.clone()), "no memory's delete takes it");
    assert_eq!(s.kv_get_start("model|another prompt").unwrap(), None);
    s.close().unwrap();
    // the older start was last used before the system prompt's read just now: it goes first
    let older = fs::read_dir(root.join("kv")).unwrap().flatten().find(|e| e.metadata().unwrap().len() > 200 << 10 && e.file_name().to_string_lossy().starts_with('p')).unwrap().path();
    fs::File::options().write(true).open(&older).unwrap().set_modified(std::time::SystemTime::UNIX_EPOCH).unwrap();
    Store::set_setting(&root, "kv.cache_mb", "1").unwrap(); // 3 memories × 200 KB + 200 KB + 50 KB: over 80%
    let s = Store::open(&root).unwrap();
    s.sleep(&Truncate).unwrap();
    assert_eq!(s.kv_get_start("model|older prompt").unwrap(), None, "the start unused longest went first");
    assert_eq!(s.kv_get_start("model|system prompt").unwrap(), Some(start), "then the memories': it stays");
    assert_eq!(at[1..].iter().filter(|(id, v)| s.kv_get(*id, *v, "k").unwrap().is_some()).count(), 3, "800 KB of 1 MB: enough gone");
    s.close().unwrap();
    // a damaged start is a miss
    let f = fs::read_dir(root.join("kv")).unwrap().flatten().find(|e| e.file_name().to_string_lossy().starts_with('p')).unwrap().path();
    let mut b = fs::read(&f).unwrap();
    let mid = b.len() / 2;
    b[mid] ^= 1;
    fs::write(&f, b).unwrap();
    assert_eq!(Store::open(&root).unwrap().kv_get_start("model|system prompt").unwrap(), None);
    fs::remove_dir_all(&root).unwrap();
}
