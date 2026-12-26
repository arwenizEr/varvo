//! Snapshots (SPEC "Snapshot"): consistent while writes go on, incremental, deletes follow, and
//! the folder opens as a store.

use varvo_core::format::*;
use varvo_core::{files_holding, Error, Keep, Manifest, NewMemory, RecallOpts, Store};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-snap-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn e(i: usize) -> Vec<f32> {
    let a = i as f32 * 0.37;
    vec![a.cos(), a.sin(), (i % 5) as f32 * 0.3, (i % 7) as f32 * 0.2]
}

fn mem(text: String, i: usize) -> NewMemory {
    NewMemory { text, embedding: e(i), trust: 3, provenance: r#"{"o":1}"#.into(), ..Default::default() }
}

/// Opens a copy of the snapshot (opening changes a folder) and returns every memory's text.
fn texts_of(snap: &Path, name: &str) -> Vec<String> {
    let copy = scratch(name);
    fn walk(a: &Path, b: &Path) {
        fs::create_dir_all(b).unwrap();
        for x in fs::read_dir(a).unwrap() {
            let p = x.unwrap().path();
            let t = b.join(p.file_name().unwrap());
            if p.is_dir() { walk(&p, &t) } else { fs::copy(&p, &t).unwrap(); }
        }
    }
    walk(snap, &copy);
    let s = Store::open(&copy).unwrap();
    let mut out: Vec<String> = s.memories().unwrap().iter().map(|(id, _, _)| s.current(*id).unwrap().unwrap().2.body.text.unwrap_or_default()).collect();
    out.sort();
    drop(s);
    fs::remove_dir_all(&copy).unwrap();
    out
}

#[test]
fn a_snapshot_is_consistent_incremental_and_follows_deletes() {
    let (root, snap) = (scratch("store"), scratch("target"));
    let s = Arc::new(Store::create(&root, &Manifest::new("t", 4, new_id(), 0)).unwrap());
    s.write_many(&(0..300).map(|i| mem(format!("memory {i}"), i)).collect::<Vec<_>>()).unwrap();
    let first = s.snapshot(&snap).unwrap();
    assert!(first.files > 2 && first.copied == first.files && first.extended == 0, "{first:?}");
    let mut want: Vec<String> = (0..300).map(|i| format!("memory {i}")).collect();
    want.sort();
    assert_eq!(texts_of(&snap, "open1"), want, "the snapshot opens as a store holding every memory");

    // only what changed is copied the second time
    let (secret, p) = s.write(&mem("the safe code is zx9931".into(), 999)).unwrap();
    p.wait().unwrap();
    let second = s.snapshot(&snap).unwrap();
    assert!(second.extended >= 1 && second.copied < first.copied && second.bytes_written < first.bytes_written, "{second:?} after {first:?}");
    assert!(texts_of(&snap, "open2").contains(&"the safe code is zx9931".to_string()));

    // a delete, purged by sleep, leaves the next snapshot too
    s.delete(secret).unwrap();
    s.sleep(&Keep).unwrap();
    // an encrypted store's files never hold the plain text (the test-encrypt feature): nothing to find
    assert!(cfg!(feature = "test-encrypt") || !files_holding(&snap, b"zx9931").unwrap().is_empty(), "still in the old snapshot");
    s.snapshot(&snap).unwrap();
    assert!(files_holding(&snap, b"zx9931").unwrap().is_empty(), "gone from the snapshot after the next one");

    // writes going on during a snapshot: whatever it holds opens whole
    let w = s.clone();
    let writer = std::thread::spawn(move || {
        for i in 0..400 {
            let (_, p) = w.write(&mem(format!("during {i}"), 2000 + i)).unwrap();
            p.wait().unwrap();
        }
    });
    let mut taken = 0;
    while !writer.is_finished() {
        s.snapshot(&snap).unwrap();
        taken += 1;
        let got = texts_of(&snap, "open3");
        assert!(got.iter().filter(|t| t.starts_with("memory ")).count() == 300, "every earlier memory, whole");
    }
    writer.join().unwrap();
    assert!(taken >= 1);

    // a damaged copy in the snapshot is copied whole again
    let seg = fs::read_dir(snap.join("clusters")).unwrap().next().unwrap().unwrap().path();
    let f = fs::read_dir(&seg).unwrap().map(|x| x.unwrap().path()).find(|p| p.file_name().unwrap().to_string_lossy().starts_with('s')).unwrap();
    let len = fs::metadata(&f).unwrap().len();
    fs::OpenOptions::new().write(true).open(&f).unwrap().set_len(len / 2).unwrap();
    let healed = s.snapshot(&snap).unwrap();
    assert!(healed.copied >= 1, "{healed:?}");
    assert_eq!(texts_of(&snap, "open4").len(), 700);

    // another store's snapshot, or a folder inside the store, is refused
    let other = Store::create(&scratch("other"), &Manifest::new("t", 4, new_id(), 0)).unwrap();
    assert!(matches!(other.snapshot(&snap), Err(Error::BadInput(_))));
    assert!(matches!(s.snapshot(&root.join("inside")), Err(Error::BadInput(_))));
    let _ = RecallOpts { k: 1, probe: None, meaning_weight: None };
    drop(other);
    drop(s);
    for d in [root, snap, scratch("other")] {
        let _ = fs::remove_dir_all(d);
    }
}

/// A file replaced under its old inode with the same length (ext4 hands inodes back) is copied
/// again: its tail no longer matches (SPEC #200).
#[test]
fn a_file_changed_under_the_same_inode_and_length_is_copied_again() {
    let (root, snap) = (scratch("same-ino"), scratch("same-ino-target"));
    let s = Store::create(&root, &Manifest::new("t", 4, new_id(), 0)).unwrap();
    s.write_many(&(0..20).map(|i| mem(format!("memory {i}"), i)).collect::<Vec<_>>()).unwrap();
    s.close().unwrap();
    let s = Store::open(&root).unwrap();
    s.snapshot(&snap).unwrap();
    let clock = root.join("clock.vv");
    let ino = std::os::unix::fs::MetadataExt::ino(&fs::metadata(&clock).unwrap());
    let mut b = fs::read(&clock).unwrap();
    b[44] ^= 1; // other bytes, same length, written in place: the same inode
    fs::write(&clock, &b).unwrap();
    assert_eq!(std::os::unix::fs::MetadataExt::ino(&fs::metadata(&clock).unwrap()), ino);
    s.snapshot(&snap).unwrap();
    assert_eq!(fs::read(snap.join("clock.vv")).unwrap(), b, "the stale copy was kept");
    drop(s);
    let _ = (fs::remove_dir_all(&root), fs::remove_dir_all(&snap));
}
