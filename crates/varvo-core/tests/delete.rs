//! Delete: hidden at once, and after the next sleep the deleted text is in no file of the store,
//! raw or inside a compressed archive block; what was made from it goes too; the rest survives.

use varvo_core::format::*;
use varvo_core::{Judge, Manifest, NewMemory, Outcome, RecallOpts, Store, Truncate};
use std::fs;
use std::path::{Path, PathBuf};

const D: u16 = 4;
const SECRET: &str = "zx4471q";

struct Says(Outcome);
impl Judge for Says {
    fn judge(&self, _: &str, _: &str) -> Outcome {
        self.0
    }
}

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-delete-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn dir(i: usize) -> Vec<f32> {
    let a = i as f32 * 0.37;
    vec![a.cos(), a.sin(), (i % 5) as f32 * 0.3, 0.2]
}

fn mem(text: &str, e: Vec<f32>) -> NewMemory {
    NewMemory { text: text.into(), embedding: e, trust: 3, provenance: r#"{"origin":"test"}"#.into(), ..Default::default() }
}

fn files_holding(root: &Path, needle: &[u8]) -> Vec<PathBuf> {
    varvo_core::files_holding(root, needle).unwrap()
}

#[test]
fn after_delete_and_sleep_the_text_is_in_no_file() {
    let root = scratch("purge");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    (m.segments.seal_bytes, m.segments.compact_open_bytes) = (4096, u64::MAX);
    let s = Store::create(&root, &m).unwrap();
    let others = s.write_many(&(0..60).map(|i| mem(&format!("ordinary note number {i}"), dir(i))).collect::<Vec<_>>()).unwrap();
    let (secret, p) = s.write(&mem(&format!("the vault code is {SECRET}, keep it safe"), dir(3))).unwrap();
    p.wait().unwrap();
    // an older version in the archive, a note, and a memory made from it
    s.rewrite_on_surprise(secret, &mem(&format!("the vault code {SECRET} changed hands"), dir(3)), &Says(Outcome::Contradicts)).unwrap();
    s.rewrite_on_surprise(secret, &mem(&format!("someone mentioned {SECRET} again"), dir(3)), &Says(Outcome::Adds)).unwrap();
    let (home, _, v) = s.current(secret).unwrap().unwrap();
    let derived = new_id();
    let summary = VersionRecord {
        source_kind: 4,
        memory_id: derived,
        version_id: new_id(),
        model_hash: s.manifest().model_hash(),
        cluster_no: home,
        trust: 3,
        embedding: Embedding::from_f32_f16(&dir(4)),
        body: Body { text: Some(format!("summary: code {SECRET}")), sources: Some(vec![(secret, v.version_id)]), ..Body::default() },
        ..v.clone()
    };
    s.append_unchecked(home, Record::Version(summary)).wait().unwrap();
    // a pointer in another cluster carries its embedding
    let other = s.create_cluster().unwrap();
    let ptr = SmallRecord { source_kind: 0, trust: 3, memory_id: secret, time: 0, body: SmallBody::Pointer { home_cluster: home, embedding: Some(v.embedding.clone()) } };
    s.append_unchecked(other, Record::Small(ptr)).wait().unwrap();
    s.sleep(&Truncate).unwrap(); // a sleep with the memory still there: caches, archive, journal
    s.flush().unwrap();
    // an encrypted store holds no plain text anywhere (the test-encrypt feature)
    assert!(cfg!(feature = "test-encrypt") || !files_holding(&root, SECRET.as_bytes()).is_empty(), "the test must start with the text on disk");

    s.delete(secret).unwrap();
    let opts = RecallOpts { k: 5, probe: None, meaning_weight: Some(0.5) };
    assert!(s.current(secret).unwrap().is_none(), "hidden at once");
    assert!(s.recall(SECRET, &dir(3), opts).unwrap().iter().all(|h| h.memory_id != secret));
    assert!(s.recall_detail(secret, None).unwrap().is_none());

    let r = s.sleep(&Truncate).unwrap();
    assert_eq!(r.purged, 2, "the memory and the one made from it");
    s.close().unwrap();
    assert_eq!(files_holding(&root, SECRET.as_bytes()), Vec::<PathBuf>::new());
    // nothing of it is left in any segment but its tombstones
    let spec = Manifest::load(&root).unwrap().embed_spec();
    for c in fs::read_dir(root.join("clusters")).unwrap() {
        for f in fs::read_dir(c.unwrap().path()).unwrap().map(|e| e.unwrap().path()).filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with('s')) {
            for (_, r) in scan_segment_with(&fs::read(&f).unwrap(), spec, 1 << 20, varvo_core::store::test_keys(&Manifest::load(&root).unwrap()).as_deref()).unwrap().records {
                let tomb = matches!(r, Record::Small(SmallRecord { body: SmallBody::Tombstone { .. }, .. }));
                assert!(tomb || ![secret, derived].contains(&r.memory_id()), "{r:?} left in {f:?}");
            }
        }
    }

    let s = Store::open(&root).unwrap();
    assert!(s.current(derived).unwrap().is_none());
    assert!(s.recall(SECRET, &dir(3), opts).unwrap().iter().all(|h| ![secret, derived].contains(&h.memory_id)));
    for id in &others {
        assert!(s.current(*id).unwrap().is_some(), "the rest survives");
    }
    assert!(matches!(s.delete(secret), Err(varvo_core::Error::NotFound)));
    s.close().unwrap();
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_guest_can_delete_and_the_owner_purges() {
    let root = scratch("guest");
    let s = Store::create(&root, &Manifest::new("test-embed", D, new_id(), 0)).unwrap();
    let (id, p) = s.write(&mem(&format!("guest will delete {SECRET}"), dir(1))).unwrap();
    p.wait().unwrap();
    s.sleep(&Truncate).unwrap();
    let g = Store::join(&root).unwrap();
    g.delete(id).unwrap();
    let t = std::time::Instant::now();
    while s.current(id).unwrap().is_some() {
        assert!(t.elapsed().as_secs() < 10, "the owner never applied the queued delete");
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    drop(g);
    std::thread::sleep(std::time::Duration::from_millis(300)); // the drained inbox is deleted
    assert_eq!(s.sleep(&Truncate).unwrap().purged, 1);
    s.close().unwrap();
    assert_eq!(files_holding(&root, SECRET.as_bytes()), Vec::<PathBuf>::new());
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn expired_cache_results_cost_no_purge_but_a_deleted_one_is_purged() {
    let root = scratch("cache");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    m.cache.default_ttl_seconds = 1;
    let s = Store::create(&root, &m).unwrap();
    let cached = |text: &str| {
        let (id, p) = s.write(&NewMemory { class: CLASS_CACHE, trust: 1, source_kind: 2, ..mem(text, dir(2)) }).unwrap();
        p.wait().unwrap();
        id
    };
    cached("tool said 1");
    std::thread::sleep(std::time::Duration::from_millis(1100));
    let r = s.sleep(&Truncate).unwrap();
    assert_eq!((r.expired, r.purged), (1, 0), "expiry is not a delete");
    let id = cached(&format!("tool said {SECRET}"));
    s.delete(id).unwrap();
    assert_eq!(s.sleep(&Truncate).unwrap().purged, 1);
    s.close().unwrap();
    assert_eq!(files_holding(&root, SECRET.as_bytes()), Vec::<PathBuf>::new());
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn files_holding_finds_text_in_compressed_archive_blocks_and_stays_fast() {
    let root = scratch("holding");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    m.sleep.fade_batch = 1;
    let s = Store::create(&root, &m).unwrap();
    let long = format!("the verbatim words of a long memory with the marker {SECRET} near its end, kept for a while");
    let (_, p) = s.write(&mem(&long, dir(1))).unwrap();
    p.wait().unwrap();
    s.advance_agent_clock(60 * 3_600_000_000); // it fades: the verbatim version moves to the archive
    s.sleep(&Truncate).unwrap();
    s.close().unwrap();
    let found = files_holding(&root, long.as_bytes());
    // an encrypted store's archive holds no plain text (the test-encrypt feature): nothing to find
    assert!(cfg!(feature = "test-encrypt") || found.iter().any(|p| p.starts_with(root.join("archive"))), "found only inside a compressed block: {found:?}");
    // a large file of junk: the walk follows layouts, so this takes milliseconds, not hours
    fs::write(root.join("tmp/junk.bin"), (0..16u32 << 20).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect::<Vec<u8>>()).unwrap();
    let t = std::time::Instant::now();
    files_holding(&root, b"nothing like this");
    assert!(t.elapsed().as_secs_f64() < 5.0, "{:?}", t.elapsed());
    fs::remove_dir_all(&root).unwrap();
}

/// A damaged stretch copied to `damaged/` that holds a deleted memory's old version goes with the
/// purge, so its text is in no file.
#[test]
fn the_purge_removes_a_damaged_copy_of_a_deleted_memory() {
    if cfg!(feature = "test-encrypt") {
        return; // damage is found by flipping a plain byte
    }
    let root = scratch("damaged");
    let s = Store::create(&root, &Manifest::new("test-embed", D, new_id(), 0)).unwrap();
    let (id, _) = s.write_keyed("vault | code", &mem(&format!("the vault code is {SECRET}"), dir(1))).unwrap();
    s.flush().unwrap();
    s.write_keyed("vault | code", &mem("the vault code was changed", dir(1))).unwrap();
    s.write(&mem("an ordinary note after it", dir(2))).unwrap().1.wait().unwrap();
    s.close().unwrap();
    let seg = root.join("clusters/c00000001/s00000001.vv");
    let mut b = fs::read(&seg).unwrap();
    b[64 + 60] ^= 0xff; // inside the first version's record
    fs::write(&seg, b).unwrap();
    // an open reads only past what the index covers: without it, the segment is read whole
    fs::remove_file(root.join("clusters/c00000001/cache.vv")).unwrap();
    let s = Store::open(&root).unwrap();
    assert!(!s.damaged().is_empty() && !files_holding(&root, SECRET.as_bytes()).is_empty(), "the old version sits in damaged/");
    s.delete(id).unwrap();
    s.sleep(&Truncate).unwrap();
    s.close().unwrap();
    assert!(files_holding(&root, SECRET.as_bytes()).is_empty(), "{:?}", files_holding(&root, SECRET.as_bytes()));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_long_text_stored_compressed_is_found_before_the_purge_and_gone_after() {
    let root = scratch("packed");
    let s = Store::create(&root, &Manifest::new("test-embed", D, new_id(), 0)).unwrap();
    let long = format!("The user's {SECRET} locker code opens the north door of building C on weekdays. ").repeat(5);
    let id = s.write_many(&[mem(&long, dir(1)), mem("The office is on floor 3", dir(2))]).unwrap()[0];
    s.flush().unwrap();
    // an encrypted store holds no text anywhere, compressed or not (the test-encrypt feature)
    assert!(cfg!(feature = "test-encrypt") || !files_holding(&root, long.as_bytes()).is_empty(), "found while it is there, stored compressed");
    assert!(files_holding(&root, SECRET.as_bytes()).is_empty(), "and not as plain bytes");
    s.delete(id).unwrap();
    s.sleep(&Truncate).unwrap();
    s.close().unwrap();
    assert!(files_holding(&root, long.as_bytes()).is_empty());
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn an_open_moves_the_store_to_minor_3_and_a_guest_refuses_an_older_owner() {
    let root = scratch("minor");
    Store::create(&root, &Manifest::new("test-embed", D, new_id(), 0)).unwrap().close().unwrap();
    let mut m = Manifest::load(&root).unwrap();
    m.format_minor = 1; // as 0.1.0 left it
    m.save(&root).unwrap();
    let owner = Store::open(&root).unwrap();
    assert_eq!(Manifest::load(&root).unwrap().format_minor, 3);
    // an older owner leaves it below 3: a guest of this version must not join
    let mut old = Manifest::load(&root).unwrap();
    old.format_minor = 1;
    old.save(&root).unwrap();
    assert!(Store::join(&root).is_err());
    owner.close().unwrap();
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn current_all_matches_current_for_each_memory() {
    let root = scratch("current-all");
    let s = Store::create(&root, &Manifest::new("test-embed", D, new_id(), 0)).unwrap();
    let ids: Vec<Id> = (0..40).map(|i| s.write(&mem(&format!("memory {i}"), dir(i))).unwrap().0).collect();
    s.flush().unwrap();
    s.rewrite_on_surprise(ids[3], &mem("memory 3, corrected", dir(3)), &Says(Outcome::Contradicts)).unwrap(); // a second record for it
    s.delete(ids[5]).unwrap();
    s.sleep(&Truncate).unwrap(); // caches written, so entries come from the files
    s.write(&mem("written after the sleep", dir(41))).unwrap().1.wait().unwrap();
    s.delete(ids[7]).unwrap();
    let mut one_by_one = Vec::new();
    for (id, ..) in s.memories().unwrap() {
        if let Some((no, e, v)) = s.current(id).unwrap() {
            one_by_one.push((id, no, e, v));
        }
    }
    let all = s.current_all().unwrap();
    assert_eq!(all.len(), 39, "40 written, one more, two deleted");
    assert_eq!(all, one_by_one);
    fs::remove_dir_all(&root).unwrap();
}
