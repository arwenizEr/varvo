//! Store tests: MANIFEST, segments and sealing, recovery, and the rebuild test:
//! delete every index and centroid file, reopen, and get the same store.

use varvo_core::format::*;
use varvo_core::{Error, Manifest, Store};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

const DIMS: u16 = 8;

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-test-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn manifest(seal_bytes: u64) -> Manifest {
    let mut m = Manifest::new("test-embed", DIMS, new_id(), 1);
    m.segments.seal_bytes = seal_bytes;
    m.embedding.encoding = "float16".into(); // these tests write float16 records by hand
    m
}

fn emb(seed: u32) -> Embedding {
    Embedding::from_f32_f16(&(0..DIMS).map(|i| ((seed * 31 + i as u32) as f32).sin()).collect::<Vec<_>>())
}

fn version(id: Id, seed: u32, text: &str) -> Record {
    Record::Version(VersionRecord {
        class: 0,
        level: 0,
        source_kind: 0,
        trust: 3,
        older_in_archive: false,
        memory_id: id,
        version_id: new_id(),
        prev_version_id: [0; 16],
        created_at: seed as i64,
        first_seen: 1,
        last_access: [0; 3],
        access_count: 0,
        strength: 0.0,
        expires_at: 0,
        model_hash: [0; 8],
        cluster_no: 0,
        importance: 0,
        session_no: 0,
        embedding: emb(seed),
        body: Body::text(text),
    })
}

fn small(id: Id, time: i64, body: SmallBody) -> Record {
    Record::Small(SmallRecord { source_kind: 0, trust: 3, memory_id: id, time, body })
}

/// Every kind of change: new memories, rewrites, accesses, notes, tombstones, pointers.
fn fill(s: &Store) -> Vec<u32> {
    let cs: Vec<u32> = (0..3).map(|_| s.create_cluster().unwrap()).collect();
    let (mut ids, mut pend) = (Vec::new(), Vec::new());
    for i in 0..240u32 {
        let c = cs[i as usize % 3];
        let id = new_id();
        pend.push(s.append_unchecked(c, version(id, i, &format!("memory {i} about topic{} and tea", i % 7))));
        ids.push((c, id));
        let (pc, pid) = ids[i as usize / 2];
        match i % 6 {
            0 => pend.push(s.append_unchecked(pc, small(pid, i as i64 * 1000, SmallBody::Access))),
            1 => pend.push(s.append_unchecked(pc, version(pid, 1000 + i, &format!("rewritten {i} coffee")))),
            2 => pend.push(s.append_unchecked(pc, small(pid, 5, SmallBody::Note { text: "adds context".into(), conflict: false }))),
            3 if i % 4 == 3 => pend.push(s.append_unchecked(pc, small(pid, 9, SmallBody::Tombstone { pointer_only: false }))),
            4 => pend.push(s.append_unchecked(cs[(i as usize / 2 + 1) % 3], small(pid, 0, SmallBody::Pointer { home_cluster: pc, embedding: Some(emb(i)) }))),
            _ => {}
        }
    }
    for p in pend {
        p.wait().unwrap();
    }
    cs
}

type Snapshot = BTreeMap<u32, (IndexFile, u32, Vec<f32>, Vec<u32>)>;

fn snapshot(s: &Store) -> Snapshot {
    s.clusters().into_iter().map(|c| (c.no, (c.index, c.live, c.centroid, c.segments))).collect()
}

/// Indexes must match exactly; centroids within float16 rounding.
fn assert_same(a: &Snapshot, b: &Snapshot) {
    assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>());
    for (no, (ia, la, ca, sa)) in a {
        let (ib, lb, cb, sb) = &b[no];
        assert_eq!(ia, ib, "index of cluster {no}");
        assert_eq!((la, sa), (lb, sb), "live count / segments of cluster {no}");
        for (x, y) in ca.iter().zip(cb) {
            assert!((x - y).abs() < 2e-3, "centroid of cluster {no}: {x} vs {y}");
        }
    }
}

fn remove_caches(root: &Path) {
    fs::remove_file(root.join("centroids.vv")).unwrap();
    for c in fs::read_dir(root.join("clusters")).unwrap() {
        fs::remove_file(c.unwrap().path().join("cache.vv")).unwrap();
    }
}

#[test]
fn rebuild_from_segments_gives_the_same_store() {
    let root = scratch("rebuild");
    let s = Store::create(&root, &manifest(4096)).unwrap();
    fill(&s);
    let live = snapshot(&s);
    assert!(live.values().all(|(_, _, _, segs)| segs.len() > 2), "test must cross seal_bytes");
    assert!(live.values().any(|(i, ..)| i.entries.values().any(|e| e.deleted)));
    assert!(live.values().any(|(i, ..)| i.entries.values().any(|e| e.pointer)));
    s.close().unwrap();

    let reopened = snapshot(&Store::open(&root).unwrap());
    assert_same(&live, &reopened);

    remove_caches(&root);
    let rebuilt = snapshot(&Store::open(&root).unwrap());
    assert_same(&live, &rebuilt);
    assert!(root.join("centroids.vv").exists(), "rebuilt caches are written back");
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn an_open_and_close_with_nothing_new_rewrites_no_unchanged_cache() {
    use std::os::unix::fs::MetadataExt;
    let root = scratch("unchanged");
    let s = Store::create(&root, &manifest(4096)).unwrap();
    fill(&s);
    s.close().unwrap();
    let inodes = || ["centroids.vv", "focus.vv"].map(|f| fs::metadata(root.join(f)).unwrap().ino());
    let before = inodes();
    Store::open(&root).unwrap().close().unwrap();
    assert_eq!(inodes(), before, "a replace would give each a new inode");
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn crash_without_close_keeps_flushed_records_and_drops_torn_tail() {
    let root = scratch("crash");
    let s = Store::create(&root, &manifest(1 << 20)).unwrap();
    let c = s.create_cluster().unwrap();
    let ids: Vec<Id> = (0..50).map(|_| new_id()).collect();
    for (i, id) in ids.iter().enumerate() {
        let _ = s.append_unchecked(c, version(*id, i as u32, "flushed"));
    }
    s.flush().unwrap();
    let before = snapshot(&s);
    drop(s); // no close: caches never written

    let seg = root.join("clusters/c00000001/s00000001.vv");
    let good_len = fs::metadata(&seg).unwrap().len();
    let torn = &version(new_id(), 99, "torn").encode()[..100];
    fs::write(&seg, [fs::read(&seg).unwrap(), torn.to_vec()].concat()).unwrap();

    let s = Store::open(&root).unwrap();
    assert_same(&before, &snapshot(&s));
    assert_eq!(fs::metadata(&seg).unwrap().len(), good_len, "torn tail truncated");
    s.append_unchecked(c, version(new_id(), 100, "after recovery")).wait().unwrap();
    s.close().unwrap();
    assert_eq!(Store::open(&root).unwrap().cluster(c).unwrap().index.entries.len(), 51);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn stale_index_is_caught_up_from_the_segments() {
    let root = scratch("catchup");
    let s = Store::create(&root, &manifest(2048)).unwrap();
    fill(&s);
    s.close().unwrap();
    let s = Store::open(&root).unwrap();
    let c = s.clusters()[0].no;
    for i in 0..40 {
        let _ = s.append_unchecked(c, version(new_id(), 5000 + i, "late"));
    }
    s.flush().unwrap();
    let live = snapshot(&s);
    drop(s); // indexes on disk are now behind
    assert_same(&live, &snapshot(&Store::open(&root).unwrap()));
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn open_cleans_tmp_locks_and_creates_private_folder() {
    let root = scratch("open");
    let s = Store::create(&root, &manifest(1 << 20)).unwrap();
    use std::os::unix::fs::PermissionsExt;
    assert_eq!(fs::metadata(&root).unwrap().permissions().mode() & 0o777, 0o700);
    assert!(matches!(Store::open(&root), Err(Error::Locked)));
    assert!(matches!(Store::create(&root, &manifest(1)), Err(Error::Exists)));
    drop(s);
    fs::write(root.join("tmp/leftover.123"), b"x").unwrap();
    let _s = Store::open(&root).unwrap();
    assert_eq!(fs::read_dir(root.join("tmp")).unwrap().count(), 0);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_segment_sealed_after_a_reopen_counts_all_its_records() {
    // an open reads only what the index doesn't cover, so it sees just the tail of the open
    // segment; its seal must still count the records written before the reopen
    let root = scratch("seal-count");
    let s = Store::create(&root, &manifest(4 << 10)).unwrap();
    let c = s.create_cluster().unwrap();
    let mut ids = Vec::new();
    let mut write = |s: &Store, n: u32| {
        for i in 0..n {
            let id = new_id();
            s.append_unchecked(c, version(id, ids.len() as u32 + i, "a memory long enough to fill a small segment in a few dozen writes")).wait().unwrap();
            ids.push(id);
        }
    };
    write(&s, 5);
    s.close().unwrap(); // its caches now cover the open segment
    let s = Store::open(&root).unwrap();
    write(&s, 60); // past seal_bytes: the segment opened from its tail is sealed
    drop(s);
    let segments = fs::read_dir(root.join(format!("clusters/c{c:08x}"))).unwrap().filter(|e| e.as_ref().unwrap().file_name().to_string_lossy().starts_with('s')).count();
    assert!(segments > 1, "the first segment was sealed");
    fs::remove_file(root.join(format!("clusters/c{c:08x}/cache.vv"))).unwrap(); // the next open reads every segment whole
    let s = Store::open(&root).unwrap();
    assert!(s.damaged().is_empty());
    for id in &ids {
        assert!(s.current(*id).unwrap().is_some());
    }
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_copy_that_dropped_its_empty_folders_still_opens() {
    for d in ["tmp", "journal", "archive", "inbox"] {
        let root = scratch(&format!("dropped-{d}"));
        drop(Store::create(&root, &manifest(1 << 20)).unwrap());
        fs::remove_dir(root.join(d)).unwrap();
        let s = Store::open(&root).unwrap();
        fill(&s);
        drop(s);
        assert!(root.join(d).is_dir(), "{d} recreated");
        drop(Store::open(&root).unwrap());
        fs::remove_dir_all(&root).unwrap();
    }
}

#[test]
fn manifest_checksum_and_backup() {
    let root = scratch("manifest");
    let m = manifest(1 << 20);
    drop(Store::create(&root, &m).unwrap());
    let bytes = m.to_bytes();
    let text = String::from_utf8(bytes.clone()).unwrap();
    let last: Vec<&str> = text.lines().rev().take(2).collect();
    assert_eq!(last[0], "}");
    assert!(last[1].starts_with("  \"checksum\": \"crc32c:"));
    assert_eq!(Manifest::from_bytes(&bytes).unwrap(), m);

    for i in 0..bytes.len() - 1 {
        let mut d = bytes.clone();
        d[i] ^= 0x01;
        assert!(Manifest::from_bytes(&d).is_err(), "byte {i}");
    }

    // the store's own MANIFEST, as created (with its encryption, under the test-encrypt feature)
    let saved = Manifest::load(&root).unwrap();
    fs::write(root.join("MANIFEST"), b"{ broken").unwrap();
    assert_eq!(Store::open(&root).unwrap().manifest().clone(), saved, "falls back to MANIFEST.bak");
    assert_eq!(fs::read(root.join("MANIFEST")).unwrap(), saved.to_bytes(), "MANIFEST restored");
    fs::write(root.join("MANIFEST.bak"), b"stale").unwrap();
    drop(Store::open(&root).unwrap());
    assert_eq!(fs::read(root.join("MANIFEST.bak")).unwrap(), saved.to_bytes(), "MANIFEST.bak repaired");
    fs::write(root.join("MANIFEST"), b"x").unwrap();
    fs::write(root.join("MANIFEST.bak"), b"x").unwrap();
    assert!(matches!(Store::open(&root), Err(Error::Manifest(_))));
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn cache_files_detect_every_flip() {
    let root = scratch("cacheflip");
    let s = Store::create(&root, &manifest(4096)).unwrap();
    fill(&s);
    let store_id = s.manifest().store_id();
    s.close().unwrap();
    let cache = varvo_core::store::test_read_cache(&root.join("clusters/c00000001/cache.vv")).unwrap();
    let h = CacheHeader::decode(&cache, store_id).unwrap();
    let part = |(at, len): (u64, u64)| cache[at as usize..(at + len) as usize].to_vec();
    let (idx, vec, terms) = (part(h.index), part(h.vectors), part(h.terms));
    assert_eq!(CacheHeader::join(h.cluster_no, &idx, &vec, &terms, store_id), cache, "cache round trip");
    for i in 0..CACHE_HEADER_LEN {
        let mut d = cache.clone();
        d[i] ^= 0x10;
        assert!(CacheHeader::decode(&d, store_id).is_err(), "cache header byte {i}");
    }
    let cen = varvo_core::store::test_read_cache(&root.join("centroids.vv")).unwrap();
    assert!(IndexFile::decode(&idx, store_id).is_ok() && CentroidsFile::decode(&cen, store_id).is_ok());
    for i in 0..idx.len() {
        let mut d = idx.clone();
        d[i] ^= 0x10;
        assert!(IndexFile::decode(&d, store_id).is_err(), "index byte {i}");
    }
    for i in 0..cen.len() {
        let mut d = cen.clone();
        d[i] ^= 0x10;
        assert!(CentroidsFile::decode(&d, store_id).is_err(), "centroids byte {i}");
    }
    let words = varvo_core::store::test_read_cache(&root.join("words.vv")).unwrap();
    let decoded = WordsFile::decode(&words, store_id).unwrap();
    assert!(!decoded.words.is_empty());
    assert_eq!(decoded.encode(store_id), words, "round trip");
    for i in 0..words.len() {
        let mut d = words.clone();
        d[i] ^= 0x10;
        assert!(WordsFile::decode(&d, store_id).is_err(), "words byte {i}");
    }
    let decoded = TermsFile::decode(&terms, store_id).unwrap();
    assert!(!decoded.terms.is_empty());
    assert_eq!(decoded.encode(store_id), terms, "round trip");
    for i in 0..terms.len() {
        let mut d = terms.clone();
        d[i] ^= 0x10;
        assert!(TermsFile::decode(&d, store_id).is_err(), "terms byte {i}");
    }
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn platform_hints_work_on_this_os() {
    let root = scratch("hints");
    fs::create_dir_all(&root).unwrap();
    let p = root.join("f");
    fs::write(&p, vec![1u8; 8192]).unwrap();
    let f = fs::File::open(&p).unwrap();
    varvo_core::os_io::uncached(&f).unwrap();
    varvo_core::os_io::durable_sync(&fs::OpenOptions::new().write(true).open(&p).unwrap()).unwrap();
    varvo_core::os_io::sync_dir(&root).unwrap();
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn opening_narrows_a_store_folder_back_to_owner_only() {
    use std::os::unix::fs::PermissionsExt;
    let root = scratch("perms");
    Store::create(&root, &manifest(4096)).unwrap().close().unwrap();
    assert_eq!(fs::metadata(&root).unwrap().permissions().mode() & 0o777, 0o700);
    fs::set_permissions(&root, fs::Permissions::from_mode(0o755)).unwrap(); // copied or unpacked wide open
    Store::open(&root).unwrap().close().unwrap();
    assert_eq!(fs::metadata(&root).unwrap().permissions().mode() & 0o777, 0o700, "the owner narrowed it");
    fs::remove_dir_all(&root).unwrap();
}

/// Every record is `RCE1`, every append-only file says so in its
/// header, no plain text reaches a segment or the archive, and a flipped byte is caught.
#[cfg(feature = "test-encrypt")]
#[test]
fn an_encrypted_store_writes_only_sealed_records() {
    let root = scratch("sealed");
    let s = Store::create(&root, &manifest(1 << 20)).unwrap();
    let id = new_id();
    let c = s.create_cluster().unwrap();
    s.append_unchecked(c, version(id, 1, "the marker qv7713 in plain words")).wait().unwrap();
    s.flush().unwrap();
    let seg = root.join(format!("clusters/c{c:08x}/s00000001.vv"));
    let b = fs::read(&seg).unwrap();
    assert_eq!(b[13] & 0x80, 0x80, "the header says encrypted");
    assert_eq!(&b[64..68], b"RCE1", "the first record is sealed");
    assert!(varvo_core::files_holding(&root, b"qv7713").unwrap().is_empty(), "no plain text on disk");
    let keys = varvo_core::store::test_keys(s.manifest());
    let scan = scan_segment_with(&b, s.manifest().embed_spec(), 1 << 20, keys.as_deref()).unwrap();
    assert_eq!(scan.records.len(), 1);
    let plain = plain_with(&b[64..], keys.as_deref()).unwrap();
    assert_eq!(plain.len(), u32::from_le_bytes(plain[4..8].try_into().unwrap()) as usize, "the plain record is sealed unpadded");
    let mut d = b.clone();
    d[64 + 40] ^= 1; // inside the ciphertext: the tag fails, the record is not returned
    assert!(scan_segment_with(&d, s.manifest().embed_spec(), 1 << 20, keys.as_deref()).map_or(true, |x| x.records.is_empty()));
    // the caches too, once a close writes them: sealed in pages, flagged, read back plain
    s.close().unwrap();
    assert!(varvo_core::files_holding(&root, b"qv7713").unwrap().is_empty(), "no plain word in any cache");
    for f in ["words.vv", "places.vv", "locator.vv", "centroids.vv", "focus.vv", "clock.vv", &format!("clusters/c{c:08x}/cache.vv")] {
        let b = fs::read(root.join(f)).unwrap();
        assert_eq!(b[13] & 0x80, 0x80, "{f} says encrypted");
        assert!(CommonHeader::decode(&varvo_core::store::test_read_cache(&root.join(f)).unwrap()).is_ok_and(|h| h.flags == 0), "{f} opens plain");
    }
    let s = Store::open(&root).unwrap();
    assert!(s.current(id).unwrap().is_some(), "reopened from its sealed caches");
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn opening_a_folder_that_is_not_a_store_changes_nothing_in_it() {
    use std::os::unix::fs::PermissionsExt;
    let root = scratch("not-a-store");
    fs::create_dir_all(&root).unwrap();
    fs::set_permissions(&root, fs::Permissions::from_mode(0o755)).unwrap();
    assert!(matches!(Store::open(&root), Err(Error::Manifest(m)) if m.contains("not a Varvo store")));
    assert!(matches!(Store::join(&root), Err(Error::Manifest(_))));
    assert!(matches!(Store::open(&root.join("missing")), Err(Error::Manifest(_))));
    assert_eq!(fs::read_dir(&root).unwrap().count(), 0);
    assert_eq!(fs::metadata(&root).unwrap().permissions().mode() & 0o777, 0o755);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_store_opens_when_its_caches_cannot_be_written() {
    // as on a full disk: the open reads the segments, and the caches wait for a later sleep or close
    use std::os::unix::fs::PermissionsExt;
    let root = scratch("caches-unwritable");
    let s = Store::create(&root, &Manifest::new("test-embed", 8, new_id(), 0)).unwrap();
    let ids: Vec<Id> = (0..20).map(|i| s.write(&varvo_core::NewMemory { text: format!("memory {i}"), embedding: (0..8).map(|j| ((i * 8 + j) as f32).sin()).collect(), trust: 3, provenance: r#"{"origin":"test"}"#.into(), ..Default::default() }).unwrap()).map(|(id, p)| { p.wait().unwrap(); id }).collect();
    drop(s); // not closed: the next open must rebuild the caches
    let tmp = root.join("tmp");
    fs::set_permissions(&tmp, fs::Permissions::from_mode(0o500)).unwrap();
    let opened = Store::open(&root);
    fs::set_permissions(&tmp, fs::Permissions::from_mode(0o700)).unwrap();
    let s = opened.unwrap();
    assert!(ids.iter().all(|id| s.current(*id).unwrap().is_some()));
    s.close().unwrap();
    fs::remove_dir_all(&root).unwrap();
}
