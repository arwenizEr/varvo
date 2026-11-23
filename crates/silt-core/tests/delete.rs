//! Delete: hidden at once, and after the next sleep the deleted text is in no file of the store,
//! raw or inside a compressed archive block; what was made from it goes too; the rest survives.

use silt_core::format::*;
use silt_core::{Judge, Manifest, NewMemory, Outcome, RecallOpts, Store, Truncate};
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
    let p = std::env::temp_dir().join(format!("silt-delete-{name}-{}", std::process::id()));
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

/// Every file under `root` where `needle` appears, raw or in a decompressed archive block.
fn files_holding(root: &Path, needle: &[u8]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_owned()];
    while let Some(d) = stack.pop() {
        for e in fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            let b = fs::read(&p).unwrap();
            let mut found = b.windows(needle.len()).any(|w| w == needle);
            // archive blocks are compressed, and journal ARCHIVE entries carry whole blocks
            for o in 0..b.len().saturating_sub(12) {
                if let Some((_, raw)) = read_block(&b[o..]) {
                    found |= raw.windows(needle.len()).any(|w| w == needle);
                }
            }
            if found {
                out.push(p);
            }
        }
    }
    out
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
    s.append(home, Record::Version(summary)).wait().unwrap();
    // a pointer in another cluster carries its embedding
    let other = s.create_cluster().unwrap();
    let ptr = SmallRecord { source_kind: 0, trust: 3, memory_id: secret, time: 0, body: SmallBody::Pointer { home_cluster: home, embedding: v.embedding.clone() } };
    s.append(other, Record::Small(ptr)).wait().unwrap();
    s.sleep(&Truncate).unwrap(); // a sleep with the memory still there: caches, archive, journal
    s.flush().unwrap();
    assert!(!files_holding(&root, SECRET.as_bytes()).is_empty(), "the test must start with the text on disk");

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
            for (_, r) in scan_segment(&fs::read(&f).unwrap(), spec, 1 << 20).unwrap().records {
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
    assert!(matches!(s.delete(secret), Err(silt_core::Error::NotFound)));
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
