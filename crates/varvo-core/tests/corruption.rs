//! Random damage never panics: every decoder returns an error or a value on corrupted, truncated
//! or extended bytes, and a store whose cache files are damaged opens and recalls exactly as an
//! undamaged copy does (caches are rebuilt from the segments).

use varvo_core::format::*;
use varvo_core::{Manifest, NewMemory, RecallOpts, Store, Truncate};
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};

const D: usize = 16;

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-corrupt-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

/// xorshift64: deterministic, so a failure names a reproducible case.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

fn v(i: usize) -> Vec<f32> {
    (0..D).map(|j| ((i * 37 + j * 11) as f32 * 0.013).sin()).collect()
}

/// A store with every kind of file: versions, fades, merges, deletes, pointers, the archive.
fn build(root: &Path) -> Id {
    build_bits(root, 8)
}

fn build_bits(root: &Path, bits: u8) -> Id {
    let mut m = Manifest::new("test-embed", D as u16, new_id(), 0);
    (m.clusters.target_records, m.recall.strength_weight, m.sleep.fade_batch) = (64, 0.0, 1);
    m.recall.vector_bits = bits; // at 8 bits a damaged cache changes no result (SPEC "Vectors")
    let s = Store::create(root, &m).unwrap();
    let store_id = s.manifest().store_id();
    let mems: Vec<NewMemory> = (0..400)
        .map(|i| NewMemory { text: format!("note {i} about topic{} and code{} with some longer words to fade", i % 13, i % 101), embedding: v(i), trust: 3, provenance: r#"{"o":1}"#.into(), ..Default::default() })
        .collect();
    let ids = s.write_many(&mems).unwrap();
    for &id in &ids[..20] {
        s.delete(id).unwrap();
    }
    s.advance_agent_clock(60 * 3_600_000_000);
    s.sleep(&Truncate).unwrap();
    s.close().unwrap();
    store_id
}

fn files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in fs::read_dir(d).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// One random corruption: overwrite a run of bytes, truncate, or append junk.
fn damage(b: &[u8], r: &mut Rng) -> Vec<u8> {
    let mut d = b.to_vec();
    match r.below(3) {
        0 if !d.is_empty() => {
            let at = r.below(d.len());
            for x in d.iter_mut().skip(at).take(1 + r.below(16)) {
                *x = r.next() as u8;
            }
        }
        1 => d.truncate(r.below(d.len())),
        _ => d.extend((0..1 + r.below(64)).map(|_| r.next() as u8)),
    }
    d
}

/// Runs the decoder that reads this kind of file.
fn decode(name: &str, b: &[u8], store_id: Id) {
    let spec = EmbedSpec { dims: D as u16, encoding: ENC_I8 };
    match name {
        n if n.starts_with('s') && n.ends_with(".vv") && n.len() == 14 => drop(scan_segment(b, spec, 1 << 20)),
        "cache.vv" => {
            // the header, then each section it points at, whatever the lengths claim
            let Ok(h) = CacheHeader::decode(b, store_id) else { return };
            let part = |(at, len): (u64, u64)| b.get(at as usize..(at as usize).saturating_add(len as usize)).unwrap_or(&[]);
            drop(IndexFile::decode(part(h.index), store_id));
            drop(TermsFile::decode(part(h.terms), store_id));
            drop(VectorsFile::decode(part(h.vectors), store_id));
            drop(VectorsView::new(part(h.vectors), store_id));
        }
        "centroids.vv" => drop(CentroidsFile::decode(b, store_id)),
        "locator.vv" => drop(LocatorFile::decode(b, store_id)),
        "words.vv" => drop(WordsFile::decode(b, store_id)),
        "places.vv" => drop(PlacesFile::decode(b, store_id)),
        "focus.vv" => drop(decode_focus(b, store_id)),
        "clock.vv" => drop(ClockFile::decode(b, store_id)),
        n if n.ends_with(".vv") => {
            drop(read_entries(b));
            drop(CommonHeader::decode(b));
        }
        _ => {}
    }
}

#[test]
fn no_decoder_panics_on_random_damage() {
    let root = scratch("decoders");
    let store_id = build(&root);
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    let mut tried = 0;
    for p in files(&root) {
        let name = p.file_name().unwrap().to_str().unwrap().to_owned();
        let b = fs::read(&p).unwrap();
        for _ in 0..400 {
            let d = damage(&b, &mut r);
            let ok = catch_unwind(AssertUnwindSafe(|| decode(&name, &d, store_id)));
            assert!(ok.is_ok(), "{} panicked on a damaged copy ({} bytes)", p.display(), d.len());
            tried += 1;
        }
    }
    assert!(tried > 4000, "covered {tried} damaged files");
    fs::remove_dir_all(&root).unwrap();
}

fn recall_all(s: &Store) -> Vec<Vec<(String, u64)>> {
    (0..30)
        .map(|i| {
            let cue = format!("topic{} code{}", i % 13, i % 101);
            s.recall(&cue, &v(i * 7 + 3), RecallOpts { k: 10, probe: Some(4), meaning_weight: None }).unwrap().into_iter().map(|h| (h.text, h.score.to_bits())).collect()
        })
        .collect()
}

/// Copies the files only, dropping empty folders as some copy tools do: the store must still open.
fn copy(from: &Path, to: &Path) {
    let _ = fs::remove_dir_all(to);
    for p in files(from) {
        let q = to.join(p.strip_prefix(from).unwrap());
        fs::create_dir_all(q.parent().unwrap()).unwrap();
        fs::copy(&p, q).unwrap();
    }
}

/// At 4 bits (SPEC "Vectors"), a damaged cache file still never panics, and recall stays close to
/// what the undamaged store returns.
#[test]
fn damaged_4_bit_cache_files_never_panic_and_change_little() {
    let root = scratch("caches4");
    build_bits(&root, 4);
    let reference = scratch("caches4-ref");
    copy(&root, &reference);
    let want = recall_all(&Store::open(&reference).unwrap());
    let caches: Vec<PathBuf> = files(&root).into_iter().filter(|p| p.ends_with("cache.vv")).collect();
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    let work = scratch("caches4-work");
    for round in 0..20 {
        copy(&root, &work);
        let victim = &caches[r.below(caches.len())];
        let at = work.join(victim.strip_prefix(&root).unwrap());
        let d = damage(&fs::read(&at).unwrap(), &mut r);
        fs::write(&at, d).unwrap();
        let got = catch_unwind(AssertUnwindSafe(|| recall_all(&Store::open(&work).unwrap())));
        let got = got.unwrap_or_else(|_| panic!("round {round}: a damaged {} panicked", victim.display()));
        let same = |a: &Vec<(String, u64)>, b: &Vec<(String, u64)>| b.iter().filter(|x| a.iter().any(|y| y.0 == x.0)).count();
        let (kept, all) = want.iter().zip(&got).fold((0, 0), |(k, n), (a, b)| (k + same(a, b), n + a.len()));
        // fusion weighs the approximate meaning ranks past the rescore, so a few hits may change; at
        // 16 dims, coarse for 4 bits, about 1 in 10 (on a real 384-dim store, 1 in 25)
        assert!(kept * 100 >= all * 80, "round {round}: a damaged {} changed {} of {all} hits", victim.display(), all - kept);
    }
    for d in [&root, &reference, &work] {
        fs::remove_dir_all(d).unwrap();
    }
}

#[test]
fn damaged_cache_files_change_no_result() {
    let root = scratch("caches");
    build(&root);
    let reference = scratch("caches-ref");
    copy(&root, &reference);
    let want = recall_all(&Store::open(&reference).unwrap());
    let caches: Vec<PathBuf> = files(&root)
        .into_iter()
        .filter(|p| ["cache.vv", "centroids.vv", "locator.vv", "words.vv", "places.vv", "focus.vv", "clock.vv"].contains(&p.file_name().unwrap().to_str().unwrap()))
        .collect();
    assert!(caches.iter().filter(|p| p.ends_with("cache.vv")).count() >= 3);
    let mut r = Rng(0x2545_F491_4F6C_DD1D);
    let work = scratch("caches-work");
    for round in 0..40 {
        copy(&root, &work);
        let victim = &caches[r.below(caches.len())];
        let at = work.join(victim.strip_prefix(&root).unwrap());
        let d = damage(&fs::read(&at).unwrap(), &mut r);
        fs::write(&at, d).unwrap();
        let got = catch_unwind(AssertUnwindSafe(|| recall_all(&Store::open(&work).unwrap())));
        let got = got.unwrap_or_else(|_| panic!("round {round}: a damaged {} panicked", victim.display()));
        // the clock only moves strength, which these recalls don't weigh
        assert_eq!(got, want, "round {round}: a damaged {} changed recall", victim.display());
    }
    for d in [&root, &reference, &work] {
        fs::remove_dir_all(d).unwrap();
    }
}

#[test]
fn damaged_data_files_never_panic() {
    let root = scratch("data");
    build(&root);
    let data: Vec<PathBuf> = files(&root).into_iter().filter(|p| p.components().any(|c| ["journal", "archive"].contains(&c.as_os_str().to_str().unwrap())) || p.file_name().unwrap().to_str().unwrap().starts_with('s')).collect();
    assert!(!data.is_empty());
    let mut r = Rng(0x1234_5678_9ABC_DEF1);
    let work = scratch("data-work");
    for round in 0..40 {
        copy(&root, &work);
        let victim = &data[r.below(data.len())];
        let at = work.join(victim.strip_prefix(&root).unwrap());
        let d = damage(&fs::read(&at).unwrap(), &mut r);
        fs::write(&at, d).unwrap();
        // losing data is allowed here (it was damaged); panicking is not
        let ok = catch_unwind(AssertUnwindSafe(|| {
            if let Ok(s) = Store::open(&work) {
                for i in 0..30 {
                    let _ = s.recall(&format!("topic{} code{}", i % 13, i % 101), &v(i * 7 + 3), RecallOpts { k: 10, probe: Some(4), meaning_weight: None });
                }
            }
        }));
        assert!(ok.is_ok(), "round {round}: a damaged {} panicked", victim.display());
    }
    for d in [&root, &work] {
        fs::remove_dir_all(d).unwrap();
    }
}

/// One cluster's memories, with a byte flipped inside the record at index `victim`: (store, ids, the
/// damaged segment's path, its length before).
fn damaged_store(name: &str, seal_bytes: u64, victim: usize) -> (PathBuf, Vec<Id>, PathBuf, u64) {
    let out = damaged_store_indexed(name, seal_bytes, victim);
    fs::remove_file(out.0.join("clusters/c00000001/cache.vv")).unwrap(); // so open reads the segment
    out
}

/// `damaged_store` with the cluster's index kept: it covers the damaged record.
fn damaged_store_indexed(name: &str, seal_bytes: u64, victim: usize) -> (PathBuf, Vec<Id>, PathBuf, u64) {
    let root = scratch(name);
    let mut m = Manifest::new("test-embed", D as u16, new_id(), 0);
    (m.segments.seal_bytes, m.clusters.split_at) = (seal_bytes, 10_000); // one cluster
    let s = Store::create(&root, &m).unwrap();
    let mem = |i: usize| NewMemory { text: format!("memory number {i} about topic{}", i % 7), embedding: v(i % 3), trust: 3, provenance: r#"{"origin":"test"}"#.into(), ..Default::default() };
    let mut ids = Vec::new();
    for i in 0..60 {
        ids.push(s.write(&mem(i)).unwrap().0);
    }
    s.flush().unwrap();
    s.close().unwrap();
    let seg = fs::read_dir(root.join("clusters/c00000001")).unwrap().map(|e| e.unwrap().path()).filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with('s')).min().unwrap();
    let mut b = fs::read(&seg).unwrap();
    let at = scan_segment_with(&b, EmbedSpec { dims: D as u16, encoding: ENC_I8 }, 1 << 20, varvo_core::store::test_keys(&Manifest::load(&root).unwrap()).as_deref()).unwrap().records[victim].0 as usize;
    b[at + 20] ^= 0xff; // inside the record's header
    let len = b.len() as u64;
    fs::write(&seg, b).unwrap();
    (root, ids, seg, len)
}

/// An open reads a segment only past what its index covers (SPEC #202): damage that appeared later
/// in covered bytes neither stops the open nor costs any other memory; a whole read finds it.
#[test]
fn damage_in_indexed_bytes_is_not_read_at_open() {
    let (root, ids, _, _) = damaged_store_indexed("damage-indexed", 8 << 20, 10);
    let s = Store::open(&root).unwrap();
    assert!(s.damaged().is_empty(), "the open read bytes its index covers");
    for (i, id) in ids.iter().enumerate().filter(|(i, _)| *i != 10) {
        assert!(s.current(*id).unwrap().is_some(), "memory {i} lost");
    }
    s.close().unwrap();
    fs::remove_file(root.join("clusters/c00000001/cache.vv")).unwrap();
    let s = Store::open(&root).unwrap();
    assert_eq!(s.damaged().len(), 1, "a whole read reports it");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_damaged_record_loses_only_itself_and_is_kept_and_reported() {
    let (root, ids, seg, len) = damaged_store("damage-open", 8 << 20, 10);
    let s = Store::open(&root).unwrap();
    let live: Vec<bool> = ids.iter().map(|id| s.current(*id).unwrap().is_some()).collect();
    assert_eq!(live.iter().filter(|l| !**l).count(), 1, "only the damaged one is unreadable: {live:?}");
    assert!(live[11..].iter().all(|l| *l), "every record after the damage is still read");
    assert_eq!(fs::metadata(&seg).unwrap().len(), len, "nothing was truncated");
    let d = s.damaged();
    assert_eq!(d.len(), 1, "{d:?}");
    assert_eq!(fs::read_dir(root.join("damaged")).unwrap().count(), 1, "its bytes kept aside");
    // more writes after it, then a reopen: all still there
    let (later, p) = s.write(&NewMemory { text: "written after the damage".into(), embedding: v(1), trust: 3, provenance: r#"{"origin":"test"}"#.into(), ..Default::default() }).unwrap();
    p.wait().unwrap();
    s.close().unwrap();
    let s = Store::open(&root).unwrap();
    assert!(s.current(later).unwrap().is_some() && ids[11..].iter().all(|id| s.current(*id).unwrap().is_some()));
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_sealed_segment_with_a_damaged_record_still_opens() {
    let (root, ids, _, _) = damaged_store("damage-sealed", 4096, 2); // small segments: the first is sealed
    let s = Store::open(&root).expect("opens instead of refusing the whole store");
    assert_eq!(ids.iter().filter(|id| s.current(**id).unwrap().is_none()).count(), 1, "only the damaged one is lost");
    assert_eq!(s.damaged().len(), 1);
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}
