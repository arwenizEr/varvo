//! The vectors file changes nothing but speed: recall through it returns exactly what reading the
//! segments whole returns, through writes, rewrites and deletes, and with the file stale, missing
//! or damaged.

use varvo_core::format::*;
use varvo_core::{Judge, Manifest, NewMemory, Outcome, RecallOpts, Store, Truncate};
use std::fs;
use std::path::{Path, PathBuf};

const D: usize = 16;

struct Says(Outcome);
impl Judge for Says {
    fn judge(&self, _: &str, _: &str) -> Outcome {
        self.0
    }
}

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-vfile-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn v(i: usize) -> Vec<f32> {
    (0..D).map(|j| ((i * 37 + j * 11) as f32 * 0.013).sin()).collect()
}

fn mem(i: usize) -> NewMemory {
    NewMemory { text: format!("note {i} about topic{} and code{}", i % 13, i % 101), embedding: v(i), trust: 3, provenance: r#"{"origin":"test"}"#.into(), ..Default::default() }
}

/// (text, similarity bits, score bits) of every hit, for exact comparison.
type Got = Vec<Vec<(String, u32, u64)>>;

fn recall_all(s: &Store) -> Got {
    (0..40)
        .map(|i| {
            let cue = format!("topic{} code{}", i % 13, i % 101);
            s.recall(&cue, &v(i * 7 + 3), RecallOpts { k: 10, probe: Some(4), meaning_weight: None })
                .unwrap()
                .into_iter()
                .map(|h| (h.text, h.similarity.to_bits(), h.score.to_bits()))
                .collect()
        })
        .collect()
}

/// Writes a store, changes it, and checks recall through the vectors files (after a reopen) against
/// recall through the segments (before any file was written). Leaves the store closed.
fn run(root: &Path) {
    let mut m = Manifest::new("test-embed", D as u16, new_id(), 0);
    (m.clusters.target_records, m.recall.strength_weight) = (128, 0.0);
    m.recall.vector_bits = 8; // exactness through the files is the 8-bit promise (SPEC "Vectors")
    let s = Store::create(root, &m).unwrap();
    let ids = s.write_many(&(0..2000).map(mem).collect::<Vec<_>>()).unwrap();
    assert!(s.clusters().len() > 8);

    // change the store under a warm cache
    for i in 2000..2100 {
        s.write(&mem(i)).unwrap().1.wait().unwrap();
    }
    for &id in &ids[..30] {
        s.rewrite_on_surprise(id, &NewMemory { text: "replaced text topic3 code7".into(), ..mem(5) }, &Says(Outcome::Contradicts)).unwrap();
    }
    for &id in &ids[30..60] {
        s.delete(id).unwrap();
    }
    s.flush().unwrap();
    s.close().unwrap(); // writes the vectors files

    // the same store, the same centroids: through the vectors files, then through the segments
    // (a reopen loads centroids at the stored precision, so both sides must come after it)
    let s = Store::open(root).unwrap();
    let files = recall_all(&s);
    for c in fs::read_dir(root.join("clusters")).unwrap() {
        let p = c.unwrap().path().join("cache.vv");
        let r = section(&p, s.manifest().store_id(), 1);
        flip(&p, (r.start + r.end) / 2); // vectors section unreadable: recall reads the segments
    }
    assert_eq!(files, recall_all(&s), "through the vectors files: exactly what the segments give");
    s.close().unwrap(); // writes the vectors files again
}

#[test]
fn the_vectors_file_returns_exactly_what_the_segments_return() {
    let root = scratch("exact");
    run(&root);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_stale_missing_or_damaged_vectors_file_changes_nothing() {
    let root = scratch("file");
    run(&root); // leaves the store closed, with a cache file in every cluster
    let files = || -> Vec<PathBuf> {
        let mut f: Vec<PathBuf> = fs::read_dir(root.join("clusters")).unwrap().map(|c| c.unwrap().path().join("cache.vv")).filter(|p| p.exists()).collect();
        f.sort();
        f
    };
    assert!(files().len() > 8, "every cluster has its vectors file");
    let s = Store::open(&root).unwrap();
    for i in 3000..3060 {
        s.write(&mem(i)).unwrap().1.wait().unwrap(); // the files are now stale
    }
    s.flush().unwrap();
    let stale = recall_all(&s);
    let f = files();
    let id = s.manifest().store_id();
    let r = section(&f[1], id, 1);
    flip(&f[1], r.start + 100);
    flip(&f[2], 30); // the cache header: no section is read through it
    assert_eq!(recall_all(&s), stale, "a damaged section or header changes nothing");
    flip(&f[2], 30); // the header back, to find its vectors section below
    for p in files() {
        let r = section(&p, id, 1);
        flip(&p, r.start + 50);
    }
    assert_eq!(recall_all(&s), stale, "no vectors section readable: the segments are read");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn the_terms_file_changes_nothing_stale_missing_or_damaged() {
    let root = scratch("terms");
    run(&root); // leaves the store closed, with a terms file in every cluster
    let files = || -> Vec<PathBuf> {
        let mut f: Vec<PathBuf> = fs::read_dir(root.join("clusters")).unwrap().map(|c| c.unwrap().path().join("cache.vv")).filter(|p| p.exists()).collect();
        f.sort();
        f
    };
    assert!(files().len() > 8, "every cluster has its cache file");
    let s = Store::open(&root).unwrap();
    // memories the files hold, changed after they were read: their listed versions no longer count
    let held: Vec<_> = s.clusters().iter().flat_map(|c| c.index.entries.iter().filter(|(_, e)| !e.deleted && !e.pointer).map(|(id, _)| *id).take(6).collect::<Vec<_>>()).collect();
    for &id in held.iter().step_by(2) {
        s.rewrite_on_surprise(id, &NewMemory { text: "changed topic5 code9".into(), ..mem(9) }, &Says(Outcome::Contradicts)).unwrap();
    }
    for &id in held.iter().skip(1).step_by(2) {
        s.delete(id).unwrap();
    }
    for i in 3000..3060 {
        s.write(&mem(i)).unwrap().1.wait().unwrap();
    }
    s.flush().unwrap();
    let (got, info) = (recall_all(&s), s.clusters()); // through the terms files
    let (f, id) = (files(), s.manifest().store_id());
    flip(&f[0], 30); // the cache header
    flip(&f[1], section(&f[1], id, 2).end - 9); // inside the last term list
    assert_eq!(recall_all(&s), got, "a damaged header and a damaged terms section change nothing");
    for p in &f[1..] {
        let at = section(p, id, 2).start + 60;
        flip(p, at);
    }
    assert_eq!(recall_all(&s), got, "no terms section readable: the current versions are read");
    s.close().unwrap();

    // rebuilt from the segments alone, every term in RAM: the same lists and the same recall
    for c in fs::read_dir(root.join("clusters")).unwrap() {
        let _ = fs::remove_file(c.unwrap().path().join("cache.vv"));
    }
    let s = Store::open(&root).unwrap();
    let terms = |cs: &[varvo_core::ClusterInfo]| cs.iter().map(|c| (c.no, c.index.terms.clone())).collect::<Vec<_>>();
    assert_eq!(terms(&s.clusters()), terms(&info), "every cluster's term lists");
    assert_eq!(recall_all(&s), got);
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_damaged_terms_file_is_written_again_at_the_next_close() {
    let root = scratch("repair");
    run(&root);
    let s = Store::open(&root).unwrap();
    let store_id = s.manifest().store_id();
    // the home cluster of the first cue's best hit: a cluster recall surely reads
    let hit = s.recall("topic0 code0", &v(3), RecallOpts { k: 1, probe: Some(4), meaning_weight: None }).unwrap()[0].memory_id;
    let home = s.clusters().into_iter().find(|c| c.index.entries.get(&hit).is_some_and(|e| !e.pointer)).unwrap().no;
    let f = root.join(format!("clusters/c{home:08x}/cache.vv"));
    flip(&f, section(&f, store_id, 2).end - 9); // a list, past the header that open checks
    let got = recall_all(&s); // falls back to the current versions, and notes the file is bad
    s.close().unwrap(); // no new data: only the failure makes it rewrite
    let terms = section(&f, store_id, 2);
    assert!(TermsFile::decode(&varvo_core::store::test_read_cache(&f).unwrap()[terms], store_id).is_ok(), "written again");
    let s = Store::open(&root).unwrap();
    assert_eq!(recall_all(&s), got);
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

/// Each cluster's cache file bytes.
fn caches(root: &Path) -> Vec<Vec<u8>> {
    let mut dirs: Vec<PathBuf> = fs::read_dir(root.join("clusters")).unwrap().map(|c| c.unwrap().path()).collect();
    dirs.sort();
    dirs.iter().map(|d| varvo_core::store::test_read_cache(&d.join("cache.vv")).unwrap()).collect()
}

/// Section `i` (0 index, 1 vectors, 2 terms) of a cluster's `cache.vv`, as a byte range.
fn section(path: &Path, store_id: Id, i: usize) -> std::ops::Range<usize> {
    let h = CacheHeader::decode(&varvo_core::store::test_read_cache(path).unwrap(), store_id).unwrap();
    let (at, len) = [h.index, h.vectors, h.terms][i];
    at as usize..(at + len) as usize
}

fn flip(path: &Path, at: usize) {
    let mut b = varvo_core::store::test_read_cache(path).unwrap(); // plain, damaged, sealed again
    b[at] ^= 0xff;
    varvo_core::store::test_write_cache(path, b).unwrap();
}

#[test]
fn caches_are_rewritten_only_when_the_new_data_is_worth_it() {
    let root = scratch("amortized");
    let mut m = Manifest::new("test-embed", D as u16, new_id(), 0);
    (m.clusters.target_records, m.recall.strength_weight) = (128, 0.0);
    m.recall.vector_bits = 8; // exactness through the files is the 8-bit promise (SPEC "Vectors")
    let s = Store::create(&root, &m).unwrap();
    s.write_many(&(0..2000).map(mem).collect::<Vec<_>>()).unwrap();
    s.close().unwrap();
    let before = caches(&root);

    // a few writes: far below a quarter of any cluster, so no cache file changes
    let s = Store::open(&root).unwrap();
    for i in 2000..2010 {
        s.write(&mem(i)).unwrap().1.wait().unwrap();
    }
    s.sleep(&Truncate).unwrap();
    s.close().unwrap();
    assert_eq!(caches(&root), before, "a small tail rewrites nothing, at sleep or at close");

    // reopened on stale caches: the index catches up, recall reads the tail from the segments
    let s = Store::open(&root).unwrap();
    let stale = recall_all(&s);
    drop(s);
    for c in fs::read_dir(root.join("clusters")).unwrap() {
        let d = c.unwrap().path();
        let _ = fs::remove_file(d.join("cache.vv"));
    }
    let s = Store::open(&root).unwrap();
    assert_eq!(recall_all(&s), stale, "stale caches give what the segments alone give");

    // a lot of new data: the clusters it went to are rewritten
    s.write_many(&(3000..4000).map(mem).collect::<Vec<_>>()).unwrap();
    let before = caches(&root);
    s.sleep(&Truncate).unwrap();
    s.close().unwrap();
    let after = caches(&root);
    assert!(before.iter().zip(&after).any(|(b, a)| b != a), "a large tail rewrites the caches");
    fs::remove_dir_all(&root).unwrap();
}

/// SPEC #156: a small tail in every cluster, under the share rule everywhere, is written once its
/// sum passes `segments.cache_unsaved_mb`, the most-changed clusters first.
#[test]
fn a_store_wide_tail_past_the_cap_rewrites_the_most_changed_clusters() {
    let root = scratch("capped");
    let mut m = Manifest::new("test-embed", D as u16, new_id(), 0);
    (m.clusters.target_records, m.recall.strength_weight, m.segments.cache_rewrite_share) = (128, 0.0, 0.99);
    m.recall.vector_bits = 8; // "recall is the same" through rewritten caches is the 8-bit promise
    let s = Store::create(&root, &m).unwrap();
    s.write_many(&(0..2000).map(mem).collect::<Vec<_>>()).unwrap();
    s.close().unwrap();
    let before = caches(&root);
    // a tail in many clusters, each far under the share: with the default cap, nothing is written
    let s = Store::open(&root).unwrap();
    s.write_many(&(2000..2400).map(mem).collect::<Vec<_>>()).unwrap();
    s.close().unwrap();
    assert_eq!(caches(&root), before, "under the cap, the share rule alone decides");
    // the same tail with a cap of 0: every cluster holding new data is written
    Store::set_setting(&root, "segments.cache_unsaved_mb", "0").unwrap();
    let s = Store::open(&root).unwrap();
    let want = recall_all(&s);
    s.close().unwrap();
    let after = caches(&root);
    assert!(after.iter().zip(&before).filter(|(a, b)| a != b).count() > before.len() / 2, "past the cap, the changed clusters are written");
    let s = Store::open(&root).unwrap();
    assert_eq!(recall_all(&s), want, "and recall is the same");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

/// 4-bit vectors files (SPEC "Vectors", encoding 3): smaller, marked 4-bit, every reported
/// similarity exact, and with every candidate rescored the same results as 8-bit files.
#[test]
fn four_bit_vectors_files_are_smaller_and_recall_the_same() {
    let root = scratch("int4");
    run(&root); // a closed store with 8-bit vectors files
    let s = Store::open(&root).unwrap();
    let eight = recall_all(&s);
    let id = s.manifest().store_id();
    s.close().unwrap();
    let vectors_bytes = || -> usize { fs::read_dir(root.join("clusters")).unwrap().map(|c| c.unwrap().path().join("cache.vv")).filter(|p| p.exists()).map(|p| section(&p, id, 1).len()).sum::<usize>() };
    let before = vectors_bytes();
    Store::set_setting(&root, "recall.vector_bits", "4").unwrap();
    // every candidate rescored: then the 4-bit rows only choose what to read, and the results are
    // exactly the 8-bit ones (how many the default 50 keeps is measured on real embeddings, BENCHMARKS)
    Store::set_setting(&root, "recall.rescore", "100000").unwrap();
    for c in fs::read_dir(root.join("clusters")).unwrap() {
        let _ = fs::remove_file(c.unwrap().path().join("cache.vv")); // written again, 4-bit, at the next close
    }
    Store::open(&root).unwrap().close().unwrap();
    let after = vectors_bytes();
    // at 16 dims a row is 36 bytes of ids and offsets plus 20 (int8) or 12 (4-bit), padded to 8:
    // 56 against 48; at 384 dims it is 424 against 232
    assert!(after * 56 <= before * 49 && after * 56 >= before * 47, "rows of 48 bytes, not 56: {after} against {before}");
    for c in fs::read_dir(root.join("clusters")).unwrap() {
        let p = c.unwrap().path().join("cache.vv");
        let b = varvo_core::store::test_read_cache(&p).unwrap(); // plain, for an encrypted store too
        assert_eq!(b[section(&p, id, 1).start + 54], ENC_I4, "the encoding byte says 4-bit");
    }
    let s = Store::open(&root).unwrap();
    let four = recall_all(&s);
    let (mut same, mut all) = (0, 0);
    for (a, b) in eight.iter().zip(&four) {
        all += a.len();
        same += b.iter().filter(|h| a.iter().any(|x| x.0 == h.0)).count();
        // for the same cue, a memory both return has the same similarity, to the bit
        for (text, sim, _) in b {
            if let Some((_, want, _)) = a.iter().find(|x| &x.0 == text) {
                assert_eq!(sim, want, "{text}: the similarity is the exact one");
            }
        }
    }
    assert_eq!(same, all, "every candidate rescored: the same hits");
    assert_eq!(four, eight, "and in the same order, with the same scores");
    s.close().unwrap();
    // back to 8 bits: the 4-bit files are not used, and recall is what it was
    Store::set_setting(&root, "recall.vector_bits", "8").unwrap();
    let s = Store::open(&root).unwrap();
    assert_eq!(recall_all(&s), eight, "8-bit again: exactly the first results");
    s.close().unwrap();
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn caches_rebuilt_from_the_segments_recall_exactly_the_same() {
    let root = scratch("rebuild");
    run(&root);
    let s = Store::open(&root).unwrap();
    let eight = recall_all(&s);
    s.close().unwrap();
    for c in fs::read_dir(root.join("clusters")).unwrap() {
        let _ = fs::remove_file(c.unwrap().path().join("cache.vv"));
    }
    Store::open(&root).unwrap().close().unwrap();
    let s = Store::open(&root).unwrap();
    assert_eq!(recall_all(&s), eight, "rebuilt caches, still 8-bit");
    s.close().unwrap();
    fs::remove_dir_all(&root).unwrap();
}
