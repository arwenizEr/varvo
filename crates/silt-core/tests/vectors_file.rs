//! The vectors file changes nothing but speed: recall through it returns exactly what reading the
//! segments whole returns, through writes, rewrites and deletes, and with the file stale, missing
//! or damaged.

use silt_core::format::*;
use silt_core::{Judge, Manifest, NewMemory, Outcome, RecallOpts, Store, Truncate};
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
    let p = std::env::temp_dir().join(format!("silt-vfile-{name}-{}", std::process::id()));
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
        fs::remove_file(c.unwrap().path().join("vectors.silt")).unwrap();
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
    run(&root); // leaves the store closed, with a vectors file in every cluster
    let files = || -> Vec<PathBuf> {
        fs::read_dir(root.join("clusters")).unwrap().map(|c| c.unwrap().path().join("vectors.silt")).filter(|p| p.exists()).collect()
    };
    assert!(files().len() > 8, "every cluster has its vectors file");
    let s = Store::open(&root).unwrap();
    for i in 3000..3060 {
        s.write(&mem(i)).unwrap().1.wait().unwrap(); // the files are now stale
    }
    s.flush().unwrap();
    let stale = recall_all(&s);
    let f = files();
    fs::remove_file(&f[0]).unwrap();
    let mut b = fs::read(&f[1]).unwrap();
    b[100] ^= 0xff;
    fs::write(&f[1], b).unwrap();
    assert_eq!(recall_all(&s), stale, "a missing and a damaged file change nothing");
    for p in files() {
        fs::remove_file(p).unwrap();
    }
    assert_eq!(recall_all(&s), stale, "no files at all: the segments are read");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn the_terms_file_changes_nothing_stale_missing_or_damaged() {
    let root = scratch("terms");
    run(&root); // leaves the store closed, with a terms file in every cluster
    let files = || -> Vec<PathBuf> {
        let mut f: Vec<PathBuf> = fs::read_dir(root.join("clusters")).unwrap().map(|c| c.unwrap().path().join("terms.silt")).filter(|p| p.exists()).collect();
        f.sort();
        f
    };
    assert!(files().len() > 8, "every cluster has its terms file");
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
    let f = files();
    fs::remove_file(&f[0]).unwrap();
    let mut b = fs::read(&f[1]).unwrap();
    let at = b.len() - 9;
    b[at] ^= 0xff; // inside the last term list
    fs::write(&f[1], b).unwrap();
    assert_eq!(recall_all(&s), got, "a missing and a damaged terms file change nothing");
    files().into_iter().for_each(|p| fs::remove_file(p).unwrap());
    assert_eq!(recall_all(&s), got, "no terms files: the current versions are read");
    s.close().unwrap();

    // rebuilt from the segments alone, every term in RAM: the same lists and the same recall
    for c in fs::read_dir(root.join("clusters")).unwrap() {
        for f in ["index.silt", "terms.silt"] {
            let _ = fs::remove_file(c.as_ref().unwrap().path().join(f));
        }
    }
    let s = Store::open(&root).unwrap();
    let terms = |cs: &[silt_core::ClusterInfo]| cs.iter().map(|c| (c.no, c.index.terms.clone())).collect::<Vec<_>>();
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
    let f = root.join(format!("clusters/c{home:08x}/terms.silt"));
    let mut b = fs::read(&f).unwrap();
    let at = b.len() - 9;
    b[at] ^= 0xff; // a list, past the header that open checks
    fs::write(&f, &b).unwrap();
    let got = recall_all(&s); // falls back to the current versions, and notes the file is bad
    s.close().unwrap(); // no new data: only the failure makes it rewrite
    assert!(TermsFile::decode(&fs::read(&f).unwrap(), store_id).is_ok(), "written again");
    let s = Store::open(&root).unwrap();
    assert_eq!(recall_all(&s), got);
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

/// Each cluster's (index, vectors file) bytes.
fn caches(root: &Path) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut dirs: Vec<PathBuf> = fs::read_dir(root.join("clusters")).unwrap().map(|c| c.unwrap().path()).collect();
    dirs.sort();
    dirs.iter().map(|d| (fs::read(d.join("index.silt")).unwrap(), fs::read(d.join("vectors.silt")).unwrap())).collect()
}

#[test]
fn caches_are_rewritten_only_when_the_new_data_is_worth_it() {
    let root = scratch("amortized");
    let mut m = Manifest::new("test-embed", D as u16, new_id(), 0);
    (m.clusters.target_records, m.recall.strength_weight) = (128, 0.0);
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
        let _ = fs::remove_file(d.join("index.silt"));
        let _ = fs::remove_file(d.join("vectors.silt"));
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
