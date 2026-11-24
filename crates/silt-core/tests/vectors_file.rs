//! The vectors file changes nothing but speed: recall through it returns exactly what reading the
//! segments whole returns, through writes, rewrites and deletes, and with the file stale, missing
//! or damaged.

use silt_core::format::*;
use silt_core::{Judge, Manifest, NewMemory, Outcome, RecallOpts, Store};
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
    let no_files = !root.join("clusters").read_dir().unwrap().any(|c| c.unwrap().path().join("vectors.silt").exists());
    assert!(no_files, "this recall must go through the segments");
    let segments = recall_all(&s);
    s.close().unwrap(); // writes the vectors files

    let s = Store::open(root).unwrap();
    assert_eq!(recall_all(&s), segments, "through the vectors files: exactly what the segments give");
    drop(s);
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
