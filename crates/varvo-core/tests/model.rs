//! Changing the embedding model: every memory moves to the new model in one step, and a change
//! killed at any point leaves a working store on the old model or the new one. The kill test is
//! slow: `cargo test --test model -- --ignored`.

use varvo_core::format::*;
use varvo_core::{Judge, Manifest, NewMemory, Outcome, RecallOpts, Store, Truncate};
use std::collections::BTreeSet;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

const OLD: u16 = 4;
const NEW: u16 = 6;
const ENV: &str = "VARVO_MODEL_DIR";

struct Says(Outcome);
impl Judge for Says {
    fn judge(&self, _: &str, _: &str) -> Outcome {
        self.0
    }
}

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-model-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

/// A stand-in model: the same text always gives the same vector.
fn model(text: &str, dims: u16) -> Vec<f32> {
    let h = text.bytes().fold(1469598103934665603u64, |h, b| (h ^ b as u64).wrapping_mul(1099511628211));
    (0..dims as u64).map(|i| ((h >> (i * 7 % 57)) & 0xff) as f32 / 255.0 - 0.5 + i as f32 * 0.01).collect()
}

fn mem(text: &str) -> NewMemory {
    NewMemory { text: text.into(), embedding: model(text, OLD), trust: 3, provenance: r#"{"origin":"test"}"#.into(), ..Default::default() }
}

/// 400 memories in several clusters, one rewritten (an archived version), one with a note, one deleted.
fn fixture(root: &Path) -> (BTreeSet<String>, Id) {
    let mut m = Manifest::new("old-model", OLD, new_id(), 0);
    m.clusters.target_records = 64;
    let s = Store::create(root, &m).unwrap();
    let ids = s.write_many(&(0..400).map(|i| mem(&format!("memory number {i}"))).collect::<Vec<_>>()).unwrap();
    s.rewrite_on_surprise(ids[1], &mem("memory number 1, corrected"), &Says(Outcome::Contradicts)).unwrap();
    s.rewrite_on_surprise(ids[2], &mem("a detail about memory 2"), &Says(Outcome::Adds)).unwrap();
    s.delete(ids[3]).unwrap();
    s.close().unwrap();
    let texts = (0..400).filter(|i| *i != 3).map(|i| if i == 1 { "memory number 1, corrected".into() } else { format!("memory number {i}") }).collect();
    (texts, ids[1])
}

/// Every live memory's text, read through the store.
fn texts(s: &Store) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for c in s.clusters() {
        for (id, e) in c.index.entries.iter().filter(|(_, e)| !e.deleted && !e.pointer) {
            assert!(out.insert(s.current(*id).unwrap().unwrap().2.body.text.unwrap()), "a memory in two places ({:?})", e);
        }
    }
    out
}

#[test]
fn every_memory_moves_to_the_new_model() {
    let root = scratch("change");
    let (want, rewritten) = fixture(&root);
    let s = Store::open(&root).unwrap();
    let before = s.clusters().len();
    let s = s.change_model("new-model", NEW, &|t| model(t, NEW)).unwrap();
    assert_eq!((s.manifest().embedding.model_id.as_str(), s.manifest().embedding.dims), ("new-model", NEW));
    assert!(s.manifest().embedding.next.is_none());
    assert_eq!(texts(&s), want);
    assert!(s.clusters().len() > 1 && before > 1);
    let opts = RecallOpts { k: 1, probe: None, meaning_weight: Some(1.0) };
    assert_eq!(s.recall("", &model("memory number 77", NEW), opts).unwrap()[0].text, "memory number 77");
    assert!(s.recall("", &model("memory number 77", OLD), opts).is_err(), "old-model cues no longer fit");
    assert_eq!(s.recall_detail(rewritten, Some(0)).unwrap().unwrap().body.text.as_deref(), Some("memory number 1"), "the archive is still found by id");
    let (id, p) = s.write(&NewMemory { embedding: model("after the change", NEW), ..mem("after the change") }).unwrap();
    p.wait().unwrap();
    s.sleep(&Truncate).unwrap();
    assert!(s.current(id).unwrap().is_some());
    s.close().unwrap();
    assert!(!root.join("clusters.next").exists() && !root.join("clusters.old").exists());
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_change_needs_a_new_model_and_no_guests() {
    let root = scratch("refuse");
    fixture(&root);
    let s = Store::open(&root).unwrap();
    let g = Store::join(&root).unwrap();
    assert!(matches!(s.change_model("new-model", NEW, &|t| model(t, NEW)), Err(varvo_core::Error::Locked)), "a guest is open");
    drop(g);
    let s = Store::open(&root).unwrap();
    assert!(matches!(s.change_model("old-model", NEW, &|t| model(t, NEW)), Err(varvo_core::Error::BadInput(_))));
    let s = Store::open(&root).unwrap();
    assert_eq!(s.manifest().embedding.model_id, "old-model");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

/// Runs only as the child of `a_change_killed_anywhere_leaves_a_working_store`.
#[test]
#[ignore]
fn child_changer() {
    let Ok(dir) = std::env::var(ENV) else { return };
    let s = Store::open(Path::new(&dir)).unwrap();
    println!("ready");
    // a slow model, so the kill lands anywhere in the change
    let s = s.change_model("new-model", NEW, &|t| {
        std::thread::sleep(Duration::from_micros(500));
        model(t, NEW)
    });
    s.unwrap().close().unwrap();
    println!("done");
}

#[test]
#[ignore]
fn a_change_killed_anywhere_leaves_a_working_store() {
    let base = scratch("kill-base");
    let (want, _) = fixture(&base);
    let (mut old, mut new) = (0, 0);
    // measure one whole change, then spread the kills over that time
    let full = {
        let root = scratch("kill-timing");
        copy_dir(&base, &root);
        let t = std::time::Instant::now();
        let st = Command::new(std::env::current_exe().unwrap()).args(["--ignored", "--exact", "child_changer"]).env(ENV, &root).stdout(Stdio::null()).status().unwrap();
        assert!(st.success());
        fs::remove_dir_all(&root).unwrap();
        t.elapsed()
    };
    for round in 0..12 {
        let root = scratch(&format!("kill{round}"));
        copy_dir(&base, &root);
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--ignored", "--exact", "child_changer", "--nocapture"])
            .env(ENV, &root)
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut out = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        while !line.contains("ready") {
            line.clear();
            out.read_line(&mut line).unwrap();
        }
        std::thread::sleep(full.mul_f64(round as f64 / 10.0));
        let _ = child.kill();
        child.wait().unwrap();
        let s = Store::open(&root).unwrap_or_else(|e| panic!("round {round}: the store does not open: {e:?}"));
        let dims = s.manifest().embedding.dims;
        assert!(s.manifest().embedding.next.is_none(), "round {round}");
        match s.manifest().embedding.model_id.as_str() {
            "old-model" => {
                assert_eq!(dims, OLD);
                old += 1;
            }
            "new-model" => {
                assert_eq!(dims, NEW);
                new += 1;
            }
            m => panic!("round {round}: model {m}"),
        }
        assert_eq!(texts(&s), want, "round {round}: every memory, once, on model {dims}");
        let q = model("memory number 9", dims);
        assert_eq!(s.recall("", &q, RecallOpts { k: 1, probe: None, meaning_weight: Some(1.0) }).unwrap()[0].text, "memory number 9", "round {round}");
        assert!(!root.join("clusters.next").exists() && !root.join("clusters.old").exists(), "round {round}");
        drop(s);
        fs::remove_dir_all(&root).unwrap();
    }
    assert!(old > 0 && new > 0, "kills landed only on one side: old {old}, new {new}");
    fs::remove_dir_all(&base).unwrap();
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for e in fs::read_dir(from).unwrap() {
        let p = e.unwrap().path();
        let t = to.join(p.file_name().unwrap());
        if p.is_dir() {
            copy_dir(&p, &t);
        } else {
            fs::copy(&p, &t).unwrap();
        }
    }
}

#[test]
fn guests_cannot_join_during_a_change_and_a_failed_change_lets_them_back() {
    let root = scratch("race");
    fixture(&root);
    let s = Store::open(&root).unwrap();
    // what a change in progress looks like on disk
    let mut m = Manifest::load(&root).unwrap();
    let mut next = m.embedding.clone();
    next.model_id = "new-model".into();
    m.embedding.next = Some(Box::new(next));
    m.save(&root).unwrap();
    assert!(matches!(Store::join(&root), Err(varvo_core::Error::Locked)));
    assert_eq!(fs::read_dir(root.join("inbox")).unwrap().count(), 0, "the refused guest left no inbox");
    // a model that gives the wrong length fails the change; the store stays on the old model
    assert!(matches!(s.change_model("new-model", NEW, &|t| model(t, OLD)), Err(varvo_core::Error::BadInput(_))));
    assert!(Manifest::load(&root).unwrap().embedding.next.is_none(), "abandoned at once");
    let g = Store::join(&root).unwrap();
    assert!(g.is_owner(), "the failed change consumed the owner, so this one owns it");
    assert_eq!(g.manifest().embedding.model_id, "old-model");
    drop(g);
    fs::remove_dir_all(&root).unwrap();
}
