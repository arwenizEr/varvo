//! The cold archive (SPEC "Cold archive"): archive files roll, all but the newest can be
//! offloaded, reads fetch them back checked, a missing hook fails clearly, and Delete purges the
//! copies too. One test, since the default cold archive is process-wide.

use silt_core::format::*;
use silt_core::{ColdArchive, ColdFolder, Error, Judge, Manifest, NewMemory, Outcome, Store, Truncate};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

struct Says(Outcome);
impl Judge for Says {
    fn judge(&self, _: &str, _: &str) -> Outcome {
        self.0
    }
}

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("silt-cold-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn mem(text: &str, i: usize) -> NewMemory {
    let a = i as f32 * 0.9;
    NewMemory { text: text.into(), embedding: vec![a.cos(), a.sin(), 0.3, 0.2], trust: 3, provenance: r#"{"origin":"test"}"#.into(), ..Default::default() }
}

fn names(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    v.sort();
    v
}

#[test]
fn offload_read_rebuild_fetch_and_purge() {
    let (root, far) = (scratch("store"), scratch("far"));
    let mut m = Manifest::new("test-embed", 4, new_id(), 0);
    m.archive.file_mb = 0; // every archiving transaction starts a new file
    let s = Store::create(&root, &m).unwrap();
    let ids: Vec<Id> = (0..3).map(|i| s.write(&mem(&format!("first words of memory {i}, code zq{i}x"), i)).unwrap()).map(|(id, p)| { p.wait().unwrap(); id }).collect();
    for (i, id) in ids.iter().enumerate() {
        s.rewrite_on_surprise(*id, &mem(&format!("memory {i} said something new"), i + 2), &Says(Outcome::Contradicts)).unwrap();
        s.sleep(&Truncate).unwrap(); // sleep moves the old version to the archive
    }
    assert_eq!(names(&root.join("archive")), ["a00000001.silt", "a00000002.silt", "a00000003.silt"], "a file per archiving write");
    assert!(matches!(s.offload_archive(), Err(Error::BadInput(_))), "no cold archive yet");

    s.set_cold_archive(Arc::new(ColdFolder(far.clone()))).unwrap();
    let r = s.offload_archive().unwrap();
    assert_eq!(r.files, 2, "all but the newest");
    assert_eq!(names(&root.join("archive")), ["a00000001.cold", "a00000002.cold", "a00000003.silt"]);
    assert_eq!(names(&far), ["a00000001.silt", "a00000002.silt"]);
    let old = s.recall_detail(ids[0], None).unwrap().unwrap();
    assert_eq!(old.body.text.as_deref(), Some("first words of memory 0, code zq0x"), "read back through the hook");
    s.close().unwrap();

    // no cold archive: a read of an offloaded file fails and names it, even a locator rebuild
    fs::remove_file(root.join("locator.silt")).unwrap();
    match Store::open(&root) {
        Err(Error::Cold(why)) => assert!(why.contains("a00000001.silt"), "{why}"),
        other => panic!("expected a Cold error, got {:?}", other.map(|_| ())),
    }
    silt_core::cold::set_default(Some(Arc::new(ColdFolder(far.clone()))));
    let s = Store::open(&root).unwrap();
    assert_eq!(s.recall_detail(ids[1], None).unwrap().unwrap().body.text.as_deref(), Some("first words of memory 1, code zq1x"), "rebuilt through the default");
    s.close().unwrap();
    silt_core::cold::set_default(None);
    let s = Store::open(&root).unwrap();
    assert!(matches!(s.recall_detail(ids[1], None), Err(Error::Cold(_))), "the locator is saved, the read still fails");

    // a copy that is not the file offloaded is refused
    let good = fs::read(far.join("a00000002.silt")).unwrap();
    fs::write(far.join("a00000002.silt"), b"not it").unwrap();
    s.set_cold_archive(Arc::new(ColdFolder(far.clone()))).unwrap();
    assert!(matches!(s.recall_detail(ids[1], None), Err(Error::Cold(_))));
    fs::write(far.join("a00000002.silt"), good).unwrap();

    // a snapshot lists the stubs
    let snap = scratch("snap");
    s.snapshot(&snap).unwrap();
    assert_eq!(names(&snap.join("archive")), ["a00000001.cold", "a00000002.cold", "a00000003.silt"]);

    // Delete purges a cold file: rewritten in place, its copy and stub gone, the text nowhere
    s.delete(ids[0]).unwrap();
    assert_eq!(s.sleep(&Truncate).unwrap().purged, 1);
    assert_eq!(names(&root.join("archive")), ["a00000001.silt", "a00000002.cold", "a00000003.silt"]);
    assert_eq!(names(&far), ["a00000002.silt"]);
    s.close().unwrap();
    assert!(silt_core::files_holding(&root, b"zq0x").unwrap().is_empty() && silt_core::files_holding(&far, b"zq0x").unwrap().is_empty());

    // fetching back makes it hot again and removes the copy
    let s = Store::open(&root).unwrap();
    s.set_cold_archive(Arc::new(ColdFolder(far.clone()))).unwrap();
    assert_eq!(s.fetch_archive().unwrap().files, 1);
    assert_eq!(names(&root.join("archive")), ["a00000001.silt", "a00000002.silt", "a00000003.silt"]);
    assert!(names(&far).is_empty());
    assert_eq!(s.recall_detail(ids[1], None).unwrap().unwrap().body.text.as_deref(), Some("first words of memory 1, code zq1x"));

    // a stale stub (a crash after the file came back) is cleared with its copy
    s.offload_archive().unwrap();
    fs::copy(far.join("a00000001.silt"), root.join("archive/a00000001.silt")).unwrap();
    s.set_cold_archive(Arc::new(ColdFolder(far.clone()))).unwrap();
    assert_eq!(names(&root.join("archive")), ["a00000001.silt", "a00000002.cold", "a00000003.silt"]);
    assert_eq!(names(&far), ["a00000002.silt"]);
    s.close().unwrap();
    assert!(matches!(Store::encrypt_into(&root, &scratch("enc"), silt_core::Key::Passphrase(b"p")), Err(Error::BadInput(_))), "encrypting needs every file hot");
    for d in [root, far, snap] {
        fs::remove_dir_all(d).unwrap();
    }
}

/// A trait object of the user's own works too: a hook that counts its gets.
#[test]
fn a_cold_archive_of_ones_own() {
    struct Counting(ColdFolder, std::sync::atomic::AtomicUsize);
    impl ColdArchive for Counting {
        fn put(&self, n: &str, b: &[u8]) -> std::io::Result<String> {
            self.0.put(n, b)
        }
        fn get(&self, l: &str) -> std::io::Result<Vec<u8>> {
            self.1.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.0.get(l)
        }
        fn remove(&self, l: &str) -> std::io::Result<()> {
            self.0.remove(l)
        }
    }
    let (root, far) = (scratch("own"), scratch("own-far"));
    let mut m = Manifest::new("test-embed", 4, new_id(), 0);
    m.archive.file_mb = 0;
    let s = Store::create(&root, &m).unwrap();
    let (a, p) = s.write(&mem("an old fact", 0)).unwrap();
    p.wait().unwrap();
    let (b, p) = s.write(&mem("another", 1)).unwrap();
    p.wait().unwrap();
    s.rewrite_on_surprise(a, &mem("a new fact", 2), &Says(Outcome::Contradicts)).unwrap();
    s.sleep(&Truncate).unwrap();
    s.rewrite_on_surprise(b, &mem("another, changed", 3), &Says(Outcome::Contradicts)).unwrap();
    s.sleep(&Truncate).unwrap();
    let hook = Arc::new(Counting(ColdFolder(far.clone()), Default::default()));
    s.set_cold_archive(hook.clone()).unwrap();
    s.offload_archive().unwrap();
    let after_offload = hook.1.load(std::sync::atomic::Ordering::SeqCst);
    assert_eq!(after_offload, 1, "offload reads its copy back once to check it");
    for _ in 0..3 {
        assert_eq!(s.recall_detail(a, None).unwrap().unwrap().body.text.as_deref(), Some("an old fact"));
    }
    assert_eq!(hook.1.load(std::sync::atomic::Ordering::SeqCst), after_offload + 1, "fetched once, then kept for the session");
    s.close().unwrap();
    fs::remove_dir_all(root).unwrap();
    fs::remove_dir_all(far).unwrap();
}
