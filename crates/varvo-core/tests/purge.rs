//! Purges that must leave no copy behind and lose nothing else (SPEC "Delete", #198).
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use varvo_core::format::*;
use varvo_core::{ColdFolder, Judge, Manifest, NewMemory, Outcome, Store, Truncate};

const D: u16 = 4;
const SECRET: &str = "zx4471q";

struct Says(Outcome);
impl Judge for Says {
    fn judge(&self, _: &str, _: &str) -> Outcome {
        self.0
    }
}

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-purge-{name}-{}", std::process::id()));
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
fn holding(root: &std::path::Path) -> Vec<PathBuf> {
    varvo_core::files_holding(root, SECRET.as_bytes()).unwrap()
}

/// A brief's older version cited the deleted memory; its current one doesn't. The old brief text
/// (a summary of the deleted memory) survives the purge in the archive.
#[test]
fn old_brief_version_citing_deleted_memory_survives_purge() {
    let root = scratch("brief");
    let s = Store::create(&root, &Manifest::new("test-embed", D, new_id(), 0)).unwrap();
    let scoped = |t: &str, i| NewMemory { terms: vec![varvo_core::scope_term("proj")], ..mem(t, dir(i)) };
    let (x, p) = s.write(&scoped(&format!("the vault code is {SECRET}"), 1)).unwrap();
    p.wait().unwrap();
    let (y, p) = s.write(&scoped("the office is on floor 3", 2)).unwrap();
    p.wait().unwrap();
    s.brief_put("proj", &format!("brief: vault code {SECRET}"), &dir(5), &[x]).unwrap();
    s.brief_put("proj", "brief: office on floor 3", &dir(5), &[y]).unwrap();
    s.delete(x).unwrap();
    s.sleep(&Truncate).unwrap();
    s.close().unwrap();
    assert_eq!(holding(&root), Vec::<PathBuf>::new(), "an old brief version made from the deleted memory survives");
}

/// An answer made from the deleted memory expired before the delete: its text survives the purge.
#[test]
fn expired_answer_made_from_deleted_memory_survives_purge() {
    let root = scratch("answer");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    m.cache.default_ttl_seconds = 1;
    m.segments.seal_bytes = 4096;
    let s = Store::create(&root, &m).unwrap();
    let (x, p) = s.write(&mem("the vault code is in the note", dir(1))).unwrap();
    p.wait().unwrap();
    for i in 0..300 {
        s.write(&mem(&format!("filler number {i} with some words to fill the segment"), dir(i))).unwrap().1.wait().unwrap();
    }
    s.answer_put("what is the code", "m1", &format!("the code is {SECRET}"), &dir(1), &[x]).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(1200));
    assert_eq!(s.sleep(&Truncate).unwrap().expired, 1);
    s.delete(x).unwrap();
    s.sleep(&Truncate).unwrap();
    s.close().unwrap();
    assert_eq!(holding(&root), Vec::<PathBuf>::new(), "an expired answer made from the deleted memory survives");
}

/// A purge that fails after compaction (here: damaged/ can't be cleaned) is never retried: after a
/// reopen the memory is no longer marked as awaiting its purge.
#[test]
fn a_purge_interrupted_after_compaction_is_never_finished() {
    let root = scratch("interrupted");
    let s = Store::create(&root, &Manifest::new("test-embed", D, new_id(), 0)).unwrap();
    let (id, _) = s.write_keyed("vault | code", &mem(&format!("the vault code is {SECRET}"), dir(1))).unwrap();
    s.flush().unwrap();
    s.write_keyed("vault | code", &mem("the vault code was changed", dir(1))).unwrap();
    s.write(&mem("an ordinary note after it", dir(2))).unwrap().1.wait().unwrap();
    s.close().unwrap();
    let seg = root.join("clusters/c00000001/s00000001.vv");
    let mut b = fs::read(&seg).unwrap();
    b[64 + 60] ^= 0xff;
    fs::write(&seg, b).unwrap();
    // an open reads only past what the index covers (SPEC #202): without it, the segment is read whole
    fs::remove_file(root.join("clusters/c00000001/cache.vv")).unwrap();
    let s = Store::open(&root).unwrap();
    assert!(!s.damaged().is_empty());
    s.delete(id).unwrap();
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(root.join("damaged"), fs::Permissions::from_mode(0o555)).unwrap();
    if fs::write(root.join("damaged/probe"), b"").is_ok() {
        eprintln!("skipped: this user (root?) writes into a read-only folder, so the purge can't be made to fail");
        return;
    }
    assert!(s.sleep(&Truncate).is_err(), "the purge fails after compacting");
    drop(s); // a crash at that point
    fs::set_permissions(root.join("damaged"), fs::Permissions::from_mode(0o755)).unwrap();
    let s = Store::open(&root).unwrap();
    s.sleep(&Truncate).unwrap();
    s.close().unwrap();
    assert_eq!(holding(&root), Vec::<PathBuf>::new(), "the purge was never finished");
}

/// A stale stub (the file and its stub both present, as a crash during offload leaves them):
/// the purge rewrites the file but leaves the cold copy, which still holds the deleted text.
#[test]
fn purge_leaves_the_cold_copy_behind_a_stale_stub() {
    let root = scratch("stale");
    let cold = scratch("stale-cold");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    m.archive.file_mb = 0;
    let s = Store::create(&root, &m).unwrap();
    let t = format!("the vault code is {SECRET}");
    let (x, p) = s.write(&NewMemory { trust: 2, ..mem(&t, dir(1)) }).unwrap();
    p.wait().unwrap();
    s.write_unique(&mem(&t, dir(1))).unwrap();
    let (_, p) = s.write(&NewMemory { trust: 2, ..mem("other", dir(2)) }).unwrap();
    p.wait().unwrap();
    s.write_unique(&mem("other", dir(2))).unwrap();
    eprintln!("{:?}", fs::read_dir(root.join("archive")).unwrap().map(|e| e.unwrap().file_name()).collect::<Vec<_>>());
    s.set_cold_archive(Arc::new(ColdFolder(cold.clone()))).unwrap();
    assert!(s.offload_archive().unwrap().files >= 1);
    s.close().unwrap();
    // the state a crash between writing the stub and removing the file leaves
    fs::copy(cold.join("a00000001.vv"), root.join("archive/a00000001.vv")).unwrap();
    assert!(root.join("archive/a00000001.cold").exists());
    varvo_core::cold::set_default(Some(Arc::new(ColdFolder(cold.clone()))));
    let s = Store::open(&root).unwrap();
    s.delete(x).unwrap();
    s.sleep(&Truncate).unwrap();
    s.close().unwrap();
    varvo_core::cold::set_default(None);
    assert_eq!(holding(&root), Vec::<PathBuf>::new());
    assert_eq!(holding(&cold), Vec::<PathBuf>::new(), "the cold copy keeps the deleted text");
}

/// A damaged block in an archive file other than the newest: a purge that rewrites that file
/// drops every block after the damage, other memories' archived versions with them.
#[test]
fn purge_drops_archive_blocks_after_a_damaged_one() {
    let root = scratch("archdmg");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    m.archive.file_mb = 0; // set below per phase
    m.archive.file_mb = 1;
    let s = Store::create(&root, &m).unwrap();
    // pseudo-random text so blocks don't compress away
    let mut seed = 12345u64;
    let mut text = |n: usize| -> String {
        (0..n).map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (b'a' + ((seed >> 33) % 26) as u8) as char }).collect()
    };
    let mut ids = Vec::new();
    for i in 0..40 {
        let t = text(60_000);
        let (id, p) = s.write(&NewMemory { trust: 2, ..mem(&t, dir(i)) }).unwrap();
        p.wait().unwrap();
        s.write_unique(&mem(&t, dir(i))).unwrap();
        ids.push(id);
    }
    s.close().unwrap();
    assert!(root.join("archive/a00000002.vv").exists(), "a1 is not the newest");
    // walk a1's blocks
    let a1 = root.join("archive/a00000001.vv");
    let mut b = fs::read(&a1).unwrap();
    let (mut o, mut starts) = (40usize, Vec::new());
    while o + 12 <= b.len() {
        starts.push(o);
        o += 12 + u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    }
    assert!(starts.len() >= 6, "{} blocks", starts.len());
    let bad = starts.len() / 2;
    b[starts[bad] + 20] ^= 0xff;
    fs::write(&a1, &b).unwrap();
    let s = Store::open(&root).unwrap();
    let last = ids[starts.len() - 1];
    assert!(s.recall_detail(last, None).unwrap().is_some(), "readable before the purge");
    s.delete(ids[0]).unwrap();
    s.sleep(&Truncate).unwrap();
    let after = s.recall_detail(last, None);
    assert!(matches!(after, Ok(Some(_))), "the purge lost a later block: {:?}", after.map(|v| v.is_some()));
}
