//! Encrypted stores through the public API (SPEC "Encryption at rest"): created with a
//! passphrase or an outside key, refused without it or with a wrong one, shared with guests,
//! rekeyed, and holding no plain text in any file.

use varvo_core::format::new_id;
use varvo_core::{files_holding, Error, Key, Manifest, NewMemory, RecallOpts, Store};
use std::fs;
use std::path::PathBuf;

const SECRET: &str = "wq8812k";
const OUTSIDE: [u8; 32] = [0x42; 32];

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-encryption-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn mem(text: String, i: usize) -> NewMemory {
    let a = i as f32 * 0.37;
    NewMemory { text, embedding: vec![a.cos(), a.sin(), (i % 5) as f32 * 0.3, 0.2], trust: 3, provenance: r#"{"o":1}"#.into(), ..Default::default() }
}

fn opts() -> RecallOpts {
    RecallOpts { k: 3, probe: None, meaning_weight: Some(0.5) }
}

#[test]
fn a_passphrase_store_opens_only_with_its_passphrase_and_holds_no_plain_text() {
    let root = scratch("pass");
    let key = Key::Passphrase(b"a long and private phrase");
    let s = Store::create_encrypted(&root, &Manifest::new("t", 4, new_id(), 0), key).unwrap();
    s.write_many(&(0..50).map(|i| mem(format!("note {i}"), i)).collect::<Vec<_>>()).unwrap();
    let (id, p) = s.write(&mem(format!("the code is {SECRET}"), 7)).unwrap();
    p.wait().unwrap();
    s.sleep(&varvo_core::Keep).unwrap();
    s.close().unwrap();
    assert!(files_holding(&root, SECRET.as_bytes()).unwrap().is_empty(), "no file holds the plain text");
    let kdf = &Manifest::load(&root).unwrap().encryption.unwrap().kdf;
    assert!(matches!(kdf, varvo_core::crypto::Kdf::Argon2id { m_kib: 65_536, t: 3, p: 4, .. }), "{kdf:?}");

    // without a key it is refused; under the test-encrypt feature the fixed test key is tried, and fails
    let refused = |r: Result<Store, Error>| matches!(r, Err(Error::KeyNeeded)) || (cfg!(feature = "test-encrypt") && matches!(r, Err(Error::WrongKey)));
    assert!(refused(Store::open(&root)));
    assert!(refused(Store::join(&root)));
    assert!(matches!(Store::open_with_key(&root, Key::Passphrase(b"a wrong phrase")), Err(Error::WrongKey)));
    assert!(matches!(Store::open_with_key(&root, Key::External { id: "k", key: &OUTSIDE }), Err(Error::WrongKey)), "the other kind of key");

    let s = Store::open_with_key(&root, key).unwrap();
    assert!(s.current(id).unwrap().unwrap().2.body.text.unwrap().contains(SECRET));
    assert_eq!(s.recall(SECRET, &mem(String::new(), 7).embedding, opts()).unwrap()[0].memory_id, id);
    // a guest beside the owner reads the same memory with the same key
    let g = Store::join_with_key(&root, key).unwrap();
    assert!(!g.is_owner());
    assert_eq!(g.recall(SECRET, &mem(String::new(), 7).embedding, opts()).unwrap()[0].memory_id, id);
    drop(g);
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn the_key_changes_without_touching_the_data_and_the_old_one_stops_working() {
    let root = scratch("rekey");
    let old = Key::External { id: "keychain:varvo-old", key: &OUTSIDE };
    let s = Store::create_encrypted(&root, &Manifest::new("t", 4, new_id(), 0), old).unwrap();
    let (id, p) = s.write(&mem(format!("kept through the change {SECRET}"), 1)).unwrap();
    p.wait().unwrap();
    assert!(matches!(Store::change_key(&root, old, Key::Passphrase(b"x")), Err(Error::Locked)), "the store must be closed");
    s.close().unwrap();
    let files = |root: &PathBuf| -> Vec<(PathBuf, Vec<u8>)> {
        let mut out = Vec::new();
        let mut stack = vec![root.clone()];
        while let Some(d) = stack.pop() {
            for e in fs::read_dir(&d).unwrap() {
                let p = e.unwrap().path();
                let name = p.file_name().unwrap().to_string_lossy().into_owned();
                if p.is_dir() {
                    stack.push(p);
                } else if !name.starts_with("MANIFEST") && name != "OWNER" {
                    out.push((p.clone(), fs::read(&p).unwrap()));
                }
            }
        }
        out.sort();
        out
    };
    let before = files(&root);

    let new = Key::Passphrase(b"the new phrase");
    assert!(matches!(Store::change_key(&root, Key::External { id: "x", key: &[1; 32] }, new), Err(Error::WrongKey)));
    Store::change_key(&root, old, new).unwrap();
    assert_eq!(files(&root), before, "only MANIFEST and its copy change");
    assert!(matches!(Store::open_with_key(&root, old), Err(Error::WrongKey)));
    let s = Store::open_with_key(&root, new).unwrap();
    assert!(s.current(id).unwrap().unwrap().2.body.text.unwrap().contains(SECRET));
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn keys_and_plain_stores_do_not_mix() {
    let root = scratch("plain");
    let m = Manifest::new("t", 4, new_id(), 0);
    let key = Key::External { id: "k", key: &OUTSIDE };
    if cfg!(feature = "test-encrypt") {
        return; // every store is encrypted there: no plain store to try
    }
    Store::create(&root, &m).unwrap().close().unwrap();
    assert!(matches!(Store::open_with_key(&root, key), Err(Error::BadInput(_))), "a key for a plain store");
    assert!(matches!(Store::change_key(&root, key, key), Err(Error::BadInput(_))));
    assert!(matches!(Store::set_setting(&root, "encryption.cipher", "none"), Err(Error::BadInput(_))), "encryption is no setting");
    let mut enc = m.clone();
    enc.encryption = Store::create_encrypted(&scratch("plain2"), &m, key).unwrap().manifest().encryption.clone();
    assert!(matches!(Store::create(&scratch("plain3"), &enc), Err(Error::BadInput(_))), "encryption comes from create_encrypted");
    for d in [root, scratch("plain2"), scratch("plain3")] {
        let _ = fs::remove_dir_all(d);
    }
}

struct Contradicts;
impl varvo_core::Judge for Contradicts {
    fn judge(&self, _: &str, _: &str) -> varvo_core::Outcome {
        varvo_core::Outcome::Contradicts
    }
}

#[test]
fn a_plain_store_is_copied_into_an_encrypted_one_with_every_memory_and_version() {
    if cfg!(feature = "test-encrypt") {
        return; // every store is encrypted there: no plain store to copy
    }
    let (src, dst) = (scratch("plain-src"), scratch("plain-dst"));
    let mut m = Manifest::new("t", 4, new_id(), 0);
    (m.clusters.target_records, m.segments.seal_bytes) = (40, 4096); // several clusters, sealed segments
    let s = Store::create(&src, &m).unwrap();
    let ids = s.write_many(&(0..300).map(|i| mem(format!("note {i} about topic{}", i % 9), i)).collect::<Vec<_>>()).unwrap();
    let act = s.rewrite_on_surprise(ids[5], &mem(format!("note 5 moved elsewhere entirely, {SECRET}"), 40), &Contradicts).unwrap();
    assert!(matches!(act, varvo_core::Action::Rewritten { .. }), "{act:?}"); // the old version goes to the archive
    let (pinned, p) = s.write(&NewMemory { class: 1, ..mem(format!("always {SECRET}"), 9) }).unwrap();
    p.wait().unwrap();
    s.sleep(&varvo_core::Keep).unwrap();
    assert!(s.cluster_count() > 2);
    let want: Vec<(varvo_core::format::Id, String)> = s.memories().unwrap().iter().map(|(id, _, _)| (*id, s.current(*id).unwrap().unwrap().2.body.text.unwrap())).collect();
    s.close().unwrap();
    let segments = |root: &PathBuf| -> Vec<(PathBuf, Vec<u8>)> {
        let mut out: Vec<_> = fs::read_dir(root.join("clusters")).unwrap().flat_map(|c| fs::read_dir(c.unwrap().path()).unwrap()).map(|e| e.unwrap().path()).filter(|p| p.file_name().unwrap().to_string_lossy().starts_with('s')).map(|p| (p.clone(), fs::read(&p).unwrap())).collect();
        out.sort();
        out
    };

    let key = Key::External { id: "k", key: &OUTSIDE };
    let r = Store::encrypt_into(&src, &dst, key).unwrap();
    let before = segments(&src);
    assert_eq!(r.memories, want.len());
    assert!(r.segments > 3 && r.archive_blocks >= 1 && r.damaged_skipped == 0, "{r:?}");
    assert!(files_holding(&dst, SECRET.as_bytes()).unwrap().is_empty(), "no plain text in the copy");
    assert!(!files_holding(&src, SECRET.as_bytes()).unwrap().is_empty(), "the plain store is left as it was");
    assert!(matches!(Store::open(&dst), Err(Error::KeyNeeded)));

    let e = Store::open_with_key(&dst, key).unwrap();
    for (id, text) in &want {
        assert_eq!(&e.current(*id).unwrap().unwrap().2.body.text.unwrap(), text, "the same memory under the same id");
    }
    assert_eq!(e.recall_detail(ids[5], Some(0)).unwrap().unwrap().body.text.unwrap(), "note 5 about topic5", "the archived version too");
    assert_eq!(e.current(pinned).unwrap().unwrap().1.class, 1, "still pinned");
    assert_eq!(e.recall("topic3", &mem(String::new(), 3).embedding, RecallOpts { k: 5, probe: None, meaning_weight: Some(0.5) }).unwrap().len(), 5);
    drop(e);
    assert_eq!(segments(&src), before, "the plain store's segments never change");

    assert!(matches!(Store::encrypt_into(&src, &dst, key), Err(Error::Exists)), "the new folder must be empty");
    assert!(matches!(Store::encrypt_into(&dst, &scratch("plain-dst2"), key), Err(Error::KeyNeeded) | Err(Error::BadInput(_))), "an encrypted store isn't copied again");
    let held = Store::open(&src).unwrap();
    assert!(matches!(Store::encrypt_into(&src, &scratch("plain-dst3"), key), Err(Error::Locked)), "nothing else may have it open");
    drop(held);
    for d in [src, dst, scratch("plain-dst2"), scratch("plain-dst3")] {
        let _ = fs::remove_dir_all(d);
    }
}

/// A guest's writes drained by the owner, and records copied by compaction, go through the journal:
/// sealed there as in the segments (they were logged plain, and a redo after a crash wrote them
/// plain into the segment).
#[test]
fn the_journal_holds_no_plain_text_after_a_drain_or_a_compaction() {
    let root = scratch("journal");
    let key = Key::External { id: "k", key: &OUTSIDE };
    let mut m = Manifest::new("t", 4, new_id(), 0);
    m.durability.group_commit_ms = 20;
    Store::create_encrypted(&root, &m, key).unwrap().close().unwrap();
    let owner = Store::open_with_key(&root, key).unwrap();
    let guest = Store::join_with_key(&root, key).unwrap();
    let (id, p) = guest.write(&mem(format!("guest says {SECRET}"), 3)).unwrap();
    p.wait().unwrap();
    let t = std::time::Instant::now();
    while owner.current(id).unwrap().is_none() {
        assert!(t.elapsed().as_secs() < 10, "the owner never drained the guest");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(files_holding(&root, SECRET.as_bytes()).unwrap().is_empty(), "drained: {:?}", files_holding(&root, SECRET.as_bytes()));
    drop(guest);
    let ids: Vec<_> = (0..40).map(|i| owner.write(&mem(format!("filler {i} {SECRET}x"), i)).unwrap()).map(|(id, p)| { p.wait().unwrap(); id }).collect();
    for id in &ids[..30] {
        owner.delete(*id).unwrap();
    }
    owner.sleep(&varvo_core::Keep).unwrap();
    assert!(files_holding(&root, SECRET.as_bytes()).unwrap().is_empty(), "compacted: {:?}", files_holding(&root, SECRET.as_bytes()));
    owner.close().unwrap();
    let _ = fs::remove_dir_all(&root);
}

/// Without the key nothing can be added: a plain record put into an encrypted segment is never
/// read, and a plain cache file is rebuilt from the segments instead of trusted.
#[test]
fn an_encrypted_store_reads_no_plain_record_or_cache_put_into_it() {
    if cfg!(feature = "test-encrypt") {
        return; // every store is encrypted there: no plain record to take
    }
    let (plain, root) = (scratch("planted-plain"), scratch("planted"));
    let key = Key::External { id: "k", key: &OUTSIDE };
    let m = Manifest::new("t", 4, new_id(), 0);
    let p = Store::create(&plain, &m).unwrap(); // the same store id, so its records pass every check but the seal
    p.write(&mem("INJECTED without the key".into(), 1)).unwrap().1.wait().unwrap();
    p.close().unwrap();
    let s = Store::create_encrypted(&root, &m, key).unwrap();
    s.write(&mem("a sealed note".into(), 2)).unwrap().1.wait().unwrap();
    s.close().unwrap();
    let seg = |r: &PathBuf| r.join("clusters/c00000001/s00000001.vv");
    let planted = fs::read(seg(&plain)).unwrap()[64..].to_vec();
    let mut b = fs::read(seg(&root)).unwrap();
    b.extend(&planted);
    b.extend(&planted); // twice, so the first is damage with a valid-looking record after it
    fs::write(seg(&root), b).unwrap();
    fs::copy(plain.join("clusters/c00000001/cache.vv"), root.join("clusters/c00000001/cache.vv")).unwrap();
    let s = Store::open_with_key(&root, key).unwrap();
    let hits = s.recall("INJECTED", &mem(String::new(), 1).embedding, opts()).unwrap();
    assert!(hits.iter().all(|h| !h.text.contains("INJECTED")) && hits.iter().any(|h| h.text == "a sealed note"), "{hits:?}");
    s.close().unwrap();
    assert!(fs::read(root.join("clusters/c00000001/cache.vv")).unwrap()[13] & 0x80 != 0, "the planted cache was rebuilt, sealed");
    for d in [plain, root] {
        let _ = fs::remove_dir_all(d);
    }
}
