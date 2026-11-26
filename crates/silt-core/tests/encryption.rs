//! Encrypted stores through the public API (SPEC "Encryption at rest"): created with a
//! passphrase or an outside key, refused without it or with a wrong one, shared with guests,
//! rekeyed, and holding no plain text in any file.

use silt_core::format::new_id;
use silt_core::{files_holding, Error, Key, Manifest, NewMemory, RecallOpts, Store};
use std::fs;
use std::path::PathBuf;

const SECRET: &str = "wq8812k";
const OUTSIDE: [u8; 32] = [0x42; 32];

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("silt-encryption-{name}-{}", std::process::id()));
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
    s.sleep(&silt_core::Keep).unwrap();
    s.close().unwrap();
    assert!(files_holding(&root, SECRET.as_bytes()).unwrap().is_empty(), "no file holds the plain text");
    let kdf = &Manifest::load(&root).unwrap().encryption.unwrap().kdf;
    assert!(matches!(kdf, silt_core::crypto::Kdf::Argon2id { m_kib: 65_536, t: 3, p: 4, .. }), "{kdf:?}");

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
    let old = Key::External { id: "keychain:silt-old", key: &OUTSIDE };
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
