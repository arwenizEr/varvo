//! Migrating a store in Silt's format, Varvo's first name (SPEC "Migrating a Silt store"): the
//! fixtures in `tests/silt-stores/` were written by Silt itself, plain and encrypted, each with a
//! keyed fact rewritten once, a named state, a cached answer, a tool result, focus and a clock.

use std::fs;
use std::path::{Path, PathBuf};
use varvo_core::{Error, Key, NewMemory, Store, ToolCall};

const KEY: [u8; 32] = [7; 32];

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-migrate-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn copy(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for e in fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        if e.path().is_dir() { copy(&e.path(), &to.join(e.file_name())) } else { fs::copy(e.path(), to.join(e.file_name())).map(|_| ()).unwrap() }
    }
}

fn files(root: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut v = Vec::new();
    for e in fs::read_dir(root).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() { v.extend(files(&p)) } else if p.file_name().unwrap() != "OWNER" { v.push((p.clone(), fs::read(&p).unwrap())) }
    }
    v.sort();
    v
}

fn silt_store(kind: &str, test: &str) -> (PathBuf, PathBuf) {
    let (src, dst) = (scratch(&format!("{test}-src")), scratch(&format!("{test}-dst")));
    copy(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/silt-stores").join(kind), &src);
    (src, dst)
}

fn everything_is_found(s: &Store) {
    assert_eq!(s.get_state("step").unwrap().map(|(v, _)| v).as_deref(), Some("3"), "a state kept under Silt's key");
    let facts: Vec<_> = s.facts_about("Ana").unwrap().into_iter().map(|(_, v)| v.body.text.unwrap_or_default()).collect();
    assert_eq!(facts, ["Ana lives in Oslo"], "the keyed fact, by its subject");
    // the fixture's answer was cached for 7 days from 2026-11-29: served while it lasts, never after
    let answer = s.memories().unwrap().into_iter().filter_map(|(id, _, _)| s.current(id).unwrap()).map(|(_, _, v)| v).find(|v| v.body.text.as_deref() == Some("Oslo")).expect("the cached answer is carried over");
    let live = answer.expires_at == 0 || answer.expires_at as i128 > std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_micros() as i128;
    assert_eq!(s.answer_get("Where does Ana live?", "m1", None).unwrap().as_deref(), live.then_some("Oslo"), "the answer, its key computed again");
    let hit = s.tool_get(&ToolCall { tool: "search", args: r#"{"q":"ana"}"#, env: "" }).unwrap();
    assert_eq!(hit.and_then(|r| r.text).as_deref(), Some("Ana: Oslo"), "a tool result kept under Silt's key");
    let m = NewMemory { text: "Ana lives in Bergen".into(), embedding: { let mut e = vec![0.0; 8]; e[1] = 1.0; e[4] = 0.5; e }, trust: 2, provenance: r#"{"origin":"test"}"#.into(), ..Default::default() };
    s.write_keyed("Ana | city", &m).unwrap();
    assert_eq!(s.facts_about("Ana").unwrap().into_iter().map(|(_, v)| v.body.text.unwrap_or_default()).collect::<Vec<_>>(), ["Ana lives in Bergen"], "and the key replaces it again");
    let (_, v) = s.get_state("step").unwrap().unwrap();
    s.put_state("step", &NewMemory { text: "4".into(), ..m.clone() }, Some(v)).unwrap();
    assert_eq!(s.get_state("step").unwrap().map(|(v, _)| v).as_deref(), Some("4"), "a put moves the state to Varvo's key");
}

fn no_silt_files_left(root: &Path) {
    assert!(files(root).iter().all(|(p, b)| !p.to_string_lossy().ends_with(".silt") && !b.starts_with(b"\x89SLT")), "every file is Varvo's");
}

#[test]
fn a_plain_silt_store_is_refused_then_migrated() {
    let (src, dst) = silt_store("plain", "plain");
    let before = files(&src);
    let Err(e) = Store::open(&src) else { panic!("a Silt store opened") };
    assert!(matches!(&e, Error::Manifest(m) if m.contains("varvo migrate")), "the error says what to do: {e:?}");
    let r = Store::migrate(&src, &dst, None).unwrap();
    assert!(r.memories >= 43 && r.segments >= 1 && r.archive_blocks >= 1 && r.keys_recomputed >= 2, "{r:?}");
    assert_eq!(files(&src), before, "the Silt store is left as it was");
    no_silt_files_left(&dst);
    assert!(matches!(Store::migrate(&dst, &scratch("again"), None), Err(Error::BadInput(_))), "a Varvo store isn't migrated");
    let s = Store::open(&dst).unwrap();
    assert_eq!(s.memories().unwrap().len(), r.memories);
    everything_is_found(&s);
    s.close().unwrap();
    assert!(matches!(Store::migrate(&src, &dst, None), Err(Error::Exists)), "never into a folder in use");
    let _ = (fs::remove_dir_all(&src), fs::remove_dir_all(&dst));
}

#[test]
fn an_encrypted_silt_store_is_migrated_with_its_key() {
    let (src, dst) = silt_store("encrypted", "encrypted");
    let key = Key::External { id: "fixture", key: &KEY };
    assert!(matches!(Store::migrate(&src, &dst, Some(Key::External { id: "fixture", key: &[8; 32] })), Err(Error::WrongKey)));
    assert!(!dst.join("MANIFEST").exists(), "nothing written with a wrong key");
    let r = Store::migrate(&src, &dst, Some(key)).unwrap();
    assert!(r.memories >= 43 && r.keys_recomputed >= 2, "{r:?}");
    no_silt_files_left(&dst);
    let s = Store::open_with_key(&dst, key).unwrap();
    assert_eq!(s.memories().unwrap().len(), r.memories);
    everything_is_found(&s);
    s.close().unwrap();
    let _ = (fs::remove_dir_all(&src), fs::remove_dir_all(&dst));
}

#[test]
fn memories_waiting_in_an_inbox_or_an_offloaded_archive_are_refused() {
    let (src, dst) = silt_store("plain", "refused");
    fs::create_dir_all(src.join("inbox")).unwrap(); // git keeps no empty folder, so the fixture lacks it
    fs::write(src.join("inbox/guest.silt"), b"queued").unwrap();
    assert!(matches!(Store::migrate(&src, &dst, None), Err(Error::BadInput(m)) if m.contains("inbox")));
    fs::remove_file(src.join("inbox/guest.silt")).unwrap();
    fs::write(src.join("archive/a00000009.cold"), b"stub").unwrap();
    assert!(matches!(Store::migrate(&src, &dst, None), Err(Error::BadInput(m)) if m.contains("offloaded")));
    assert!(!dst.join("MANIFEST").exists());
    let _ = (fs::remove_dir_all(&src), fs::remove_dir_all(&dst));
}

