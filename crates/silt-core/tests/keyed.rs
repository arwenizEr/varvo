//! Keyed facts (SPEC "Keyed facts"): a fact written with a key replaces the memory holding that
//! key, with no judge; the same text is an access; a less trusted source only leaves a note; the key
//! survives a rebuild, a judged rewrite, and is freed by a delete.

use silt_core::format::*;
use silt_core::{Judge, Keyed, Manifest, NewMemory, Outcome, Store, Truncate};
use std::fs;

fn scratch(name: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!("silt-keyed-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn fact(text: &str, e: [f32; 4], trust: u8) -> NewMemory {
    NewMemory { text: text.into(), embedding: e.to_vec(), trust, source_kind: if trust == 0 { 3 } else { 0 }, provenance: r#"{"origin":"test"}"#.into(), ..Default::default() }
}

struct Contradicts;
impl Judge for Contradicts {
    fn judge(&self, _: &str, _: &str) -> Outcome {
        Outcome::Contradicts
    }
}

#[test]
fn a_keyed_fact_is_replaced_by_its_key_and_keeps_its_history() {
    let root = scratch("replace");
    let s = Store::create(&root, &Manifest::new("test-embed", 4, new_id(), 0)).unwrap();
    let e = [1.0, 0.2, 0.0, 0.0];
    let (id, w) = s.write_keyed("Maya | city", &fact("Maya lives in Lisbon", e, 3)).unwrap();
    assert_eq!(w, Keyed::Written);
    assert_eq!(s.write_keyed("maya |  CITY", &fact("maya lives in  lisbon", e, 3)).unwrap(), (id, Keyed::Seen), "case and spacing ignored");
    // an embedding almost the same: still replaced, since no near-copy shortcut applies to a key
    let (again, r) = s.write_keyed("Maya | city", &fact("Maya lives in Porto", [1.0, 0.2, 0.001, 0.0], 3)).unwrap();
    assert_eq!((again, r), (id, Keyed::Replaced));
    assert_eq!(s.current(id).unwrap().unwrap().2.body.text.as_deref(), Some("Maya lives in Porto"));
    assert_eq!(s.recall_detail(id, None).unwrap().unwrap().body.text.as_deref(), Some("Maya lives in Lisbon"), "the old one archived");
    // a web page may not replace what the user said: a note, unchanged
    assert_eq!(s.write_keyed("Maya | city", &fact("Maya lives in Madrid", e, 0)).unwrap(), (id, Keyed::Noted));
    assert_eq!(s.current(id).unwrap().unwrap().2.body.text.as_deref(), Some("Maya lives in Porto"));
    // another key is another memory
    let (other, w) = s.write_keyed("Maya | employer", &fact("Maya works at a bakery", [0.0, 1.0, 0.0, 0.0], 3)).unwrap();
    assert!(w == Keyed::Written && other != id);
    // a judged rewrite keeps the key
    s.rewrite_on_surprise(id, &fact("Maya moved to Faro", [0.0, 0.0, 1.0, 0.0], 3), &Contradicts).unwrap();
    assert_eq!(s.write_keyed("Maya | city", &fact("Maya lives in Braga", e, 3)).unwrap(), (id, Keyed::Replaced));
    s.close().unwrap();

    // the key is found again after the locator is rebuilt from the records
    fs::remove_file(root.join("locator.silt")).unwrap();
    let s = Store::open(&root).unwrap();
    assert_eq!(s.write_keyed("Maya | city", &fact("Maya lives in Coimbra", e, 3)).unwrap(), (id, Keyed::Replaced));
    // deleted, the key is free again
    s.delete(id).unwrap();
    s.sleep(&Truncate).unwrap();
    let (new, w) = s.write_keyed("Maya | city", &fact("Maya lives in Évora", e, 3)).unwrap();
    assert!(w == Keyed::Written && new != id);
    s.close().unwrap();
    fs::remove_dir_all(root).unwrap();
}
