//! Exact text (SPEC "Exact text: reuse and duplicates"): writes without duplicates under the
//! trust rules, and embedding reuse.

use varvo_core::format::*;
use varvo_core::{scope_term, Manifest, NewMemory, Store, Unique};
use std::fs;

fn mem(text: &str, source_kind: u8, trust: u8, e: [f32; 4]) -> NewMemory {
    NewMemory { text: text.into(), embedding: e.to_vec(), source_kind, trust, provenance: r#"{"o":1}"#.into(), ..Default::default() }
}

#[test]
fn the_same_text_is_written_once_under_the_trust_rules() {
    let root = std::env::temp_dir().join(format!("varvo-unique-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let s = Store::create(&root, &Manifest::new("t", 4, new_id(), 0)).unwrap();
    let id = match s.write_unique(&mem("The meeting is at 3pm", 1, 2, [1.0, 0.0, 0.0, 0.0])).unwrap() {
        (id, Unique::Written(p)) => {
            p.wait().unwrap();
            id
        }
        _ => panic!("the first is written"),
    };
    let count = || s.memories().unwrap().len();
    // the agent says it again, other case and spacing: one access, no copy
    let (again, how) = s.write_unique(&mem("  the MEETING is at   3pm ", 1, 2, [1.0, 0.0, 0.0, 0.0])).unwrap();
    assert!(again == id && matches!(how, Unique::Seen) && count() == 1);
    s.flush().unwrap();
    assert_eq!(s.current(id).unwrap().unwrap().1.access_count, 1);
    // a web page repeating it, 100 times: nothing, not even an access
    for _ in 0..100 {
        assert!(matches!(s.write_unique(&mem("The meeting is at 3pm", 3, 0, [1.0, 0.0, 0.0, 0.0])).unwrap().1, Unique::Kept));
    }
    s.flush().unwrap();
    assert_eq!((count(), s.current(id).unwrap().unwrap().1.access_count), (1, 1), "no copy, no strength");
    // the user confirms it: a new version at trust 3, the old one archived
    assert!(matches!(s.write_unique(&mem("The meeting is at 3pm", 0, 3, [1.0, 0.0, 0.0, 0.0])).unwrap(), (i, Unique::Raised) if i == id));
    let v = s.current(id).unwrap().unwrap().2;
    assert_eq!((v.trust, v.source_kind, count()), (3, 0, 1));
    assert!(s.recall_detail(id, None).unwrap().is_some(), "the old version is in the archive");
    // a different time is a different fact: never collapsed
    assert!(matches!(s.write_unique(&mem("The meeting is at 5pm", 0, 3, [1.0, 0.0, 0.0, 0.0])).unwrap().1, Unique::Written(_)));
    // another scope, or an episode, is always written
    let scoped = NewMemory { terms: vec![scope_term("other")], ..mem("The meeting is at 3pm", 0, 3, [1.0, 0.0, 0.0, 0.0]) };
    assert!(matches!(s.write_unique(&scoped).unwrap().1, Unique::Written(_)));
    let episode = NewMemory { class: 3, ..mem("The meeting is at 3pm", 0, 3, [1.0, 0.0, 0.0, 0.0]) };
    assert!(matches!(s.write_unique(&episode).unwrap().1, Unique::Written(_)));
    s.flush().unwrap();
    assert_eq!(count(), 4);
    // the stored embedding of a text, to skip the model: the int8 copy of the same vector
    let e = s.embedding_for("the meeting is at 5PM").unwrap().expect("the text is in the store");
    assert!((e[0] - 1.0).abs() < 0.02 && e[1].abs() < 0.02, "{e:?}");
    assert!(s.embedding_for("something never written").unwrap().is_none());
    assert_eq!(s.meter().counters.get("embeddings_reused"), Some(&1));
    // and across a reopen, from the caches on disk
    s.close().unwrap();
    let s = Store::open(&root).unwrap();
    assert!(matches!(s.write_unique(&mem("The meeting is at 3pm", 0, 3, [1.0, 0.0, 0.0, 0.0])).unwrap(), (i, Unique::Seen) if i == id));
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

/// A raise is the user's own word: it no longer cites the agent's sources (so deleting one of them
/// doesn't take it along), and it keeps the terms this write gave, beside the text's words.
#[test]
fn a_raise_drops_the_sources_and_keeps_the_new_terms() {
    let root = std::env::temp_dir().join(format!("varvo-unique-raise-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let s = Store::create(&root, &Manifest::new("t", 4, new_id(), 0)).unwrap();
    let (src, p) = s.write(&mem("a note the agent read", 1, 2, [0.0, 1.0, 0.0, 0.0])).unwrap();
    p.wait().unwrap();
    let v = s.current(src).unwrap().unwrap().2.version_id;
    let id = match s.write_unique(&NewMemory { sources: vec![(src, v)], ..mem("The meeting is at 3pm", 1, 2, [1.0, 0.0, 0.0, 0.0]) }).unwrap() {
        (id, Unique::Written(p)) => {
            p.wait().unwrap();
            id
        }
        _ => panic!("the first is written"),
    };
    let user = NewMemory { terms: vec!["tag:work".into()], ..mem("The meeting is at 3pm", 0, 3, [1.0, 0.0, 0.0, 0.0]) };
    assert!(matches!(s.write_unique(&user).unwrap(), (i, Unique::Raised) if i == id));
    let body = s.current(id).unwrap().unwrap().2.body;
    assert_eq!(body.sources, None);
    let k = body.keywords.unwrap();
    assert!(k.contains(&"tag:work".to_string()) && k.contains(&"meeting".to_string()), "{k:?}");
    s.delete(src).unwrap();
    s.sleep(&varvo_core::Keep).unwrap();
    assert!(s.current(id).unwrap().is_some(), "the user's memory outlives the agent's source");
    drop(s);
    let _ = fs::remove_dir_all(root);
}
