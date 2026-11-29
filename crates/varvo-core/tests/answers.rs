//! The answer cache for a question put another way (SPEC "Answer cache"): served only when recall
//! finds exactly the memories the answer was made from, still unchanged, and the question means
//! nearly the same; never on closeness alone.

use varvo_core::format::*;
use varvo_core::{Judge, Manifest, NewMemory, Outcome, Store};

struct Contradicts;
impl Judge for Contradicts {
    fn judge(&self, _: &str, _: &str) -> Outcome {
        Outcome::Contradicts
    }
}

fn mem(text: &str, e: [f32; 4]) -> NewMemory {
    NewMemory { text: text.into(), embedding: e.to_vec(), trust: 3, provenance: r#"{"o":1}"#.into(), ..Default::default() }
}

#[test]
fn a_question_put_another_way_gets_the_answer_only_on_the_same_unchanged_memories() {
    let root = std::env::temp_dir().join(format!("varvo-answers-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let s = Store::create(&root, &Manifest::new("test-embed", 4, new_id(), 0)).unwrap();
    let ids = s.write_many(&[mem("Maya lives in Porto", [1.0, 0.0, 0.0, 0.0]), mem("Maya moved there in 2023", [0.9, 0.1, 0.0, 0.0])]).unwrap();
    let q = [0.8, 0.6, 0.0, 0.0]; // "Where does Maya live?"
    s.answer_put("Where does Maya live?", "m1", "In Porto.", &q, &ids).unwrap();

    let reworded = [0.78, 0.62, 0.05, 0.0]; // "Which city is Maya living in?", cosine about 0.998
    assert_eq!(s.answer_get_like("Which city is Maya living in?", &reworded, "m1", &ids).unwrap().as_deref(), Some("In Porto."));
    assert_eq!(s.answer_get_like("where does maya  LIVE?", &[0.0, 0.0, 1.0, 0.0], "m1", &ids).unwrap().as_deref(), Some("In Porto."), "the exact question needs no closeness");
    // the same memories, another question: its meaning is not close
    assert_eq!(s.answer_get_like("When did Maya move?", &[0.2, 0.1, 0.97, 0.0], "m1", &ids).unwrap(), None);
    // close in meaning, but recall finds other memories now
    assert_eq!(s.answer_get_like("Which city is Maya living in?", &reworded, "m1", &ids[..1]).unwrap(), None);
    // another model's answer is not this model's
    assert_eq!(s.answer_get_like("Which city is Maya living in?", &reworded, "m2", &ids).unwrap(), None);
    // a source changed since: no answer, however close
    s.rewrite_on_surprise(ids[0], &mem("Maya lives in Braga now", [0.0, 1.0, 0.0, 0.0]), &Contradicts).unwrap();
    assert_eq!(s.answer_get_like("Which city is Maya living in?", &reworded, "m1", &ids).unwrap(), None);
    let used = s.meter();
    assert!(used.counters.get("answer_cache_hits_similar").copied().unwrap_or(0) >= 1, "{:?}", used.counters);
    s.close().unwrap();
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn keeping_the_order_puts_the_last_contexts_memories_first() {
    let root = std::env::temp_dir().join(format!("varvo-keep-order-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let mut m = Manifest::new("test-embed", 4, new_id(), 0);
    m.recall.context_keep_order = true;
    let s = Store::create(&root, &m).unwrap();
    s.write_many(&[mem("alpha fact", [1.0, 0.0, 0.0, 0.0]), mem("beta fact", [0.9, 0.3, 0.0, 0.0]), mem("gamma fact", [0.0, 1.0, 0.0, 0.0])]).unwrap();
    let texts = |c: varvo_core::Context| c.fresh.into_iter().map(|h| h.text).collect::<Vec<_>>();
    let first = texts(s.assemble_context("alpha", &[1.0, 0.05, 0.0, 0.0], 4000).unwrap());
    assert_eq!(&first[..2], ["alpha fact", "beta fact"], "the first context, best first");
    // the next cue ranks gamma first, but alpha and beta were in the last context: they lead, as before
    let second = texts(s.assemble_context("gamma", &[0.2, 1.0, 0.0, 0.0], 4000).unwrap());
    let shared: Vec<&String> = second.iter().filter(|t| first.contains(t)).collect();
    assert_eq!(second[..shared.len()].iter().collect::<Vec<_>>(), shared, "shared memories first: {second:?}");
    assert_eq!(shared.iter().map(|t| first.iter().position(|f| f == *t).unwrap()).collect::<Vec<_>>(), (0..shared.len()).collect::<Vec<_>>(), "in the last context's order");
    s.close().unwrap();
    std::fs::remove_dir_all(&root).unwrap();
}
