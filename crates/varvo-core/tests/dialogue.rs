//! The Dialogue fade in a real sleep: a conversation memory keeps the user's words and half the
//! reply at level 1, only the user's words at level 2, and the archive keeps the whole round.

use varvo_core::format::*;
use varvo_core::{Dialogue, Manifest, NewMemory, Store};

const HOUR: i64 = 3_600_000_000;

#[test]
fn a_sleep_with_dialogue_fades_a_chat_round_to_the_users_words() {
    let root = std::env::temp_dir().join(format!("varvo-dialogue-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let mut m = Manifest::new("test-embed", 4, new_id(), 0);
    m.sleep.fade_batch = 1; // fade as soon as one is due
    let s = Store::create(&root, &m).unwrap();
    let round = "user: My sister Ana is visiting from Lisbon on June 3rd, she is vegetarian.\nassistant: How lovely! For a vegetarian guest you could try a chickpea curry, a mushroom risotto or a big mezze platter, and Lisbon visitors often enjoy a pastel de nata for dessert.";
    let (id, p) = s.write(&NewMemory { text: round.into(), embedding: vec![1.0, 0.0, 0.0, 0.0], trust: 3, provenance: r#"{"o":1}"#.into(), ..Default::default() }).unwrap();
    p.wait().unwrap();
    s.advance_agent_clock(10 * HOUR);
    assert_eq!(s.sleep(&Dialogue).unwrap().faded, 1);
    let one = s.current(id).unwrap().unwrap().2;
    assert_eq!(one.level, 1);
    let text = one.body.text.unwrap();
    assert!(text.starts_with("user: My sister Ana is visiting from Lisbon on June 3rd, she is vegetarian.\nassistant: How lovely!") && !text.contains("pastel"), "{text}");
    s.advance_agent_clock(60 * HOUR);
    s.sleep(&Dialogue).unwrap();
    let two = s.current(id).unwrap().unwrap().2;
    assert_eq!((two.level, two.body.text.as_deref()), (2, Some("user: My sister Ana is visiting from Lisbon on June 3rd, she is vegetarian.")));
    assert_eq!(s.recall_detail(id, Some(0)).unwrap().unwrap().body.text.as_deref(), Some(round), "the whole round in the archive");
    s.close().unwrap();
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_cue_that_asks_what_the_assistant_said_gets_the_whole_round() {
    use varvo_core::{asks_what_was_said, Form};
    for yes in ["What did you recommend for her dinner?", "Can you remind me what you suggested?", "You told me a recipe last week", "In our previous chat, which restaurant was it?", "What was the name of the hotel you mentioned?"] {
        assert!(asks_what_was_said(yes), "{yes}");
    }
    for no in ["Where does my sister live?", "What did I say about Ana?", "How many cats do I have?", "Did your sister call?", "What was the date of the trip?"] {
        assert!(!asks_what_was_said(no), "{no}");
    }
    let root = std::env::temp_dir().join(format!("varvo-dialogue-said-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let mut m = Manifest::new("test-embed", 4, new_id(), 0);
    m.sleep.fade_batch = 1;
    let s = Store::create(&root, &m).unwrap();
    let round = "user: My sister Ana is visiting from Lisbon, she is vegetarian.\nassistant: For a vegetarian guest try a chickpea curry or a mushroom risotto, and for dessert a pastel de nata.";
    let (id, p) = s.write(&NewMemory { text: round.into(), embedding: vec![1.0, 0.0, 0.0, 0.0], trust: 3, provenance: r#"{"o":1}"#.into(), ..Default::default() }).unwrap();
    p.wait().unwrap();
    s.advance_agent_clock(70 * HOUR);
    s.sleep(&Dialogue).unwrap();
    s.sleep(&Dialogue).unwrap();
    assert_eq!(s.current(id).unwrap().unwrap().2.level, 2);
    let plain = s.assemble_context("Ana visiting, vegetarian", &[1.0, 0.0, 0.0, 0.0], 4000).unwrap();
    assert_eq!((plain.fresh[0].text.as_str(), plain.forms[0]), ("user: My sister Ana is visiting from Lisbon, she is vegetarian.", Form::Short));
    let asked = s.assemble_context("what dessert did you recommend for Ana?", &[1.0, 0.0, 0.0, 0.0], 4000).unwrap();
    assert_eq!((asked.fresh[0].text.as_str(), asked.forms[0]), (round, Form::Full), "the assistant's words, from the archive");
    s.close().unwrap();
    std::fs::remove_dir_all(root).unwrap();
}
