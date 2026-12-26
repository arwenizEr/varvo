//! Keyed facts (SPEC "Keyed facts"): a fact written with a key replaces the memory holding that
//! key, with no judge; the same text is an access; a less trusted source only leaves a note; the key
//! survives a rebuild, a judged rewrite, and is freed by a delete.

use varvo_core::format::*;
use varvo_core::{Judge, Keyed, Manifest, NewMemory, Outcome, Store, Truncate};
use std::fs;

fn scratch(name: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-keyed-{name}-{}", std::process::id()));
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
    assert_eq!(s.replaced_version(id).unwrap().unwrap().body.text.as_deref(), Some("Maya lives in Lisbon"), "what it said before");
    // a web page may not replace what the user said: a note, unchanged
    assert_eq!(s.write_keyed("Maya | city", &fact("Maya lives in Madrid", e, 0)).unwrap(), (id, Keyed::Noted));
    assert_eq!(s.current(id).unwrap().unwrap().2.body.text.as_deref(), Some("Maya lives in Porto"));
    // another key is another memory
    let (other, w) = s.write_keyed("Maya | employer", &fact("Maya works at a bakery", [0.0, 1.0, 0.0, 0.0], 3)).unwrap();
    assert!(w == Keyed::Written && other != id);
    assert!(s.replaced_version(other).unwrap().is_none(), "a first version replaced nothing");
    // a judged rewrite keeps the key
    s.rewrite_on_surprise(id, &fact("Maya moved to Faro", [0.0, 0.0, 1.0, 0.0], 3), &Contradicts).unwrap();
    assert_eq!(s.write_keyed("Maya | city", &fact("Maya lives in Braga", e, 3)).unwrap(), (id, Keyed::Replaced));
    s.close().unwrap();

    // the key is found again after the locator is rebuilt from the records
    fs::remove_file(root.join("locator.vv")).unwrap();
    let s = Store::open(&root).unwrap();
    assert_eq!(s.write_keyed("Maya | city", &fact("Maya lives in Coimbra", e, 3)).unwrap(), (id, Keyed::Replaced));
    assert_eq!(s.replaced_version(id).unwrap().unwrap().body.text.as_deref(), Some("Maya lives in Braga"), "found from the rebuilt locator");
    // deleted, the key is free again
    s.delete(id).unwrap();
    s.sleep(&Truncate).unwrap();
    let (new, w) = s.write_keyed("Maya | city", &fact("Maya lives in Évora", e, 3)).unwrap();
    assert!(w == Keyed::Written && new != id);
    s.close().unwrap();
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_key_written_a_little_differently_finds_the_same_fact_and_terms_survive_a_rewrite() {
    let root = scratch("fuzzy");
    let s = Store::create(&root, &Manifest::new("test-embed", 4, new_id(), 0)).unwrap();
    let e = [0.0, 1.0, 0.0, 0.0];
    let (id, _) = s.write_keyed("Hines Ward | position", &fact("Hines Ward plays the position of wide receiver", e, 3)).unwrap();
    // the property's words held by the other's: the same key
    assert_eq!(s.write_keyed("hines ward | position played", &fact("Hines Ward plays the position of cornerback", e, 3)).unwrap(), (id, Keyed::Replaced));
    // another property of the subject, or the same property of another subject: other facts
    let (team, w) = s.write_keyed("Hines Ward | team", &fact("Hines Ward plays for the Steelers", e, 3)).unwrap();
    assert!(w == Keyed::Written && team != id);
    let (other, w) = s.write_keyed("Rogerio Ceni | position", &fact("Rogerio Ceni plays the position of goalkeeper", e, 3)).unwrap();
    assert!(w == Keyed::Written && other != id);
    let mut about: Vec<(String, String)> = s.facts_about("HINES ward").unwrap().into_iter().map(|(k, v)| (k, v.body.text.unwrap())).collect();
    about.sort();
    assert_eq!(about, [("hines ward | position".to_string(), "Hines Ward plays the position of cornerback".to_string()), ("hines ward | team".into(), "Hines Ward plays for the Steelers".into())], "the held key, not the new spelling");
    // a judged rewrite keeps the terms the memory was found by: its key, and a scope
    s.rewrite_on_surprise(team, &fact("Hines Ward retired from the Steelers", [0.0, 0.0, 1.0, 0.0], 3), &Contradicts).unwrap();
    assert_eq!(s.facts_about("hines ward").unwrap().len(), 2);
    let (scoped, p) = s.write(&NewMemory { terms: vec![varvo_core::scope_term("billing")], ..fact("Invoices go out on the 3rd", [0.5, 0.5, 0.0, 0.0], 3) }).unwrap();
    p.wait().unwrap();
    s.rewrite_on_surprise(scoped, &fact("Invoices go out on the 5th", [0.0, 0.5, 0.5, 0.0], 3), &Contradicts).unwrap();
    assert!(s.brief_sources("billing").unwrap().iter().any(|(id, _)| *id == scoped), "still in its scope");
    s.close().unwrap();
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn the_walk_follows_a_chain_of_keyed_facts() {
    let root = scratch("walk");
    let s = Store::create(&root, &Manifest::new("test-embed", 4, new_id(), 0)).unwrap();
    let e = [0.3, 0.3, 0.3, 0.3];
    for (key, text) in [
        ("Our Mutual Friend | author", "The author of Our Mutual Friend is Charles Darwin."),
        ("Charles Darwin | spouse", "Charles Darwin is married to Amala Paul."),
        ("Amala Paul | citizenship", "Amala Paul is a citizen of Belgium."),
        ("Belgium | capital", "The capital of Belgium is Brussels."),
        ("Thomas Kyd | city of birth", "Thomas Kyd was born in the city of Leeds."),
    ] {
        s.write_keyed(key, &fact(text, e, 3)).unwrap();
    }
    let texts = |hops| -> Vec<String> { s.facts_named_in(&["The author of Our Mutual Friend is Charles Darwin.".into()], hops).unwrap().into_iter().map(|(_, v)| v.body.text.unwrap()).collect() };
    let two = texts(2);
    assert!(two.contains(&"Charles Darwin is married to Amala Paul.".to_string()) && two.contains(&"Amala Paul is a citizen of Belgium.".to_string()), "{two:?}");
    assert!(!two.iter().any(|t| t.contains("Brussels") || t.contains("Leeds")), "three hops away, or not named: {two:?}");
    assert!(texts(3).iter().any(|t| t.contains("Brussels")), "a third hop reaches it");
    assert!(texts(1).iter().all(|t| !t.contains("Belgium")), "one hop stops at the spouse");
    s.close().unwrap();
    fs::remove_dir_all(root).unwrap();
}

/// The walk after the store is closed and opened again: its subjects are then in words.vv, not RAM.
#[test]
fn the_walk_finds_subjects_after_a_reopen() {
    let root = scratch("walk-reopen");
    let s = Store::create(&root, &Manifest::new("test-embed", 4, new_id(), 0)).unwrap();
    s.write_keyed("Our Mutual Friend | author", &fact("The author of Our Mutual Friend is Charles Darwin.", [1.0, 0.0, 0.0, 0.0], 3)).unwrap();
    s.write_keyed("Charles Darwin | spouse", &fact("Charles Darwin is married to Amala Paul.", [0.0, 1.0, 0.0, 0.0], 3)).unwrap();
    s.close().unwrap();
    let s = Store::open(&root).unwrap();
    assert_eq!(s.subjects_named_in("The author of Our Mutual Friend is Charles Darwin.", Some("our mutual friend")), ["charles darwin"]);
    let walked: Vec<String> = s.facts_named_in(&["The author of Our Mutual Friend is Charles Darwin.".into()], 2).unwrap().into_iter().map(|(_, v)| v.body.text.unwrap()).collect();
    assert!(walked.contains(&"Charles Darwin is married to Amala Paul.".to_string()), "{walked:?}");
    s.close().unwrap();
    fs::remove_dir_all(root).unwrap();
}

/// A subject held as its key wrote it without punctuation ("ford fseries") is named by a text that
/// writes it with punctuation; a quote mark of any kind is not part of a name.
#[test]
fn the_walk_matches_subjects_written_with_or_without_punctuation() {
    let root = scratch("walk-folded");
    let s = Store::create(&root, &Manifest::new("test-embed", 4, new_id(), 0)).unwrap();
    s.write_keyed("ford fseries | maker", &fact("The company that produced Ford F-Series is Ford Motor Company.", [1.0, 0.0, 0.0, 0.0], 3)).unwrap();
    s.write_keyed("Ford Motor Company | founder", &fact("Ford Motor Company was founded by Henry Ford.", [0.0, 0.0, 1.0, 0.0], 3)).unwrap();
    s.write_keyed("Blood on the Tracks | performer", &fact("Blood on the Tracks was performed by Bob Dylan.", [0.0, 1.0, 0.0, 0.0], 3)).unwrap();
    s.write_keyed("Zoë's Café | owner", &fact("Zoë's Café is owned by Zoë Marlowe.", [0.0, 0.0, 0.0, 1.0], 3)).unwrap();
    let q = "Who founded the maker of the Ford F-Series, who performed \"Blood on the Tracks\", and who owns «Zoë's Café»?";
    let mut named = s.subjects_named_in(q, None);
    named.sort();
    assert_eq!(named, ["blood on the tracks", "ford fseries", "zoë's café"]);
    let walked: Vec<String> = s.facts_named_in(&[q.into()], 2).unwrap().into_iter().map(|(_, v)| v.body.text.unwrap()).collect();
    assert!(walked.contains(&"Ford Motor Company was founded by Henry Ford.".to_string()), "the second hop, from the folded subject's fact: {walked:?}");
    assert_eq!(s.subjects_named_in("Ford Motor Company was founded by Henry Ford.", Some("ford motor company")), Vec::<String>::new(), "its own subject is not followed");
    s.close().unwrap();
    fs::remove_dir_all(root).unwrap();
}

/// Past 3 facts a subject holds, the walk takes those the question asks about; a key keeps its
/// subject as written, so "The Who" is not named by a question that only asks "who".
#[test]
fn the_walk_takes_the_facts_the_question_asks_about() {
    let root = scratch("walk-asked");
    let s = Store::create(&root, &Manifest::new("test-embed", 4, new_id(), 0)).unwrap();
    let e = |i: usize| { let mut v = [0.1f32; 4]; v[i % 4] = 1.0; v };
    s.write_keyed("Fernando Lugo | citizen of", &fact("Fernando Lugo is a citizen of the United Kingdom.", e(0), 3)).unwrap();
    for (i, (p, t)) in [("capital", "The capital of the United Kingdom is London."), ("official language", "The official language of the United Kingdom is English."), ("head of state", "The head of state of the United Kingdom is Charles III."), ("continent", "The United Kingdom is located in the continent of Europe.")].into_iter().enumerate() {
        s.write_keyed(&format!("United Kingdom | {p}"), &fact(t, e(i + 1), 3)).unwrap();
    }
    s.write_keyed("The Who | city of founding", &fact("The Who was founded in the city of London.", e(2), 3)).unwrap();
    let q = "To which continent does Fernando Lugo belong, by who he is a citizen of?";
    let walked: Vec<String> = s.facts_named_in(&[q.into()], 2).unwrap().into_iter().map(|(_, v)| v.body.text.unwrap()).collect();
    assert!(walked.contains(&"The United Kingdom is located in the continent of Europe.".to_string()), "{walked:?}");
    assert!(!walked.iter().any(|t| t.contains("The Who")), "{walked:?}");
    assert_eq!(walked.len(), 4, "Lugo's fact and 3 of the country's: {walked:?}");
    s.close().unwrap();
    fs::remove_dir_all(root).unwrap();
}

/// key_held says which held key a write would replace: the key itself, or the same subject's key
/// whose property words hold the new one's or are held by them; nothing else is guessed (a caller
/// with a model resolves the rest, `varvo.facts.resolve_key`).
#[test]
fn key_held_names_the_key_a_write_would_replace() {
    let root = scratch("key-held");
    let s = Store::create(&root, &Manifest::new("test-embed", 4, new_id(), 0)).unwrap();
    s.write_keyed("Hey Jude | performed by", &fact("Hey Jude was performed by The Beatles.", [1.0, 0.2, 0.0, 0.0], 3)).unwrap();
    assert_eq!(s.key_held("hey jude |  Performed By").unwrap().as_deref(), Some("hey jude | performed by"));
    assert_eq!(s.key_held("hey jude | performed").unwrap().as_deref(), Some("hey jude | performed by"), "words held by the other's");
    assert_eq!(s.key_held("hey jude | performer").unwrap(), None, "another word: the caller's model decides");
    assert_eq!(s.key_held("let it be | performed by").unwrap(), None);
    s.close().unwrap();
    fs::remove_dir_all(root).unwrap();
}

/// A script written without spaces gives its character pairs as terms, others the same words as
/// before; the walk finds a subject inside such a word (SPEC #179).
#[test]
fn scripts_without_spaces_give_character_pairs_and_the_walk_finds_their_subjects() {
    use varvo_core::store::tokens;
    assert_eq!(tokens("罗马尼亚的首都"), ["罗马", "马尼", "尼亚", "亚的", "的首", "首都"]);
    assert_eq!(tokens("Nat King Cole的音乐 茶"), ["nat", "king", "cole", "的音", "音乐", "茶"]);
    assert_eq!(tokens("İstanbul'da yaşıyor, a b2 x"), ["istanbul", "da", "yaşıyor", "b2"], "other scripts: as before, İ lowercased to i");
    assert_eq!(tokens("東京タワーは333メートル"), ["東京", "京タ", "タワ", "ワー", "ーは", "333", "メー", "ート", "トル"]);
    let root = scratch("walk-unspaced");
    let s = Store::create(&root, &Manifest::new("test-embed", 4, new_id(), 0)).unwrap();
    s.write_keyed("《双城记》 | 作者", &fact("《双城记》的作者是查尔斯·狄更斯。", [1.0, 0.0, 0.0, 0.0], 3)).unwrap();
    s.write_keyed("查尔斯·狄更斯 | 国籍", &fact("查尔斯·狄更斯是英国公民。", [0.0, 1.0, 0.0, 0.0], 3)).unwrap();
    s.write_keyed("英国 | 首都", &fact("英国的首都是伦敦。", [0.0, 0.0, 1.0, 0.0], 3)).unwrap();
    let q = "《双城记》的作者是哪国公民？";
    assert!(s.subjects_named_in(q, None).contains(&"《双城记》".to_string()), "{:?}", s.subjects_named_in(q, None));
    let walked: Vec<String> = s.facts_named_in(&[q.into()], 3).unwrap().into_iter().map(|(_, v)| v.body.text.unwrap()).collect();
    assert!(walked.contains(&"查尔斯·狄更斯是英国公民。".to_string()) && walked.contains(&"英国的首都是伦敦。".to_string()), "{walked:?}");
    s.close().unwrap();
    fs::remove_dir_all(root).unwrap();
}

/// A name with an ending joined by an apostrophe is named by its part before it, the first or the
/// last (SPEC #181, #182); the
/// whole word is still tried, so "Zoë's Café" keeps its match.
#[test]
fn the_walk_names_a_subject_before_an_apostrophe() {
    let root = scratch("walk-apostrophe");
    let s = Store::create(&root, &Manifest::new("test-embed", 4, new_id(), 0)).unwrap();
    s.write_keyed("Blair Walsh | spor", &fact("Blair Walsh amerikan futbolu oynar.", [1.0, 0.0, 0.0, 0.0], 3)).unwrap();
    s.write_keyed("Nicolae Ceaușescu | eş", &fact("Nicolae Ceaușescu, Elena Ceaușescu ile evlidir.", [0.0, 1.0, 0.0, 0.0], 3)).unwrap();
    s.write_keyed("Zoë's Café | owner", &fact("Zoë's Café is owned by Zoë Marlowe.", [0.0, 0.0, 1.0, 0.0], 3)).unwrap();
    s.write_keyed("Mike D'Antoni | pozisyon", &fact("Mike D'Antoni, point guard pozisyonunu oynar.", [0.0, 0.0, 0.0, 1.0], 3)).unwrap();
    let mut named = s.subjects_named_in("Blair Walsh'ın sporu ve Nicolae Ceaușescu’nun eşi kim? Zoë's Café kimin? Mike D'Antoni'nin sporu?", None);
    named.sort();
    assert_eq!(named, ["blair walsh", "mike d'antoni", "nicolae ceaușescu", "zoë's café"]);
    s.close().unwrap();
    fs::remove_dir_all(root).unwrap();
}

/// A name ending in an abbreviation is held with its final dot, and the walk names it, mid-sentence,
/// at the end of a question or in quotes (SPEC #185); a plain name before a full stop still matches.
#[test]
fn the_walk_names_a_subject_ending_in_a_dot() {
    let root = scratch("walk-dot");
    let s = Store::create(&root, &Manifest::new("test-embed", 4, new_id(), 0)).unwrap();
    s.write_keyed("Aiginiakos F.C. | sport", &fact("Aiginiakos F.C. is associated with the sport of basketball.", [1.0, 0.0, 0.0, 0.0], 3)).unwrap();
    s.write_keyed("Born in the U.S.A. | performer", &fact("Born in the U.S.A. was performed by Bruce Springsteen.", [0.0, 1.0, 0.0, 0.0], 3)).unwrap();
    s.write_keyed("Paris | country", &fact("Paris is in France.", [0.0, 0.0, 1.0, 0.0], 3)).unwrap();
    let mut named = s.subjects_named_in("Which sport does Aiginiakos F.C. play? Who performed \"Born in the U.S.A.\"? I live in Paris.", None);
    named.sort();
    assert_eq!(named, ["aiginiakos f.c.", "born in the u.s.a.", "paris"]);
    assert_eq!(s.subjects_named_in("Who founded Aiginiakos F.C.?", None), ["aiginiakos f.c."]);
    s.close().unwrap();
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn writes_of_one_new_key_from_many_threads_make_one_memory() {
    let root = scratch("threads");
    let s = Store::create(&root, &Manifest::new("m", 4, new_id(), 0)).unwrap();
    let got: Vec<(Id, Keyed)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..8).map(|i| {
            let s = &s;
            sc.spawn(move || s.write_keyed("Ana | city", &fact(&format!("Ana lives in town {i}"), [1.0, 0.0, 0.0, 0.0], 3)).unwrap())
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(got.iter().all(|(id, _)| *id == got[0].0), "every write landed on the one memory holding the key");
    assert_eq!(got.iter().filter(|(_, w)| *w == Keyed::Written).count(), 1, "the key was created once");
    assert_eq!(s.facts_about("ana").unwrap().len(), 1);
    drop(s);
    let _ = fs::remove_dir_all(root);
}
