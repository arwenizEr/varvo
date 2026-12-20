//! Memories that stand for a file (SPEC "Media"): the media field, the kind term, recall by kind
//! once the clusters near a text cue hold only texts, and exact text with pictures sharing a caption.

use std::fs;
use std::path::PathBuf;
use varvo_core::format::*;
use varvo_core::{Filter, Manifest, NewMemory, RecallOpts, Store, Truncate};

const D: u16 = 16;

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-media-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn unit(v: Vec<f32>) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter().map(|x| x / n).collect()
}

/// A direction among the first eight numbers: what a text is about (seeded, spread evenly).
fn about(i: usize) -> Vec<f32> {
    let mut x = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    unit((0..8).map(|_| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % 2001) as f32 / 1000.0 - 1.0
    }).collect())
}

fn text(i: usize) -> Vec<f32> {
    unit(about(i).into_iter().chain([0.0; 8]).collect())
}

/// A picture of what `about(i)` describes, far off in the last eight numbers, as a model that
/// puts text and pictures in one space keeps them apart.
fn picture(i: usize) -> Vec<f32> {
    unit(about(i).into_iter().map(|x| 0.3 * x).chain([0.35; 8]).collect())
}

fn media(i: usize) -> Option<String> {
    Some(format!(r#"{{"type":"image/jpeg","uri":"photos/{i}.jpg"}}"#))
}

fn mem(t: &str, e: Vec<f32>, media: Option<String>) -> NewMemory {
    NewMemory { text: t.into(), embedding: e, trust: 3, provenance: r#"{"origin":"test"}"#.into(), media, ..Default::default() }
}

const IMAGES: usize = 200;

fn store(root: &PathBuf) -> Store {
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    (m.clusters.target_records, m.clusters.split_at, m.clusters.merge_below, m.clusters.probe, m.recall.strength_weight) = (32, 64, 2, 2, 0.0);
    m.embedding.rotation = Some(1); // one seed: the same recalls every run (SPEC #186)
    let s = Store::create(root, &m).unwrap();
    let mut ms: Vec<NewMemory> = (0..IMAGES).map(|i| mem(&format!("photo {i}"), picture(i), media(i))).collect();
    ms.extend((0..3000).map(|i| mem(&format!("note {i}"), text(IMAGES + i), None)));
    s.write_many(&ms).unwrap();
    s.sleep(&Truncate).unwrap(); // splits into many clusters
    s
}

fn image_no(s: &Store, id: Id) -> Option<usize> {
    let (_, _, v) = s.current(id).unwrap()?;
    v.body.media.as_deref()?.split("photos/").nth(1)?.split('.').next()?.parse().ok()
}

fn found(s: &Store, filter: &Filter, probe: Option<usize>) -> usize {
    let o = RecallOpts { k: 1, probe, meaning_weight: Some(1.0) };
    (0..IMAGES).filter(|&i| s.recall_with("", &text(i), o, filter, None).unwrap().first().and_then(|h| image_no(s, h.memory_id)) == Some(i)).count()
}

#[test]
fn a_text_cue_recalls_its_picture_by_kind() {
    let root = scratch("kind");
    let s = store(&root);
    assert!(s.cluster_count() > 20, "the test needs the clusters near a text cue to hold texts");
    let images = Filter { kinds: Some(vec!["image".into()]), ..Default::default() };
    let (by_kind, every) = (found(&s, &images, None), found(&s, &images, Some(10_000)));
    // as many as reading every cluster, give or take the 4-bit rows' near ties
    assert!(by_kind >= IMAGES * 3 / 4 && by_kind + IMAGES / 50 >= every, "{by_kind} of {IMAGES}, {every} reading every cluster");
    // without the kind, a text cue recalls texts: they are all nearer than any picture
    let o = RecallOpts { k: 10, probe: None, meaning_weight: Some(1.0) };
    assert!(s.recall(&"", &text(3), o).unwrap().iter().all(|h| image_no(&s, h.memory_id).is_none()));
    let texts = Filter { kinds: Some(vec!["text".into()]), ..Default::default() };
    assert!(s.recall_with("", &picture(3), o, &texts, None).unwrap().iter().all(|h| image_no(&s, h.memory_id).is_none()));
    s.close().unwrap();
    // the kind term is derived from the records: it comes back when the indexes are rebuilt
    for f in ["locator.vv", "words.vv", "places.vv"] {
        let _ = fs::remove_file(root.join(f));
    }
    let s = Store::open(&root).unwrap();
    assert!(found(&s, &images, None) + IMAGES / 50 >= by_kind, "the kind's clusters found again from the records");
    s.close().unwrap();
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn media_is_checked_kept_and_never_a_text_duplicate() {
    let root = scratch("checks");
    let s = Store::create(&root, &Manifest::new("test-embed", D, new_id(), 0)).unwrap();
    for bad in ["not json", r#"{"uri":"a.png"}"#, r#"{"type":"png","uri":"a.png"}"#, r#"{"type":"image/png"}"#, r#"{"type":"image/png","uri":""}"#] {
        assert!(s.write(&mem("x", picture(1), Some(bad.into()))).is_err(), "{bad}");
    }
    // two pictures sharing a caption stay two memories; a text with that caption is a third
    let (a, _) = s.write_unique(&mem("a photo", picture(1), media(1))).unwrap();
    let (b, _) = s.write_unique(&mem("a photo", picture(2), media(2))).unwrap();
    let (c, _) = s.write_unique(&mem("a photo", text(1), None)).unwrap();
    s.flush().unwrap();
    assert!(a != b && b != c && a != c);
    let (again, _) = s.write_unique(&mem("a photo", picture(1), media(1))).unwrap();
    assert_eq!(again, a, "the same picture and caption is the same memory");
    // the text's embedding is reused, never a picture's
    let reused = s.embedding_for("a photo").unwrap().unwrap();
    let dot: f32 = reused.iter().zip(text(1)).map(|(x, y)| x * y).sum();
    assert!(dot > 0.99);
    let (_, _, v) = s.current(a).unwrap().unwrap();
    assert_eq!(v.body.media, media(1));
    s.close().unwrap();
    let _ = fs::remove_dir_all(&root);
}

