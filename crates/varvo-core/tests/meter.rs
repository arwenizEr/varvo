//! The meter (SPEC "Meter"): counters match a hand count with an owner and a guest, a gone
//! program's file is folded once even across a crash, and a tampered file is skipped.

use varvo_core::format::*;
use varvo_core::lookups::cache_key;
use varvo_core::{Manifest, MeterFile, NewMemory, RecallOpts, Store};
use std::fs;
use std::path::PathBuf;

const D: u16 = 4;

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-meter-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn mem(text: String, i: usize) -> NewMemory {
    let a = i as f32 * 0.37;
    NewMemory { text, embedding: vec![a.cos(), a.sin(), (i % 5) as f32 * 0.3, 0.2], trust: 3, provenance: r#"{"o":1}"#.into(), ..Default::default() }
}

fn n(s: &Store, k: &str) -> u64 {
    *s.meter().counters.get(k).unwrap_or(&0)
}

#[test]
fn counters_match_a_hand_count_with_an_owner_and_a_guest() {
    let root = scratch("count");
    let s = Store::create(&root, &Manifest::new("t", D, new_id(), 0)).unwrap();
    // every text is 12 characters: 3 tokens at characters / 4
    s.write_many(&(0..100).map(|i| mem(format!("memory {i:05}"), i)).collect::<Vec<_>>()).unwrap();
    let mut returned = 0;
    for i in 0..100 {
        returned += s.recall("memory", &mem(String::new(), i).embedding, RecallOpts { k: 3, probe: None, meaning_weight: None }).unwrap().len() as u64;
    }
    assert_eq!((n(&s, "recalls"), n(&s, "hits_returned"), n(&s, "tokens_returned")), (100, returned, 3 * returned));

    // caches: a miss, then a hit; an answer: a hit, then a miss once its source changed
    assert!(s.cache_get("weather", "{}").unwrap().is_none());
    let (_, p) = s.write(&NewMemory { class: CLASS_CACHE, cache_key: Some(cache_key("weather", "{}")), ..mem("sunny".into(), 1) }).unwrap();
    p.wait().unwrap();
    assert!(s.cache_get("weather", "{}").unwrap().is_some());
    let (src, p) = s.write(&mem("source fact".into(), 2)).unwrap();
    p.wait().unwrap();
    s.answer_put("q?", "m", "a.", &mem(String::new(), 3).embedding, &[src]).unwrap();
    assert!(s.answer_get("q?", "m", None).unwrap().is_some());
    s.delete(src).unwrap();
    assert!(s.answer_get("q?", "m", None).unwrap().is_none());
    assert_eq!([n(&s, "tool_cache_misses"), n(&s, "tool_cache_hits"), n(&s, "answer_cache_hits"), n(&s, "answer_cache_misses")], [1, 1, 1, 1]);

    // the same stable part twice is one reuse
    for _ in 0..2 {
        s.assemble_context("memory", &mem(String::new(), 5).embedding, 200).unwrap();
    }
    assert_eq!((n(&s, "contexts"), n(&s, "stable_prefix_reused")), (2, 1));

    // a guest counts in its own file; both are summed
    let recalls = n(&s, "recalls");
    let g = Store::join(&root).unwrap();
    for i in 0..10 {
        g.recall("memory", &mem(String::new(), i).embedding, RecallOpts { k: 1, probe: None, meaning_weight: None }).unwrap();
    }
    g.flush().unwrap();
    assert_eq!(n(&s, "recalls"), recalls + 10);
    assert_eq!(fs::read_dir(root.join("meter")).unwrap().filter(|e| e.as_ref().unwrap().path().extension().is_some_and(|x| x == "json")).count(), 2);

    // its program gone, the owner folds the guest's file into folded.json once
    drop(g);
    s.sleep(&varvo_core::Keep).unwrap();
    assert!(root.join("meter/folded.json").exists());
    assert_eq!(n(&s, "recalls"), recalls + 10, "folded, not lost or doubled");
    s.sleep(&varvo_core::Keep).unwrap();
    assert_eq!(n(&s, "recalls"), recalls + 10, "and not folded again");

    // with a tokenizer of the caller's, tokens are its count and the file says so
    s.set_tokenizer(Some(Box::new(|t: &str| t.split_whitespace().count())));
    let before = n(&s, "tokens_returned");
    let hits = s.recall("memory", &mem(String::new(), 0).embedding, RecallOpts { k: 2, probe: None, meaning_weight: None }).unwrap().len() as u64;
    assert_eq!(n(&s, "tokens_returned"), before + 2 * hits);
    assert!(s.meter().tokenizers.contains(&"caller".to_string()));
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_crash_mid_fold_counts_nothing_twice_and_a_tampered_file_is_skipped() {
    let root = scratch("fold");
    let s = Store::create(&root, &Manifest::new("t", D, new_id(), 0)).unwrap();
    s.flush().unwrap();
    let dir = root.join("meter");
    let file = |name: &str, recalls: u64, folded: Vec<String>| {
        let m = MeterFile { program: name.into(), tokenizer: "chars/4".into(), counters: [("recalls".to_string(), recalls)].into(), folded, ..Default::default() };
        fs::write(dir.join(format!("{name}.json")), m.encode()).unwrap();
    };
    let base = n(&s, "recalls");
    // a crash after folded.json took program "gone" in, before its file was deleted
    file("gone", 7, vec![]);
    fs::write(dir.join("gone.lock"), b"").unwrap();
    file("folded", 7, vec!["gone".into()]);
    assert_eq!(n(&s, "recalls"), base + 14, "before the fold the leftover is counted twice");
    s.sleep(&varvo_core::Keep).unwrap();
    assert_eq!(n(&s, "recalls"), base + 7, "the fold deletes it without adding it again");
    assert!(!dir.join("gone.json").exists() && !dir.join("gone.lock").exists());

    // a file whose counters were edited fails its CRC and is skipped
    let mut m = MeterFile::decode(&fs::read(dir.join("folded.json")).unwrap()).unwrap();
    let mut text = m.encode();
    m.counters.insert("recalls".into(), 7000);
    text = text.replace("\"recalls\":7", "\"recalls\":7000");
    fs::write(dir.join("folded.json"), &text).unwrap();
    assert!(MeterFile::decode(text.as_bytes()).is_none());
    assert_eq!(n(&s, "recalls"), base);
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

/// Writes, deletes, sleeps and the two latency histograms are counted, and the Prometheus text
/// holds them with cumulative buckets, in seconds, and the gauges (SPEC #201).
#[test]
fn latencies_and_counts_reach_the_prometheus_text() {
    let root = scratch("prom");
    let s = Store::create(&root, &Manifest::new("t", D, new_id(), 0)).unwrap();
    let ids = s.write_many(&(0..5).map(|i| mem(format!("memory {i}"), i)).collect::<Vec<_>>()).unwrap();
    for i in 0..3 {
        s.recall("memory", &mem(String::new(), i).embedding, RecallOpts { k: 2, probe: None, meaning_weight: None }).unwrap();
    }
    s.delete(ids[0]).unwrap();
    s.sleep(&varvo_core::Keep).unwrap();
    assert_eq!((n(&s, "memories_written"), n(&s, "memories_deleted"), n(&s, "sleeps")), (5, 1, 1));
    let buckets: u64 = s.meter().counters.iter().filter(|(k, _)| k.starts_with("recall_us_le_")).map(|(_, v)| v).sum();
    assert_eq!(buckets, 3, "each recall in one bucket");
    let text = s.metrics().unwrap();
    for line in ["varvo_recalls_total 3", "varvo_memories_written_total 5", "varvo_recall_seconds_bucket{le=\"+Inf\"} 3", "varvo_recall_seconds_count 3", "varvo_sleep_seconds_count 1", "varvo_memories 4", "# TYPE varvo_recall_seconds histogram"] {
        assert!(text.lines().any(|l| l == line), "{line:?} missing from:\n{text}");
    }
    assert!(!text.contains("recall_us_"), "histogram counters appear only as the histogram");
    // cumulative: never decreasing, and every sample line is `name{labels} value`
    let mut last = 0u64;
    for l in text.lines().filter(|l| l.starts_with("varvo_recall_seconds_bucket")) {
        let v: u64 = l.rsplit(' ').next().unwrap().parse().unwrap();
        assert!(v >= last, "{l}");
        last = v;
    }
    assert!(text.lines().filter(|l| !l.starts_with('#')).all(|l| l.split(' ').count() == 2 && l.starts_with("varvo_")));
    drop(s);
    let _ = fs::remove_dir_all(root);
}
