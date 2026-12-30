//! Routing, k-means bulk load, recall, pointers, BM25 and fusion.

use varvo_core::format::*;
use varvo_core::{Error, Manifest, NewMemory, RecallOpts, Store};
use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;

const D: usize = 16;

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-recall-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn store(name: &str, target: u32, margin: f64) -> (Store, PathBuf) {
    let root = scratch(name);
    let mut m = Manifest::new("test-embed", D as u16, new_id(), 0);
    m.clusters.target_records = target;
    m.clusters.boundary_margin = margin;
    m.recall.strength_weight = 0.0; // these tests compare against exact search by meaning
    // exact search here runs over the original float32 vectors; int8 rounds the stored ones
    // more than float16, so a near tie can swap. Routing, not encoding, is what is tested.
    m.embedding.encoding = "float16".into();
    (Store::create(&root, &m).unwrap(), root)
}

/// 20 topics; each memory is its topic direction plus noise, unit length.
fn vector(i: usize) -> Vec<f32> {
    let mut s = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut noise = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s % 2000) as f32 / 1000.0 - 1.0
    };
    let topic = i % 20;
    let v: Vec<f32> = (0..D).map(|j| if j == topic % D { 3.0 } else if j == (topic * 7 + 3) % D { 1.5 } else { 0.0 } + noise()).collect();
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.into_iter().map(|x| x / n).collect()
}

fn mem(i: usize, text: String) -> NewMemory {
    NewMemory { text, embedding: vector(i), class: 0, source_kind: 0, trust: 3, importance: 0, provenance: r#"{"origin":"test"}"#.into(), session_no: 0, keep: Vec::new(), cache_key: None, links: Vec::new(), entities: Vec::new(), sources: Vec::new(), terms: Vec::new(), ttl_seconds: None, media: None }
}

fn opts(k: usize, probe: usize, w: f64) -> RecallOpts {
    RecallOpts { k, probe: Some(probe), meaning_weight: Some(w) }
}

/// Exact top k by cosine over the float16 vectors the store keeps.
fn exact(q: &[f32], n: usize, k: usize) -> HashSet<usize> {
    let mut s: Vec<(usize, f32)> = (0..n).map(|i| (i, Embedding::from_f32_f16(&vector(i)).to_f32().iter().zip(q).map(|(a, b)| a * b).sum())).collect();
    s.sort_by(|a, b| b.1.total_cmp(&a.1));
    s.into_iter().take(k).map(|(i, _)| i).collect()
}

#[test]
fn bulk_load_makes_clusters_and_full_probe_matches_exact_search() {
    let (s, root) = store("bulk", 32, 0.0);
    let n = 2000;
    let ids = s.write_many(&(0..n).map(|i| mem(i, format!("memory {i}"))).collect::<Vec<_>>()).unwrap();
    s.flush().unwrap();
    let k = n.div_ceil(32);
    assert_eq!(s.clusters().len(), k);
    assert!(s.clusters().iter().all(|c| c.live > 0), "every k-means cluster got members");
    let index_of: std::collections::HashMap<Id, usize> = ids.iter().enumerate().map(|(i, id)| (*id, i)).collect();
    let (mut got, mut partial) = (0, 0);
    for qi in (0..n).step_by(97) {
        let q = vector(qi + 100_000);
        let want = exact(&q, n, 10);
        let hits = s.recall("", &q, opts(10, k, 1.0)).unwrap();
        got += hits.iter().filter(|h| want.contains(&index_of[&h.memory_id])).count();
        partial += s.recall("", &q, opts(10, 6, 1.0)).unwrap().iter().filter(|h| want.contains(&index_of[&h.memory_id])).count();
    }
    let total = n.div_ceil(97) * 10;
    assert_eq!(got, total, "probing every cluster is exact search");
    assert!(partial as f64 / total as f64 > 0.8, "6 of {k} clusters found {partial}/{total}");
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn keyword_ranking_finds_rare_words_and_fusion_mixes_both() {
    let (s, root) = store("bm25", 512, 0.0);
    for i in 0..300 {
        let _ = s.write(&mem(i, format!("ordinary note number {i}"))).unwrap();
    }
    let rare = s.write(&mem(7, "the access code is zebra42".into())).unwrap().0;
    s.flush().unwrap();
    let q = vector(13);
    assert_eq!(s.recall("what is the zebra42 code", &q, opts(5, 12, 0.0)).unwrap()[0].memory_id, rare);
    let meaning = s.recall("what is the zebra42 code", &q, opts(5, 12, 1.0)).unwrap();
    assert!(meaning.iter().all(|h| h.memory_id != rare), "rare text is far from the cue in meaning");
    let fused = s.recall("what is the zebra42 code", &q, opts(5, 12, 0.5)).unwrap();
    assert!(fused.iter().any(|h| h.memory_id == rare) && fused.iter().any(|h| h.memory_id == meaning[0].memory_id));
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn pointers_lead_home_and_each_memory_is_returned_once() {
    let (s, root) = store("ptr", 32, 2.0); // margin 2: every memory also gets a pointer
    let n = 1000;
    s.write_many(&(0..n).map(|i| mem(i, format!("m{i}"))).collect::<Vec<_>>()).unwrap();
    s.flush().unwrap(); // pointers are not waited for
    assert!(s.clusters().iter().flat_map(|c| c.index.entries.values()).filter(|e| e.pointer).count() >= n * 9 / 10);
    for probe in [1, 3, 40] {
        let hits = s.recall("", &vector(5), opts(20, probe, 1.0)).unwrap();
        assert_eq!(hits.len(), 20);
        assert_eq!(hits.iter().map(|h| h.memory_id).collect::<HashSet<_>>().len(), 20, "no duplicates at probe {probe}");
        assert!(hits.iter().all(|h| h.text.starts_with('m')), "texts come from home records");
    }
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_bare_pointer_not_yet_in_a_vectors_file_is_scored_from_its_home() {
    let (s, root) = store("bare", 32, 0.0); // no pointers but the one below
    let ids: Vec<Id> = s.write_many(&(0..200).map(|i| mem(i, format!("m{i}"))).collect::<Vec<_>>()).unwrap();
    s.close().unwrap(); // every cluster's vectors file saved
    let s = Store::open(&root).unwrap();
    let cs = s.clusters();
    let home = |id: &Id| cs.iter().find(|c| c.index.entries.get(id).is_some_and(|e| !e.pointer)).unwrap().no;
    // the cluster a probe of 1 reads for this cue, and a memory living elsewhere, pointed at from there
    let q = vector(12);
    let c = home(&s.recall("", &q, opts(1, 1, 1.0)).unwrap()[0].memory_id);
    let i = (0..200).find(|&i| home(&ids[i]) != c).unwrap();
    let (x, h) = (ids[i], home(&ids[i]));
    s.append_unchecked(c, Record::Small(SmallRecord { source_kind: 4, trust: 3, memory_id: x, time: 0, body: SmallBody::Pointer { home_cluster: h, embedding: None } })).wait().unwrap();
    let hits = s.recall("", &q, opts(200, 1, 1.0)).unwrap();
    let hit = hits.iter().find(|h| h.memory_id == x).expect("found through the pointer");
    let exact: f32 = vector(i).iter().zip(&q).map(|(a, b)| a * b).sum();
    assert!((hit.similarity - exact).abs() < 0.01, "{} against {exact}", hit.similarity);
    assert_eq!(hit.text, format!("m{i}"));
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn deleted_memories_are_not_returned_and_recall_survives_reopen() {
    let (s, root) = store("delete", 512, 0.0);
    let ids: Vec<Id> = (0..50).map(|i| s.write(&mem(i, format!("fact {i}"))).unwrap().0).collect();
    let tomb = SmallRecord { source_kind: 0, trust: 3, memory_id: ids[0], time: 0, body: SmallBody::Tombstone { pointer_only: false } };
    s.append_unchecked(1, Record::Small(tomb)).wait().unwrap();
    let before = s.recall("fact", &vector(0), opts(50, 12, 0.5)).unwrap();
    assert_eq!(before.len(), 49);
    assert!(before.iter().all(|h| h.memory_id != ids[0] && h.trust == 3));
    s.close().unwrap();
    let s = Store::open(&root).unwrap();
    assert_eq!(s.recall("fact", &vector(0), opts(50, 12, 0.5)).unwrap(), before);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn bad_input_is_refused_before_anything_is_written() {
    let (s, root) = store("bad", 512, 0.0);
    let mut m = mem(0, "x".into());
    m.trust = 4;
    assert!(matches!(s.write(&m), Err(Error::BadInput(_))));
    m.trust = 3;
    m.embedding.pop();
    assert!(matches!(s.write(&m), Err(Error::BadInput(_))));
    assert!(matches!(s.recall("", &[0.0; 3], opts(1, 1, 1.0)), Err(Error::BadInput(_))));
    assert_eq!(s.clusters().len(), 0);
    fs::remove_dir_all(&root).unwrap();
}
