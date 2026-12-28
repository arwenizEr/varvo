//! Recall quality that must not drop: a change to placement, quantization, probing or scoring that
//! finds fewer of the right memories fails here, with no model and no download. The floors are the
//! values measured when they were set, less a margin (docs/BENCHMARKS.md, "Recall quality gates").

use varvo_core::format::*;
use varvo_core::{Keep, Manifest, NewMemory, RecallOpts, Store};
use std::collections::HashSet;
use std::fs;

const D: usize = 128;
const N: usize = 8000;
const TOPICS: u64 = 64;
const QUERIES: usize = 300;

fn rng(s: &mut u64) -> f32 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    (*s % 2_000_001) as f32 / 1_000_000.0 - 1.0
}

/// A point near topic `t`: real embeddings cluster by topic, with spread inside each.
fn near(t: u64, seed: u64, spread: f32) -> Vec<f32> {
    let (mut c, mut s) = (t.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1, seed.wrapping_mul(0x2545_F491_4F6C_DD1D) | 1);
    (0..D).map(|_| rng(&mut c) + spread * rng(&mut s)).collect()
}

fn cos(a: &[f32], b: &[f32]) -> f32 {
    let (d, na, nb) = a.iter().zip(b).fold((0.0, 0.0, 0.0), |(d, na, nb), (x, y)| (d + x * y, na + x * x, nb + y * y));
    d / (na * nb).sqrt()
}

/// The mean share of the true top 10 (by exact cosine over every memory) that recall returns.
fn recall_at_10(s: &Store, ids: &[Id], vecs: &[Vec<f32>]) -> f64 {
    let mut total = 0.0;
    for q in 0..QUERIES {
        let cue = near(q as u64 % TOPICS, 1_000_000 + q as u64, 0.9);
        let mut exact: Vec<(f32, usize)> = vecs.iter().enumerate().map(|(i, v)| (cos(&cue, v), i)).collect();
        exact.sort_by(|a, b| b.0.total_cmp(&a.0));
        let truth: HashSet<Id> = exact[..10].iter().map(|(_, i)| ids[*i]).collect();
        let got = s.recall("", &cue, RecallOpts { k: 10, probe: None, meaning_weight: Some(1.0) }).unwrap();
        total += got.iter().filter(|h| truth.contains(&h.memory_id)).count() as f64 / 10.0;
    }
    total / QUERIES as f64
}

#[test]
fn recall_finds_the_true_top_10_and_exact_words() {
    let root = std::env::temp_dir().join(format!("varvo-quality-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let mut m = Manifest::new("quality", D as u16, new_id(), 0);
    m.clusters.target_records = 400; // about 20 clusters, so probing matters
    let s = Store::create(&root, &m).unwrap();
    let vecs: Vec<Vec<f32>> = (0..N).map(|i| near(i as u64 % TOPICS, i as u64, 0.9)).collect();
    // every memory has one rare word of its own, as a name or a number would be
    let text = |i: usize| format!("note {i} about topic {} with tag zq{i:05}x", i as u64 % TOPICS);
    let ids = s.write_many(&(0..N).map(|i| NewMemory { text: text(i), embedding: vecs[i].clone(), trust: 3, provenance: r#"{"o":"quality"}"#.into(), ..Default::default() }).collect::<Vec<_>>()).unwrap();

    let loaded = recall_at_10(&s, &ids, &vecs);
    s.sleep(&Keep).unwrap(); // clusters split and pointers repaired: the placement recall then uses
    let slept = recall_at_10(&s, &ids, &vecs);

    // a cue on the memory's topic and holding its rare word picks it out of the ~125 alike
    let mut words = 0;
    for i in (0..N).step_by(N / 200) {
        let cue = near(i as u64 % TOPICS, 5_000_000 + i as u64, 0.9);
        let got = s.recall(&format!("which note has tag zq{i:05}x"), &cue, RecallOpts { k: 5, probe: None, meaning_weight: None }).unwrap();
        words += got.iter().any(|h| h.memory_id == ids[i]) as usize;
    }
    let words = words as f64 / 200.0;
    eprintln!("recall@10 after loading {loaded:.3}, after sleep {slept:.3}; exact word found {words:.3}; {} clusters", s.cluster_count());
    // measured 2026-12-26: 0.990-0.992, 0.987-0.988 and 0.430-0.440 over three runs (BENCHMARKS,
    // "Recall quality gates"); the third later ranged 0.39-0.45, so its floor leaves room for that.
    // Raise a floor when a change lifts its value
    assert!(loaded >= 0.97, "recall@10 after loading fell to {loaded:.3}");
    assert!(slept >= 0.97, "recall@10 after a sleep fell to {slept:.3}");
    assert!(words >= 0.35, "a cue's exact word found its memory only {words:.3} of the time");
    drop(s);
    let _ = fs::remove_dir_all(root);
}
