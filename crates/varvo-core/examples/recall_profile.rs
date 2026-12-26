//! Recall time on a store of synthetic memories, for profiling (docs/BENCHMARKS.md, "Where recall
//! spends its time"). Usage: recall_profile <dir> [memories] [queries] [seconds to keep querying].
//! Builds the store once (kept in <dir> for the next run), then recalls with text and embedding
//! cues; prints JSON. Run it under `sample <pid>` (macOS) or `perf record` (Linux) to see where the
//! time goes.

use varvo_core::format::new_id;
use varvo_core::{Manifest, NewMemory, RecallOpts, Store};
use std::path::Path;
use std::time::Instant;

const DIMS: u16 = 384;

/// A small deterministic generator, so every run builds the same store.
fn rng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// Embeddings around 64 topics, as real ones cluster; text from a 5,000-word vocabulary.
fn memory(i: u64) -> (String, Vec<f32>) {
    let mut s = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let topic = i % 64;
    let mut t = topic.wrapping_mul(0x2545_F491_4F6C_DD1D) | 1;
    let embedding = (0..DIMS).map(|_| (rng(&mut t) % 1000) as f32 / 1000.0 - 0.5 + ((rng(&mut s) % 1000) as f32 / 1000.0 - 0.5) * 0.6).collect();
    let text = (0..40).map(|_| format!("w{}", rng(&mut s) % 5000)).collect::<Vec<_>>().join(" ");
    (text, embedding)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).expect("usage: recall_profile <dir> [memories] [queries] [seconds]");
    let n: u64 = args.get(2).map_or(100_000, |a| a.parse().unwrap());
    let queries: u64 = args.get(3).map_or(200, |a| a.parse().unwrap());
    let secs: f64 = args.get(4).map_or(0.0, |a| a.parse().unwrap());
    let root = Path::new(dir).join(format!("store-{n}"));
    let built = Instant::now();
    if !root.exists() {
        let s = Store::create(&root, &Manifest::new("profile", DIMS, new_id(), 0)).unwrap();
        for chunk in (0..n).collect::<Vec<_>>().chunks(1000) {
            let ms: Vec<NewMemory> = chunk.iter().map(|&i| {
                let (text, embedding) = memory(i);
                NewMemory { text, embedding, trust: 2, source_kind: 1, provenance: r#"{"origin":"recall_profile"}"#.into(), ..Default::default() }
            }).collect();
            s.write_many(&ms).unwrap();
        }
        s.sleep(&varvo_core::Keep).unwrap(); // splits clusters to their target size
        s.close().unwrap();
    }
    let build_s = built.elapsed().as_secs_f64();
    let opened = Instant::now();
    let s = Store::open(&root).unwrap();
    let open_ms = opened.elapsed().as_secs_f64() * 1e3;
    let mut lat = Vec::new();
    let start = Instant::now();
    let mut q = 0u64;
    while q < queries || start.elapsed().as_secs_f64() < secs {
        let (text, embedding) = memory(1_000_000 + q);
        let cue: String = text.split(' ').take(6).collect::<Vec<_>>().join(" ");
        let t = Instant::now();
        let hits = s.recall(&cue, &embedding, RecallOpts { k: 10, probe: None, meaning_weight: None }).unwrap();
        lat.push(t.elapsed().as_secs_f64() * 1e3);
        assert!(!hits.is_empty());
        q += 1;
    }
    lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |p: f64| lat[((lat.len() - 1) as f64 * p) as usize];
    println!(
        "{{\"memories\": {n}, \"clusters\": {}, \"build_s\": {build_s:.1}, \"open_ms\": {open_ms:.1}, \"queries\": {}, \"p50_ms\": {:.3}, \"p90_ms\": {:.3}, \"p99_ms\": {:.3}}}",
        s.cluster_count(),
        lat.len(),
        pct(0.5),
        pct(0.9),
        pct(0.99)
    );
    s.close().unwrap();
}
