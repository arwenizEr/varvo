//! What a store costs in RAM once opened, and the size of its locator file: `open_ram <dir>
//! <memories> [nosession]` writes that many small memories in sessions of 50 (or none), sleeps,
//! closes, then reopens and prints JSON: the heap still allocated after opening (live bytes, not RSS, which keeps
//! memory the allocator has freed), and its peak while opening.
use silt_core::{format::new_id, Keep, Manifest, NewMemory, Store};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        PEAK.fetch_max(LIVE.fetch_add(l.size(), Relaxed) + l.size(), Relaxed);
        System.alloc(l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        LIVE.fetch_sub(l.size(), Relaxed);
        PEAK.fetch_max(LIVE.fetch_add(n, Relaxed) + n, Relaxed);
        System.realloc(p, l, n)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Relaxed);
        System.dealloc(p, l)
    }
}
#[global_allocator]
static A: Counting = Counting;

fn mb(b: usize) -> f64 {
    b as f64 / 1048576.0
}

const D: u16 = 16;

/// A pseudo-random direction per memory (seeded by `i`): spread like real embeddings, so the
/// clusters split as they would. A smooth function of `i` puts every vector on one plane.
fn noise(i: usize) -> Vec<f32> {
    let mut x = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (0..D)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .collect()
}

fn batch(from: usize, to: usize, sessions: bool) -> Vec<NewMemory> {
    (from..to)
        .map(|i| NewMemory {
            text: format!("note {i} about topic{}", i % 997),
            embedding: noise(i),
            trust: 3,
            session_no: if sessions { 1 + (i / 50) as u64 } else { 0 },
            provenance: r#"{"o":1}"#.into(),
            ..Default::default()
        })
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (dir, n): (std::path::PathBuf, usize) = (std::path::Path::new(&a[1]).join("store"), a[2].parse().unwrap());
    let s = Store::create(&dir, &Manifest::new("ram", D, new_id(), 0)).unwrap();
    let sessions = a.len() <= 3;
    for start in (0..n).step_by(10_000) {
        s.write_many(&batch(start, (start + 10_000).min(n), sessions)).unwrap();
    }
    s.sleep(&Keep).unwrap();
    s.close().unwrap();
    let before = LIVE.load(Relaxed);
    PEAK.store(before, Relaxed);
    let s = Store::open(&dir).unwrap();
    let (live, peak) = (LIVE.load(Relaxed) - before, PEAK.load(Relaxed) - before);
    let t = std::time::Instant::now();
    let replay = s.replay(1 + (n / 100) as u64).unwrap().len();
    let replay_us = t.elapsed().as_micros();
    let t = std::time::Instant::now();
    for k in 1..=20 {
        s.replay(1 + (n / 50 / 21 * k) as u64).unwrap();
    }
    let replay_warm_us = t.elapsed().as_micros() / 20;
    let locator = std::fs::metadata(dir.join("locator.silt")).map(|m| m.len()).unwrap_or(0);
    // a sleep that saves the locator: a quarter more memories, so its share rule calls for it
    s.write_many(&batch(n, n + n / 4, sessions)).unwrap();
    s.flush().unwrap();
    let before = LIVE.load(Relaxed);
    PEAK.store(before, Relaxed);
    let t = std::time::Instant::now();
    s.sleep(&Keep).unwrap();
    let (sleep_ms, sleep_peak) = (t.elapsed().as_millis(), PEAK.load(Relaxed) - before);
    println!("{{\"memories\": {n}, \"open_heap_mb\": {:.1}, \"open_peak_mb\": {:.1}, \"locator_bytes\": {locator}, \"replay_found\": {replay}, \"replay_us\": {replay_us}, \"replay_other_sessions_us\": {replay_warm_us}, \"sleep_after_adding_a_quarter_peak_mb\": {:.1}, \"sleep_ms\": {sleep_ms}}}", mb(live), mb(peak), mb(sleep_peak));
    drop(s);
}
