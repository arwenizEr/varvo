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

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (dir, n): (std::path::PathBuf, usize) = (std::path::Path::new(&a[1]).join("store"), a[2].parse().unwrap());
    const D: u16 = 16;
    let s = Store::create(&dir, &Manifest::new("ram", D, new_id(), 0)).unwrap();
    for start in (0..n).step_by(10_000) {
        let ms: Vec<NewMemory> = (start..(start + 10_000).min(n))
            .map(|i| NewMemory {
                text: format!("note {i} about topic{}", i % 997),
                embedding: (0..D as usize).map(|j| ((i * 7 + j * 3) as f32 * 0.37).sin()).collect(),
                trust: 3,
                session_no: if a.len() > 3 { 0 } else { 1 + (i / 50) as u64 },
                provenance: r#"{"o":1}"#.into(),
                ..Default::default()
            })
            .collect();
        s.write_many(&ms).unwrap();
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
    println!("{{\"memories\": {n}, \"open_heap_mb\": {:.1}, \"open_peak_mb\": {:.1}, \"locator_bytes\": {locator}, \"replay_found\": {replay}, \"replay_us\": {replay_us}, \"replay_other_sessions_us\": {replay_warm_us}}}", mb(live), mb(peak));
    drop(s);
}
