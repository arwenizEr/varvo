//! The heap an open of an existing store peaks at, and what it holds after: `open_peak <dir>`.
//! For comparing changes to open on one store, built once with `open_ram`.
use varvo_core::Store;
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

fn main() {
    let dir = std::env::args().nth(1).expect("open_peak <dir>");
    let before = LIVE.load(Relaxed);
    PEAK.store(before, Relaxed);
    let t = std::time::Instant::now();
    let s = Store::open(std::path::Path::new(&dir)).unwrap();
    let (ms, live, peak) = (t.elapsed().as_millis(), LIVE.load(Relaxed) - before, PEAK.load(Relaxed) - before);
    println!("{{\"open_ms\": {ms}, \"open_heap_mb\": {:.1}, \"open_peak_mb\": {:.1}}}", live as f64 / 1048576.0, peak as f64 / 1048576.0);
    s.close().unwrap(); // saves the caches: the next open measures a clean store
}
