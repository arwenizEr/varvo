//! The owner's recall latency, alone and while 4 guests write at full speed: first guests of this
//! store, then (the control, the same work) guests of another store whose owner runs in this
//! process too. The difference is what draining into this store costs its recall.
//! `guests_bench <dir> [memories]`, or `python3 bench/run.py guests`. Prints JSON.

use varvo_core::format::new_id;
use varvo_core::{Manifest, NewMemory, RecallOpts, Store};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

const D: usize = 384;

fn emb(i: usize) -> Vec<f32> {
    (0..D).map(|j| ((i * 31 + j * 7) as f32 * 0.011).sin()).collect()
}

fn mem(i: usize) -> NewMemory {
    NewMemory { text: format!("memory number {i} about topic {}", i % 97), embedding: emb(i), trust: 3, provenance: r#"{"origin":"bench"}"#.into(), ..Default::default() }
}

fn recall_us(s: &Store, i: usize) -> f64 {
    let start = Instant::now();
    s.recall("topic 42", &emb(i * 13 + 5), RecallOpts { k: 10, probe: None, meaning_weight: None }).unwrap();
    start.elapsed().as_secs_f64() * 1e6
}

fn p50(mut t: Vec<f64>) -> f64 {
    t.sort_by(f64::total_cmp);
    t[t.len() / 2]
}

/// The owner's recall p50 with the writers running and with them paused, in alternating short
/// windows so both see nearly the same store size; and the writes per second while running.
fn paired(owner: &Store, roots: &[PathBuf], n: usize) -> (f64, f64, f64) {
    let (stop, run, written) = (AtomicBool::new(false), AtomicBool::new(false), AtomicUsize::new(0));
    std::thread::scope(|s| {
        for (g, root) in roots.iter().enumerate() {
            let (stop, run, written) = (&stop, &run, &written);
            s.spawn(move || {
                let st = Store::join(root).unwrap();
                let mut i = n + g * 1_000_000;
                while !stop.load(Ordering::Relaxed) {
                    if !run.load(Ordering::Relaxed) {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                        continue;
                    }
                    st.write(&mem(i)).unwrap().1.wait().unwrap();
                    written.fetch_add(1, Ordering::Relaxed);
                    i += 1;
                }
                st.close().unwrap();
            });
        }
        let (mut on, mut off, mut busy_secs) = (Vec::new(), Vec::new(), 0.0);
        for round in 0..60 {
            run.store(true, Ordering::Relaxed);
            let t = Instant::now();
            std::thread::sleep(std::time::Duration::from_millis(50));
            on.extend((0..5).map(|i| recall_us(owner, round * 10 + i)));
            busy_secs += t.elapsed().as_secs_f64();
            run.store(false, Ordering::Relaxed);
            std::thread::sleep(std::time::Duration::from_millis(250)); // the last drain lands
            off.extend((0..5).map(|i| recall_us(owner, round * 10 + 5 + i)));
        }
        stop.store(true, Ordering::Relaxed);
        (p50(on), p50(off), written.load(Ordering::Relaxed) as f64 / busy_secs)
    })
}

fn fresh(p: &Path) -> Store {
    let _ = std::fs::remove_dir_all(p);
    Store::create(p, &Manifest::new("bench", D as u16, new_id(), 0)).unwrap()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let base = PathBuf::from(&args[1]).join("guests");
    let n: usize = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(20_000);
    let root = base.join("shared");
    let other = base.join("other");
    let owner = fresh(&root);
    owner.write_many(&(0..n).map(mem).collect::<Vec<_>>()).unwrap();
    let other_owner = fresh(&other);
    for i in 0..100 {
        recall_us(&owner, i); // warm the page cache
    }
    let mut out = Vec::new();
    for (name, roots) in [("this_store", vec![root.clone(); 4]), ("another_store", vec![other.clone(); 4])] {
        let (on, off, rate) = paired(&owner, &roots, n);
        out.push(format!(r#""{name}": {{"recall_p50_us_writing": {on:.0}, "recall_p50_us_paused": {off:.0}, "change_pct": {:.1}, "guest_writes_per_s": {rate:.0}}}"#, (on / off - 1.0) * 100.0));
    }
    println!(r#"{{"memories": {n}, "guests": 4, {}}}"#, out.join(", "));
    owner.close().unwrap();
    other_owner.close().unwrap();
    std::fs::remove_dir_all(&base).unwrap();
}
