//! Write speed per durability mode through the store's shard writers, about 1 KiB per memory.
//! Usage: write_bench <dir> [seconds per mode]. Prints JSON. Run through `python3 bench/run.py writes`.

use varvo_core::format::new_id;
use varvo_core::{Manifest, NewMemory, Store};
use std::sync::mpsc::channel;
use std::time::Instant;

const DIMS: u16 = 384;

fn mem(i: usize) -> NewMemory {
    let embedding = (0..DIMS).map(|j| ((i * 31 + j as usize) as f32).sin()).collect();
    NewMemory { text: format!("{i:0>200}"), embedding, class: 0, source_kind: 1, trust: 2, importance: 0, provenance: r#"{"origin":"write_bench"}"#.into(), session_no: 0, keep: Vec::new(), cache_key: None, links: Vec::new(), entities: Vec::new(), sources: Vec::new(), terms: Vec::new(), ttl_seconds: None, media: None }
}

/// `wait_each`: the caller waits for every write before the next; otherwise writes are pipelined
/// and a second thread collects the acknowledgments.
fn run(dir: &str, secs: f64, group_commit_ms: u64, wait_each: bool) -> String {
    let root = format!("{dir}/store-{group_commit_ms}-{wait_each}");
    let mut m = Manifest::new("bench", DIMS, new_id(), 0);
    m.durability.group_commit_ms = group_commit_ms;
    let s = Store::create(std::path::Path::new(&root), &m).unwrap();
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    let collector = (!wait_each).then(|| {
        let (tx, rx) = channel::<(Instant, varvo_core::Pending)>();
        (tx, std::thread::spawn(move || rx.into_iter().map(|(t, p)| { p.wait().unwrap(); ms(t) }).collect::<Vec<f64>>()))
    });
    let (start, mut n, mut lat) = (Instant::now(), 0, Vec::new());
    while start.elapsed().as_secs_f64() < secs {
        let t = Instant::now();
        let (_, p) = s.write(&mem(n)).unwrap();
        match &collector {
            Some((tx, _)) => tx.send((t, p)).unwrap(),
            None => {
                p.wait().unwrap();
                lat.push(ms(t));
            }
        }
        n += 1;
    }
    if let Some((tx, h)) = collector {
        drop(tx);
        lat = h.join().unwrap();
    }
    let total = start.elapsed().as_secs_f64();
    lat.sort_by(f64::total_cmp);
    s.close().unwrap();
    std::fs::remove_dir_all(&root).unwrap();
    let pct = |p: f64| lat[((lat.len() - 1) as f64 * p) as usize];
    format!(
        r#"{{"writes": {n}, "seconds": {total:.3}, "writes_per_s": {:.0}, "ack_ms_p50": {:.3}, "ack_ms_p99": {:.3}}}"#,
        n as f64 / total,
        pct(0.5),
        pct(0.99)
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).expect("usage: write_bench <dir> [seconds]");
    let secs: f64 = args.get(2).map_or(3.0, |s| s.parse().unwrap());
    println!(
        r#"{{"record_bytes_about": 1024, "seconds_per_mode": {secs}, "fsync_each_write_waited": {}, "group_10ms_pipelined": {}, "group_100ms_pipelined": {}}}"#,
        run(dir, secs, 0, true),
        run(dir, secs, 10, false),
        run(dir, secs, 100, false),
    );
}
