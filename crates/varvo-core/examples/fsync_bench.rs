//! Writes/s with plain fsync vs durable_sync (F_FULLFSYNC on macOS), per write vs grouped every 100 ms.
//! Usage: fsync_bench <dir> [seconds per mode]. Prints JSON. Run through `python3 bench/run.py fsync`.

use varvo_core::os_io::{durable_sync, plain_fsync};
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::time::{Duration, Instant};

fn run(dir: &str, secs: f64, sync: fn(&File) -> std::io::Result<()>, group: Option<Duration>) -> String {
    let path = format!("{dir}/fsync_bench.dat");
    let f = File::create(&path).unwrap();
    let rec = [0x5Au8; 1024];
    let (start, mut last_sync) = (Instant::now(), Instant::now());
    let (mut writes, mut off, mut syncs) = (0u64, 0u64, Vec::new());
    while start.elapsed().as_secs_f64() < secs {
        f.write_all_at(&rec, off).unwrap();
        off += rec.len() as u64;
        writes += 1;
        if group.is_none_or(|g| last_sync.elapsed() >= g) {
            let t = Instant::now();
            sync(&f).unwrap();
            syncs.push(t.elapsed().as_secs_f64() * 1e3);
            last_sync = Instant::now();
        }
    }
    sync(&f).unwrap();
    let total = start.elapsed().as_secs_f64();
    fs::remove_file(&path).unwrap();
    syncs.sort_by(f64::total_cmp);
    let pct = |p: f64| syncs[((syncs.len() - 1) as f64 * p) as usize];
    format!(
        r#"{{"writes": {writes}, "seconds": {total:.3}, "writes_per_s": {:.0}, "syncs": {}, "sync_ms_p50": {:.3}, "sync_ms_p99": {:.3}}}"#,
        writes as f64 / total,
        syncs.len(),
        pct(0.5),
        pct(0.99)
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).expect("usage: fsync_bench <dir> [seconds]");
    let secs: f64 = args.get(2).map_or(3.0, |s| s.parse().unwrap());
    let g = Some(Duration::from_millis(100));
    println!(
        r#"{{"record_bytes": 1024, "seconds_per_mode": {secs}, "fsync_per_write": {}, "durable_per_write": {}, "fsync_grouped_100ms": {}, "durable_grouped_100ms": {}}}"#,
        run(dir, secs, plain_fsync, None),
        run(dir, secs, durable_sync, None),
        run(dir, secs, plain_fsync, g),
        run(dir, secs, durable_sync, g),
    );
}
