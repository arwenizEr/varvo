//! Disk use over a simulated year on the agent clock, decay on vs off.
//! Each day: 50 writes (~600-byte texts, 384-dim embeddings), 20 recalls, 4 active hours, a sleep.
//! Usage: year_sim <dir> [days]. Prints JSON. Run through `python3 bench/run.py year`.

use varvo_core::format::new_id;
use varvo_core::{Manifest, NewMemory, RecallOpts, Store, Truncate};
use std::path::Path;

const DIMS: usize = 384;
const HOUR: i64 = 3_600_000_000;

/// (bytes this process has read from and written to disk), from the OS's own counters.
fn disk_io() -> (u64, u64) {
    #[cfg(target_vendor = "apple")]
    {
        let mut r: libc::rusage_info_v2 = unsafe { std::mem::zeroed() };
        let ok = unsafe { libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V2, &mut r as *mut _ as *mut libc::rusage_info_t) } == 0;
        if ok { (r.ri_diskio_bytesread, r.ri_diskio_byteswritten) } else { (0, 0) }
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let io = std::fs::read_to_string("/proc/self/io").unwrap_or_default();
        let get = |k: &str| io.lines().find_map(|l| l.strip_prefix(k)).and_then(|v| v.trim().parse().ok()).unwrap_or(0);
        (get("read_bytes:"), get("write_bytes:"))
    }
}

/// Bytes in the cluster folders' files whose name starts with `prefix` (s = segments).
fn sized(p: &Path, prefix: &str) -> u64 {
    std::fs::read_dir(p.join("clusters")).map_or(0, |d| {
        d.flatten()
            .flat_map(|c| std::fs::read_dir(c.path()).into_iter().flatten().flatten())
            .filter(|f| f.file_name().to_str().is_some_and(|n| n.starts_with(prefix)))
            .map(|f| f.metadata().map_or(0, |m| m.len()))
            .sum()
    })
}

fn files(p: &Path) -> u64 {
    std::fs::read_dir(p).map_or(0, |d| d.flatten().map(|e| if e.path().is_dir() { files(&e.path()) } else { 1 }).sum())
}

fn size(p: &Path) -> u64 {
    std::fs::read_dir(p).map_or(0, |d| d.flatten().map(|e| if e.path().is_dir() { size(&e.path()) } else { e.metadata().map_or(0, |m| m.len()) }).sum())
}

fn vector(i: u64) -> Vec<f32> {
    let mut s = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let topic = (i % 40) as usize;
    (0..DIMS)
        .map(|d| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (if d % 40 == topic { 1.0 } else { 0.0 }) + (s % 1000) as f32 / 4000.0
        })
        .collect()
}

fn run(dir: &str, days: u64, decay: bool) -> String {
    let root = format!("{dir}/year-{decay}");
    let mut m = Manifest::new("sim", DIMS as u16, new_id(), 0);
    if !decay {
        m.strength.level_thresholds = [-1e9; 3]; // nothing ever fades or merges
    }
    let s = Store::create(Path::new(&root), &m).unwrap();
    let words = "the user mentioned that the meeting about the quarterly plan moved to thursday and asked to keep the notes short";
    let mut rows = Vec::new();
    let mut n = 0u64;
    let (mut logical, io0) = (0u64, disk_io());
    for day in 1..=days {
        let day_start = disk_io().1;
        let pending: Vec<_> = (0..50)
            .map(|_| {
                n += 1;
                let text = format!("day {day} item {n}: {}", words.repeat(5));
                logical += text.len() as u64 + DIMS as u64 + 4; // the text and an int8 embedding
                s.write(&NewMemory { text, embedding: vector(n), trust: 3, provenance: r#"{"origin":"sim"}"#.into(), ..Default::default() }).unwrap().1
            })
            .collect();
        for p in pending {
            p.wait().unwrap();
        }
        let writes_written = disk_io().1 - day_start;
        let recalls: u64 = std::env::var("RECALLS").map_or(20, |v| v.parse().unwrap());
        for q in 0..recalls {
            let target = 1 + (n * 7919 + q * 104_729) % n;
            s.recall("", &vector(target), RecallOpts { k: 10, probe: None, meaning_weight: Some(1.0) }).unwrap();
        }
        s.advance_agent_clock(4 * HOUR);
        let before = varvo_core::os_io::SYNCS.load(std::sync::atomic::Ordering::Relaxed);
        let io_before = disk_io().1;
        let r = s.sleep(&Truncate).unwrap();
        let sleep_written = disk_io().1 - io_before;
        let sleep_syncs = varvo_core::os_io::SYNCS.load(std::sync::atomic::Ordering::Relaxed) - before;
        if day % 30 == 0 || day == days {
            let root = Path::new(&root);
            let (clusters, archive, journal) = (size(&root.join("clusters")), size(&root.join("archive")), size(&root.join("journal")));
            let io = disk_io();
            let (read, written) = (io.0 - io0.0, io.1 - io0.1);
            rows.push(format!(
                r#"{{"day": {day}, "memories": {n}, "clusters_bytes": {clusters}, "segment_bytes": {}, "index_bytes": {}, "vectors_bytes": {}, "archive_bytes": {archive}, "archive_files": {}, "journal_bytes": {journal}, "clusters": {}, "files": {}, "disk_written_bytes": {written}, "disk_read_bytes": {read}, "write_amplification": {:.2}, "syncs_in_last_sleep": {sleep_syncs}, "bytes_written_in_last_sleep": {sleep_written}, "bytes_written_by_last_writes": {writes_written}, "last_sleep": "{r:?}"}}"#,
                sized(root, "s"),
                sized(root, "index"),
                sized(root, "vectors"),
                files(&root.join("archive")),
                s.clusters().len(),
                files(root),
                written as f64 / logical as f64
            ));
            eprintln!("decay {decay} {}", rows.last().unwrap());
        }
    }
    drop(s);
    std::fs::remove_dir_all(&root).unwrap();
    format!("[{}]", rows.join(", "))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).expect("usage: year_sim <dir> [days]");
    let days: u64 = args.get(2).map_or(365, |d| d.parse().unwrap());
    println!(r#"{{"days": {days}, "writes_per_day": 50, "active_hours_per_day": 4, "decay_on": {}, "decay_off": {}}}"#, run(dir, days, true), run(dir, days, false));
}
