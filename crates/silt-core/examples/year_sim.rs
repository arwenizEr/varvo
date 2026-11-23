//! Disk use over a simulated year on the agent clock, decay on vs off.
//! Each day: 50 writes (~600-byte texts, 384-dim embeddings), 20 recalls, 4 active hours, a sleep.
//! Usage: year_sim <dir> [days]. Prints JSON. Run through `python3 bench/run.py year`.

use silt_core::format::new_id;
use silt_core::{Manifest, NewMemory, RecallOpts, Store, Truncate};
use std::path::Path;

const DIMS: usize = 384;
const HOUR: i64 = 3_600_000_000;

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
    for day in 1..=days {
        let pending: Vec<_> = (0..50)
            .map(|_| {
                n += 1;
                let text = format!("day {day} item {n}: {}", words.repeat(5));
                s.write(&NewMemory { text, embedding: vector(n), trust: 3, provenance: r#"{"origin":"sim"}"#.into(), ..Default::default() }).unwrap().1
            })
            .collect();
        for p in pending {
            p.wait().unwrap();
        }
        for q in 0..20 {
            let target = 1 + (n * 7919 + q * 104_729) % n;
            s.recall("", &vector(target), RecallOpts { k: 10, probe: None, meaning_weight: Some(1.0) }).unwrap();
        }
        s.advance_agent_clock(4 * HOUR);
        let r = s.sleep(&Truncate).unwrap();
        if day % 30 == 0 || day == days {
            let root = Path::new(&root);
            let (clusters, archive, journal) = (size(&root.join("clusters")), size(&root.join("archive")), size(&root.join("journal")));
            rows.push(format!(
                r#"{{"day": {day}, "memories": {n}, "clusters_bytes": {clusters}, "archive_bytes": {archive}, "journal_bytes": {journal}, "clusters": {}, "last_sleep": "{r:?}"}}"#,
                s.clusters().len()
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
