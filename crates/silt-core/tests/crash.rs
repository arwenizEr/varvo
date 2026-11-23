//! kill -9 tests (slow): `cargo test --test crash -- --ignored`.
//! A child process writes and prints each memory id once its flush returned; the parent kills it
//! at a random moment, reopens the store, and checks every acknowledged memory is there and intact.

use silt_core::format::*;
use silt_core::{Manifest, Store};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::Duration;

const ENV: &str = "SILT_CRASH_DIR";
const DIMS: u16 = 8;

fn hex(id: &Id) -> String {
    id.iter().map(|b| format!("{b:02x}")).collect()
}

fn version(id: Id) -> Record {
    Record::Version(VersionRecord {
        class: 0,
        level: 0,
        source_kind: 0,
        trust: 3,
        older_in_archive: false,
        memory_id: id,
        version_id: new_id(),
        prev_version_id: [0; 16],
        created_at: 0,
        first_seen: 0,
        last_access: [0; 3],
        access_count: 0,
        strength: 0.0,
        expires_at: 0,
        model_hash: [0; 8],
        cluster_no: 0,
        importance: 0,
        session_no: 0,
        embedding: Embedding::from_f32_f16(&(0..DIMS).map(|i| (id[15] as f32 + i as f32).cos()).collect::<Vec<_>>()),
        body: Body::text(&format!("memory {}", hex(&id))),
    })
}

/// Runs only as the child of `kill_9_never_loses_an_acknowledged_write`.
#[test]
#[ignore]
fn child_writer() {
    let Ok(dir) = std::env::var(ENV) else { return };
    let root = std::path::Path::new(&dir);
    let s = if root.join("MANIFEST").exists() {
        Store::open(root).unwrap()
    } else {
        let mut m = Manifest::new("crash-embed", DIMS, new_id(), 0);
        m.segments.seal_bytes = 8192;
        Store::create(root, &m).unwrap()
    };
    while s.clusters().len() < 4 {
        s.create_cluster().unwrap();
    }
    let mut out = std::io::stdout().lock();
    loop {
        let batch: Vec<Id> = (0..500).map(|_| new_id()).collect();
        let pending: Vec<_> = batch.iter().map(|id| s.append(1 + id[15] as u32 % 4, version(*id))).collect();
        for p in pending {
            p.wait().unwrap(); // acknowledged only after its group commit
        }
        for id in &batch {
            writeln!(out, "ack {}", hex(id)).unwrap();
        }
        out.flush().unwrap();
    }
}

#[test]
#[ignore]
fn kill_9_never_loses_an_acknowledged_write() {
    let dir = std::env::temp_dir().join(format!("silt-crash-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut acked: Vec<String> = Vec::new();
    for run in 0..30 {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "child_writer", "--ignored", "--nocapture"])
            .env(ENV, &dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let reader = std::thread::spawn(move || {
            BufReader::new(stdout).lines().map_while(|l| l.ok()).filter_map(|l| l.strip_prefix("ack ").map(str::to_owned)).collect::<Vec<_>>()
        });
        std::thread::sleep(Duration::from_millis(50 + new_id()[15] as u64 * 2));
        child.kill().unwrap(); // SIGKILL on Unix
        child.wait().unwrap();
        let got = reader.join().unwrap();
        assert!(!got.is_empty() || run > 0, "child wrote nothing; is it running?");
        acked.extend(got);

        let s = Store::open(&dir).unwrap();
        let found: std::collections::HashMap<String, (u32, IndexEntry)> =
            s.clusters().into_iter().flat_map(|c| c.index.entries.into_iter().map(move |(id, e)| (hex(&id), (c.no, e)))).collect();
        for h in &acked {
            let &(c, e) = found.get(h).unwrap_or_else(|| panic!("run {run}: acknowledged memory {h} lost"));
            let Record::Version(v) = s.read_record(c, e.segment_no, e.offset).unwrap() else { panic!("not a version") };
            assert_eq!(v.body.text.unwrap(), format!("memory {h}"), "run {run}: memory {h} wrong");
        }
    }
    eprintln!("{} acknowledged memories across 30 kills, none lost or wrong", acked.len());
    std::fs::remove_dir_all(&dir).unwrap();
}
